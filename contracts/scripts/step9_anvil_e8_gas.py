import csv
import hashlib
import statistics
from pathlib import Path

import vyper
from web3 import Web3

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "contracts" / "contracts"
OUT_CSV = REPO_ROOT / "results" / "tables" / "gas_report.csv"
ANVIL_URL = "http://127.0.0.1:8545"


def compile_vyper(filename: str):
    src = (CONTRACTS_DIR / filename).read_text(encoding="utf-8")
    out = vyper.compile_code(src, output_formats=["abi", "bytecode"])
    return out["abi"], out["bytecode"]


def deploy_contract(w3: Web3, sender: str, filename: str, *ctor_args):
    abi, bytecode = compile_vyper(filename)
    factory = w3.eth.contract(abi=abi, bytecode=bytecode)
    tx_hash = factory.constructor(*ctor_args).transact({"from": sender})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    assert receipt.status == 1, f"Deploy {filename} failed!"
    contract = w3.eth.contract(address=receipt.contractAddress, abi=abi)
    return contract, receipt.gasUsed


def send_tx(w3: Web3, fn_call, sender: str):
    tx_hash = fn_call.transact({"from": sender})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    assert receipt.status == 1, "Transaction reverted!"
    return receipt


def fake_addr(seed_str: str) -> str:
    raw20 = hashlib.sha256(seed_str.encode()).digest()[:20]
    return Web3.to_checksum_address("0x" + raw20.hex())


def main():
    w3 = Web3(Web3.HTTPProvider(ANVIL_URL))
    assert w3.is_connected(), "Chưa bật Anvil! Hãy mở 1 terminal riêng và chạy lệnh: anvil"

    accts = w3.eth.accounts
    owner, reporter, creator = accts[0], accts[1], accts[2]
    victims = accts[3:8]  # 5 ví nạn nhân

    print(f"Đã kết nối Anvil (chain_id={w3.eth.chain_id}, block={w3.eth.block_number})")

    # =========================================================================
    # 1. DEPLOY 3 SMART CONTRACT THẬT LÊN ANVIL
    # =========================================================================
    registry, reg_gas = deploy_contract(w3, owner, "RugRiskRegistry.vy", 7000, 604800)
    scam, _ = deploy_contract(w3, creator, "MockToken.vy", "Scam Token", "SCAM", 10**24)
    weth, _ = deploy_contract(w3, creator, "MockToken.vy", "Mock WETH", "mWETH", 10**24)
    pool1, pool_gas = deploy_contract(w3, creator, "GuardedPool.vy", registry.address, scam.address, weth.address)

    print("\n=== ĐỊA CHỈ SMART CONTRACT VỪA DEPLOY LÊN ANVIL ===")
    print(f"  RugRiskRegistry : {registry.address} (deploy gas={reg_gas:,})")
    print(f"  MockToken SCAM  : {scam.address}")
    print(f"  MockToken mWETH : {weth.address}")
    print(f"  GuardedPool #1  : {pool1.address} (deploy gas={pool_gas:,})")

    model_id = hashlib.sha256(b"rugbench_d1_rf_v1").digest()
    meta_hash = hashlib.sha256(b"meta_v1").digest()
    send_tx(w3, registry.functions.add_reporter(reporter), owner)
    send_tx(w3, registry.functions.register_model(model_id, meta_hash), owner)

    # =========================================================================
    # 2. MÔ PHỎNG RUG PULL (E8): LƯỢT 1 (CHƯA GẮN CỜ) vs LƯỢT 2 (ĐÃ GẮN CỜ)
    # =========================================================================
    print("\n=== MÔ PHỎNG RUG PULL (E8) ===")
    for v in victims:
        send_tx(w3, weth.functions.transfer(v, 10**20), creator)

    # --- Lượt 1: Chưa gắn cờ -> 5 ví nạn nhân mua SCAM, rồi creator rút sạch thanh khoản ---
    send_tx(w3, scam.functions.approve(pool1.address, 10**23), creator)
    send_tx(w3, weth.functions.approve(pool1.address, 10**23), creator)
    send_tx(w3, pool1.functions.add_liquidity(10**22, 10**21, False), creator)

    bought_victims = 0
    for v in victims:
        send_tx(w3, weth.functions.approve(pool1.address, 10**19), v)
        send_tx(w3, pool1.functions.swap(weth.address, 10**19, 1, False), v)
        bought_victims += 1

    creator_shares = pool1.functions.shares(creator).call()
    creator_weth_before = weth.functions.balanceOf(creator).call()
    send_tx(w3, pool1.functions.remove_liquidity(creator_shares), creator)
    stolen_weth = weth.functions.balanceOf(creator).call() - creator_weth_before
    print(f"  [Lượt 1 - Không bảo vệ] {bought_victims}/5 nạn nhân đã mua SCAM -> Creator rút chạy {stolen_weth / 10**18:.2f} mWETH!")

    # --- Lượt 2: AI gắn cờ SCAM (score = 9200 >= 7000) -> 5/5 nạn nhân được bảo vệ ---
    pool2, _ = deploy_contract(w3, creator, "GuardedPool.vy", registry.address, scam.address, weth.address)
    send_tx(w3, scam.functions.approve(pool2.address, 10**23), creator)
    send_tx(w3, weth.functions.approve(pool2.address, 10**23), creator)
    send_tx(w3, pool2.functions.add_liquidity(10**22, 10**21, False), creator)

    send_tx(
        w3,
        registry.functions.submit_score(scam.address, 9200, hashlib.sha256(b"scam_f").digest(), model_id),
        reporter,
    )

    blocked = 0
    for v in victims:
        send_tx(w3, weth.functions.approve(pool2.address, 10**19), v)
        try:
            send_tx(w3, pool2.functions.swap(weth.address, 10**19, 1, False), v)
        except Exception as e:
            assert "high-risk token" in str(e)
            blocked += 1
    print(f"  [Lượt 2 - Đã gắn cờ AI] {blocked}/5 nạn nhân ĐƯỢC CHẶN AN TOÀN (0 mWETH thiệt hại)!")

    # Kiểm chứng tùy chọn accept_risk=True vẫn hoạt động & phát event RiskWarning
    rcpt_optin = send_tx(w3, pool2.functions.swap(weth.address, 10**19, 1, True), victims[0])
    warnings = pool2.events.RiskWarning().process_receipt(rcpt_optin)
    assert len(warnings) == 1 and warnings[0]["args"]["score"] == 9200
    print(f"  [Opt-in accept_risk=True] Đi qua thành công + phát event RiskWarning(score={warnings[0]['args']['score']})")

    # =========================================================================
    # 3. ĐO GAS CHUẨN TRÊN ANVIL (T5-01, 5 vòng lặp) -> results/tables/gas_report.csv
    # =========================================================================
    print("\n=== ĐO GAS CHI TIẾT TRÊN ANVIL (T5-01) ===")
    N_RUNS = 5
    samples = {
        "submit_score_cold": [],
        "submit_score_warm": [],
        "submit_batch_1": [],
        "submit_batch_10": [],
        "submit_batch_50": [],
        "pool_add_liquidity": [],
        "pool_swap_unflagged": [],
        "pool_swap_flagged_accept_risk": [],
        "pool_remove_liquidity": [],
    }

    for r in range(N_RUNS):
        # Cold vs Warm submit_score
        tok = fake_addr(f"single_run_{r}")
        rc_cold = send_tx(
            w3, registry.functions.submit_score(tok, 8500, hashlib.sha256(f"c{r}".encode()).digest(), model_id), reporter
        )
        rc_warm = send_tx(
            w3, registry.functions.submit_score(tok, 8800, hashlib.sha256(f"w{r}".encode()).digest(), model_id), reporter
        )
        samples["submit_score_cold"].append(rc_cold.gasUsed)
        samples["submit_score_warm"].append(rc_warm.gasUsed)

        # submit_batch 1, 10, 50
        for bsz in (1, 10, 50):
            items = [
                (fake_addr(f"b_{bsz}_{r}_{i}"), 7500 + (i * 31) % 2000, hashlib.sha256(f"b{bsz}_{r}_{i}".encode()).digest(), model_id)
                for i in range(bsz)
            ]
            rc_b = send_tx(w3, registry.functions.submit_batch(items), reporter)
            samples[f"submit_batch_{bsz}"].append(rc_b.gasUsed)

        # GuardedPool operations (tạo cặp token mới mỗi vòng để đo công bằng)
        t_clean, _ = deploy_contract(w3, creator, "MockToken.vy", f"Clean{r}", f"CLN{r}", 10**24)
        p_bench, _ = deploy_contract(w3, creator, "GuardedPool.vy", registry.address, t_clean.address, weth.address)
        send_tx(w3, t_clean.functions.approve(p_bench.address, 10**23), creator)
        send_tx(w3, weth.functions.approve(p_bench.address, 10**23), creator)
        rc_add = send_tx(w3, p_bench.functions.add_liquidity(10**22, 10**21, False), creator)
        samples["pool_add_liquidity"].append(rc_add.gasUsed)

        send_tx(w3, weth.functions.approve(p_bench.address, 10**20), victims[0])
        rc_sw0 = send_tx(w3, p_bench.functions.swap(weth.address, 10**18, 1, False), victims[0])
        samples["pool_swap_unflagged"].append(rc_sw0.gasUsed)

        # Gắn cờ rồi đo swap với accept_risk=True
        send_tx(w3, registry.functions.submit_score(t_clean.address, 9100, hashlib.sha256(f"fl{r}".encode()).digest(), model_id), reporter)
        rc_sw1 = send_tx(w3, p_bench.functions.swap(weth.address, 10**18, 1, True), victims[0])
        samples["pool_swap_flagged_accept_risk"].append(rc_sw1.gasUsed)

        sh = p_bench.functions.shares(creator).call()
        rc_rem = send_tx(w3, p_bench.functions.remove_liquidity(sh), creator)
        samples["pool_remove_liquidity"].append(rc_rem.gasUsed)

    # Lưu bảng CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    batch_map = {"submit_batch_1": 1, "submit_batch_10": 10, "submit_batch_50": 50}
    rows = []
    for op, vals in samples.items():
        mean_g = statistics.mean(vals)
        std_g = statistics.stdev(vals) if len(vals) > 1 else 0.0
        n_tok = batch_map.get(op, 1)
        row = {
            "network_spec": "anvil_local",
            "operation": op,
            "n_runs": len(vals),
            "batch_size": n_tok,
            "gas_mean": round(mean_g, 1),
            "gas_std": round(std_g, 1),
            "gas_min": min(vals),
            "gas_max": max(vals),
            "gas_per_token": round(mean_g / n_tok, 1),
        }
        rows.append(row)
        print(f"  {op:30s}: mean={row['gas_mean']:10,.1f} ± {row['gas_std']:6,.1f} | per_token={row['gas_per_token']:9,.1f}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nĐã xuất bảng đo gas chuẩn -> {OUT_CSV}")


if __name__ == "__main__":
    main()