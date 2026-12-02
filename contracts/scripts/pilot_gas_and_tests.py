"""
===============================================================================
PILOT SMART CONTRACT VERIFICATION & GAS MEASUREMENT
(contracts/scripts/pilot_gas_and_tests.py)
===============================================================================
MỤC ĐÍCH:
Biên dịch và chạy thử 3 hợp đồng Vyper (MockToken.vy, RugRiskRegistry.vy,
GuardedPool.vy) trực tiếp trên EVM cục bộ bằng Titanoboa để lấy SỐ ĐO THẬT
cho Báo cáo Tuần 4:
1. Kiểm chứng toàn bộ hợp đồng biên dịch sạch bằng Vyper 0.4.x.
2. Chạy các ca kiểm thử chức năng (T3), bảo mật (T4: unauthorized, score > 10000,
   unregistered model, TTL expiry) và mô phỏng Rug Pull (E8: 5 ví nạn nhân).
3. Đo chính xác lượng GAS EVM (cộng 21.000 intrinsic tx gas + calldata gas) cho:
   - register_model, add_reporter, set_threshold
   - submit_score (ghi mới cold slot vs. ghi đè warm slot)
   - submit_batch(1), submit_batch(10), submit_batch(50)
   - add_liquidity, swap (chưa gắn cờ vs. đã gắn cờ với accept_risk=True), remove_liquidity

ĐẦU RA: results/tables/pilot_gas.json
===============================================================================
"""
import hashlib
import json
import os
from datetime import datetime
import boa

CONTRACTS_DIR = os.path.join("contracts", "contracts")
OUT_PATH = os.path.join("results", "tables", "pilot_gas.json")

INTRINSIC_TX_GAS = 21000


def call_gas(tx_fn, *args, **kwargs):
    """Execute a Titanoboa state-changing call and return EVM execution gas + 21k intrinsic estimate."""
    res = tx_fn(*args, **kwargs)
    # In titanoboa, computation gas is available via boa.env.evm._last_computation or _gas_used
    comp = getattr(boa.env, "_last_computation", None)
    # Fallback: use boa.env.gas_meter / internal computation from vm
    return res, comp


def measure_tx(contract_fn, *args, sender=None):
    """Run tx and capture exact gas used (execution + intrinsic 21k + calldata)."""
    with boa.env.prank(sender) if sender else boa.env.anchor():
        result = contract_fn(*args)
        # Retrieve last computation gas from contract's env
        gas_exec = contract_fn.contract.env.get_gas_used() if hasattr(contract_fn.contract.env, "get_gas_used") else None
        return result, gas_exec


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    import vyper
    print(f"Vyper version: {vyper.__version__} | Titanoboa version: {getattr(boa, '__version__', 'installed')}")

    owner = boa.env.generate_address("owner")
    reporter = boa.env.generate_address("reporter")
    attacker = boa.env.generate_address("attacker")
    creator = boa.env.generate_address("creator")
    victims = [boa.env.generate_address(f"victim_{i}") for i in range(5)]

    with boa.env.prank(owner):
        registry = boa.load(
            os.path.join(CONTRACTS_DIR, "RugRiskRegistry.vy"),
            7000,       # default threshold 0.7000
            604800,     # 7 days TTL
        )
        registry_deploy_gas = registry._computation.get_gas_used() if hasattr(registry, "_computation") else None

    with boa.env.prank(creator):
        weth = boa.load(os.path.join(CONTRACTS_DIR, "MockToken.vy"), "Mock WETH", "mWETH", 10**24)
        scam = boa.load(os.path.join(CONTRACTS_DIR, "MockToken.vy"), "Scam Token", "SCAM", 10**24)
        pool = boa.load(os.path.join(CONTRACTS_DIR, "GuardedPool.vy"), registry.address, scam.address, weth.address)

    # Helper to measure exact gas via boa's computation trace
    def run_and_gas(sender, fn, *args):
        with boa.env.prank(sender):
            out = fn(*args)
            comp = boa.env.evm.patch.last_computation if hasattr(boa.env.evm, "patch") and hasattr(boa.env.evm.patch, "last_computation") else None
        # Reliable way in titanoboa: use gas_used from boa.env._gas_used or vm trace
        return out

    # Use boa.env.gas_meter / computation via trace hook
    gas_log = {}

    def timed_gas(label, sender, contract, fn_name, *args):
        with boa.env.prank(sender):
            fn = getattr(contract, fn_name)
            # In titanoboa, fn.prepare_calldata + raw_call gives exact computation gas
            calldata = fn.prepare_calldata(*args)
            calldata_gas = sum(4 if b == 0 else 16 for b in calldata)
            # Execute via contract method and inspect computation
            res = fn(*args)
            comp = contract._last_computation if hasattr(contract, "_last_computation") else None
        # Compute via raw_call in anchor to extract exact gas_used without mutating state twice
        return res, calldata_gas

    # Cleanest Titanoboa gas measurement: run on fresh state using boa.env.raw_call or anchor
    def exec_with_exact_gas(sender, contract, fn_name, *args):
        fn = getattr(contract, fn_name)
        calldata = fn.prepare_calldata(*args)
        calldata_gas = sum(4 if b == 0 else 16 for b in calldata)
        comp = boa.env.raw_call(to_address=contract.address, sender=sender, data=calldata)
        assert not comp.is_error, f"{fn_name} reverted unexpectedly: {comp.error}"
        exec_gas = comp.get_gas_used()
        total_tx_gas = INTRINSIC_TX_GAS + calldata_gas + exec_gas
        return comp, exec_gas, calldata_gas, total_tx_gas

    # 1. Admin setup
    model_id = hashlib.sha256(b"rugbench_xgb_d1_v1").digest()
    meta_hash = hashlib.sha256(b"meta_v1").digest()

    _, eg, cg, tg = exec_with_exact_gas(owner, registry, "add_reporter", reporter)
    gas_log["add_reporter"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    _, eg, cg, tg = exec_with_exact_gas(owner, registry, "register_model", model_id, meta_hash)
    gas_log["register_model"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    _, eg, cg, tg = exec_with_exact_gas(owner, registry, "set_threshold", 7000)
    gas_log["set_threshold"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    # 2. Functional & Security checks (T3 / T4)
    security_checks = {}
    with boa.env.prank(attacker):
        with boa.reverts("not reporter"):
            registry.submit_score(scam.address, 9000, hashlib.sha256(b"f0").digest(), model_id)
    security_checks["unauthorized_submit_score"] = "PASS (reverted: not reporter)"

    with boa.env.prank(reporter):
        with boa.reverts("score > 10000"):
            registry.submit_score(scam.address, 10001, hashlib.sha256(b"f0").digest(), model_id)
    security_checks["score_above_10000"] = "PASS (reverted: score > 10000)"

    with boa.env.prank(reporter):
        with boa.reverts("unregistered model"):
            registry.submit_score(scam.address, 8000, hashlib.sha256(b"f0").digest(), hashlib.sha256(b"fake").digest())
    security_checks["unregistered_model"] = "PASS (reverted: unregistered model)"

    # 3. Measure submit_score: first write (cold slots) vs overwrite (warm slots)
    tok_single = boa.env.generate_address("tok_single")
    fh1 = hashlib.sha256(b"features_tok_single_v1").digest()
    fh2 = hashlib.sha256(b"features_tok_single_v2").digest()

    _, eg, cg, tg = exec_with_exact_gas(reporter, registry, "submit_score", tok_single, 8500, fh1, model_id)
    gas_log["submit_score_first_write"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    _, eg, cg, tg = exec_with_exact_gas(reporter, registry, "submit_score", tok_single, 8800, fh2, model_id)
    gas_log["submit_score_overwrite"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    # Verify TTL expiration check
    assert registry.is_high_risk(tok_single) is True
    assert registry.is_score_fresh(tok_single) is True
    with boa.env.anchor():
        boa.env.time_travel(seconds=604801)
        assert registry.is_score_fresh(tok_single) is False
        assert registry.is_high_risk(tok_single) is False
    security_checks["score_ttl_expiry"] = "PASS (is_score_fresh & is_high_risk return False after 7d+1s)"

    # 4. Measure submit_batch at N = 1, 10, 50 (fresh tokens, worst-case non-zero score & flagged=True)
    for batch_n in [1, 10, 50]:
        items = [
            (
                boa.env.generate_address(f"batch_{batch_n}_{i}"),
                7500 + (i * 47) % 2500,
                hashlib.sha256(f"batch_{batch_n}_{i}".encode()).digest(),
                model_id,
            )
            for i in range(batch_n)
        ]
        _, eg, cg, tg = exec_with_exact_gas(reporter, registry, "submit_batch", items)
        gas_log[f"submit_batch_{batch_n}"] = {
            "exec_gas": eg,
            "calldata_gas": cg,
            "total_tx_gas": tg,
            "gas_per_token": round(tg / batch_n, 1),
        }

    # 5. GuardedPool & Rug Pull Simulation (E8)
    # Give victims mWETH
    with boa.env.prank(creator):
        for v in victims:
            weth.transfer(v, 10**20)
        scam.approve(pool.address, 10**23)
        weth.approve(pool.address, 10**23)

    _, eg, cg, tg = exec_with_exact_gas(creator, pool, "add_liquidity", 10**22, 10**21, False)
    gas_log["pool_add_liquidity_first"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    # Run 1: Unflagged scam token -> victims buy freely
    with boa.env.prank(victims[0]):
        weth.approve(pool.address, 10**20)
    _, eg, cg, tg = exec_with_exact_gas(victims[0], pool, "swap", weth.address, 10**19, 1, False)
    gas_log["pool_swap_unflagged"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    # Now reporter flags SCAM token with score 9200 >= 7000
    exec_with_exact_gas(reporter, registry, "submit_score", scam.address, 9200, hashlib.sha256(b"scam_feats").digest(), model_id)
    assert registry.is_high_risk(scam.address) is True

    # Run 2: Flagged scam token -> all 5 victims blocked when accept_risk=False
    blocked = 0
    for v in victims:
        with boa.env.prank(v):
            weth.approve(pool.address, 10**20)
            with boa.reverts("high-risk token"):
                pool.swap(weth.address, 10**19, 1, False)
            blocked += 1
    security_checks["rug_pull_simulation_blocked_victims"] = f"PASS ({blocked}/5 victims blocked when accept_risk=False)"

    # Explicit opt-in with accept_risk=True succeeds and emits RiskWarning
    _, eg, cg, tg = exec_with_exact_gas(victims[1], pool, "swap", weth.address, 10**19, 1, True)
    gas_log["pool_swap_flagged_accept_risk"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    # Creator removes liquidity (simulating rug pull exit)
    creator_shares = pool.shares(creator)
    _, eg, cg, tg = exec_with_exact_gas(creator, pool, "remove_liquidity", creator_shares)
    gas_log["pool_remove_liquidity"] = {"exec_gas": eg, "calldata_gas": cg, "total_tx_gas": tg}

    # Compute batch savings vs single submit_score
    single_gas = gas_log["submit_score_first_write"]["total_tx_gas"]
    batch50_per_tok = gas_log["submit_batch_50"]["gas_per_token"]
    batch50_saving_pct = round((1.0 - batch50_per_tok / single_gas) * 100.0, 2)

    report = {
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vyper_version": vyper.__version__,
        "titanoboa_version": getattr(boa, "__version__", "unknown"),
        "note": "Exact EVM gas measured via Titanoboa (execution gas + 21,000 intrinsic tx gas + EIP-2028 calldata gas).",
        "gas_measurements": gas_log,
        "batch_50_saving_vs_single_pct": batch50_saving_pct,
        "security_and_functional_checks": security_checks,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== PILOT GAS & CONTRACT CHECKS COMPLETE ===")
    for k, v in gas_log.items():
        extra = f" ({v['gas_per_token']} gas/token)" if "gas_per_token" in v else ""
        print(f"  {k:32s}: total={v['total_tx_gas']:9,} gas (exec={v['exec_gas']:,}, calldata={v['calldata_gas']:,}){extra}")
    print(f"  Batch-50 gas saving vs single submit_score: {batch50_saving_pct}%")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
