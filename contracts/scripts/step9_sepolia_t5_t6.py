import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import vyper
from dotenv import load_dotenv
from web3 import Web3

from src.reporter.submit import load_model_and_test_batch

REGISTRY_VY = REPO_ROOT / "contracts" / "contracts" / "RugRiskRegistry.vy"
DEPLOY_INFO = REPO_ROOT / "artifacts" / "sepolia_deployment.json"
LATENCY_CSV = REPO_ROOT / "results" / "tables" / "sepolia_latency.csv"


def send_signed(w3: Web3, acct, tx_dict: dict):
    nonce = w3.eth.get_transaction_count(acct.address, "pending")
    tx_dict.pop("gasPrice", None)  # Bỏ gasPrice cũ để dùng chuẩn EIP-1559 của Sepolia
    tx_dict["from"] = acct.address
    tx_dict["nonce"] = nonce
    tx_dict["chainId"] = w3.eth.chain_id
    if "maxFeePerGas" not in tx_dict:
        priority = w3.eth.max_priority_fee
        base = w3.eth.get_block("latest")["baseFeePerGas"]
        tx_dict["maxPriorityFeePerGas"] = priority
        tx_dict["maxFeePerGas"] = base * 2 + priority
    if "gas" not in tx_dict:
        tx_dict["gas"] = int(w3.eth.estimate_gas(tx_dict) * 1.2)
    signed = acct.sign_transaction(tx_dict)
    t0 = time.perf_counter()
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
    latency_s = time.perf_counter() - t0
    assert receipt.status == 1, f"Tx reverted trên Sepolia: {tx_hash.hex()}"
    return tx_hash.hex(), receipt, latency_s

def main():
    parser = argparse.ArgumentParser(description="Bước 9B: Deploy Sepolia + T6 E2E + T5-02 Latency")
    parser.add_argument("--reuse", action="store_true", help="Dùng lại địa chỉ contract trong artifacts/sepolia_deployment.json")
    parser.add_argument("--tx-count", type=int, default=3, help="Số tx đo latency (test thử=3; đo thật=15 mỗi khung giờ x 2 khung giờ)")
    parser.add_argument("--window-label", default="window_1", help="Nhãn khung giờ đo (vd: morning_utc7, evening_utc7)")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    rpc_url = os.environ["SEPOLIA_RPC_URL"]
    private_key = os.environ["REPORTER_PRIVATE_KEY"]

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    assert w3.is_connected(), f"Không kết nối được Sepolia RPC: {rpc_url}"
    assert w3.eth.chain_id == 11155111, f"Sai mạng! Sepolia phải có chain_id=11155111, hiện tại={w3.eth.chain_id}"

    acct = w3.eth.account.from_key(private_key)
    bal_eth = w3.eth.get_balance(acct.address) / 10**18
    print(f"Ví Sepolia: {acct.address} | Số dư: {bal_eth:.5f} SepoliaETH")
    assert bal_eth > 0.005, "Ví không đủ SepoliaETH! Hãy xin thêm từ faucet trước."

    compiled = vyper.compile_code(REGISTRY_VY.read_text(encoding="utf-8"), output_formats=["abi", "bytecode"])
    abi, bytecode = compiled["abi"], compiled["bytecode"]

    # Nạp mô hình AI thật & dự án từ tập test D1
    records, model_id, meta_hash, thr_bps = load_model_and_test_batch(limit=max(3, args.tx_count))

    # 1. Deploy hoặc tải lại RugRiskRegistry trên Sepolia
    if args.reuse and DEPLOY_INFO.exists():
        info = json.loads(DEPLOY_INFO.read_text(encoding="utf-8"))
        reg_addr = Web3.to_checksum_address(info["registry_address"])
        reg = w3.eth.contract(address=reg_addr, abi=abi)
        print(f"Dùng lại RugRiskRegistry trên Sepolia: {reg_addr}")
    else:
        print("Đang deploy RugRiskRegistry.vy lên Sepolia Testnet...")
        factory = w3.eth.contract(abi=abi, bytecode=bytecode)
        tx_hex, rcpt, lat = send_signed(
            w3, acct, factory.constructor(thr_bps, 604800).build_transaction({"from": acct.address})
        )
        reg_addr = rcpt.contractAddress
        reg = w3.eth.contract(address=reg_addr, abi=abi)
        print(f"  DEPLOY THÀNH CÔNG! Địa chỉ: {reg_addr} (gas={rcpt.gasUsed:,}, latency={lat:.2f}s)")
        print(f"  Xem trực tiếp trên Etherscan: https://sepolia.etherscan.io/address/{reg_addr}")

        # Cấp quyền reporter cho chính ví này & đăng ký model_id thật
        send_signed(w3, acct, reg.functions.add_reporter(acct.address).build_transaction({"from": acct.address}))
        send_signed(w3, acct, reg.functions.register_model(model_id, meta_hash).build_transaction({"from": acct.address}))
        time.sleep(3)

        DEPLOY_INFO.parent.mkdir(parents=True, exist_ok=True)
        DEPLOY_INFO.write_text(
            json.dumps({
                "network": "sepolia_glamsterdam",
                "chain_id": 11155111,
                "registry_address": reg_addr,
                "deploy_tx": tx_hex,
                "model_id_hex": "0x" + model_id.hex(),
                "deployed_at_utc": datetime.now(timezone.utc).isoformat(),
            }, indent=2),
            encoding="utf-8",
        )

    # 2. Chạy T6 (3 lượt đầu-cuối) + T5-02 (đo độ trễ xác nhận thật trên Sepolia)
    vn_now = datetime.now(timezone(timedelta(hours=7)))
    lbl_lo = args.window_label.lower()
    if (("night" in lbl_lo or "evening" in lbl_lo) and 6 <= vn_now.hour < 18) or (
        ("day" in lbl_lo or "morning" in lbl_lo) and (vn_now.hour < 6 or vn_now.hour >= 18)
    ):
        print(
            f"[CẢNH BÁO] Giờ hiện tại là {vn_now.strftime('%Y-%m-%d %H:%M UTC+7')}, "
            f"có thể không khớp với nhãn --window-label='{args.window_label}'!"
        )
    print(f"\n=== CHẠY T6 & T5-02 TRÊN SEPOLIA ({args.tx_count} giao dịch, khung giờ={args.window_label}, {vn_now.strftime('%Y-%m-%d %H:%M UTC+7')}) ===")
    rows = []
    latencies = []
    for i, r in enumerate(records[:args.tx_count], start=1):
        tx_dict = reg.functions.submit_score(
            r["token"], r["score_bps"], r["feature_hash"], r["model_id"]
        ).build_transaction({"from": acct.address})
        tx_hex, rcpt, lat = send_signed(w3, acct, tx_dict)

        # Kiểm chứng T6: đọc ngược từ Sepolia về so từng byte (retry chống trễ node Public RPC)
        matched = False
        for _ in range(5):
            time.sleep(2)
            sc, fl, fh, mid, _, _ = reg.functions.get_record(r["token"]).call()
            matched = (sc == r["score_bps"]) and (fh == r["feature_hash"]) and (mid == r["model_id"])
            if matched:
                break
        assert matched, f"Sai lệch hash trên Sepolia tại lượt {i}!"

        latencies.append(lat)
        rows.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "network_spec": "sepolia_glamsterdam",
            "window": args.window_label,
            "run_idx": i,
            "operation": "submit_score",
            "tx_hash": tx_hex,
            "block_number": rcpt.blockNumber,
            "gas_used": rcpt.gasUsed,
            "latency_s": round(lat, 3),
            "t6_hash_match": matched,
        })
        print(f"  [{i:02d}/{args.tx_count}] tx=0x{tx_hex[:12]}... | block={rcpt.blockNumber} | gas={rcpt.gasUsed:,} | latency={lat:.2f}s | T6_match={matched}")

    # Lưu nối vào CSV
    LATENCY_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LATENCY_CSV.exists()
    with open(LATENCY_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    med = statistics.median(latencies)
    p95 = float(np.percentile(latencies, 95))
    print(f"\n=== KẾT QUẢ ĐỘ TRỄ SEPOLIA ({args.window_label}) ===")
    print(f"  Số tx: {len(latencies)} | Median: {med:.2f}s | P95: {p95:.2f}s | T6 hash match: 100%")
    print(f"  Lưu tại -> {LATENCY_CSV}")


if __name__ == "__main__":
    main()