import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv

from src.reporter.hashing import (
    canonical_feature_hash,
    deterministic_token_address,
    prob_to_bps,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_VY = REPO_ROOT / "contracts" / "contracts" / "RugRiskRegistry.vy"
MODEL_PATH = REPO_ROOT / "artifacts" / "models" / "d1_best_model.pkl"
META_PATH = REPO_ROOT / "artifacts" / "models" / "d1_best_model_meta.json"
FEATURES_CSV = REPO_ROOT / "data" / "processed" / "features_d1.csv"
SCHEMA_JSON = REPO_ROOT / "data" / "processed" / "d1_schema.json"
SPLITS_JSON = REPO_ROOT / "artifacts" / "splits" / "d1_splits.json"
LOG_CSV = REPO_ROOT / "results" / "tables" / "reporter_log.csv"


def load_model_and_test_batch(limit: int):
    """Nạp mô hình D1 tốt nhất và chấm điểm 'limit' dự án đầu tiên trong tập test D1."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Chưa thấy {MODEL_PATH}. Hãy chạy: python src/benchmark/train_eval.py --dataset d1"
        )

    pipe = joblib.load(MODEL_PATH)
    model_id = sha256_file(MODEL_PATH)
    meta_hash = sha256_file(META_PATH)

    with open(SCHEMA_JSON, "r", encoding="utf-8") as f:
        fcols = json.load(f)["feature_columns"]
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        test_idx = json.load(f)["test_idx"][:limit]
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    df = pd.read_csv(FEATURES_CSV).loc[test_idx]
    X_te = df[fcols].to_numpy()
    probs = pipe.predict_proba(X_te)[:, 1]

    records = []
    for (_, row), p in zip(df.iterrows(), probs):
        row_id = int(row["row_id"])
        feat_dict = {col: row[col] for col in fcols}
        records.append({
            "row_id": row_id,
            "y_true": int(row["label"]),
            "token": deterministic_token_address(row_id),
            "p_rug": float(p),
            "score_bps": prob_to_bps(p),
            "feature_hash": canonical_feature_hash(feat_dict),
            "model_id": model_id,
        })

    return records, model_id, meta_hash, int(meta.get("val_threshold_bps", 7000))


def append_log_rows(rows: list[dict]):
    """Ghi nhật ký giao dịch vào results/tables/reporter_log.csv."""
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc", "network", "mode", "row_id", "y_true", "token",
        "p_rug", "score_bps", "flagged_onchain", "feature_hash_hex",
        "model_id_hex", "tx_hash", "gas_used", "latency_s", "verified_match",
    ]
    write_header = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_local(records, model_id, meta_hash, threshold_bps, use_batch: bool):
    """Chạy trực tiếp trên EVM cục bộ (Titanoboa) — test ngay không cần Anvil/Sepolia."""
    import boa

    owner = boa.env.generate_address("owner")
    reporter = boa.env.generate_address("reporter")

    with boa.env.prank(owner):
        reg = boa.load(str(REGISTRY_VY), threshold_bps, 604800)
        reg.add_reporter(reporter)
        reg.register_model(model_id, meta_hash)

    log_rows = []
    if use_batch:
        items = [(r["token"], r["score_bps"], r["feature_hash"], r["model_id"]) for r in records]
        calldata = reg.submit_batch.prepare_calldata(items)
        t0 = time.perf_counter()
        comp = boa.env.raw_call(to_address=reg.address, sender=reporter, data=calldata)
        latency = time.perf_counter() - t0
        assert not comp.is_error, f"submit_batch failed: {comp.error}"
        total_gas = 21000 + sum(4 if b == 0 else 16 for b in calldata) + comp.get_gas_used()
        per_tok_gas = round(total_gas / len(records), 1)

        for r in records:
            sc, fl, fh, mid, _, _ = reg.get_record(r["token"])
            matched = (sc == r["score_bps"]) and (fh == r["feature_hash"]) and (mid == r["model_id"])
            assert matched, f"Mismatch on token {r['token']}"
            log_rows.append({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "network": "titanoboa_local",
                "mode": f"submit_batch({len(records)})",
                "row_id": r["row_id"],
                "y_true": r["y_true"],
                "token": r["token"],
                "p_rug": round(r["p_rug"], 6),
                "score_bps": r["score_bps"],
                "flagged_onchain": fl,
                "feature_hash_hex": "0x" + r["feature_hash"].hex(),
                "model_id_hex": "0x" + r["model_id"].hex(),
                "tx_hash": "local_batch",
                "gas_used": per_tok_gas,
                "latency_s": round(latency, 6),
                "verified_match": matched,
            })
        print(f"[LOCAL BATCH x{len(records)}] total_gas={total_gas:,} ({per_tok_gas:,.1f}/token) | 100% hash verified!")
    else:
        for r in records:
            calldata = reg.submit_score.prepare_calldata(
                r["token"], r["score_bps"], r["feature_hash"], r["model_id"]
            )
            t0 = time.perf_counter()
            comp = boa.env.raw_call(to_address=reg.address, sender=reporter, data=calldata)
            latency = time.perf_counter() - t0
            assert not comp.is_error, f"submit_score failed: {comp.error}"
            tx_gas = 21000 + sum(4 if b == 0 else 16 for b in calldata) + comp.get_gas_used()

            sc, fl, fh, mid, _, _ = reg.get_record(r["token"])
            matched = (sc == r["score_bps"]) and (fh == r["feature_hash"]) and (mid == r["model_id"])
            assert matched, f"Mismatch on token {r['token']}"
            log_rows.append({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "network": "titanoboa_local",
                "mode": "submit_score",
                "row_id": r["row_id"],
                "y_true": r["y_true"],
                "token": r["token"],
                "p_rug": round(r["p_rug"], 6),
                "score_bps": r["score_bps"],
                "flagged_onchain": fl,
                "feature_hash_hex": "0x" + r["feature_hash"].hex(),
                "model_id_hex": "0x" + r["model_id"].hex(),
                "tx_hash": "local_single",
                "gas_used": tx_gas,
                "latency_s": round(latency, 6),
                "verified_match": matched,
            })
            print(
                f"  row={r['row_id']:4d} | y_true={r['y_true']} | p_rug={r['p_rug']:.4f} "
                f"| score={r['score_bps']:5d} | flagged={str(fl):5s} | gas={tx_gas:,} | match={matched}"
            )

    append_log_rows(log_rows)
    print(f"Đã ghi {len(log_rows)} dòng vào -> {LOG_CSV}")


def run_rpc(records, model_id, use_batch: bool, network_name: str):
    """Gửi giao dịch thật qua Web3 tới Anvil hoặc Sepolia bằng biến môi trường trong .env."""
    import vyper
    from web3 import Web3

    load_dotenv(REPO_ROOT / ".env")
    rpc_url = os.environ["RPC_URL"]
    private_key = os.environ["REPORTER_PRIVATE_KEY"]
    registry_addr = Web3.to_checksum_address(os.environ["REGISTRY_ADDRESS"])

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    assert w3.is_connected(), f"Không kết nối được RPC: {rpc_url}"
    acct = w3.eth.account.from_key(private_key)

    abi = vyper.compile_code(REGISTRY_VY.read_text(encoding="utf-8"), output_formats=["abi"])["abi"]
    reg = w3.eth.contract(address=registry_addr, abi=abi)

    assert reg.functions.reporters(acct.address).call(), "Ví hiện tại chưa được add_reporter!"
    assert reg.functions.models(model_id).call(), "model_id chưa được register_model trên contract!"

    def send_tx(fn_call):
        nonce = w3.eth.get_transaction_count(acct.address)
        tx = fn_call.build_transaction({
            "from": acct.address,
            "nonce": nonce,
            "gasPrice": w3.eth.gas_price,
            "chainId": w3.eth.chain_id,
        })
        signed = acct.sign_transaction(tx)
        t0 = time.perf_counter()
        tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
        latency = time.perf_counter() - t0
        assert receipt.status == 1, f"Giao dịch bị revert: {tx_hash.hex()}"
        return tx_hash.hex(), receipt.gasUsed, latency

    log_rows = []
    if use_batch:
        items = [(r["token"], r["score_bps"], r["feature_hash"], r["model_id"]) for r in records]
        tx_hex, gas_used, latency = send_tx(reg.functions.submit_batch(items))
        for r in records:
            sc, fl, fh, mid, _, _ = reg.functions.get_record(r["token"]).call()
            matched = (sc == r["score_bps"]) and (fh == r["feature_hash"]) and (mid == r["model_id"])
            assert matched
            log_rows.append({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "network": network_name,
                "mode": f"submit_batch({len(records)})",
                "row_id": r["row_id"],
                "y_true": r["y_true"],
                "token": r["token"],
                "p_rug": round(r["p_rug"], 6),
                "score_bps": r["score_bps"],
                "flagged_onchain": fl,
                "feature_hash_hex": "0x" + r["feature_hash"].hex(),
                "model_id_hex": "0x" + r["model_id"].hex(),
                "tx_hash": tx_hex,
                "gas_used": round(gas_used / len(records), 1),
                "latency_s": round(latency, 4),
                "verified_match": matched,
            })
        print(f"[{network_name} BATCH x{len(records)}] tx={tx_hex} | gas={gas_used:,} | latency={latency:.2f}s")
    else:
        for r in records:
            tx_hex, gas_used, latency = send_tx(
                reg.functions.submit_score(r["token"], r["score_bps"], r["feature_hash"], r["model_id"])
            )
            sc, fl, fh, mid, _, _ = reg.functions.get_record(r["token"]).call()
            matched = (sc == r["score_bps"]) and (fh == r["feature_hash"]) and (mid == r["model_id"])
            assert matched
            log_rows.append({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "network": network_name,
                "mode": "submit_score",
                "row_id": r["row_id"],
                "y_true": r["y_true"],
                "token": r["token"],
                "p_rug": round(r["p_rug"], 6),
                "score_bps": r["score_bps"],
                "flagged_onchain": fl,
                "feature_hash_hex": "0x" + r["feature_hash"].hex(),
                "model_id_hex": "0x" + r["model_id"].hex(),
                "tx_hash": tx_hex,
                "gas_used": gas_used,
                "latency_s": round(latency, 4),
                "verified_match": matched,
            })
            print(f"  tx={tx_hex[:14]}... | score={r['score_bps']} | gas={gas_used:,} | latency={latency:.2f}s")

    append_log_rows(log_rows)
    print(f"Đã ghi {len(log_rows)} dòng vào -> {LOG_CSV}")


def main():
    parser = argparse.ArgumentParser(description="RugBench Off-chain AI -> On-chain Reporter")
    parser.add_argument("--mode", choices=["local", "rpc"], default="local")
    parser.add_argument("--limit", type=int, default=10, help="Số token test D1 cần chấm (tối đa 50 nếu --batch)")
    parser.add_argument("--batch", action="store_true", help="Gửi gộp bằng submit_batch thay vì submit_score lẻ")
    parser.add_argument("--network", default="anvil", help="Tên mạng ghi vào log khi dùng --mode rpc (vd: anvil, sepolia)")
    args = parser.parse_args()

    records, model_id, meta_hash, thr_bps = load_model_and_test_batch(args.limit)
    print(f"Model: {MODEL_PATH.name} | model_id=0x{model_id.hex()[:16]}... | threshold={thr_bps} bps")

    if args.mode == "local":
        run_local(records, model_id, meta_hash, thr_bps, args.batch)
    else:
        run_rpc(records, model_id, args.batch, args.network)


if __name__ == "__main__":
    main()