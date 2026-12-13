"""
RugBench Standalone Web Server (Step 10, Group 5 Trunginator, IS355).

Serves the bespoke web UI (demo/index.html) and JSON endpoints backed by:
- Trained D1 model (artifacts/models/d1_best_model.pkl) + SHAP attributions
- Live Sepolia RugRiskRegistry contract queries (with 30s cache and offline fallback)
- Real gas, latency, and 5-model benchmark tables from results/tables/

Run:
    python demo/server.py
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd
import vyper
from dotenv import load_dotenv
from web3 import Web3

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporter.hashing import (  # noqa: E402
    canonical_feature_hash,
    deterministic_token_address,
    prob_to_bps,
    sha256_file,
)

VN_TZ = timezone(timedelta(hours=7))
INDEX_HTML = Path(__file__).resolve().parent / "index.html"
TABLES_DIR = REPO_ROOT / "results" / "tables"
MODEL_PATH = REPO_ROOT / "artifacts" / "models" / "d1_best_model.pkl"
META_PATH = REPO_ROOT / "artifacts" / "models" / "d1_best_model_meta.json"
FEATURES_CSV = REPO_ROOT / "data" / "processed" / "features_d1.csv"
SCHEMA_JSON = REPO_ROOT / "data" / "processed" / "d1_schema.json"
SPLITS_JSON = REPO_ROOT / "artifacts" / "splits" / "d1_splits.json"
DEPLOY_JSON = REPO_ROOT / "artifacts" / "sepolia_deployment.json"
REGISTRY_VY = REPO_ROOT / "contracts" / "contracts" / "RugRiskRegistry.vy"


def _clean_records(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    clean_df = df.astype(object).where(pd.notnull(df), None)
    return clean_df.to_dict(orient="records")


def _detect_chain(row: pd.Series) -> str:
    for c in ["eth", "bsc", "polygon", "arbi", "base", "ftm", "crono", "snow"]:
        col = f"chain_{c}"
        if col in row.index and int(row[col]) == 1:
            return c.upper()
    return "EVM"


def _extract_class1_shap(shap_vals, n_features: int) -> np.ndarray:
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
        return arr[0] if arr.ndim == 2 else arr.reshape(-1)[:n_features]
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        cls_idx = 1 if arr.shape[2] > 1 else 0
        return arr[0, :, cls_idx]
    if arr.ndim == 2:
        return arr[0, :]
    return arr.reshape(-1)[:n_features]


class RugBenchState:
    """Thread-safe container holding loaded ML assets, tables, and Sepolia RPC client."""

    def __init__(self):
        self.pipe = joblib.load(MODEL_PATH)
        self.meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.model_id_bytes = sha256_file(MODEL_PATH)
        self.model_id_hex = "0x" + self.model_id_bytes.hex()
        self.fcols = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))["feature_columns"]
        test_idx = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))["test_idx"]

        df_all = pd.read_csv(FEATURES_CSV)
        self.df_test = df_all.loc[test_idx].copy().reset_index(drop=True)
        probs = self.pipe.predict_proba(self.df_test[self.fcols].to_numpy())[:, 1]
        self.df_test["p_rug"] = probs
        self.df_test["score_bps"] = [prob_to_bps(p) for p in probs]
        self.df_test["token_addr"] = [
            deterministic_token_address(int(r)) for r in self.df_test["row_id"]
        ]
        self.df_test["chain"] = [_detect_chain(r) for _, r in self.df_test.iterrows()]
        # Exact iterrows() native Python types to match src/reporter/submit.py
        self.df_test["feature_hash_hex"] = [
            "0x" + canonical_feature_hash({c: r[c] for c in self.fcols}).hex()
            for _, r in self.df_test.iterrows()
        ]

        self.row_map = {int(r["row_id"]): idx for idx, r in self.df_test.iterrows()}

        # Build SHAP explainer safely (use native XGBoost TreeSHAP when available to avoid slow numba/shap startup)
        estimator = self.pipe[-1]
        if hasattr(estimator, "get_booster"):
            self.explainer = ("xgb_contribs", estimator)
        else:
            import shap

            X_bg = (
                self.pipe[:-1].transform(self.df_test[self.fcols].to_numpy(dtype=float))
                if len(self.pipe) > 1
                else self.df_test[self.fcols].to_numpy(dtype=float)
            )
            try:
                self.explainer = ("tree", shap.TreeExplainer(estimator))
            except Exception:
                self.explainer = (
                    "kernel",
                    shap.Explainer(lambda x: estimator.predict_proba(x)[:, 1], X_bg[:50]),
                )

        # Sepolia contract setup
        load_dotenv(REPO_ROOT / ".env")
        self.rpc_url = os.environ.get(
            "SEPOLIA_RPC_URL", "https://ethereum-sepolia-rpc.publicnode.com"
        )
        self.deploy_info = (
            json.loads(DEPLOY_JSON.read_text(encoding="utf-8"))
            if DEPLOY_JSON.exists()
            else {}
        )
        self.reg_addr = self.deploy_info.get("registry_address", "")
        abi = vyper.compile_code(
            REGISTRY_VY.read_text(encoding="utf-8"), output_formats=["abi"]
        )["abi"]
        self.w3 = Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": 12}))
        self.rpc_connected = bool(self.reg_addr) and self.w3.is_connected()
        self.contract = (
            self.w3.eth.contract(
                address=Web3.to_checksum_address(self.reg_addr), abi=abi
            )
            if self.rpc_connected
            else None
        )

        # Tables
        self.gas_df = self._read_csv("gas_report.csv")
        self.sepolia_log_df = self._read_csv("sepolia_latency.csv")
        self.reporter_log_df = self._read_csv("reporter_log.csv")
        self.d1_df = self._read_csv("eval_d1_summary.csv")
        self.d1_tab = self._read_json("eval_d1_tabpfn.json")
        self.d2_df = self._read_csv("eval_d2_summary.csv")
        self.d2_tab = self._read_json("eval_d2_tabpfn.json")
        self.sc_df = self._read_csv("shortcut.csv")
        self.sc_tab = self._read_csv("shortcut_tabpfn.csv")

        if not self.sepolia_log_df.empty and "run_idx" in self.sepolia_log_df.columns:
            n_sep = int(self.sepolia_log_df["run_idx"].max())
        else:
            n_sep = len(self.sepolia_log_df) if not self.sepolia_log_df.empty else 0
        self.sepolia_tokens = (
            set(self.df_test.iloc[:n_sep]["token_addr"].tolist()) if n_sep > 0 else set()
        )
        self.df_test["on_sepolia"] = self.df_test["token_addr"].isin(self.sepolia_tokens)

        self._cache_lock = threading.Lock()
        self._onchain_cache: dict[str, tuple[float, dict]] = {}

    def _read_csv(self, name: str) -> pd.DataFrame:
        p = TABLES_DIR / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    def _read_json(self, name: str) -> dict:
        p = TABLES_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def compute_shap(self, row: pd.Series) -> list[dict]:
        X_raw = row[self.fcols].to_numpy(dtype=float).reshape(1, -1)
        X_proc = self.pipe[:-1].transform(X_raw) if len(self.pipe) > 1 else X_raw
        kind, exp_obj = self.explainer
        if kind == "tree":
            sv = exp_obj.shap_values(X_proc)
            impacts = _extract_class1_shap(sv, len(self.fcols))
        elif kind == "xgb_contribs":
            import xgboost as xgb

            contribs = exp_obj.get_booster().predict(
                xgb.DMatrix(X_proc), pred_contribs=True
            )
            impacts = np.asarray(contribs[0, :-1], dtype=float)
        else:
            impacts = np.asarray(exp_obj(X_proc).values[0], dtype=float).reshape(-1)[
                : len(self.fcols)
            ]

        items = []
        for fname, val, imp in zip(self.fcols, X_raw[0], impacts):
            v = None if np.isnan(val) else round(float(val), 5)
            items.append({
                "feature": fname,
                "value": v,
                "shap_impact": round(float(imp), 6),
                "abs_impact": round(abs(float(imp)), 6),
            })
        items.sort(key=lambda x: x["abs_impact"], reverse=True)
        return items

    def query_onchain(self, token_addr: str, source: str) -> dict:
        if source == "offline":
            if self.reporter_log_df.empty:
                return {"ok": True, "recorded": False, "source": "offline"}
            sub = self.reporter_log_df[
                self.reporter_log_df["token"].str.lower() == token_addr.lower()
            ]
            if sub.empty:
                return {"ok": True, "recorded": False, "source": "offline"}
            last = sub.iloc[-1]
            return {
                "ok": True,
                "recorded": True,
                "source": "offline",
                "score": int(last["score_bps"]),
                "flagged": bool(last["flagged_onchain"]),
                "feature_hash": str(last["feature_hash_hex"]),
                "model_id": str(last["model_id_hex"]),
                "updated_at": 0,
                "updated_str": "Nhật ký cục bộ (Titanoboa)",
                "reporter": "Local Titanoboa Reporter",
                "is_fresh": True,
                "is_high_risk": bool(last["flagged_onchain"]),
                "threshold": int(self.meta.get("val_threshold_bps", 5000)),
                "score_ttl": 604800,
            }

        # Live Sepolia RPC with 30s TTL cache
        now = time.time()
        with self._cache_lock:
            cached = self._onchain_cache.get(token_addr.lower())
            if cached and (now - cached[0]) < 30.0:
                return cached[1]

        if not self.rpc_connected or self.contract is None:
            return {
                "ok": False,
                "recorded": False,
                "source": "sepolia",
                "error": "Không kết nối được Sepolia RPC",
            }

        try:
            checksum_tok = Web3.to_checksum_address(token_addr)
            score, flagged, fh, mid, updated_at, reporter = (
                self.contract.functions.get_record(checksum_tok).call()
            )
            if int(updated_at) == 0:
                res = {"ok": True, "recorded": False, "source": "sepolia"}
            else:
                fresh = self.contract.functions.is_score_fresh(checksum_tok).call()
                high_risk = self.contract.functions.is_high_risk(checksum_tok).call()
                threshold = self.contract.functions.threshold().call()
                ttl = self.contract.functions.score_ttl().call()
                ts_str = datetime.fromtimestamp(int(updated_at), tz=VN_TZ).strftime(
                    "%Y-%m-%d %H:%M:%S UTC+7"
                )
                res = {
                    "ok": True,
                    "recorded": True,
                    "source": "sepolia",
                    "score": int(score),
                    "flagged": bool(flagged),
                    "feature_hash": "0x" + bytes(fh).hex(),
                    "model_id": "0x" + bytes(mid).hex(),
                    "updated_at": int(updated_at),
                    "updated_str": ts_str,
                    "reporter": reporter,
                    "is_fresh": bool(fresh),
                    "is_high_risk": bool(high_risk),
                    "threshold": int(threshold),
                    "score_ttl": int(ttl),
                }
            with self._cache_lock:
                self._onchain_cache[token_addr.lower()] = (now, res)
            return res
        except Exception as exc:
            return {
                "ok": False,
                "recorded": False,
                "source": "sepolia",
                "error": str(exc),
            }

    def get_bootstrap_payload(self) -> dict:
        df_sorted = self.df_test.sort_values(
            by=["on_sepolia", "row_id"], ascending=[False, True]
        )
        tokens = [
            {
                "row_id": int(r["row_id"]),
                "label": int(r["label"]),
                "chain": str(r["chain"]),
                "p_rug": round(float(r["p_rug"]), 6),
                "score_bps": int(r["score_bps"]),
                "token_addr": str(r["token_addr"]),
                "on_sepolia": bool(r["on_sepolia"]),
            }
            for _, r in df_sorted.iterrows()
        ]

        # Build D1 5-model table
        d1_rows = _clean_records(
            self.d1_df[["method", "mcc_mean", "f1_mean", "pr_auc_mean", "roc_auc_mean"]]
        ) if not self.d1_df.empty else []
        if "at_0_50" in self.d1_tab:
            a = self.d1_tab["at_0_50"]
            d1_rows.append({
                "method": "tabpfn",
                "mcc_mean": a["mcc_mean"],
                "f1_mean": a["f1_mean"],
                "pr_auc_mean": a["pr_auc_mean"],
                "roc_auc_mean": a["roc_auc_mean"],
            })

        # Build D2 leakage table
        d2_rows = (
            _clean_records(
                self.d2_df[
                    self.d2_df["setting"].isin(["d2_orig", "d2_noleak", "d2_noleak_fair10k"])
                ][["setting", "method", "mcc_mean", "f1_mean", "pr_auc_mean"]]
            )
            if not self.d2_df.empty
            else []
        )
        if "fair_10k_noleak" in self.d2_tab:
            f10 = self.d2_tab["fair_10k_noleak"]
            d2_rows.append({
                "setting": "d2_noleak_fair10k",
                "method": "tabpfn",
                "mcc_mean": f10["mcc_mean"],
                "f1_mean": f10["f1_mean"],
                "pr_auc_mean": f10["pr_auc_mean"],
            })

        # Build D3 shortcut table
        sc_all = (
            pd.concat([self.sc_df, self.sc_tab], ignore_index=True)
            if not self.sc_df.empty and not self.sc_tab.empty
            else self.sc_df
        )

        latencies = (
            self.sepolia_log_df["latency_s"].tolist()
            if not self.sepolia_log_df.empty
            else []
        )
        if not self.sepolia_log_df.empty:
            cold_gas = self.sepolia_log_df[self.sepolia_log_df["gas_used"] > 200_000]["gas_used"]
            warm_gas = self.sepolia_log_df[self.sepolia_log_df["gas_used"] <= 200_000]["gas_used"]
            sep_cold_mean = (
                round(float(cold_gas.mean()), 1)
                if not cold_gas.empty
                else round(float(self.sepolia_log_df["gas_used"].mean()), 1)
            )
            sep_warm_mean = round(float(warm_gas.mean()), 1) if not warm_gas.empty else 0.0
        else:
            sep_cold_mean = 0.0
            sep_warm_mean = 0.0
        latency_stats = {
            "count": len(latencies),
            "median": round(float(np.median(latencies)), 3) if latencies else 0.0,
            "p95": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
            "gas_mean": sep_cold_mean,
            "gas_warm_mean": sep_warm_mean,
            "t6_matches": int(self.sepolia_log_df["t6_hash_match"].sum())
            if not self.sepolia_log_df.empty
            else 0,
        }

        return {
            "model": {
                "best_method": str(self.meta.get("best_method", "xgb")).upper(),
                "test_mcc_mean": float(self.meta.get("test_mcc_mean", 0.0)),
                "val_threshold_bps": int(self.meta.get("val_threshold_bps", 5000)),
                "model_id_hex": self.model_id_hex,
            },
            "sepolia": {
                "rpc_connected": self.rpc_connected,
                "registry_address": self.reg_addr,
                "network": self.deploy_info.get("network", "sepolia_glamsterdam"),
                "deploy_tx": self.deploy_info.get("deploy_tx", ""),
            },
            "tokens": tokens,
            "gas_report": _clean_records(self.gas_df),
            "sepolia_latency": _clean_records(self.sepolia_log_df),
            "latency_stats": latency_stats,
            "benchmark": {
                "d1": d1_rows,
                "d2": d2_rows,
                "d3_sdi": _clean_records(sc_all),
            },
        }

    def get_token_detail(self, row_id: int, source: str) -> dict | None:
        idx = self.row_map.get(row_id)
        if idx is None:
            return None
        row = self.df_test.iloc[idx]
        onchain = self.query_onchain(str(row["token_addr"]), source)
        local_fh = str(row["feature_hash_hex"])
        local_score = int(row["score_bps"])

        hash_match = False
        if onchain.get("recorded"):
            hash_match = (
                onchain["score"] == local_score
                and onchain["feature_hash"].lower() == local_fh.lower()
                and onchain["model_id"].lower() == self.model_id_hex.lower()
            )

        return {
            "row_id": int(row["row_id"]),
            "label": int(row["label"]),
            "chain": str(row["chain"]),
            "p_rug": round(float(row["p_rug"]), 6),
            "score_bps": local_score,
            "token_addr": str(row["token_addr"]),
            "local_feature_hash": local_fh,
            "local_model_id": self.model_id_hex,
            "val_threshold_bps": int(self.meta.get("val_threshold_bps", 5000)),
            "onchain": onchain,
            "hash_match": hash_match,
            "shap_features": self.compute_shap(row),
        }


def make_handler(state: RugBenchState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict):
            raw = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                raw = INDEX_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/bootstrap":
                self._send_json(200, state.get_bootstrap_payload())
                return

            if path.startswith("/api/token/"):
                try:
                    row_id = int(path.split("/api/token/")[1].strip("/"))
                except ValueError:
                    self._send_json(400, {"error": "Invalid row_id"})
                    return
                qs = parse_qs(parsed.query)
                source = qs.get("source", ["sepolia"])[0]
                detail = state.get_token_detail(row_id, source)
                if detail is None:
                    self._send_json(404, {"error": f"Token row_id {row_id} not found"})
                    return
                self._send_json(200, detail)
                return

            self._send_json(404, {"error": "Not found"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description="RugBench Web Console Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8500)
    args = parser.parse_args()

    print("Đang nạp mô hình AI, dữ liệu D1 và kết nối Sepolia...")
    state = RugBenchState()
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.daemon_threads = True
    print(f"RugBench Web Console sẵn sàng tại: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
        server.server_close()


if __name__ == "__main__":
    main()
