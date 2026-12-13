"""
RugBench Web Console (Step 10, Group 5 Trunginator, IS355).

Swiss Financial / On-Chain Audit Console uniting:
1. Off-chain ML scoring (d1_best_model.pkl) and local SHAP attribution.
2. Live Sepolia RugRiskRegistry verification (score, feature_hash, model_id, TTL).
3. Interactive GuardedPool.vy swap gatekeeper simulation.
4. On-chain Gas and Latency comparison (Anvil vs Sepolia Glamsterdam).
5. Five-model benchmark across D1, D2 (leakage), and D3 (compiler shortcut SDI).
"""

import html
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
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
TABLES_DIR = REPO_ROOT / "results" / "tables"
MODEL_PATH = REPO_ROOT / "artifacts" / "models" / "d1_best_model.pkl"
META_PATH = REPO_ROOT / "artifacts" / "models" / "d1_best_model_meta.json"
FEATURES_CSV = REPO_ROOT / "data" / "processed" / "features_d1.csv"
SCHEMA_JSON = REPO_ROOT / "data" / "processed" / "d1_schema.json"
SPLITS_JSON = REPO_ROOT / "artifacts" / "splits" / "d1_splits.json"
DEPLOY_JSON = REPO_ROOT / "artifacts" / "sepolia_deployment.json"
REGISTRY_VY = REPO_ROOT / "contracts" / "contracts" / "RugRiskRegistry.vy"

st.set_page_config(
    page_title="RugBench On-Chain Audit Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Global Swiss Financial Console Stylesheet
# ---------------------------------------------------------------------------
def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        :root {
            --bg-page: #F6F7F9;
            --bg-surface: #FFFFFF;
            --bg-subtle: #EEF1F5;
            --border-hair: #E2E6EC;
            --text-primary: #111827;
            --text-muted: #4B5563;
            --accent: #1D4ED8;
            --danger: #DC2626;
            --success: #059669;
            --warning: #D97706;
            --text-heading: 18px;
            --text-body: 14.5px;
            --text-sm: 13px;
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
            background-color: var(--bg-page);
            font-size: var(--text-body);
            font-variant-numeric: tabular-nums;
        }

        /* Hide Streamlit default header chrome & eliminate dead vertical gaps */
        [data-testid="stHeader"] {
            height: 0px !important;
            min-height: 0px !important;
            overflow: hidden !important;
            background: transparent !important;
        }
        [data-testid="stSidebarCollapsedControl"],
        section[data-testid="stSidebar"] {
            display: none !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1400px !important;
            padding: 0.9rem 1.5rem 1.6rem 1.5rem !important;
            margin: 0 auto !important;
        }
        [data-testid="stVerticalBlock"] {
            gap: 0.55rem !important;
        }
        [data-testid="stHorizontalBlock"] {
            gap: 0.85rem !important;
            align-items: stretch !important;
        }
        .stMarkdown p, .stMarkdown li {
            font-size: var(--text-body);
            line-height: 1.45;
            margin-bottom: 0.25rem;
        }

        /* Single-line Masthead */
        .rb-masthead {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px 24px;
            padding: 0 0 12px 0;
            border-bottom: 1px solid var(--border-hair);
            margin-bottom: 4px;
        }
        .rb-brand-group {
            display: flex;
            align-items: baseline;
            gap: 14px;
            flex-wrap: wrap;
        }
        .rb-wordmark {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 28px;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.05;
            color: var(--text-primary);
            margin: 0;
        }
        .rb-subtitle {
            font-size: var(--text-body);
            color: var(--text-muted);
            margin: 0;
        }
        .rb-meta-bar {
            display: flex;
            align-items: center;
            gap: 18px;
            flex-wrap: wrap;
            font-size: var(--text-sm);
            color: var(--text-muted);
        }
        .rb-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: var(--text-sm);
            color: var(--text-primary);
        }
        .rb-link {
            color: var(--accent) !important;
            font-weight: 600;
            text-decoration: none;
            border-bottom: 1px solid rgba(29, 78, 216, 0.35);
            transition: border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1);
        }
        .rb-link:hover {
            color: #1E40AF !important;
            border-bottom-color: #1E40AF;
        }

        /* Tabs bar */
        [data-baseweb="tab-list"] {
            gap: 24px !important;
            border-bottom: 1px solid var(--border-hair) !important;
            margin-bottom: 6px !important;
            background: transparent !important;
        }
        [data-baseweb="tab"] {
            padding: 8px 2px !important;
            font-size: var(--text-body) !important;
            font-weight: 600 !important;
            color: var(--text-muted) !important;
            background: transparent !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            color: var(--accent) !important;
        }
        [data-baseweb="tab-highlight"] {
            background-color: var(--accent) !important;
            height: 2px !important;
        }
        [data-baseweb="tab-panel"] {
            padding-top: 6px !important;
        }

        /* Unified 4-column KPI strip */
        .rb-kpi-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background: var(--bg-surface);
            border: 1px solid var(--border-hair);
            border-radius: 6px;
            margin: 2px 0 4px 0;
        }
        .rb-kpi-cell {
            padding: 12px 16px;
            border-right: 1px solid var(--border-hair);
        }
        .rb-kpi-cell:last-child {
            border-right: none;
        }
        .rb-kpi-label {
            font-size: var(--text-sm);
            color: var(--text-muted);
            font-weight: 500;
            margin-bottom: 4px;
        }
        .rb-kpi-val {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 22px;
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.15;
            color: var(--text-primary);
            margin-bottom: 3px;
        }
        .rb-kpi-sub {
            font-size: var(--text-sm);
            color: var(--text-muted);
            line-height: 1.3;
        }
        .rb-danger { color: var(--danger); }
        .rb-success { color: var(--success); }
        .rb-warning { color: var(--warning); }
        .rb-accent { color: var(--accent); }

        /* Surface panel styling (applied cleanly to Streamlit bordered containers) */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--bg-surface) !important;
            border: 1px solid var(--border-hair) !important;
            border-radius: 6px !important;
            padding: 14px 16px !important;
        }

        .rb-panel-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: var(--text-heading);
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0 0 8px 0;
            line-height: 1.25;
        }

        /* Crisp audit key-value table */
        .rb-table {
            width: 100%;
            border-collapse: collapse;
            font-size: var(--text-sm);
            margin-bottom: 10px;
        }
        .rb-table th, .rb-table td {
            padding: 7px 6px;
            border-bottom: 1px solid var(--border-hair);
            text-align: left;
            vertical-align: top;
        }
        .rb-table th {
            color: var(--text-muted);
            font-weight: 600;
            width: 34%;
        }
        .rb-table td {
            color: var(--text-primary);
            word-break: break-all;
        }
        .rb-table tr:last-child th,
        .rb-table tr:last-child td {
            border-bottom: none;
        }

        .rb-divider {
            border-top: 1px solid var(--border-hair);
            margin: 10px 0 10px 0;
        }

        /* Gatekeeper outcome strip */
        .rb-outcome {
            padding: 10px 12px;
            border-radius: 4px;
            font-size: var(--text-sm);
            line-height: 1.45;
            border-left: 3px solid var(--accent);
            background: var(--bg-subtle);
            margin-top: 6px;
        }
        .rb-outcome-danger {
            border-left-color: var(--danger);
            background: #FEF2F2;
            color: #7F1D1D;
        }
        .rb-outcome-warn {
            border-left-color: var(--warning);
            background: #FFFBEB;
            color: #78350F;
        }
        .rb-outcome-ok {
            border-left-color: var(--success);
            background: #ECFDF5;
            color: #064E3B;
        }

        /* Compact inputs & primary button */
        div[data-testid="stSelectbox"] label,
        div[data-testid="stNumberInput"] label,
        div[data-testid="stRadio"] label {
            font-size: var(--text-sm) !important;
            color: var(--text-muted) !important;
            font-weight: 600 !important;
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background-color: var(--accent) !important;
            border: 1px solid var(--accent) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: var(--text-body) !important;
            padding: 0.45rem 0.9rem !important;
            transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1) !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background-color: #1E40AF !important;
        }

        /* Mobile responsiveness */
        @media (max-width: 900px) {
            [data-testid="stMainBlockContainer"] {
                padding: 0.75rem 0.9rem 1.4rem 0.9rem !important;
            }
            .rb-kpi-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .rb-kpi-cell {
                border-bottom: 1px solid var(--border-hair);
            }
        }
        @media (max-width: 520px) {
            .rb-kpi-strip {
                grid-template-columns: 1fr;
            }
            .rb-kpi-cell {
                border-right: none;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition: none !important;
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_styles()


# ---------------------------------------------------------------------------
# Cached data & contract loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_ml_bundle():
    """Load frozen D1 pipeline, SHAP explainer, and test split dataframe."""
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    model_id = sha256_file(MODEL_PATH)
    fcols = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))["feature_columns"]
    test_idx = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))["test_idx"]

    df_all = pd.read_csv(FEATURES_CSV)
    df_test = df_all.loc[test_idx].copy().reset_index(drop=True)
    probs = pipe.predict_proba(df_test[fcols].to_numpy())[:, 1]
    df_test["p_rug"] = probs
    df_test["score_bps"] = [prob_to_bps(p) for p in probs]
    df_test["token_addr"] = [deterministic_token_address(int(r)) for r in df_test["row_id"]]
    # Match exact iterrows() native Python types used by src/reporter/submit.py
    df_test["feature_hash_hex"] = [
        "0x" + canonical_feature_hash({col: r[col] for col in fcols}).hex()
        for _, r in df_test.iterrows()
    ]

    estimator = pipe[-1]
    X_bg = (
        pipe[:-1].transform(df_test[fcols].to_numpy(dtype=float))
        if len(pipe) > 1
        else df_test[fcols].to_numpy(dtype=float)
    )
    try:
        explainer = ("tree", shap.TreeExplainer(estimator))
    except Exception:
        if hasattr(estimator, "get_booster"):
            explainer = ("xgb_contribs", estimator)
        else:
            explainer = ("kernel", shap.Explainer(lambda x: estimator.predict_proba(x)[:, 1], X_bg[:50]))

    return pipe, explainer, meta, model_id, fcols, df_test


@st.cache_resource
def get_sepolia_contract():
    """Compile RugRiskRegistry ABI and bind to the deployed Sepolia contract."""
    load_dotenv(REPO_ROOT / ".env")
    rpc_url = os.environ.get("SEPOLIA_RPC_URL", "https://ethereum-sepolia-rpc.publicnode.com")
    deploy_info = json.loads(DEPLOY_JSON.read_text(encoding="utf-8")) if DEPLOY_JSON.exists() else {}
    reg_addr = deploy_info.get("registry_address", "")
    abi = vyper.compile_code(REGISTRY_VY.read_text(encoding="utf-8"), output_formats=["abi"])["abi"]
    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 12}))
    connected = bool(reg_addr) and w3.is_connected()
    contract = (
        w3.eth.contract(address=Web3.to_checksum_address(reg_addr), abi=abi)
        if connected
        else None
    )
    return w3, contract, deploy_info, rpc_url, connected


@st.cache_data(ttl=30)
def fetch_onchain_state(token_addr: str):
    """Query live RugRiskRegistry state on Sepolia for a given token."""
    _, contract, _, _, connected = get_sepolia_contract()
    if not connected or contract is None:
        return {"ok": False, "error": "Chưa kết nối Sepolia RPC"}
    try:
        checksum_tok = Web3.to_checksum_address(token_addr)
        score, flagged, fh, mid, updated_at, reporter = contract.functions.get_record(checksum_tok).call()
        fresh = contract.functions.is_score_fresh(checksum_tok).call()
        high_risk = contract.functions.is_high_risk(checksum_tok).call()
        threshold = contract.functions.threshold().call()
        ttl = contract.functions.score_ttl().call()
        return {
            "ok": True,
            "score": int(score),
            "flagged": bool(flagged),
            "feature_hash": bytes(fh),
            "model_id": bytes(mid),
            "updated_at": int(updated_at),
            "reporter": reporter,
            "is_fresh": bool(fresh),
            "is_high_risk": bool(high_risk),
            "threshold": int(threshold),
            "score_ttl": int(ttl),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@st.cache_data
def load_csv_safe(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_json_safe(path_str: str) -> dict:
    p = Path(path_str)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def extract_class1_shap(shap_vals, n_features: int) -> np.ndarray:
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


def compute_row_shap(pipe, explainer, row_series: pd.Series, fcols: list[str]) -> pd.DataFrame:
    X_raw = row_series[fcols].to_numpy(dtype=float).reshape(1, -1)
    X_proc = pipe[:-1].transform(X_raw) if len(pipe) > 1 else X_raw
    kind, exp_obj = explainer
    if kind == "tree":
        sv = exp_obj.shap_values(X_proc)
        impacts = extract_class1_shap(sv, len(fcols))
    elif kind == "xgb_contribs":
        import xgboost as xgb

        contribs = exp_obj.get_booster().predict(xgb.DMatrix(X_proc), pred_contribs=True)
        impacts = np.asarray(contribs[0, :-1], dtype=float)
    else:
        impacts = np.asarray(exp_obj(X_proc).values[0], dtype=float).reshape(-1)[: len(fcols)]
    return (
        pd.DataFrame({
            "feature": fcols,
            "value": X_raw[0],
            "shap_impact": impacts,
            "abs_impact": np.abs(impacts),
        })
        .sort_values("abs_impact", ascending=False)
        .reset_index(drop=True)
    )


def format_chain_name(row: pd.Series) -> str:
    for c in ["eth", "bsc", "polygon", "arbi", "base", "ftm", "crono", "snow"]:
        col = f"chain_{c}"
        if col in row.index and int(row[col]) == 1:
            return c.upper()
    return "EVM"


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Inter, sans-serif", size=13, color="#111827"),
        margin=dict(l=8, r=28, t=28, b=24),
        xaxis=dict(gridcolor="#E2E6EC", zerolinecolor="#CBD5E1"),
        yaxis=dict(gridcolor="#E2E6EC"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
    )
    return fig


# ---------------------------------------------------------------------------
# Load data & render Masthead
# ---------------------------------------------------------------------------
pipe, explainer, model_meta, model_id_bytes, fcols, df_test = load_ml_bundle()
_, _, deploy_info, _, rpc_connected = get_sepolia_contract()
sepolia_log_df = load_csv_safe(str(TABLES_DIR / "sepolia_latency.csv"))
reporter_log_df = load_csv_safe(str(TABLES_DIR / "reporter_log.csv"))
gas_df = load_csv_safe(str(TABLES_DIR / "gas_report.csv"))

if not sepolia_log_df.empty and "run_idx" in sepolia_log_df.columns:
    n_sepolia_logged = int(sepolia_log_df["run_idx"].max())
else:
    n_sepolia_logged = len(sepolia_log_df) if not sepolia_log_df.empty else 0
sepolia_tokens = set(df_test.iloc[:n_sepolia_logged]["token_addr"].tolist()) if n_sepolia_logged > 0 else set()

reg_addr = deploy_info.get("registry_address", "")
short_reg = f"{reg_addr[:8]}...{reg_addr[-6:]}" if reg_addr.startswith("0x") else "Chưa deploy"
short_mid = f"0x{model_id_bytes.hex()[:8]}...{model_id_bytes.hex()[-6:]}"
rpc_label = "Sepolia RPC trực tuyến" if rpc_connected else "Chế độ ngoại tuyến"
rpc_color = "#059669" if rpc_connected else "#D97706"
etherscan_html = (
    f'<a class="rb-link" href="https://sepolia.etherscan.io/address/{html.escape(reg_addr)}" target="_blank">Etherscan Sepolia ↗</a>'
    if reg_addr.startswith("0x")
    else ""
)

st.markdown(
    f"""
    <div class="rb-masthead">
      <div class="rb-brand-group">
        <h1 class="rb-wordmark">RugBench</h1>
        <p class="rb-subtitle">Kiểm toán mô hình AI phát hiện rug pull và xác thực on-chain trên Ethereum Sepolia</p>
      </div>
      <div class="rb-meta-bar">
        <span>Model <span class="rb-mono">{html.escape(model_meta.get('best_method', 'xgb').upper())} ({short_mid})</span></span>
        <span>Registry <span class="rb-mono">{short_reg}</span></span>
        <span style="color:{rpc_color};font-weight:600;">{rpc_label}</span>
        {etherscan_html}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "Kiểm tra Token & GuardedPool",
    "Hiệu năng On-chain (Anvil & Sepolia)",
    "Benchmark 5 Mô hình AI & Chỉ số SDI",
])


# ===========================================================================
# TAB 1: TOKEN INSPECTOR + SHAP + ON-CHAIN PROOF + GUARDED POOL
# ===========================================================================
with tab1:
    df_ordered = df_test.copy()
    df_ordered["on_sepolia"] = df_ordered["token_addr"].isin(sepolia_tokens)
    df_ordered = df_ordered.sort_values(by=["on_sepolia", "row_id"], ascending=[False, True]).reset_index(drop=True)

    # Compact 1-line horizontal control bar
    ctl1, ctl2, ctl3 = st.columns([1.05, 2.25, 1.1])
    with ctl1:
        filter_mode = st.selectbox(
            "Lọc tập test D1",
            ["Tất cả (200)", f"Đã ghi Sepolia ({len(sepolia_tokens)})", "Chỉ Rug Pull (1)", "Chỉ An toàn (0)"],
        )
    if filter_mode.startswith("Đã ghi"):
        df_view = df_ordered[df_ordered["on_sepolia"]].reset_index(drop=True)
    elif filter_mode.startswith("Chỉ Rug"):
        df_view = df_ordered[df_ordered["label"] == 1].reset_index(drop=True)
    elif filter_mode.startswith("Chỉ An"):
        df_view = df_ordered[df_ordered["label"] == 0].reset_index(drop=True)
    else:
        df_view = df_ordered

    def format_option(idx: int) -> str:
        r = df_view.iloc[idx]
        tag = "[Sepolia] " if r["on_sepolia"] else ""
        lbl = "Rug (1)" if int(r["label"]) == 1 else "An toàn (0)"
        return f"{tag}Row #{int(r['row_id'])} · {format_chain_name(r)} · {lbl} · p={r['p_rug']:.3f} · {r['token_addr'][:10]}..."

    with ctl2:
        sel_idx = st.selectbox("Token cần kiểm định", list(range(len(df_view))), format_func=format_option)
    with ctl3:
        verify_source = st.selectbox(
            "Nguồn xác thực",
            ["Sepolia Live RPC", "Offline Log (reporter_log.csv)"],
            index=0 if rpc_connected else 1,
        )

    row = df_view.iloc[sel_idx]
    token_addr = row["token_addr"]
    local_fh = bytes.fromhex(str(row["feature_hash_hex"]).replace("0x", ""))
    local_score = int(row["score_bps"])
    p_rug = float(row["p_rug"])

    # Fetch on-chain or offline log record
    chain_record = None
    rpc_err = None
    if verify_source.startswith("Sepolia"):
        res = fetch_onchain_state(token_addr)
        if res["ok"] and res["updated_at"] > 0:
            chain_record = res
        elif not res["ok"]:
            rpc_err = res["error"]
    else:
        if not reporter_log_df.empty:
            sub = reporter_log_df[reporter_log_df["token"].str.lower() == token_addr.lower()]
            if not sub.empty:
                last = sub.iloc[-1]
                chain_record = {
                    "ok": True,
                    "score": int(last["score_bps"]),
                    "flagged": bool(last["flagged_onchain"]),
                    "feature_hash": bytes.fromhex(str(last["feature_hash_hex"]).replace("0x", "")),
                    "model_id": bytes.fromhex(str(last["model_id_hex"]).replace("0x", "")),
                    "updated_at": 0,
                    "reporter": "Local Titanoboa Log",
                    "is_fresh": True,
                    "is_high_risk": bool(last["flagged_onchain"]),
                    "threshold": int(model_meta.get("val_threshold_bps", 5000)),
                    "score_ttl": 604800,
                }

    if rpc_err:
        st.warning(f"RPC tạm gián đoạn ({rpc_err}). Hãy chuyển Nguồn xác thực sang Offline Log.")

    # Unified 4-column KPI strip with hairline vertical dividers
    true_lbl = "Nhãn thật: Rug Pull (1)" if int(row["label"]) == 1 else "Nhãn thật: An toàn (0)"
    p_cls = "rb-danger" if p_rug >= 0.5 else "rb-success"

    if chain_record is not None:
        hash_match = (
            chain_record["score"] == local_score
            and chain_record["feature_hash"] == local_fh
            and chain_record["model_id"] == model_id_bytes
        )
        reg_text = "Rủi ro cao" if chain_record["is_high_risk"] else "An toàn"
        reg_cls = "rb-danger" if chain_record["is_high_risk"] else "rb-success"
        ttl_sub = "Điểm còn hạn TTL 7 ngày" if chain_record["is_fresh"] else "Điểm đã hết hạn TTL"
        hash_text = "Khớp 100%" if hash_match else "Sai lệch"
        hash_cls = "rb-success" if hash_match else "rb-danger"
        hash_sub = "On-chain == Off-chain SHA-256" if hash_match else "Không trùng chữ ký dữ liệu"
    else:
        reg_text = "Chưa ghi on-chain"
        reg_cls = ""
        ttl_sub = "Chọn token [Sepolia] để kiểm chứng live"
        hash_text = "Chưa có bản ghi"
        hash_cls = ""
        hash_sub = f"Mới gửi {len(sepolia_tokens)} token lên Sepolia testnet"

    st.markdown(
        f"""
        <div class="rb-kpi-strip">
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">Xác suất Rug Pull (AI)</div>
            <div class="rb-kpi-val {p_cls}">{p_rug * 100:.2f}%</div>
            <div class="rb-kpi-sub">{true_lbl} · {format_chain_name(row)}</div>
          </div>
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">Điểm chuẩn hóa on-chain</div>
            <div class="rb-kpi-val">{local_score:,} / 10,000</div>
            <div class="rb-kpi-sub">Ngưỡng val tối ưu: {model_meta.get('val_threshold_bps', 5000):,} bps</div>
          </div>
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">Trạng thái RugRiskRegistry</div>
            <div class="rb-kpi-val {reg_cls}">{reg_text}</div>
            <div class="rb-kpi-sub">{ttl_sub}</div>
          </div>
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">Toàn vẹn SHA-256</div>
            <div class="rb-kpi-val {hash_cls}">{hash_text}</div>
            <div class="rb-kpi-sub">{hash_sub}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Balanced 2-column stage: Left SHAP (1.2fr) | Right Audit + GuardedPool (1.0fr)
    col_left, col_right = st.columns([1.22, 1.0])

    with col_left:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">Đóng góp đặc trưng SHAP (Top 12)</h2>', unsafe_allow_html=True)
            shap_df = compute_row_shap(pipe, explainer, row, fcols)
            top12 = shap_df.head(12).iloc[::-1]
            bar_colors = ["#DC2626" if v > 0 else "#059669" for v in top12["shap_impact"]]
            fig_shap = go.Figure(
                go.Bar(
                    x=top12["shap_impact"],
                    y=top12["feature"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:+.3f}" for v in top12["shap_impact"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            style_plotly(fig_shap, height=405)
            fig_shap.update_layout(
                margin=dict(l=8, r=52, t=6, b=28),
                xaxis_title="Đỏ: đẩy tăng nguy cơ rug pull · Xanh: đẩy giảm nguy cơ",
                yaxis_title="",
            )
            st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})

    with col_right:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">Xác thực On-chain &amp; Cổng GuardedPool.vy</h2>', unsafe_allow_html=True)
            if chain_record is not None:
                ts_str = (
                    datetime.fromtimestamp(chain_record["updated_at"], tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S UTC+7")
                    if chain_record["updated_at"] > 0
                    else "Local Titanoboa Log"
                )
                onchain_fh_str = "0x" + chain_record["feature_hash"].hex()
                onchain_mid_str = "0x" + chain_record["model_id"].hex()
                rep_str = chain_record["reporter"]
                thr_ttl_str = f"score={chain_record['score']:,} · threshold={chain_record['threshold']:,} · TTL={chain_record['score_ttl'] // 86400} ngày"
            else:
                onchain_fh_str = "Chưa ghi trên chuỗi"
                onchain_mid_str = "Chưa ghi trên chuỗi"
                rep_str = "Chưa ghi trên chuỗi"
                thr_ttl_str = f"Ước lượng AI={local_score:,} · threshold={model_meta.get('val_threshold_bps', 5000):,}"

            st.markdown(
                f"""
                <table class="rb-table">
                  <tr><th>Địa chỉ Token</th><td class="rb-mono">{html.escape(token_addr)}</td></tr>
                  <tr><th>Local feature_hash</th><td class="rb-mono">0x{local_fh.hex()[:34]}...</td></tr>
                  <tr><th>On-chain feature_hash</th><td class="rb-mono">{html.escape(onchain_fh_str[:36])}{'...' if len(onchain_fh_str) > 36 else ''}</td></tr>
                  <tr><th>On-chain model_id</th><td class="rb-mono">{html.escape(onchain_mid_str[:36])}{'...' if len(onchain_mid_str) > 36 else ''}</td></tr>
                  <tr><th>Thông số hợp đồng</th><td>{html.escape(thr_ttl_str)}</td></tr>
                  <tr><th>Ví Reporter &amp; Thời gian</th><td><span class="rb-mono">{html.escape(rep_str[:22])}{'...' if len(rep_str) > 22 else ''}</span> · {html.escape(ts_str if chain_record else 'Chưa nộp')}</td></tr>
                </table>
                <div class="rb-divider"></div>
                """,
                unsafe_allow_html=True,
            )

            g1, g2 = st.columns([1.0, 1.1])
            with g1:
                swap_amount = st.number_input("Số mWETH mua Token", min_value=0.1, max_value=100.0, value=10.0, step=1.0)
            with g2:
                st.write("")
                accept_risk = st.checkbox("Chấp nhận rủi ro (_accept_risk = True)", value=False)

            effective_high_risk = (
                chain_record["is_high_risk"]
                if chain_record is not None
                else (local_score >= int(model_meta.get("val_threshold_bps", 5000)))
            )
            effective_score = chain_record["score"] if chain_record is not None else local_score

            # Live preview or click outcome
            res_in, res_out = 1000.0, 10000.0
            amt_out = (swap_amount * 997.0 * res_out) / (res_in * 1000.0 + swap_amount * 997.0)
            clicked = st.button("Thực thi GuardedPool.swap", type="primary", use_container_width=True)

            if clicked or True:
                prefix = "Kết quả thực thi: " if clicked else "Dự báo trạng thái cổng swap: "
                if effective_high_risk and not accept_risk:
                    st.markdown(
                        f'<div class="rb-outcome rb-outcome-danger"><strong>{prefix}REVERT "high-risk token"</strong><br>'
                        f'GuardedPool._check_risk() đọc is_high_risk == True (điểm {effective_score:,} bps) và _accept_risk == False, hủy giao dịch tức thì để bảo toàn {swap_amount:.2f} mWETH.</div>',
                        unsafe_allow_html=True,
                    )
                elif effective_high_risk and accept_risk:
                    st.markdown(
                        f'<div class="rb-outcome rb-outcome-warn"><strong>{prefix}Phát RiskWarning &amp; Cho phép Swap</strong><br>'
                        f'Người dùng chủ động bật _accept_risk = True. Hợp đồng phát event RiskWarning(score={effective_score:,}) và đổi {swap_amount:.2f} mWETH lấy {amt_out:.2f} TOKEN (phí 0.3%).</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="rb-outcome rb-outcome-ok"><strong>{prefix}Swap thành công</strong><br>'
                        f'Token đạt ngưỡng an toàn ({effective_score:,} bps). Giao dịch đổi {swap_amount:.2f} mWETH lấy {amt_out:.2f} TOKEN theo x * y = k (phí 0.3%).</div>',
                        unsafe_allow_html=True,
                    )

    with st.expander("Xem bảng 33 đặc trưng đầu vào của token đang chọn"):
        st.dataframe(
            shap_df[["feature", "value", "shap_impact"]].style.format({"value": "{:.4f}", "shap_impact": "{:+.5f}"}),
            use_container_width=True,
            height=280,
        )


# ===========================================================================
# TAB 2: ON-CHAIN GAS (ANVIL VS SEPOLIA GLAMSTERDAM) & LATENCY
# ===========================================================================
with tab2:
    anvil_cold = float(gas_df.loc[gas_df["operation"] == "submit_score_cold", "gas_mean"].iloc[0]) if not gas_df.empty else 0.0
    anvil_warm = float(gas_df.loc[gas_df["operation"] == "submit_score_warm", "gas_mean"].iloc[0]) if not gas_df.empty else 0.0
    batch50 = float(gas_df.loc[gas_df["operation"] == "submit_batch_50", "gas_per_token"].iloc[0]) if not gas_df.empty else 0.0
    sep_gas_mean = float(sepolia_log_df["gas_used"].mean()) if not sepolia_log_df.empty else 0.0
    med_lat = float(np.median(sepolia_log_df["latency_s"])) if not sepolia_log_df.empty else 0.0
    p95_lat = float(np.percentile(sepolia_log_df["latency_s"], 95)) if not sepolia_log_df.empty else 0.0

    st.markdown(
        f"""
        <div class="rb-kpi-strip">
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">submit_score ghi mới (Anvil)</div>
            <div class="rb-kpi-val">{anvil_cold:,.0f} gas</div>
            <div class="rb-kpi-sub">Cấp phát mới 6 storage slots</div>
          </div>
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">submit_score ghi đè (Anvil)</div>
            <div class="rb-kpi-val rb-success">{anvil_warm:,.0f} gas</div>
            <div class="rb-kpi-sub">Tiết kiệm {(1 - anvil_warm / anvil_cold) * 100 if anvil_cold else 0:.1f}% trên warm slots</div>
          </div>
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">submit_batch(50) / token</div>
            <div class="rb-kpi-val rb-accent">{batch50:,.1f} gas</div>
            <div class="rb-kpi-sub">Tiết kiệm {(1 - batch50 / anvil_cold) * 100 if anvil_cold else 0:.1f}% nhờ gộp lô</div>
          </div>
          <div class="rb-kpi-cell">
            <div class="rb-kpi-label">Sepolia (Hardfork Glamsterdam)</div>
            <div class="rb-kpi-val rb-warning">{sep_gas_mean:,.0f} gas</div>
            <div class="rb-kpi-sub">Gấp {sep_gas_mean / anvil_cold if anvil_cold else 0:.2f}x Anvil · Median {med_lat:.2f}s / P95 {p95_lat:.2f}s</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g_col1, g_col2 = st.columns([1.25, 1.0])
    with g_col1:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">Chi phí Gas từng hàm trên Anvil (T5-01, 5 vòng lặp)</h2>', unsafe_allow_html=True)
            if not gas_df.empty:
                fig_gas = px.bar(
                    gas_df.sort_values("gas_mean"),
                    x="gas_mean",
                    y="operation",
                    orientation="h",
                    text="gas_mean",
                    color_discrete_sequence=["#1D4ED8"],
                    labels={"gas_mean": "Gas trung bình", "operation": ""},
                )
                fig_gas.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
                style_plotly(fig_gas, height=340)
                fig_gas.update_layout(margin=dict(l=8, r=70, t=8, b=28))
                st.plotly_chart(fig_gas, use_container_width=True, config={"displayModeBar": False})

    with g_col2:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">So sánh Anvil vs Sepolia Glamsterdam (06/10/2026)</h2>', unsafe_allow_html=True)
            comp_df = pd.DataFrame({
                "Môi trường": ["Anvil (Pre-Glamsterdam)", "Sepolia (Glamsterdam)"],
                "Gas submit_score": [anvil_cold, sep_gas_mean],
            })
            fig_cmp = px.bar(
                comp_df,
                x="Môi trường",
                y="Gas submit_score",
                text="Gas submit_score",
                color="Môi trường",
                color_discrete_map={"Anvil (Pre-Glamsterdam)": "#1D4ED8", "Sepolia (Glamsterdam)": "#D97706"},
            )
            fig_cmp.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
            style_plotly(fig_cmp, height=285)
            fig_cmp.update_layout(showlegend=False, yaxis_range=[0, max(anvil_cold, sep_gas_mean, 1) * 1.2], margin=dict(l=8, r=16, t=8, b=24))
            st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})
            st.caption("Glamsterdam hardfork định giá lại thao tác cấp phát state mới (SSTORE), làm phí ghi mới trên Sepolia tăng gấp hơn 4 lần so với EVM tiêu chuẩn.")

    t_col1, t_col2 = st.columns([1.2, 1.0])
    with t_col1:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">Nhật ký giao dịch trực tiếp trên Sepolia (T5-02 &amp; T6)</h2>', unsafe_allow_html=True)
            if not sepolia_log_df.empty:
                disp = sepolia_log_df[["window", "run_idx", "block_number", "gas_used", "latency_s", "t6_hash_match", "tx_hash"]].copy()
                disp["etherscan_url"] = disp["tx_hash"].apply(lambda h: f"https://sepolia.etherscan.io/tx/0x{str(h).lstrip('0x')}")
                st.dataframe(
                    disp[["window", "run_idx", "block_number", "gas_used", "latency_s", "t6_hash_match", "etherscan_url"]],
                    column_config={"etherscan_url": st.column_config.LinkColumn("Etherscan", display_text="Xem Tx ↗")},
                    use_container_width=True,
                    height=220,
                    hide_index=True,
                )
            else:
                st.info("Chưa có dữ liệu trong sepolia_latency.csv.")

    with t_col2:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">Bảng tổng hợp Gas trên Anvil</h2>', unsafe_allow_html=True)
            if not gas_df.empty:
                st.dataframe(
                    gas_df[["operation", "batch_size", "gas_mean", "gas_std", "gas_per_token"]],
                    use_container_width=True,
                    height=220,
                    hide_index=True,
                )


# ===========================================================================
# TAB 3: BENCHMARK 5 MODELS & SHORTCUT SDI
# ===========================================================================
with tab3:
    d1_df = load_csv_safe(str(TABLES_DIR / "eval_d1_summary.csv"))
    d1_tab = load_json_safe(str(TABLES_DIR / "eval_d1_tabpfn.json"))
    d2_df = load_csv_safe(str(TABLES_DIR / "eval_d2_summary.csv"))
    d2_tab = load_json_safe(str(TABLES_DIR / "eval_d2_tabpfn.json"))
    sc_df = load_csv_safe(str(TABLES_DIR / "shortcut.csv"))
    sc_tab = load_csv_safe(str(TABLES_DIR / "shortcut_tabpfn.csv"))

    b1, b2 = st.columns(2)
    with b1:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">D1 (TM-RugPull): MCC 5 mô hình (n_test = 200)</h2>', unsafe_allow_html=True)
            if not d1_df.empty:
                d1_rows = d1_df[["method", "mcc_mean", "f1_mean", "pr_auc_mean", "roc_auc_mean"]].copy()
                if "at_0_50" in d1_tab:
                    a = d1_tab["at_0_50"]
                    d1_rows = pd.concat([
                        d1_rows,
                        pd.DataFrame([{
                            "method": "tabpfn",
                            "mcc_mean": a["mcc_mean"],
                            "f1_mean": a["f1_mean"],
                            "pr_auc_mean": a["pr_auc_mean"],
                            "roc_auc_mean": a["roc_auc_mean"],
                        }]),
                    ], ignore_index=True)
                d1_rows["method"] = d1_rows["method"].str.upper()
                fig_d1 = px.bar(
                    d1_rows,
                    x="method",
                    y="mcc_mean",
                    text="mcc_mean",
                    color="method",
                    color_discrete_sequence=["#64748B", "#1D4ED8", "#0F766E", "#0284C7", "#4338CA"],
                )
                fig_d1.update_traces(texttemplate="%{text:.4f}", textposition="outside", cliponaxis=False)
                style_plotly(fig_d1, height=300)
                fig_d1.update_layout(showlegend=False, yaxis_range=[0, 1.0], xaxis_title="", yaxis_title="MCC")
                st.plotly_chart(fig_d1, use_container_width=True, config={"displayModeBar": False})

    with b2:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">D2 (SolRPDS): Rò rỉ (orig) vs Bỏ lộ đề (noleak) vs 10k</h2>', unsafe_allow_html=True)
            if not d2_df.empty:
                d2_show = d2_df[d2_df["setting"].isin(["d2_orig", "d2_noleak", "d2_noleak_fair10k"])][
                    ["setting", "method", "mcc_mean"]
                ].copy()
                if "fair_10k_noleak" in d2_tab:
                    d2_show = pd.concat([
                        d2_show,
                        pd.DataFrame([{
                            "setting": "d2_noleak_fair10k",
                            "method": "tabpfn",
                            "mcc_mean": d2_tab["fair_10k_noleak"]["mcc_mean"],
                        }]),
                    ], ignore_index=True)
                d2_show["method"] = d2_show["method"].str.upper()
                fig_d2 = px.bar(
                    d2_show,
                    x="method",
                    y="mcc_mean",
                    color="setting",
                    barmode="group",
                    text="mcc_mean",
                    color_discrete_map={
                        "d2_orig": "#DC2626",
                        "d2_noleak": "#1D4ED8",
                        "d2_noleak_fair10k": "#059669",
                    },
                )
                fig_d2.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
                style_plotly(fig_d2, height=300)
                fig_d2.update_layout(yaxis_range=[0, 0.55], xaxis_title="", yaxis_title="MCC")
                st.plotly_chart(fig_d2, use_container_width=True, config={"displayModeBar": False})

    d3_c1, d3_c2 = st.columns([1.25, 1.0])
    with d3_c1:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">D3 (RPHunter): Hiệu ứng học vẹt trình biên dịch (F1 hỗn hợp vs Same-Era bzzr0)</h2>', unsafe_allow_html=True)
            if not sc_df.empty:
                sc_all = pd.concat([sc_df, sc_tab], ignore_index=True) if not sc_tab.empty else sc_df.copy()
                sc_all["method"] = sc_all["method"].str.upper()
                melted = sc_all.melt(
                    id_vars="method",
                    value_vars=["f1_all", "f1_era_only", "f1_same_era_bzzr0"],
                    var_name="Cấu hình",
                    value_name="F1",
                )
                fig_d3 = px.bar(
                    melted,
                    x="method",
                    y="F1",
                    color="Cấu hình",
                    barmode="group",
                    text="F1",
                    color_discrete_map={
                        "f1_all": "#1D4ED8",
                        "f1_era_only": "#D97706",
                        "f1_same_era_bzzr0": "#DC2626",
                    },
                )
                fig_d3.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
                style_plotly(fig_d3, height=300)
                fig_d3.update_layout(yaxis_range=[0, 1.12], xaxis_title="")
                st.plotly_chart(fig_d3, use_container_width=True, config={"displayModeBar": False})

    with d3_c2:
        with st.container(border=True):
            st.markdown('<h2 class="rb-panel-title">Bảng chỉ số phụ thuộc lối tắt (SDI)</h2>', unsafe_allow_html=True)
            if not sc_df.empty:
                sc_all = pd.concat([sc_df, sc_tab], ignore_index=True) if not sc_tab.empty else sc_df.copy()
                sc_all["method"] = sc_all["method"].str.upper()
                st.dataframe(
                    sc_all.style.format({
                        "f1_all": "{:.4f}",
                        "f1_era_only": "{:.4f}",
                        "f1_no_era": "{:.4f}",
                        "f1_same_era_bzzr0": "{:.4f}",
                        "sdi_f1": "{:.4f}",
                    }),
                    use_container_width=True,
                    height=240,
                    hide_index=True,
                )
                st.caption("Khi cố định cùng phiên bản trình biên dịch (bzzr0), F1 giảm từ 0.96 xuống 0.03–0.18, phơi bày lối tắt theo thời đại bytecode.")
