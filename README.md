# RugBench — Group 5 (Trunginator) · IS355 Blockchain Technology

> **Paper:** *RugBench: Auditing Leakage, Shortcuts, and On-Chain Risk Enforcement in Rug Pull Detection*
> **Presentation & Demo Video (Google Drive):** https://drive.google.com/drive/folders/13Oxo0q6Be3e0XSP-FZXmC3U4GOj6ZVJW?usp=sharing
> **Course Report (LNCS):** Source in [`report_lncs/main.tex`](report_lncs/main.tex) (compiled on Overleaf with `pdfLaTeX`, Week 5 snapshot at `v1.0-report`, final audited + on-chain release targeting `v2.0-final`).
> **Scope Status (Complete for IS355):** All 9 offline ML scenarios (`T1`, `T2`, `T7`), all 6 post-Week-5 leakage/shortcut audits (`E1`–`E5`, `E7`) with 7-point Data Cards (`data/cards/`), all Vyper 0.4.3 on-chain tests & deployments (`T3`–`T6` on Anvil + Sepolia Glamsterdam at `0x5F7437A61c4840D4F8117FB8eaB31A17Bb1fF0F9`), and the interactive Demo (`demo/server.py`, `demo/app.py`) are complete and reproducible.

---

## 1. Repository Structure

```text
rugbench/
├── configs/                    # Shared experiment config + frozen per-scenario YAMLs (T1-01..T7-02)
├── data/
│   ├── cards/                  # 7-point Datasheets for Datasets audit cards (D1.md, D2.md, D3.md)
│   ├── asof_D1.csv             # 33-feature as-of knowability table for D1 (TM-RugPull)
│   ├── raw/                    # Raw public datasets + SHA-256 manifests (manifest.json)
│   ├── interim/                # Intermediate Parquet caches (git-ignored)
│   └── processed/              # Cleaned feature tables & schemas (D1, D2 orig/noleak, D3)
├── src/
│   ├── data/                   # Download, verification, cleaning, D3 bytecode feature extraction
│   ├── benchmark/              # Splits, 50-trial Optuna tuning, 5-seed train/eval, TabPFN, repro baselines
│   ├── report/                 # Week 4 docx/workflow figure scripts
│   └── reporter/               # Python on-chain reporter bridge (hashing.py, submit.py)
├── scripts/                    # Week 5 reproducible results pipeline (raw export, stats, SHAP, figures, manifest)
├── contracts/                  # Vyper 0.4.3 smart contracts (RugRiskRegistry.vy, GuardedPool.vy, MockToken.vy)
├── artifacts/
│   ├── splits/                 # Frozen train/val/test & 5x5 CV indices (JSON)
│   ├── params/                 # Frozen M2 Optuna best hyperparameters & validation thresholds (JSON)
│   └── models/                 # Exported best model metadata & SHA-256 model_id (.pkl git-ignored)
├── results/
│   ├── raw/                    # Standardized long-format raw runs (T1-01..T7-02)
│   ├── processed/              # TreeSHAP & error analysis summaries (JSON)
│   ├── tables/                 # Paper-ready CSV + LaTeX booktabs tables (Tab_*.csv / .tex) + env_*.json
│   ├── figures/                # Vector PDF + 300 DPI PNG paper figures (Fig_*.pdf / .png)
│   ├── RESULTS_MANIFEST.csv    # Traceability map R1..R32 -> file -> raw source -> command -> commit
│   └── DEVIATIONS.md           # Deviation log against the pre-registered Week 4 plan
├── report_lncs/                # Springer LNCS LaTeX report source (main.tex, references.bib)
├── demo/                       # Interactive EVM Forensics web demo (server.py + index.html, app.py)
├── Makefile                    # One-command regeneration (`make results`)
├── requirements.lock           # Canonical pinned Python dependencies
└── .env.example                # Environment variable template (never commit .env or private keys)
```

---

## 2. Environment & Installation

* **Canonical Environment (captured in [`results/tables/env_d1.json`](results/tables/env_d1.json) and [`requirements.lock`](requirements.lock)):**
  * OS: Windows 10/11 (multi-machine runs also logged in `env_d2.json`, `env_d3.json`, `env_repro_baselines.json`)
  * Python `3.14.7` (with CUDA PyTorch `2.11.0+cu128` on NVIDIA RTX 3060 Ti)
  * Key libraries: `numpy==2.5.3`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `optuna==5.1.0`, `scipy==1.18.1`, `matplotlib==3.11.2`, `tabpfn==10.3.0`, `shap==0.54.1`
  * GNU Make `4.4.1` (optional on Windows; `python scripts/reproduce_results.py` runs the identical pipeline)

```powershell
python -m pip install -r requirements.lock
python -m pip install shap jinja2
# Optional on Windows for `make results`:
winget install ezwinports.make
```

> **TabPFN / Secrets:** Copy `.env.example` to `.env` if setting `TABPFN_TOKEN` or testnet RPC URLs. **Never commit `.env`, mnemonics, or private keys.**

---

## 3. Data Sources & Integrity Verification (SHA-256)

| Dataset | Official Source & Version | Download Date | Local Path | Raw File SHA-256 (from `manifest.json`) |
| :--- | :--- | :--- | :--- | :--- |
| **D1 – TM-RugPull** | https://github.com/mohamadpishdar/RugPull_Defender (commit `6e94a453`) | 2026-12-03 | `data/raw/d1_tm_rugpull/dataset.xlsx` | `27da51d4f28b8bba73fc70c19dde48891e33741962531f4ea1865929789bb2a3` |
| **D2 – SolRPDS** | https://huggingface.co/datasets/DeFiLab/SolRPDS (rev `d0758847`) | 2026-11-26 | `data/raw/d2_solrpds/{2021,2022,2023,Jan_2024-Nov_2024}.csv` | `2021.csv`: `cb4f1a9d...` · `2022.csv`: `5ae30954...` · `2023.csv`: `40547321...` · `2024`: `0e034bf1...` |
| **D3 – RPHunter** | https://figshare.com/s/e6e7cce0b6574770e7ce (`Dataset.zip`) | 2026-11-26 | `data/raw/d3_rphunter/Dataset.zip` | `1e176ece84791edd96d85e73351383cd30df1027442427c6228c3d2e6138fb7e` |

Full per-file hashes are stored in `data/raw/*/manifest.json`.

---

## 4. Reproducing All Results (One Command)

### A. Regenerate all tables, SHAP attributions, Phase 2 audits, figures, and manifest
From the repository root:

```powershell
# Core Week 5 ML + on-chain raw exports, tables, SHAP, figures, manifest:
make results
# Equivalent cross-platform command without GNU Make:
python scripts/reproduce_results.py

# Phase 2 leakage/shortcut audits (E1-E5, E7), fixed SDI, master table & figures:
make audit
# Equivalent without GNU Make:
python scripts/run_phase2_audits.py
```

`make results` runs `export_week5_raw.py` → `export_onchain_raw.py` → `build_week5_tables.py` → `run_shap_and_errors.py` → `make_paper_figures.py` → `generate_manifest.py`. `make audit` runs `run_e1_d1_asof_audit.py` → `run_e2_d2_pool_creation.py` → `run_e3_sdi_audit.py` → `run_e4_d3_source_audit.py` → `build_phase2_master_and_figures.py` → `generate_manifest.py` (`R1..R32`).

### B. Re-running Step 2–5 Training Pipelines (Optional)

```powershell
# Step 3: Clean data & extract bytecode features
python src/data/clean_d1.py
python src/data/clean_d2.py
python src/data/build_d3_features.py

# Step 4–5: Splits, Optuna tuning, 5-seed CPU + TabPFN GPU, Published vs Reproduced
python src/benchmark/build_splits.py
python src/benchmark/tune_models.py --dataset all
python src/benchmark/train_eval.py --dataset all
python src/benchmark/run_tabpfn.py --dataset all --chunk-size 2000
python src/benchmark/run_repro_baselines.py --dataset all --include-tabpfn
```

### C. Smart Contracts (`T3`–`T6`, Anvil / Sepolia Glamsterdam) & Interactive Demo
Contracts in `contracts/contracts/` (`MockToken.vy`, `RugRiskRegistry.vy`, `GuardedPool.vy`, `UnguardedPool.vy`) target Vyper `0.4.3`. Live Sepolia (Glamsterdam hardfork) deployment metadata is recorded in `artifacts/sepolia_deployment.json` (`0x5F7437A61c4840D4F8117FB8eaB31A17Bb1fF0F9`, canonical RF `model_id = 0xdf413917...`). Configure `SEPOLIA_RPC_URL` and `REPORTER_PRIVATE_KEY` strictly inside git-ignored `.env` (never commit keys):

```powershell
# T3 functional & T4 Hypothesis fuzzing tests:
python -m pytest contracts/tests/ --junitxml=results/raw/T3_T4_tests.xml
# T5-01 Anvil gas profiling & 5-victim rug-pull simulation (requires local `anvil`):
python contracts/scripts/step9_anvil_e8_gas.py
# T5-02 Sepolia confirmation latency & T6 E2E hash verification (requires .env):
python contracts/scripts/step9_sepolia_t5_t6.py --reuse --tx-count 15 --window-label evening_utc7
# Launch interactive web demo:
python demo/server.py
```

---

## 5. Building the Overleaf LNCS Report Bundle

```powershell
python scripts/sync_overleaf_assets.py
```

This copies the exact generated figures from `results/figures/` into `report_lncs/figures/` and packages `report_lncs_overleaf.zip` for direct upload to Overleaf (`Compiler = pdfLaTeX`, `Main document = main.tex`).
