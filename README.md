# RugBench — Group 5 (Trunginator) · IS355 Blockchain Technology

> **Paper:** *RugBench: A Fair, Leakage-Audited Benchmark of Five Machine Learning Methods for Rug Pull Detection*
> **Week 5 LNCS Report:** Source in [`report_lncs/main.tex`](report_lncs/main.tex) (compiled on Overleaf with `pdfLaTeX`, release tag `v1.0-report`).
> **Scope Status (Week 5):** All 9 offline ML scenarios (`T1-01..04`, `T2-01..03`, `T7-01..02`) are complete and reproducible via `make results`. Smart contract & on-chain scenarios (`T3`–`T6`) are implemented in Vyper 0.4.3 and compiled, with full test execution deferred to Milestone M3 (honestly reported as `Not run` in Week 5).

---

## 1. Repository Structure

```text
rugbench/
├── configs/                    # Shared experiment config + frozen per-scenario YAMLs (T1-01..T7-02)
├── data/
│   ├── raw/                    # Raw public datasets + SHA-256 manifests (manifest.json)
│   ├── interim/                # Intermediate Parquet caches (git-ignored)
│   └── processed/              # Cleaned feature tables & schemas (D1, D2 orig/noleak, D3)
├── src/
│   ├── data/                   # Download, verification, cleaning, D3 bytecode feature extraction
│   ├── benchmark/              # Splits, 50-trial Optuna tuning, 5-seed train/eval, TabPFN, repro baselines
│   ├── report/                 # Week 4 docx/workflow figure scripts
│   └── reporter/               # Python on-chain reporter bridge (scheduled post-Week 5)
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
│   ├── RESULTS_MANIFEST.csv    # Traceability map R1..R19 -> file -> raw source -> command -> commit
│   └── DEVIATIONS.md           # Deviation log against the pre-registered Week 4 plan
├── report_lncs/                # Springer LNCS LaTeX report source (main.tex, references.bib)
├── demo/                       # Streamlit demo app (scheduled for final milestone)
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

### A. Regenerate all Week 5 tables, SHAP attributions, figures, and manifest
From the repository root:

```powershell
make results
# Equivalent cross-platform command without GNU Make:
python scripts/reproduce_results.py
```

This runs 5 steps in order: `export_week5_raw.py` → `build_week5_tables.py` → `run_shap_and_errors.py` → `make_paper_figures.py` → `generate_manifest.py`, outputting `results/raw/*.csv`, `results/tables/Tab_*.{csv,tex}`, `results/figures/Fig_*.{pdf,png}`, and `results/RESULTS_MANIFEST.csv`.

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

### C. Smart Contracts (Anvil / Sepolia — Post-Week 5)
Contracts in `contracts/contracts/` (`MockToken.vy`, `RugRiskRegistry.vy`, `GuardedPool.vy`) target Vyper `0.4.3`. When deploying to local Anvil or Sepolia testnet in the next milestone, configure `RPC_URL` and `REPORTER_PRIVATE_KEY` only inside git-ignored `.env` (never pass private keys on the command line or commit them).

---

## 5. Building the Overleaf LNCS Report Bundle

```powershell
python scripts/sync_overleaf_assets.py
```

This copies the exact generated figures from `results/figures/` into `report_lncs/figures/` and packages `report_lncs_overleaf.zip` for direct upload to Overleaf (`Compiler = pdfLaTeX`, `Main document = main.tex`).
