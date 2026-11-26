# Age-preserving integration of healthy-skin scRNA-seq (BMDE 521)

Can an **age module** added to integration models (scVI → **scVI-Age**, scCobra → **scCobra-Age**) keep the
**age signal** better than state-of-the-art integration methods, without damaging cell-type signals?
Design: `code_agent_handoff.md`. Context: `handoff.md`.

## Setup

| Step | Command |
|---|---|
| Environment (Python 3.12, CPU torch) | `python -m venv ~/.venvs/skin-main` then `pip install torch --index-url https://download.pytorch.org/whl/cpu` and `pip install -r requirements.txt` |
| scCobra, scGALA, CellANOVA | `bash scripts/install_tools.sh` (clones them to `~/bmde521_tools`, pinned commits) |
| Data location | Default `~/bmde521_data` (outside OneDrive, ~20 GB). Override with `SKIN_DATA_DIR` |
| Data download | Zenodo record 15784080 → `h5ad formatted datasets.zip` → unzip into `<data>/raw/` |
| Tests | `python -m pytest tests` |

## Layout

| Path | Content |
|---|---|
| `src/config.py` | Paths, age groups (pediatric < 18, young 18–39, middle 40–59, old ≥ 60), masked datasets, seed |
| `src/io_utils.py` | Read `obs` / `var` / matrix rows of large h5ad files without loading them |
| `src/audit.py` | Metadata audit (step 0) |
| `src/splits.py` | Fixed donor splits (train / test by donor; tuning by leave-one-dataset-out), age coverage (wide / some / none) |
| `src/age_module.py` | Shared age module: age head + optional dataset adversary (GRL, gradient reversal layer) |
| `docs/sccobra_training_loop.md` | How scCobra trains, and where the age module plugs in (scCobra-Age) |
| `scripts/install_tools.sh` | Install the GitHub-only tools |
| `src/combine.py`, `scripts/build_combined.py` | Combined dataset: ≤ 5,000 cells per donor, 3,000 HVG, raw counts → `<data>/processed/combined_hvg.h5ad` |
| `src/baselines.py`, `scripts/run_local_baselines.py` | No integration (PCA) and Harmony (laptop) → `<data>/processed/embeddings/` |
| `src/gpu_baselines.py`, `notebooks/02_gpu_baselines_colab.ipynb` | scVI, scCobra, CellANOVA on Colab (GPU) |
| `docs/handoff_baselines.md` | Handoff for the next agent: state of the baselines, decisions, open questions |
| `notebooks/00_metadata_audit.ipynb` | Step 0: audit table, figure 1, donor splits |
| `results/` | Tables and figures (committed); data and models are not committed |
