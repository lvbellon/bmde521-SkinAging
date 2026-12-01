# Handoff: integration baselines (Dec 3 checkpoint)

For the next agent taking over the **baselines** section. Written 2026-11-25.
Project design: `code_agent_handoff.md` (repo root). Project context: `handoff.md`.

## 1. The project in two lines

Age-preserving integration of healthy-skin scRNA-seq (Skin Explorer, 25 datasets). We add an **age module**
(age head + optional dataset adversary, `src/age_module.py`) to scVI (**scVI-Age**) and scCobra (**scCobra-Age**)
and benchmark them against **baselines**: no integration, Harmony, scVI, scCobra, scGALA, CellANOVA.

## 2. Working with the user

| Rule | Detail |
|---|---|
| Language | English, simple. The user is not a native speaker: use **the same term every time**, explain abbreviations at first use |
| Format | Tables and diagrams preferred. Strong ML background, weaker biology: explain biology briefly |
| Terms | integration, age signal, wide-age datasets, over-correction, dataset, age module, scVI-Age, scCobra-Age, base models |
| Git | **One branch per experiment** (e.g. `baselines/mac-run`, `scvi-age/v1`), pushed to GitHub. Do not commit directly on `main`. Commit messages end with the co-author line used in `git log` |
| Pronouns | they/them |
| Memory | Do not restart long background jobs killed for low memory unless asked (laptop: 17 GB RAM, often ~3 GB free) |

## 3. Environment

| Item | Value |
|---|---|
| Local venv | `C:\Users\LauraValentinaBellon\.venvs\skin-main` (Python 3.12, CPU torch 2.15, scanpy 1.12.6, scvi-tools 1.5.2, harmonypy 0.0.10). Jupyter kernel "Python (skin-main)" |
| Tools | scCobra, scGALA, CellANOVA in `~/bmde521_tools`, added to the path by `scripts/install_tools.sh` (`.pth` file). Pinned commits inside the script |
| Data (local) | `~/bmde521_data` (outside OneDrive). Override with env var `SKIN_DATA_DIR` |
| Data (Colab) | `My Drive/bmde521/` → `SKIN_DATA_DIR=/content/drive/MyDrive/bmde521` |
| GPU | None locally → GPU methods run on **Colab (T4)**. Colab now runs **Python 3.13** (code was tested on 3.12) |
| Tests | `python -m pytest -q tests -p no:cacheprovider` (6 tests, all pass) |

## 4. What is done

| Step | Output | Where |
|---|---|---|
| Metadata audit (step 0) | Donor and dataset tables, figure 1, donor splits | `results/tables/`, `results/figures/fig1_donor_age_per_dataset.png`, `<data>/processed/donor_splits.csv` (+ `.json`) |
| Combined dataset | 426,512 cells × 3,000 HVG, raw counts in `X`; obs: dataset, donor, cell type, age, age group, split, `age_label_ok` | `<data>/processed/combined_hvg.h5ad` (279 MB), built by `scripts/build_combined.py` |
| No integration (PCA) | 50 PCs | `<data>/processed/embeddings/unintegrated_pca.npy` |
| Harmony | 50 dims, batch = dataset | `<data>/processed/embeddings/harmony.npy` |
| GPU baselines code | scVI, scCobra, CellANOVA, each tested on 4,000 cells (CPU) | `src/gpu_baselines.py`, `notebooks/02_gpu_baselines_colab.ipynb` |
| **GPU baselines, run on the Mac (2026-11-28)** | CellANOVA 0.9 min (71,129 cells), scVI 2.1 min (Apple GPU, 19 epochs), scCobra 26.1 min (CPU, 30,000 iterations) | `<data>/processed/embeddings/{cellanova,scvi,sccobra}.npy`, `scripts/run_gpu_baselines.py`, branch `baselines/mac-run` |

Sanity check (15-NN classifier, 3-fold, evaluation subset; not a benchmark result):

| Method | Cell-type accuracy | Dataset accuracy (lower = more mixing) |
|---|---|---|
| No integration (PCA) | 0.971 | 0.741 |
| Harmony | 0.963 | 0.298 |
| scVI | 0.981 | 0.395 |
| scCobra | 0.976 | 0.456 |
| CellANOVA | 0.971 | 0.591 |

Embedding format: `<method>.npy` + `<method>.obs_names.npy` (cell names) + `<method>.json` (settings, run time).
Load with `src.baselines.load_embedding(name)`.

## 5. Fixed decisions (do not change without asking the user)

| Decision | Rule | Code |
|---|---|---|
| Age groups | pediatric < 18 (masked), young 18–39, middle 40–59 (masked), old ≥ 60 | `src/config.py`, `src/splits.py` |
| Splits | By donor, train / test only (no validation: too few young donors). Tuning = leave-one-wide-age-dataset-out on train donors | `src/splits.py` |
| Masked datasets | Ji 2020, Boothby 2021 (skin-cancer-adjacent): cells used, age labels masked; sensitivity analysis later | `config.AGE_LABEL_EXCLUDED_DATASETS` |
| Age coverage | wide-age (≥ 2 young and ≥ 2 old): Tabib, Zou, Boldo, Belote → main evaluation. some-age (≥ 1 each): Xu, Reynolds 2023, Theocharidis → extra only | `splits.age_coverage` |
| Fibroblast analysis | Datasets with ≥ 100 fibroblasts (Belote has 0) | `config.MIN_FIBROBLASTS` |
| Combined dataset | ≤ 5,000 cells per donor; 3,000 HVG (Seurat v3, batch = dataset, no MT/ribosomal genes) | `src/combine.py` |
| Batch key | `dataset` for every method | |
| Latent size | 10 for scVI and scCobra (scCobra's is hard-coded) | `gpu_baselines.N_LATENT` |
| Evaluation subset | ≤ 500 cells per donor (71,129 cells), seed 0. **All** methods are scored on it; all except CellANOVA train on all cells | `gpu_baselines.subsample_per_donor` |
| CellANOVA control pool | Adult datasets whose known-age donors are all < 50: Alkon, Gao, Liu, Rojahn, Vorstandlechner | `gpu_baselines.cellanova_control_pool` |

## 6. Colab notebook (not needed on the Mac: use `scripts/run_gpu_baselines.py`)

`notebooks/02_gpu_baselines_colab.ipynb`, in this order: setup → evaluation subset → **CellANOVA first** (needs ~10 GB RAM) → scVI → scCobra → check.

| User step | State |
|---|---|
| Upload `combined_hvg.h5ad` and `donor_splits.csv` to `My Drive/bmde521/processed/` | Unknown — confirm |
| GitHub token as Colab secret `GITHUB_TOKEN` (fine-grained, read-only Contents, this repo only), notebook access on | **Failed last time: `SecretNotFoundError`.** Instructions were given to the user; confirm it is added |
| Runtime: T4 GPU | Unknown |

Expected issues and fixes:

| Issue | Fix |
|---|---|
| Out of memory in CellANOVA | Colab High-RAM, or `max_cells=300` in section 1 (then the evaluation subset changes for all methods) |
| Packages break after install (numpy / jax versions) | Runtime → Restart session, then Run all |
| Python 3.13 incompatibility (torch_geometric, POT, scvi-tools, harmonypy) | Fix in `requirements.txt` / `install_tools.sh` / notebook; scGALA (torch_geometric) is not needed for this notebook |
| Repo folder name | The user changed `REPO` to `/content/BMDE521` in their copy; either name works |

## 7. Open decisions (ask the user)

| Decision | Options | Recommendation given |
|---|---|---|
| **scGALA** | scGALA is an anchor finder, not a full integration method. Its batch-correction example plugs it into **INSCT** (TensorFlow + ivis + annoy + hnswlib), trained **with cell-type labels** (unfair on cell-type metrics) | Try scGALA + INSCT **without** cell-type labels in a separate Colab environment; if installation is too hard, drop scGALA and explain why in the report. Note: `scGALA.get_match_scanorama` calls `get_alignments` with `min_percentile`, which `get_alignments` does not accept (bug), so the Scanorama route needs a patch |
| Evaluation subset | ≤ 500 cells per donor (in place) | User has not explicitly confirmed |

## 8. Known facts about the data and tools

| Fact | Consequence |
|---|---|
| Files have **no `X`**; raw counts are in `layers/raw_counts` (normalized values in `layers/normalized`) | All readers use `layers/raw_counts` |
| Belote 2021 is **Smart-seq2** (read counts, ~100× larger than 10x UMI counts) and the only dataset with that technology | Keep; mention as a limitation |
| Gene lists differ slightly between files (51,668 vs 51,700); 51,668 shared | `combine.shared_genes` |
| scCobra's latent batch discriminator is **not** in the encoder objective | scCobra-Age must also run with λ_adv = 0 (ablation). Details: `docs/sccobra_training_loop.md` |
| CellANOVA calls `AnnData(..., dtype=...)` (removed in anndata ≥ 0.11) | Patched inside `run_cellanova` only |
| CellANOVA's GitHub repo holds 4.5 GB of example data; PyPI release is older | `install_tools.sh` downloads only its 3 code files |

## 9. Next steps after the baselines (Dec 3 checkpoint)

1. Copy the Colab embeddings back (or run evaluation on Colab).
2. Evaluation notebook (`03_*`): batch mixing and cell-type quality (scib-metrics) on the evaluation subset; age metrics: held-out age prediction on test donors of wide-age datasets, shuffled-age negative control, calibrated score (see `code_agent_handoff.md` section 7).
3. Simulation of known age effects (section 7 of the design).
4. Later checkpoints: scVI-Age v1 (Dec 8), scCobra-Age v1 (Dec 12), tuning (Dec 15), biology (Dec 18), report (Dec 22).
