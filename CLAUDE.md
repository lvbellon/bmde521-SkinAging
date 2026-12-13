# BMDE 521 final project: donor-age signal after integration of healthy-skin scRNA-seq

Question: does integrating Skin Explorer (25 healthy-skin datasets) keep donor-age signal? Main external test:
Gur 2022 fibroblasts (91 samples = **53 people**; group by person, never by sample). Report due 2026-12-22,
reader Prof. Jun Ding. Results so far: `docs/results_summary.md`; the report outline and every amendment live in
the user's Claude doc "BMDE 521 Final Report — Draft Outline".

## Analysis rules (frozen plan, 2026-12-08)

- Main endpoint: women only, 17 young (<40) vs 7 old (60+), leave-pair-out donor AUC (`src/metrics._pair_auc`),
  linear probe main, kNN sensitivity; null = within-sex permutations; CIs = 4,000 person bootstraps
  (`scripts/gur_person_ci.py`).
- Claim only if the 95 % CI excludes chance AND p < 0.05. Report every result, null or not.
- Any new analysis is an **amendment written in the outline doc BEFORE it runs**; exploratory ones are labelled.
- New experiments stop 2026-12-14; after that only writing and filtering.

## Which skill to use

| Task | Skill | Environment |
|---|---|---|
| QC, normalisation, HVG, PCA, pseudobulk, plots of cells | `scanpy` | `~/.venvs/skin-main` |
| scVI, scVI-Age, MrVI, reference mapping | `scvi-tools` | `~/.venvs/skin-main` (scvi 1.5.2) |
| Reading / writing `.h5ad`; files from old environments | `anndata` | write with skin-main (anndata 0.13); old envs cannot read nullable strings: export npz/csv or read with h5py |
| Bulk or pseudobulk differential expression (GTEx, Gur) | `pydeseq2` | `~/.venvs/skin-main` |
| Pathway / GO enrichment of gene lists | `pathway-enrichment` | `~/.venvs/skin-main` (gseapy 1.3) |
| Checking references (marked † in the outline) | `literature-review` | — |
| Report figures | `dataviz` | `scripts/make_report_figures.py` |

Tool-specific environments (old pinned versions; do not upgrade):

| Environment | Tool | Notes |
|---|---|---|
| `~/.venvs/sccross` | scCross (Py 3.10, scipy 1.8) | run from `~/bmde521_data/sccross` (reads `./gene_sets`); episcanpy/pybedtools are placeholders (ATAC only); sklearn randomized PCA crashes, use numpy SVD |
| `~/.venvs/ssp` | scSemiProfiler (scvi 1.0.4) | needs the CPU patch in `scripts/run_semiprofiler_gtex.py` |
| `~/.venvs/sidish` | SIDISH | repo files copied into site-packages |
| `~/.venvs/unagi` | UNAGI (anndata 0.8) | inputs via `scripts/unagi_assemble.py` |
| `~/.venvs/biolord`, `geneformer`, `census` | biolord, Geneformer, CELLxGENE Census | |

## Data (outside the repo)

`~/bmde521_data/`: `processed/combined_hvg_gur.h5ad` (86,522 cells x 3,000 HVG, raw counts, all methods),
`processed/embeddings_gur/<method>.npy` (+ `.obs_names.npy`, `.json`), `processed/gur_sample_person.csv`
(sample -> person), `external/gtex/` (GTEx v8 reads + phenotypes), `external/gur_geo/` (GSE195452), `logs/`.

## Working conventions

- One git branch per experiment (`eval/<name>`), ideally in its own worktree so running queues are not disturbed.
  No force-push when PRs are open. Commit messages end with the Co-Authored-By line given by the session.
- Long jobs: `caffeinate -i ...` (the Mac sleeps otherwise), logs in `~/bmde521_data/logs/`.
- Python: `~/.venvs/skin-main/bin/python -W ignore scripts/<script>.py`; scripts add the repo root to `sys.path`
  and import `src.config` for paths.
- Write for the user in simple English, with tables.
