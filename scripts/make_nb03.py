import nbformat as nbf
nb = nbf.v4.new_notebook(); C=[]
md=lambda s: C.append(nbf.v4.new_markdown_cell(s)); code=lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# 03 – Age-signal benchmark of the baselines (Dec 3 checkpoint)

Reads the tables written by `scripts/run_benchmark.py` (all metrics are computed there, in `src/metrics.py`) and draws the figures.

| Part | Question | Source |
|---|---|---|
| 1. Batch mixing + cell-type quality | Does each method mix datasets and keep cell types? | scib-metrics, evaluation subset (≤ 500 cells per donor, 71,129 cells) |
| 2. Age signal | Can young vs old be predicted from the embedding, **within one wide-age dataset and one cell type**, for held-out donors? | logistic regression, held-out young + old donor pair |
| 3. Controls | Negative: donor ages shuffled inside each dataset. Positive (reference): each wide-age dataset alone, PCA without integration | same classifier |
| 4. Calibrated age-signal score | (S_method − S_shuffled) / (S_reference − S_shuffled) | 0 = like shuffled ages, 1 = like the dataset alone (50 PCs) |

**Equal size:** all methods are compared at **10 dimensions** (scCobra's latent size is fixed at 10; PCA and CellANOVA = first 10 PCs, Harmony rerun on 10 PCs). A classifier finds more age signal in more dimensions, so the 50-dimension versions are only a sensitivity check (section 6).

**Held-out schemes:** `all_donors` = every young × old donor pair held out in turn (main measure for the baselines, which never see age labels); `test_donors` = only the fixed test pair (1 young + 1 old per dataset; this is the measure scVI-Age and scCobra-Age will use, so it is shown for comparison).""")
code("""import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import config, audit
T = config.TABLE_DIR
# Main comparison: every method at 10 dimensions (scCobra's latent size is fixed at 10)
METHODS = ['unintegrated_pca_d10', 'harmony_d10', 'scvi', 'sccobra', 'cellanova_d10']
D50 = ['unintegrated_pca', 'harmony', 'cellanova']   # 50-dimension versions: sensitivity check only
NAMES = {'unintegrated_pca_d10': 'No integration (PCA)', 'harmony_d10': 'Harmony', 'scvi': 'scVI', 'sccobra': 'scCobra',
         'cellanova_d10': 'CellANOVA', 'reference_d50': 'Reference (dataset alone, 50 PCs)',
         'reference_d10': 'Reference (dataset alone, 10 PCs)',
         'unintegrated_pca': 'No integration (PCA), 50 dims', 'harmony': 'Harmony, 50 dims', 'cellanova': 'CellANOVA, 50 dims'}
COLORS = dict(zip(METHODS, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))  # fixed categorical order
COLORS['reference_d50'] = '#555555'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'axes.axisbelow': True, 'font.size': 9})""")
md("## 1. Batch mixing and cell-type quality (scib-metrics, raw values; higher = better)")
code("""scib_all = pd.read_csv(T / 'benchmark_scib.csv', index_col=0)
scib = scib_all.reindex(METHODS).rename(index=NAMES)
scib.round(3)""")
md("""## 2. Age signal per method

`cell_auc` = AUC of young vs old on the cells of the held-out pair (each donor weighted equally), mean over cell types in a dataset, then mean over the 4 wide-age datasets. 0.5 = no age signal.""")
code("""age = pd.read_csv(T / 'benchmark_age_summary.csv')
age = age[age.value == 'cell_auc']
wide = [c for c in age.columns if c not in ('quantity', 'method', 'scheme', 'value', 'mean')]
summary = age.pivot_table(index='method', columns=['scheme', 'quantity'], values='mean').reindex(METHODS + ['reference_d50', 'reference_d10'])
summary.rename(index=NAMES).round(3)""")
md("Per dataset (`all_donors`). Wide-age datasets: number of (dataset, cell type) groups with ≥ 2 young and ≥ 2 old donors is in `benchmark_age_eligible_groups.csv`.")
code("""per_ds = age[(age.scheme == 'all_donors')].set_index(['quantity', 'method'])[wide]
per_ds.columns = [audit.short_name(c) for c in per_ds.columns]
per_ds.loc['auc'].reindex(METHODS + ['reference_d50', 'reference_d10']).rename(index=NAMES).round(3)""")
code("""groups = pd.read_csv(T / 'benchmark_age_eligible_groups.csv')
groups.assign(dataset=groups.dataset.map(audit.short_name))""")
md("""## 3. Figure – age signal per wide-age dataset

Each dot = one method (mean over cell types). Grey line = reference (the dataset alone); dashed = mean shuffled-age AUC of all methods.""")
code("""auc = per_ds.loc['auc']; shuf = per_ds.loc['auc_shuffled']
fig, ax = plt.subplots(figsize=(9, 3.2))
xs = np.arange(len(auc.columns))
offs = np.linspace(-0.25, 0.25, len(METHODS))
for o, m in zip(offs, METHODS):
    ax.scatter(xs + o, auc.loc[m], s=40, color=COLORS[m], edgecolor='white', linewidth=1.5, zorder=3, label=NAMES[m])
for x, c in zip(xs, auc.columns):
    ax.hlines(auc.loc['reference_d50', c], x - 0.35, x + 0.35, color=COLORS['reference_d50'], lw=2, zorder=2,
              label=NAMES['reference_d50'] if x == 0 else None)
    ax.hlines(shuf.loc[METHODS, c].mean(), x - 0.35, x + 0.35, color=COLORS['reference_d50'], lw=1, ls='--', zorder=2,
              label='Shuffled ages (mean)' if x == 0 else None)
ax.axhline(0.5, color='#999999', lw=0.8)
ax.set_xticks(xs, auc.columns); ax.set_ylabel('Age AUC (young vs old)'); ax.set_ylim(0.2, 1.0)
ax.legend(fontsize=7, ncol=2, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
ax.set_title('Age signal within wide-age datasets (held-out donor pairs)', loc='left')
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_age_auc_per_dataset.png', dpi=200)""")
md("""## 4. Figure – trade-off: batch mixing vs age signal

x = iLISI (batch mixing), y = age AUC (`all_donors`). Labels show the scib bio-conservation score (cell-type quality). The goal for scVI-Age and scCobra-Age: move **up** (more age signal) without moving **left** (less mixing) or losing bio conservation.""")
code("""s = summary[('all_donors', 'auc')]
fig, ax = plt.subplots(figsize=(5, 3.6))
for m in METHODS:
    x, y = scib.loc[NAMES[m], 'iLISI'], s[m]
    ax.scatter(x, y, s=60, color=COLORS[m], edgecolor='white', linewidth=2, zorder=3)
    ax.annotate(f"{NAMES[m]}\\nbio {scib.loc[NAMES[m], 'Bio conservation']:.2f}", (x, y), xytext=(6, 4),
                textcoords='offset points', fontsize=7)
ax.axhline(s['reference_d50'], color=COLORS['reference_d50'], lw=1.5, label=NAMES['reference_d50'])
ax.axhline(summary.loc[METHODS, ('all_donors', 'auc_shuffled')].mean(), color=COLORS['reference_d50'], lw=1, ls='--',
           label='Shuffled ages (mean)')
ax.set_xlabel('Batch mixing (iLISI)'); ax.set_ylabel('Age AUC (mean of wide-age datasets)')
ax.legend(fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.62, 0.93))
ax.set_title('Batch mixing vs age signal', loc='left')
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_tradeoff_mixing_vs_age.png', dpi=200)""")
md("## 5. Calibrated age-signal score\n\nMean over datasets first, then calibrated. Reference = each wide-age dataset alone with **50 PCs**, the same ceiling for every method (a 10-PC reference has no age signal, AUC ≈ shuffled, so it cannot be the positive control).")
code("""summary.xs('calibrated_score', axis=1, level='quantity').reindex(METHODS).rename(index=NAMES).round(2)""")
md("## 6. Sensitivity: 50-dimension versions of PCA, Harmony, CellANOVA\n\nSame metrics. With 50 dimensions, PCA and Harmony show much more age signal than at 10: most of the difference comes from embedding size.")
code("""full = age.pivot_table(index='method', columns=['scheme', 'quantity'], values='mean')
pairs = [(a, b) for a, b in zip(['unintegrated_pca_d10', 'harmony_d10', 'cellanova_d10'], D50)]
pd.DataFrame({'10 dims': [full.loc[a, ('all_donors', 'auc')] for a, _ in pairs],
              '50 dims': [full.loc[b, ('all_donors', 'auc')] for _, b in pairs],
              'iLISI 10 dims': [scib_all.loc[a, 'iLISI'] for a, _ in pairs],
              'iLISI 50 dims': [scib_all.loc[b, 'iLISI'] for _, b in pairs]},
             index=['No integration (PCA)', 'Harmony', 'CellANOVA']).round(3)""")
md("""## 7. Is the real-age signal more than chance? Exact permutation test

`scripts/run_age_permutation.py`. In each wide-age dataset, **every** possible way to label the same number of donors "old" is scored with the same metric (labels permuted jointly over cell types). p = share of labellings with an AUC at least as high as the true one (one-sided). **Pooled p** = the same for the mean over datasets (one random labelling per dataset, 100,000 draws).

With few donors, a single dataset has little power: Boldo (2 young + 2 old donors) has only 6 labellings, so its p can never be below 1/6 ≈ 0.17. Only the pooled test can reach p < 0.05.""")
code("""perm = pd.read_csv(T / 'benchmark_age_permutation.csv')
perm['dataset'] = perm.dataset.map(audit.short_name)
PM = METHODS + ['reference_d50']
perm.pivot_table(index='method', columns='dataset', values=['cell_auc', 'p_cell']).reindex(PM).rename(index=NAMES).round(3)""")
code("""perm.drop_duplicates('dataset').set_index('dataset')[['n_labellings', 'smallest_possible_p']].round(3)""")
md("""### Figure – true labels vs every possible labelling

Grey = all labellings (the null), for the reference (dataset alone, 50 PCs). Coloured = true labels, per method.""")
code("""null = pd.read_csv(T / 'benchmark_age_permutation_null.csv'); null['dataset'] = null.dataset.map(audit.short_name)
dss = sorted(perm.dataset.unique())
fig, ax = plt.subplots(figsize=(9, 3.2))
rng = np.random.default_rng(0)
for x, ds in enumerate(dss):
    v = null[(null.method == 'reference_d50') & (null.dataset == ds)].cell_auc.values
    ax.scatter(x - 0.3 + rng.uniform(-0.08, 0.08, len(v)), v, s=8, color='#bbbbbb', zorder=2,
               label='Every labelling (reference)' if x == 0 else None)
    for o, m in zip(np.linspace(-0.1, 0.3, len(PM)), PM):
        r = perm[(perm.method == m) & (perm.dataset == ds)].iloc[0]
        ax.scatter(x + o, r.cell_auc, s=42, color=COLORS[m], edgecolor='white', linewidth=1.5, zorder=3,
                   label=NAMES[m] if x == 0 else None)
ax.axhline(0.5, color='#999999', lw=0.8)
ax.set_xticks(range(len(dss)), dss); ax.set_ylabel('Age AUC (young vs old)')
ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
ax.set_title('True age labels against all possible labellings', loc='left')
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_age_permutation.png', dpi=200, bbox_inches='tight')""")
md("""## 8. Sensitivity: which wide-age datasets count?

The 4 wide-age datasets were chosen **before** any result (≥ 2 young and ≥ 2 old donors). Removing datasets because their age signal is weak would be selection by outcome, so the main result keeps all 4. Two other versions are shown only as checks:

| Dataset set | Why |
|---|---|
| all 4 (main) | chosen in advance |
| without Belote | Belote's AUC is below 0.5; the Belote check (`scripts/check_belote.py`) found no donor variable that explains it, and the value is inside its permutation null (3 young donors only) |
| Boldo + Zou only (**post hoc**) | the two datasets with the clearest signal, chosen **after** seeing results: an upper bound, not evidence |""")
code("""sens = pd.read_csv(T / 'benchmark_age_sensitivity.csv')
sens.pivot_table(index='method', columns='datasets', values=['auc', 'calibrated_score', 'pooled_p'], sort=False) \\
    .reindex(PM).rename(index=NAMES).round(3)""")
md("Belote check, donor table (no variable is tied to age group):")
code("""pd.read_csv(T / 'belote_donors.csv', index_col=0)[['age', 'age_group', 'sex', 'region', 'suffix', 'n_cells', 'median_counts']]""")
md("""## 9. Continuous age (all adult donors)

`scripts/run_age_regression.py`. Uses every adult donor with an age (38 instead of 27: the 40–59-year-olds are added). Leave-one-donor-out ridge regression of age on the embedding; per donor, mean predicted age minus the training mean age (removes the intercept bias of leave-one-out); Spearman with true age over donors; mean over cell types. 1,000 permutations of donor ages inside each dataset; pooled p over datasets.""")
code("""reg = pd.read_csv(T / 'benchmark_age_regression.csv'); reg['dataset'] = reg.dataset.map(audit.short_name)
reg.pivot_table(index='method', columns='dataset', values=['spearman', 'p']).reindex(PM).rename(index=NAMES).round(2)""")
code("""pool = pd.read_csv(T / 'benchmark_age_regression_pooled.csv')
pool.pivot_table(index='method', columns='datasets', values=['spearman', 'pooled_p'], sort=False).reindex(PM).rename(index=NAMES).round(3)""")
md("""## 10. Negative controls (`scripts/run_controls.py`)

| Control | Question | Expected |
|---|---|---|
| Fake age (same-age split) | Donors of ONE age group (old: Ji 10, Belote 7, Tabib 5) split at random into two fake groups | AUC ≈ 0.5 |
| Stress vs age (donors) | Does the dissociation-stress score (16 immediate-early / heat-shock genes) differ by age? | No |
| Stress vs age direction | Inside each held-out donor: Spearman(P(old), stress score) | ≈ 0 |
| Stress genes among age genes | Rank of stress genes by \\|t\\| of old vs young (pseudobulk, fixed effect per dataset × cell type) | Not higher than other genes |

Ji's age labels are masked in the main analysis (tumour-adjacent skin, all old), but a split among its donors needs no age label. Baselines never see age labels, so the fake-age control checks the metric here; it will be reused for scVI-Age.""")
code("""fake = pd.read_csv(T / 'controls_fake_age.csv'); fake['dataset'] = fake.dataset.map(audit.short_name)
fake.groupby(['method', 'dataset']).cell_auc.agg(['mean', 'std', 'count']).unstack('dataset').reindex(METHODS).rename(index=NAMES).round(3)""")
md("The standard deviation over random splits (≈ 0.10–0.18) is the noise level of a single-dataset AUC: differences between methods smaller than this inside one dataset are not meaningful.")
code("""from scipy.stats import spearmanr
dn = pd.read_csv(T / 'controls_stress_donors.csv'); dn['dataset'] = dn.dataset.map(audit.short_name)
pd.DataFrame([dict(dataset=ds, n_donors=len(g), spearman_age_stress=spearmanr(g.age, g.stress).statistic,
                   p=spearmanr(g.age, g.stress).pvalue) for ds, g in dn.groupby('dataset')]).round(3)""")
code("""al = pd.read_csv(T / 'controls_stress_alignment.csv'); al['dataset'] = al.dataset.map(audit.short_name)
al.pivot_table(index='method', columns='dataset', values='rho_within_donor').reindex(METHODS).rename(index=NAMES).round(3)""")
code("""sg = pd.read_csv(T / 'controls_stress_genes.csv')
from scipy.stats import mannwhitneyu
print('median |t| percentile of stress genes:', sg[sg.stress_gene].abs_t_percentile.median().round(2),
      '| Mann-Whitney p (stress genes higher):', round(mannwhitneyu(sg[sg.stress_gene].t_old_vs_young.abs(),
      sg[~sg.stress_gene].t_old_vs_young.abs().dropna(), alternative='greater').pvalue, 3))
sg[sg.stress_gene].round(3)""")
md("""## 11. External real-age test: Gur 2022 fibroblasts

The 4 wide-age datasets have only 2–3 young donors each, so the real-age test above is underpowered (section 7). **Gur et al. 2022** fills this gap:

| Property | Value |
|---|---|
| Source | Human dermal fibroblast atlas (Steele et al. 2025, *Nat Immunol*), CELLxGENE dataset `e0df3c48`, author label `Gur_2022`, disease = normal |
| Donors | **53 healthy people** (91 samples; corrected 2026-12-05, `src/gur.py`), ages 28–75 (23 young < 40, 23 middle, **7 old ≥ 60, all women**), **one study** (age not confounded with dataset) |
| Cells | 15,393 fibroblasts (median 182 per sample), MARS-seq (plate-based, lower depth: median 268 counts per cell vs 1,259 in our data) |
| Genes | 2,446 of our 3,000 HVG present (the others set to 0) |
| Independence | Not one of our 25 datasets; **never used for training or tuning** (split = `external`) |

How it was used (`scripts/run_gur_external.py`, `scripts/evaluate_gur.py`):

| Step | What |
|---|---|
| 1. Integrate | Gur added as a 26th dataset to the evaluation subset (86,522 cells); every baseline rerun, 10 dimensions |
| 2. Young / old AUC | Inside Gur: held-out young + old PERSON pairs (150 random pairs of 23 × 7), balanced weights; shuffled control (10 permutations of person ages) |
| 3. Continuous age | All 53 people: leave-one-person-out ridge, Spearman(predicted, true age); 200 permutations → p |
| 4. Gur mixing | Share of the 30 nearest neighbours of Gur cells that come from other datasets |
| 5. Gur cell type kept | Share of Gur cells whose 30 nearest *non-Gur* neighbours are mostly fibroblasts |
| Reference | Gur alone, PCA (50 and 10 PCs), no integration |

Before this, a transfer check (`scripts/external_age_gur.py`) showed that Gur's fibroblast age effects agree with those in our datasets (Spearman of gene age effects 0.12, permutation p = 0.004, wide-age datasets; person level), unlike bulk GTEx skin (−0.01, p = 0.55): Gur measures the same kind of age signal.""")
code("""gur = pd.read_csv(T / 'gur_external.csv').set_index('method')
GM = METHODS + ['reference_d50', 'reference_d10']
gur.reindex(GM).rename(index=NAMES)[['cell_auc', 'donor_auc', 'cell_auc_shuffled', 'calibrated_score', 'spearman',
                                     'spearman_p', 'gur_mixing', 'gur_celltype_kept']].round(3)""")
md("""### Figure – age signal vs cell identity in the external dataset

x = continuous-age Spearman inside Gur (all 53 people), y = share of Gur cells next to fibroblasts of other datasets. Grey line = Gur alone (reference, 50 PCs). Good = right **and** top.""")
code("""fig, ax = plt.subplots(figsize=(5.4, 3.8))
for m in METHODS:
    r = gur.loc[m]
    ax.scatter(r.spearman, r.gur_celltype_kept, s=70, color=COLORS[m], edgecolor='white', linewidth=2, zorder=3)
    off = {'unintegrated_pca_d10': (-8, 6, 'right'), 'cellanova_d10': (8, 8, 'left'), 'harmony_d10': (8, -18, 'left'),
           'scvi': (6, -14, 'left'), 'sccobra': (8, -4, 'left')}[m]
    ax.annotate(f"{NAMES[m]}\\nAUC {r.cell_auc:.2f}", (r.spearman, r.gur_celltype_kept), xytext=off[:2],
                textcoords='offset points', fontsize=7, ha=off[2])
ax.axvline(gur.loc['reference_d50', 'spearman'], color=COLORS['reference_d50'], lw=1.5,
           label='Gur alone (reference, 50 PCs)')
ax.axvline(gur.loc['reference_d50', 'spearman_null_mean'], color=COLORS['reference_d50'], lw=1, ls='--',
           label='Permuted ages (mean)')
ax.set_xlabel('Age signal inside Gur (Spearman, 53 people)'); ax.set_ylabel('Gur cells next to fibroblasts')
ax.set_xlim(-0.1, 0.55); ax.set_ylim(-0.05, 1.08)
ax.legend(fontsize=7, frameon=False, loc='center left')
ax.set_title('External test: age signal vs cell identity', loc='left')
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_gur_age_vs_identity.png', dpi=200)""")
md("""### Findings (person level, 2026-12-05; linear probe)

| Finding | Evidence |
|---|---|
| **The external test has power, but less than first reported** | Gur alone: young/old AUC 0.62, donor-level AUC 0.81, Spearman 0.31 (p = 0.04). At sample level (before the fix) these were 0.70 / 0.89 / 0.48: part of that was the same person in training and test |
| **Young/old separation: every integration loses signal** | cell AUC 0.49–0.56 and donor AUC 0.49–0.70 vs 0.62 / 0.81 for Gur alone (shuffled 0.51–0.53) |
| **Continuous age (linear): no integration is clearly worse than Gur alone** | Spearman 0.27–0.35 vs 0.31 (CellANOVA 0.35, p = 0.02; Harmony 0.34; scVI 0.27, p = 0.09); with only 53 people these differences are within noise |
| **Nonlinear probes favour scVI** | trees / kNN donor AUC: scVI 0.85 / 0.85 vs Gur alone 0.73 / 0.73 (`nonlinear_probe.csv`, `docs/notes_weak_age_signal.md`) |
| **scCobra: age signal with broken cell identity** | young/old AUC 0.56 (calibrated 0.28), but only 4 % of Gur cells next to fibroblasts: Gur cells are placed beside other cell types |
| **CellANOVA** | Keeps continuous age (0.35, p = 0.02) but not the young/old split (AUC 0.49); Gur hardly integrated (1.6 %) |
| **Gur is hard to integrate** | Mixing ≤ 17.5 % for every method (Harmony best); low-depth MARS-seq |

**Targets for scVI-Age / scCobra-Age (set before the person-level fix):** Gur age signal above scVI's, with ≥ 90 % of Gur cells next to fibroblasts.

### Caveats

| Caveat | Why it matters |
|---|---|
| 53 people, only 7 old (all women); samples, cells and depth per person rise with age | Low power for young/old; sex fully confounded with old age (`docs/notes_mrvi_gur.md`) |
| One external study, fibroblasts only | Tests fibroblast age signal; other cell types are covered by the simulation |
| MARS-seq, low depth, 554 HVG missing | Technology differs from most of our data; part of the loss vs the reference may be technical |
| 150 of 540 young × old pairs | Random subset to save time; the continuous-age test uses all donors |
| Single run per method | No seed variation yet |""")
nb.cells=C
nb.metadata['kernelspec']={'name':'skin-main','display_name':'Python (skin-main)','language':'python'}
nbf.write(nb,'notebooks/03_age_signal_benchmark.ipynb')
