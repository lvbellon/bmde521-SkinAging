"""Builds notebooks/05_scvi_age.ipynb (run from the repository root: python scripts/make_nb05.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# 05 – scVI-Age: scVI + the age module

*Updated 2026-12-05: all Gur numbers are at PERSON level (91 samples = 53 people; `src/gur.py`, `docs/notes_weak_age_signal.md`).*

**Question:** does adding the age module to scVI keep more age signal, without losing batch mixing or cell types?

```
cells ──► scVI encoder ──► z ─┬──► scVI decoder (dataset as covariate)  → ELBO (unchanged)
                              ├──► age head + one offset per dataset     → λ_age · age loss   (the age module)
                              └──► GRL ─► dataset classifier             → λ_adv · adversary  (optional; off in the final model)
```

| Part | Detail | Code |
|---|---|---|
| Age head | predicts age from z; **one offset per dataset**, so only age differences **inside** a dataset help (a dataset with one age group is explained by its offset and does not push z) | `src/age_module.py` |
| Age labels | **TRAIN donors only**; never test donors, never the external Gur data, never Ji / Boothby | `src/scvi_age.py: age_labels` |
| Training | same as the scVI baseline: 10 latent dims, 2 layers, negative binomial, batch size 512, early stopping, Apple GPU | `src/scvi_age.py: run_scvi_age` |
| Data | evaluation subset (≤ 500 cells per donor) + Gur 2022 fibroblasts: 86,522 cells | `scripts/run_scvi_age.py` |
| Evaluation | integration (scib-metrics), external Gur (53 people; person level since 2026-12-05), wide-age test donors, simulation (test donors), markers and pathways (inside Gur) | `scripts/evaluate_scvi_age.py`, notebooks 03–04 |

| Version | Age target | Labelled donors | Head | Loss weighting |
|---|---|---|---|---|
| v1 | young (< 40) vs old (≥ 60) | 35 | MLP, 64 units | per cell |
| **v2** | **continuous age** (all adult train donors, also 40–59) | **57** | **linear + L2 penalty** | **per donor** (each donor counts equally) |""")

code("""import sys, re, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import config
T = config.TABLE_DIR
pd.set_option('display.width', 200)
# Same fixed categorical colours as notebooks 03-04; scVI-Age = violet (slot 7: slot 6 green is confused with
# Harmony under red-green colour blindness). Direct labels are always added as a second cue.
COL = {'PCA': '#257de0', 'Harmony': '#f47230', 'scVI': '#00b894', 'scCobra': '#f2a600', 'CellANOVA': '#ee7fac',
       'scVI-Age': '#6a4ce2', 'shuffled': '#9a9a9a', 'reference': '#555555'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'axes.axisbelow': True, 'font.size': 9})

def load(name):
    t = pd.read_csv(T / f'{name}.csv', index_col=0)
    t.columns = [c.replace('gur_gur_', 'gur_') for c in t.columns]
    return t

def by_setting(t, cols):
    t = t[t.index.str.startswith('scvi_age')].copy()
    t['setting'] = [re.sub(r'_s\\d+$', '', i) for i in t.index]
    g = t.groupby('setting')[cols]
    out = pd.concat({'mean': g.mean(), 'sd': g.std()}, axis=1).swaplevel(axis=1)[cols]
    out['n_seeds'] = g.size()
    return out""")

md("""## 1. v1: λ grid (one seed)

`la` = λ_age, `ad` = λ_adv (dataset adversary). Higher = better for every column.""")
code("""v1 = load('scvi_age_v1')
cols = ['iLISI', 'KMeans ARI', 'wide_test_auc', 'gur_cell_auc', 'gur_donor_auc', 'gur_spearman', 'gur_mixing', 'gur_celltype_kept']
v1.loc[[i for i in v1.index if not re.search(r'_s\\d+$', i)], cols].round(3)""")
md("""| Finding | Evidence |
|---|---|
| The base (λ = 0) matches the scVI baseline on integration | iLISI 0.071 vs 0.074; on Gur it is higher (person level: Spearman 0.35 vs 0.27, donor AUC 0.81 vs 0.70; one scVI run) |
| **The dataset adversary over-corrects** | mixing of Gur 10 % → 55–60 %, but only 16–22 % of Gur cells stay next to fibroblasts; KMeans ARI falls |
| Large λ_age trades cell types for age | λ_age 1000: KMeans ARI 0.46 → 0.26 |
| The v1 age head memorises the 35 training donors | training age loss ≈ 0.00 (log `scvi_age_v1_grid.log`) |""")

md("## 2. v1 with 3 seeds (mean ± SD), and the shuffled-age control")
code("""s1 = by_setting(v1, ['iLISI', 'KMeans ARI', 'wide_test_auc', 'gur_cell_auc', 'gur_donor_auc', 'gur_spearman'])
s1[s1[('n_seeds', '')] >= 3].round(3)""")
md("""v1 gains are within the run-to-run noise, and the shuffled control reaches almost the same wide-age test AUC (0.56 vs 0.57): v1 does **not** learn a generalisable age direction. The wide-age test-donor metric (one held-out pair per dataset) is too noisy to decide anything; it is reported but not used below.""")

md("""## 3. v2 with 3 seeds: the selected design

Base = λ = 0 (identical model in v1 and v2).""")
code("""v2 = load('scvi_age_v2')
cols = ['iLISI', 'KMeans ARI', 'gur_cell_auc', 'gur_donor_auc', 'gur_spearman', 'gur_celltype_kept']
s2 = by_setting(v2, cols)
s2.round(3)""")

md("""## 4. Selection rule (fixed before looking at age): largest λ_age whose iLISI and KMeans ARI stay within 0.02 of base

| | Version A (main, as agreed) | Version C (correction, **decided after seeing the v2 results**) |
|---|---|---|
| Cell-type metric | scib KMeans ARI, **one** k-means run | same KMeans ARI, **mean of 10 k-means runs** (`scripts/robust_celltype_metrics.py`) |
| Why C | – | one k-means run varies by ±0.029 on the same embedding: more than the 0.02 margin |
| Result | no λ_age passes | **λ_age = 10 passes and is selected** (λ_age = 30 fails) |""")
code("""rob = pd.read_csv(T / 'scvi_age_v2_celltype_robust.csv', index_col=0)
rob['setting'] = [re.sub(r'_s\\d+$', '', i) for i in rob.index]
rc = ['iLISI', 'KMeans ARI', 'kmeans_ari_robust', 'kmeans_nmi_robust', 'celltype_knn_purity', 'celltype_knn_purity_min']
g = rob.groupby('setting')[rc]
rt = pd.concat({'mean': g.mean(), 'sd': g.std()}, axis=1).swaplevel(axis=1)[rc]
base = rt.loc['scvi_age_la0_ad0', ('kmeans_ari_robust', 'mean')]
rt[('rule C passes', '')] = (rt[('kmeans_ari_robust', 'mean')] >= base - 0.02) & \\
    (rt[('iLISI', 'mean')] >= rt.loc['scvi_age_la0_ad0', ('iLISI', 'mean')] - 0.02)
rt.round(3)""")

md("""### Figure 1 – age signal on external donors vs cell-type quality

x = robust KMeans ARI (mean of 10 k-means runs), y = Gur donor-level AUC (53 external people, person level). Error bars = SD over 3 seeds. Grey band = the 0.02 margin below base.""")
code("""names = {'scvi_age_la0_ad0': ('Base scVI (λ=0)', COL['scVI']), 'scvi_age2_la3_ad0': ('scVI-Age λ=3', COL['scVI-Age']),
         'scvi_age2_la10_ad0': ('scVI-Age λ=10 (selected)', COL['scVI-Age']), 'scvi_age2_la30_ad0': ('scVI-Age λ=30', COL['scVI-Age']),
         'scvi_age2_la10_ad0_shuffled': ('Shuffled ages λ=10', COL['shuffled'])}
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.axvspan(base - 0.02, base + 0.03, color='#eeeeee', zorder=0, label='within 0.02 of base')
for k, (lab, c) in names.items():
    x, xs = rt.loc[k, ('kmeans_ari_robust', 'mean')], rt.loc[k, ('kmeans_ari_robust', 'sd')]
    y, ys = s2.loc[k, ('gur_donor_auc', 'mean')], s2.loc[k, ('gur_donor_auc', 'sd')]
    ax.errorbar(x, y, xerr=xs, yerr=ys, fmt='o', ms=8, color=c, mec='white', mew=1.5, elinewidth=1, capsize=0, zorder=3)
    ax.annotate(lab, (x, y), xytext=(7, 4), textcoords='offset points', fontsize=7)
ax.set_xlabel('Cell-type quality (robust KMeans ARI)'); ax.set_ylabel('Gur donor-level AUC (external, 53 people)')
ax.set_xlim(base - 0.045, base + 0.03)
ax.legend(fontsize=7, frameon=False, loc='lower left')
ax.set_title('scVI-Age v2: age on new donors vs cell types', loc='left')
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_scvi_age_tradeoff.png', dpi=200)""")
md("""| Finding (v2) | Evidence |
|---|---|
| **The gain is age-specific** | Gur donor AUC (person level): base 0.80 → scVI-Age λ = 10 **0.82**, shuffled ages **0.68** (seed SD 0.05) |
| No memorisation | training age loss 0.07–0.44 (log `scvi_age_v2_runs.log`) |
| Cell types and mixing kept at λ = 10 | robust ARI −0.004, kNN purity −0.004, iLISI −0.006; Gur cells next to fibroblasts 85 % (base 83 %) |
| Continuous age ordering | λ = 10: Gur Spearman 0.37 (p 0.02) vs base 0.35, shuffled 0.25; λ = 30: 0.39 (Gur alone 0.31) but fails the rule |""")

md("""## 5. Simulation (notebook 04), **test donors only**

scVI-Age is trained on the simulated labels of train donors, so every method is scored on test donors only (`simulation_*_testdonors.csv`). Added signal = AUC(effect) − AUC(null), fibroblasts.""")
code("""e = pd.read_csv(T / 'simulation_embedding_testdonors.csv')
LV = pd.MultiIndex.from_product([['weak', 'strong'], ['balanced', 'partial', 'full']])
MN = {'pca': 'PCA', 'harmony': 'Harmony', 'scvi': 'scVI', 'scvi_age': 'scVI-Age', 'sccobra': 'scCobra', 'cellanova': 'CellANOVA'}
emb = e[e.cell_type == 'Fibroblasts'].pivot_table(index='method', columns=['strength', 'level'], values='added_signal').reindex(columns=LV)
noise = e[e.cell_type == 'Keratinocytes'].groupby('strength').added_signal.agg(['min', 'max'])
display(emb.rename(index=MN).round(3)); display(noise.round(3))
gn = pd.read_csv(T / 'simulation_genes_testdonors.csv').pivot_table(index='method', columns=['strength', 'level'], values='auroc').reindex(columns=LV)
gn.round(2)""")
md("### Figure 2 – strong effect, test donors: added signal in the embedding")
code("""fig, ax = plt.subplots(figsize=(6.4, 3.2))
xs = np.arange(3); meths = ['pca', 'scvi', 'scvi_age', 'sccobra', 'cellanova']
ax.axhspan(noise.loc['strong', 'min'], noise.loc['strong', 'max'], color='#e6e6e6', zorder=0, label='noise (keratinocytes)')
for o, m in zip(np.linspace(-0.24, 0.24, len(meths)), meths):
    y = emb.loc[m, 'strong'].values
    ax.scatter(xs + o, y, s=46, color=COL[MN[m]], edgecolor='white', linewidth=1.5, zorder=3)
    for x_, y_ in zip(xs + o, y):
        if m in ('scvi', 'scvi_age'):
            ax.annotate(MN[m], (x_, y_), xytext=(0, 6 if m == 'scvi_age' else -12), textcoords='offset points',
                        fontsize=6.5, ha='center')
ax.axhline(0, color='#999999', lw=0.8)
ax.set_xticks(xs, ['balanced', 'partial', 'full (age = dataset)'])
ax.set_ylabel('Added signal (test donors)')
handles = [plt.Line2D([], [], marker='o', ls='', color=COL[MN[m]], label=MN[m]) for m in meths]
ax.legend(handles=handles + [plt.Rectangle((0, 0), 1, 1, color='#e6e6e6', label='noise (keratinocytes)')],
          fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
ax.set_title('Strong simulated effect, fibroblasts', loc='left')
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_scvi_age_simulation.png', dpi=200, bbox_inches='tight')""")
md("""| Finding | Evidence |
|---|---|
| **scVI-Age recovers part of the effect when age = dataset (embedding)** | strong / full: scVI 0.00 → scVI-Age 0.13 (noise range −0.05 to 0.06) |
| Same or better when age is not fully tied to dataset | strong / balanced 0.29 → 0.35; partial 0.45 → 0.45 |
| **Corrected expression is not fixed** | strong / full gene AUROC: scVI 0.52, scVI-Age 0.51; no integration 0.88, CellANOVA 0.88 |
| Weak effect: inconclusive | one seed, test donors only; values inside the noise range |""")

md("""## 6. Ageing markers and pathways, inside the external Gur donors

`scripts/run_markers_pathways.py`: corrected expression of the Gur fibroblasts → donor pseudobulk → age effect per gene (`~ age + sex`). Reference = **Gur alone, no integration**. Gene sets (GenAge, SenMayo, GTEx Skin ageing, Reactome / KEGG senescence, Hallmark) are used only here, never in training. GO "aging" (GO:0007568) was not available in the downloaded libraries.""")
code("""agree = pd.read_csv(T / 'markers_agreement.csv', index_col=0)
agree.round(3)""")
code("""gs = pd.read_csv(T / 'markers_gsea.csv'); gs['NES'] = pd.to_numeric(gs.NES, errors='coerce')
gs['group'] = gs.method.str.replace(r' \\(seed \\d\\)', '', regex=True)
panel = ['GTEx Skin 20-29 vs 70-79 Up', 'GTEx Skin 20-29 vs 60-69 Up', 'GenAge (human)', 'SenMayo',
         'Reactome: Cellular Senescence', 'KEGG: Cellular senescence', 'Hallmark: Epithelial Mesenchymal Transition',
         'Hallmark: Interferon Alpha Response', 'Hallmark: Inflammatory Response']
tab = gs[gs.Term.isin(panel)].groupby(['Term', 'group']).NES.agg(lambda s: f"{s.mean():+.2f}" + (f" (±{s.std():.2f})" if len(s) > 1 else ''))
tab.unstack('group')[['Gur alone (reference)', 'scVI', 'scVI-Age', 'CellANOVA']].reindex(panel)""")
md("""| Finding | Evidence |
|---|---|
| The reference is credible | Gur alone (person level) agrees with bulk skin ageing: GTEx Skin 70–79 Up NES +1.66 (FDR 0.03); top-200 overlap with GTEx Skin 70–79 Up 18 vs 7.9 expected, p = 0.0005 |
| **Gene-level age effects: CellANOVA is the most faithful** | agreement with Gur alone: CellANOVA 0.38, scVI 0.15–0.23, scVI-Age 0.17–0.24 |
| scVI and scVI-Age **flip or inflate** some sets | GTEx Skin 70–79 Up flipped; GenAge negative; SenMayo and EMT inflated (NES ≈ +2.5 to +4 vs reference ≈ +1) |
| Marker-overlap counts are noisy | they vary more between seeds than between methods |

## 7. Summary

| Test | scVI-Age v2 (λ = 10) vs scVI |
|---|---|
| External real ages (Gur, 53 people), embedding | **slightly better** young/old separation (donor AUC 0.82 vs 0.80); shuffled ages 0.68 |
| Simulation, embedding | **better** under strong, full confounding (0.13 vs 0.00) |
| Simulation and Gur, corrected expression (genes, pathways) | **same**: neither keeps gene-level age effects when age and dataset overlap |
| Cell types, batch mixing | kept (within the 0.02 margin, robust metric) |
| Negative control (shuffled ages) | gain disappears (worse than base) |

**Why the gene level does not change:** scVI's decoder takes the dataset as an input; when age and dataset overlap, the decoder can explain the age effect as a dataset effect, and corrected expression (averaged over datasets) removes it, wherever the latent space puts age. An embedding-level module cannot fix this; it needs an outside definition of batch effect (CellANOVA's young-only control pool).

**Practical recommendation:** use the scVI-Age embedding for cell states, trajectories and UNAGI; do gene-level ageing analysis (DE, pathways) with CellANOVA or pseudobulk with a dataset covariate.

### Limitations

| Limitation | Note |
|---|---|
| Rule correction C decided after seeing v2 | disclosed; version A numbers shown (section 4) |
| 3 seeds | SDs are rough |
| Simulation: one seed, test donors only | weak-effect results inconclusive |
| External test: one study, fibroblasts, MARS-seq | covers fibroblasts only |

**Next:** scCobra-Age (same module, Dec 9–12); v3 / Phase 2 idea: decoder-side fix (age as a decoder covariate + control-pool-defined batch effect).""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "skin-main", "display_name": "Python (skin-main)", "language": "python"}
nbf.write(nb, "notebooks/05_scvi_age.ipynb")
