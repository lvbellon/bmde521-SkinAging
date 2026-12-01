import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 04 – Simulation of a known age effect

**Question:** if we add an age effect we know exactly, how much of it does each integration method keep?

Real age labels are noisy and tied to dataset, so this simulation is the main age measure (handoff, section 7a). Everything is computed by `scripts/run_simulation.py` (simulated data + methods) and `scripts/evaluate_simulation.py` (scores, `src/metrics.py`); this notebook reads the tables and draws the figures.

| Step | What is done | Code |
|---|---|---|
| 1. Synthetic age | Every donor gets a random **young / old** label, unrelated to real age, at one **confounding level** (how much simulated age is tied to dataset) | `simulate.assign_sim_age` |
| 2. Affected genes | Random genes expressed in **fibroblasts**, half up, half down in old donors | `simulate.choose_effect_genes` |
| 3. Add the effect | **Binomial thinning** of the raw counts (counts are only removed, so they stay real counts) | `simulate.inject_effect` |
| 4. Integrate | PCA (no integration), Harmony, scVI, scCobra, CellANOVA, all at **10 dimensions** | `run_simulation.py` |
| 5. Score | Embedding level and gene level (below) | `evaluate_simulation.py` |

| Confounding level | Datasets outside the control pool |
|---|---|
| balanced | every dataset: half of its donors old (age not tied to dataset) |
| partial | one third all old, one third all young, one third mixed |
| full | half of the datasets all old, half all young (age = dataset) |

The **control pool** (CellANOVA's 5 young-only datasets) is always young.

| Effect strength | Genes changed | True log2 fold change (abs.) |
|---|---|---|
| weak | 100 | 0.5 – 1.5 |
| strong | 300 | 1.0 – 2.5 |

Each level is run twice: **effect run** (effect added) and **null run** (same labels, no effect). Same cells as the benchmark: evaluation subset, ≤ 500 cells per donor, 71,129 cells.""")

code("""import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import config, audit
T = config.TABLE_DIR
SIM = config.PROCESSED_DIR / 'simulation'
LEVELS = ['balanced', 'partial', 'full']
STRENGTHS = ['weak', 'strong']
EMB = ['pca', 'harmony', 'scvi', 'sccobra', 'cellanova']
NAMES = {'pca': 'No integration (PCA)', 'harmony': 'Harmony', 'scvi': 'scVI', 'sccobra': 'scCobra', 'cellanova': 'CellANOVA'}
COLORS = dict(zip(EMB, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))  # same fixed order as notebook 03
GENE = ['No integration', 'No integration + dataset covariate', 'scVI', 'CellANOVA']
GCOLORS = {'No integration': '#257de0', 'No integration + dataset covariate': '#555555', 'scVI': '#00b894', 'CellANOVA': '#ee7fac'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'axes.axisbelow': True, 'font.size': 9})
for s in STRENGTHS:
    print(s, json.loads((SIM / s / 'settings.json').read_text())['n_effect_genes'], 'effect genes')""")

md("## 1. Simulated donors per confounding level")
code("""rows = []
for level in LEVELS:
    obs = pd.read_csv(SIM / 'weak' / f'{level}_effect' / 'obs.csv', index_col=0)
    d = obs.drop_duplicates('donor_key')
    per_ds = d.groupby('dataset').sim_age.apply(lambda x: (x == 'old').mean())
    rows.append(dict(level=level, donors_old=(d.sim_age == 'old').sum(), donors_young=(d.sim_age == 'young').sum(),
                     datasets_all_old=(per_ds == 1).sum(), datasets_all_young=(per_ds == 0).sum(),
                     datasets_mixed=((per_ds > 0) & (per_ds < 1)).sum(), fraction_cells_old=(obs.sim_age == 'old').mean()))
pd.DataFrame(rows).set_index('level').round(2)""")

md("""## 2. Embedding level: does the age effect survive in the embedding?

AUC of simulated old vs young from the 10-dimension embedding (logistic regression; **whole datasets held out**, `StratifiedGroupKFold` by dataset, AUC per fold, then mean). Computed in fibroblasts (affected) and keratinocytes (not affected = **negative control**).

**Added signal = AUC(effect run) − AUC(null run).** 0 = none of the simulated effect was kept.""")
code("""emb = pd.read_csv(T / 'simulation_embedding.csv')
fib = emb[emb.cell_type == 'Fibroblasts']
added = fib.pivot_table(index='method', columns=['strength', 'level'], values='added_signal')
added = added.reindex(index=EMB, columns=pd.MultiIndex.from_product([STRENGTHS, LEVELS]))
added.rename(index=NAMES).round(3)""")
md("Effect-run and null-run AUC (fibroblasts), and the negative control (keratinocytes, added signal):")
code("""fib.pivot_table(index='method', columns=['strength', 'level'], values=['effect', 'null']) \\
   .reindex(index=EMB).rename(index=NAMES).round(3)""")
code("""ker = emb[emb.cell_type == 'Keratinocytes']
ker.pivot_table(index='method', columns=['strength', 'level'], values='added_signal') \\
   .reindex(index=EMB, columns=pd.MultiIndex.from_product([STRENGTHS, LEVELS])).rename(index=NAMES).round(3)""")

md("""### Figure 1 – added signal in the embedding

Dots = methods (fibroblasts). Grey band = range of the negative control (keratinocytes, all methods): values inside the band are noise.""")
code("""fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
xs = np.arange(len(LEVELS)); offs = np.linspace(-0.24, 0.24, len(EMB))
for ax, s in zip(axes, STRENGTHS):
    k = ker[ker.strength == s].added_signal
    ax.axhspan(k.min(), k.max(), color='#dddddd', zorder=1, label='Negative control range (keratinocytes)')
    ax.axhline(0, color='#999999', lw=0.8)
    for o, m in zip(offs, EMB):
        if m in added.index and added.loc[m, s].notna().any():
            ax.scatter(xs + o, added.loc[m, s], s=42, color=COLORS[m], edgecolor='white', linewidth=1.5, zorder=3, label=NAMES[m])
    ax.set_xticks(xs, LEVELS); ax.set_xlabel('Confounding level')
    ax.set_title(f'{s} effect', loc='left')
axes[0].set_ylabel('Added signal\\nAUC(effect) − AUC(null)')
axes[1].legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.suptitle('Age effect kept in the 10-dimension embedding (fibroblasts)', x=0.01, ha='left', fontsize=10)
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_sim_embedding_added_signal.png', dpi=200, bbox_inches='tight')""")

md("""## 3. Gene level: can the true age effect be found in the corrected expression?

Donor pseudobulk (mean expression per donor in fibroblasts), then per gene the old-vs-young difference across donors.

| Score | Meaning |
|---|---|
| `auroc` | AUROC of \\|t\\| for picking the affected genes among all 3,000 (0.5 = chance, 1 = perfect) |
| `spearman` | Spearman correlation of estimated vs true log2 fold change, all genes |
| `corr_affected` | Pearson correlation of estimated vs true log2 fold change, affected genes only |

Methods with corrected expression: scVI (`get_normalized_expression`, averaged over all datasets) and CellANOVA (denoised matrix). Baselines: log-normalized counts with no integration, and the same with **dataset as a covariate** (`~ dataset + age`, least squares). The covariate model cannot be estimated at the full level (age = dataset).""")
code("""genes = pd.read_csv(T / 'simulation_genes.csv')
def gtab(col):
    return genes.pivot_table(index='method', columns=['strength', 'level'], values=col) \\
                .reindex(index=GENE, columns=pd.MultiIndex.from_product([STRENGTHS, LEVELS]))
gtab('auroc').round(2)""")
code("gtab('spearman').round(2)")
code("gtab('corr_affected').round(2)")

md("### Figure 2 – finding the affected genes (AUROC)")
code("""au = gtab('auroc')
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
xs = np.arange(len(LEVELS))
for ax, s in zip(axes, STRENGTHS):
    ax.axhline(0.5, color='#999999', lw=0.8)
    for m in GENE:
        y = au.loc[m, s]
        ax.plot(xs, y, color=GCOLORS[m], lw=2, marker='o', ms=7, mec='white', mew=1.5, zorder=3, label=m)
    ax.set_xticks(xs, LEVELS); ax.set_xlabel('Confounding level'); ax.set_title(f'{s} effect', loc='left')
axes[0].set_ylabel('AUROC (affected genes)'); axes[0].set_ylim(0.3, 1.0)
axes[1].legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.suptitle('Age effect found at gene level (fibroblast pseudobulk)', x=0.01, ha='left', fontsize=10)
fig.tight_layout(); fig.savefig(config.FIG_DIR / 'fig_sim_gene_auroc.png', dpi=200, bbox_inches='tight')""")

md("""## 4. Findings

| Finding | Evidence |
|---|---|
| **Weak effect: no 10-dimension embedding keeps it.** | Added signal ≤ 0.07, mostly inside the negative-control range |
| **Strong effect: scVI's embedding keeps it best, unless age = dataset.** | scVI added signal ≈ 0.42 (balanced), 0.37 (partial), ≈ 0 (full) |
| **Strong effect, full confounding: only scCobra's embedding keeps it.** | scCobra added signal 0.22 (balanced), 0.13 (partial), 0.28 (full; effect-run AUC 0.71); scVI ≈ 0 at full |
| **CellANOVA keeps the effect in gene expression, not in its embedding.** | Gene AUROC 0.93–0.94 (strong) at every level, even full; embedding added signal ≤ 0.05 |
| **scVI's corrected expression over-corrects.** | Weak: AUROC 0.43–0.62 even when balanced; strong: 0.40 at full |
| **A simple baseline is hard to beat.** | No integration (± dataset covariate): AUROC 0.82–0.97 at every level |

**Target for scVI-Age / scCobra-Age:** keep the age effect under **full** confounding (where plain scVI loses it) and keep weak effects in corrected expression, without losing batch mixing.

## 5. Caveats

| Caveat | Why it matters |
|---|---|
| At the **full** level, null-run AUCs are far below 0.5 (e.g. PCA ≈ 0.34) | Each held-out dataset has only one age group, so the classifier's dataset features point the wrong way. The added signal removes this bias, but the full column is noisier. |
| One random seed per level | No uncertainty intervals yet (bootstrap or more seeds is a next step). |
| One affected cell type, uniform effect | Real ageing differs by cell type and gene; this is a controlled test, not a model of real ageing. |
| scCobra has no corrected expression | It is scored at embedding level only (runs on the CPU on the Mac, ~21 min per run). |""")

nb.cells = C
nb.metadata["kernelspec"] = {"name": "skin-main", "display_name": "skin-main", "language": "python"}
nbf.write(nb, "notebooks/04_simulation.ipynb")
