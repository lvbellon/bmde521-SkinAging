"""Real-age UNAGI run vs a null of 4 shuffled-age runs (2026-12-05). Extends unagi_label_check.py (1 shuffle) to the
shuffles with seeds 0-3 (gur_shuffled, gur_shuffled_1..3; scripts/unagi_make_shuffled.py <seed>), all run with
identical settings (scripts/run_unagi.py). All runs share the Gur input, so every compound / pathway has the same
in-data genes in every run and all items are comparable.
Run with the UNAGI environment: ~/.venvs/unagi/bin/python scripts/unagi_shuffled_null.py

Question: do the real age labels change UNAGI's perturbation output beyond what random labels do? Baseline = how much
two shuffled runs agree with each other. If real-vs-shuffled agreement is as high as shuffled-vs-shuffled agreement,
the output does not carry age-specific signal.

| Output (results/tables/) | Content |
|---|---|
| unagi_null_pairs.csv | per pair of runs (real-vs-shuffled, shuffled-vs-shuffled) and kind: Spearman of scores, the same with gene-set size removed, significant (padj < 0.05) in each, overlap and Jaccard of significant sets, Jaccard of top 20 |
| unagi_null_items.csv | per item significant in the real run or in its top 20: real score and rank, null min / mean / max score, rank of the real score among the 5 runs (5 = highest), number of shuffles where significant |
| unagi_null_summary.csv | per kind: real significant items, how many are significant in all / none of the shuffles, how many score above every shuffle |
"""
import itertools
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path.home() / "bmde521_data" / "unagi"
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
REAL = "gur"
NULL = ["gur_shuffled", "gur_shuffled_1", "gur_shuffled_2", "gur_shuffled_3"]
KINDS = [("compounds", "drug_perturbation_score", "data_drug_overlap_genes"),
         ("pathways", "pathway_perturbation_score", "data_pathway_overlap_genes")]


def load(run, key, genes_key):
    u = pickle.load(open(ROOT / run / f"{run}_4" / "attribute.pkl", "rb"))
    t = pd.DataFrame(u[key]["0.5"]["overall"]["top_compounds"]).set_index("compound")
    t["score"] = t["perturbation score"].astype(float)
    t["padj"] = t["pval_adjusted"].astype(float)
    t["n_genes"] = [len(u[genes_key].get(k, [])) for k in t.index]
    t["rank"] = np.arange(1, len(t) + 1)   # UNAGI's own order
    return t


def residual(y, x):
    return y - np.polyval(np.polyfit(x, y, 1), x)


def jac(a, b):
    return len(a & b) / max(len(a | b), 1)


def pair(a, b, rn):
    sa, sb = set(a.index[a.padj < 0.05]), set(b.index[b.padj < 0.05])
    ta, tb = set(a.sort_values("rank").index[:20]), set(b.sort_values("rank").index[:20])
    return dict(spearman_scores=spearmanr(a.score, b.score).statistic,
                partial_spearman_size=spearmanr(residual(rankdata(a.score), rn),
                                                residual(rankdata(b.score), rn)).statistic,
                sig_a=len(sa), sig_b=len(sb), sig_both=len(sa & sb), sig_jaccard=jac(sa, sb),
                top20_jaccard=jac(ta, tb))


def main():
    pairs, items, summary = [], [], []
    for kind, key, gk in KINDS:
        d = {r: load(r, key, gk) for r in [REAL] + NULL}
        idx = d[REAL].index
        assert all(set(d[r].index) == set(idx) for r in NULL), f"{kind}: runs test different items"
        d = {r: t.loc[idx] for r, t in d.items()}
        assert all((d[r].n_genes == d[REAL].n_genes).all() for r in NULL), f"{kind}: gene sets differ"
        rn = rankdata(d[REAL].n_genes)
        for r1, r2 in itertools.combinations([REAL] + NULL, 2):
            pairs.append(dict(kind=kind, run_a=r1, run_b=r2,
                              type="real_vs_shuffled" if r1 == REAL else "shuffled_vs_shuffled",
                              **pair(d[r1], d[r2], rn)))

        S = pd.DataFrame({r: d[r].score for r in [REAL] + NULL})
        sig_null = pd.DataFrame({r: d[r].padj < 0.05 for r in NULL}).sum(axis=1)
        real = d[REAL]
        it = pd.DataFrame(dict(
            kind=kind, n_genes=real.n_genes, real_score=real.score, real_rank=real["rank"], real_padj=real.padj,
            null_min=S[NULL].min(axis=1), null_mean=S[NULL].mean(axis=1), null_max=S[NULL].max(axis=1),
            real_rank_among_runs=S.rank(axis=1)[REAL], n_shuffles_sig=sig_null))
        keep = (real.padj < 0.05) | (real["rank"] <= 20)
        items.append(it[keep].sort_values("real_rank").rename_axis("item").reset_index())

        sig = it[real.padj < 0.05]
        summary.append(dict(
            kind=kind, n_items=len(it), real_sig=len(sig),
            null_sig_mean=float(np.mean([(d[r].padj < 0.05).sum() for r in NULL])),
            real_sig_in_all_shuffles=int((sig.n_shuffles_sig == len(NULL)).sum()),
            real_sig_in_no_shuffle=int((sig.n_shuffles_sig == 0).sum()),
            real_sig_above_all_shuffles=int((sig.real_score > sig.null_max).sum()),
            real_sig_in_no_shuffle_and_above_all=int(((sig.n_shuffles_sig == 0) & (sig.real_score > sig.null_max)).sum()),
            # expected share above all 4 shuffles if labels do not matter: 1/5
            all_items_above_all_shuffles_share=float((it.real_score > it.null_max).mean())))

    P, I, Sm = pd.DataFrame(pairs), pd.concat(items), pd.DataFrame(summary)
    P.to_csv(TABLES / "unagi_null_pairs.csv", index=False)
    I.to_csv(TABLES / "unagi_null_items.csv", index=False)
    Sm.to_csv(TABLES / "unagi_null_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(P.round(3).to_string(index=False), "\n")
    print(P.groupby(["kind", "type"])[["spearman_scores", "partial_spearman_size", "sig_jaccard", "top20_jaccard"]]
          .agg(["mean", "min", "max"]).round(3).to_string(), "\n")
    print(Sm.round(3).to_string(index=False), "\n")
    print(I.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
