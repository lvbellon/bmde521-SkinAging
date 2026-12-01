"""Score the simulation runs (scripts/run_simulation.py) with src/metrics.py.

Embedding level: AUC of simulated old vs young (GroupKFold by donor) in fibroblasts (affected) and keratinocytes
(not affected = negative control), for the effect run and the null run; added signal = AUC(effect) - AUC(null).
Gene level (methods with expression): recovery of the true log2 fold changes from donor pseudobulk.
Usage: python scripts/evaluate_simulation.py [--smoke] [--test-donors]   (scores every strength found)
Outputs: results/tables/simulation_embedding.csv, results/tables/simulation_genes.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, metrics, simulate  # noqa: E402

CELL_TYPES = {"Fibroblasts": "affected", "Keratinocytes": "not affected"}
EMB_METHODS = ["pca", "harmony", "scvi", "cellanova", "sccobra", "scvi_age"]
GENE_METHODS = {"lognorm": "No integration", "scvi": "scVI", "cellanova": "CellANOVA", "scvi_age": "scVI-Age"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--test-donors", action="store_true",
                   help="score TEST donors only (needed for scVI-Age, whose age loss saw train-donor labels)")
    args = p.parse_args()
    base = config.PROCESSED_DIR / ("simulation_smoke" if args.smoke else "simulation")
    emb_rows, gene_rows = [], []
    test = None
    if args.test_donors:
        sp = pd.read_csv(config.PROCESSED_DIR / "donor_splits.csv")
        test = set(sp.loc[sp.split == "test", "donor_key"])
    for root in sorted(p for p in base.iterdir() if (p / "truth.csv").exists()):
        score(root, emb_rows, gene_rows, test)
    emb = pd.DataFrame(emb_rows)
    wide = emb.pivot_table(index=["strength", "level", "method", "cell_type"], columns="kind", values="auc").reset_index()
    wide = wide.reindex(columns=[*wide.columns[:4], "effect", "null"])
    wide["added_signal"] = wide["effect"] - wide["null"]
    genes = pd.DataFrame(gene_rows)
    suffix = ("_smoke" if args.smoke else "") + ("_testdonors" if args.test_donors else "")
    wide.to_csv(config.TABLE_DIR / f"simulation_embedding{suffix}.csv", index=False)
    genes.to_csv(config.TABLE_DIR / f"simulation_genes{suffix}.csv", index=False)
    print(wide.round(3).to_string(index=False))
    print(genes.round(3).to_string(index=False))


def score(root, emb_rows, gene_rows, test=None):
    strength = root.name
    truth = pd.read_csv(root / "truth.csv")
    for level in simulate.LEVELS:
        for kind in ["effect", "null"]:
            d = root / f"{level}_{kind}"
            if not (d / "obs.csv").exists():
                continue
            obs = pd.read_csv(d / "obs.csv", index_col=0)
            rows = np.ones(len(obs), bool) if test is None else obs.donor_key.isin(test).values
            for m in EMB_METHODS:
                if not (d / f"{m}.npy").exists():
                    continue
                z = np.load(d / f"{m}.npy")
                for ct, role in CELL_TYPES.items():
                    emb_rows.append(dict(strength=strength, level=level, kind=kind, method=m, cell_type=ct, role=role,
                                         auc=metrics.sim_embedding_auc(obs[rows], z[rows], ct)))
            if kind != "effect":
                continue
            donors = obs[rows].drop_duplicates("donor_key").set_index("donor_key")
            for m, name in GENE_METHODS.items():
                f = d / f"{m}.pseudobulk.csv"
                if not f.exists():
                    continue
                pb = pd.read_csv(f, index_col=0)
                pb = pb.loc[pb.index.intersection(donors.index)]
                for cov in ([False, True] if m == "lognorm" else [False]):
                    r = metrics.sim_gene_recovery(pb, donors.sim_age, donors.dataset, truth.lfc.values, covariate=cov)
                    gene_rows.append(dict(strength=strength, level=level, method=name + (" + dataset covariate" if cov else ""), **r))
            print(strength, level, "done", flush=True)


if __name__ == "__main__":
    main()
