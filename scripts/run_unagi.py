"""UNAGI pilot (design C): train UNAGI on one prepared input and run its analysis + in-silico drug and pathway
perturbation. Run with the UNAGI environment (~/.venvs/unagi) and the portable Java on PATH (iDREM).

Same settings for every run (so runs can be compared): 3 stages (young / middle / old), ziln distribution,
20 initial epochs, 10 epochs per iteration, 5 iterations, batch size 512, CPU; analysis with 1,000 background
samplings; drugs = CMap direct drug-target genes shipped with UNAGI (cmap_drug_target_genes.npy); pathways = UNAGI's
default pathway database.
Outputs: <data>/unagi/<run>/ (UNAGI files) and results/tables/unagi_<run>_{compounds,pathways}.csv
Usage: PATH=<jdk>/bin:$PATH ~/.venvs/unagi/bin/python scripts/run_unagi.py gur [--max-iter 5] [--background 1000]
"""
import argparse
import os
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path.home() / "bmde521_data" / "unagi"
TOOLS = Path.home() / "bmde521_tools"
REPO = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--max-iter", type=int, default=5)
    p.add_argument("--background", type=int, default=1000)
    p.add_argument("--skip-training", action="store_true")
    args = p.parse_args()
    import scanpy as sc
    from UNAGI import UNAGI
    from UNAGI.perturbations import get_top_compounds, get_top_pathways

    d = ROOT / args.run
    os.chdir(d)
    t = time.time()
    if not args.skip_training:
        u = UNAGI()
        u.setup_data(str(d / "dataset.h5ad"), stage_key="stage", total_stage=3, label_key="name.simple")
        u.setup_training(task=args.run, dist="ziln", device="cpu", GPU=False, epoch_initial=20, epoch_iter=10,
                         max_iter=args.max_iter, BATCHSIZE=512)
        u.run_UNAGI(idrem_dir=str(TOOLS / "idrem"))
        print(time.strftime("%H:%M:%S"), "TRAINING DONE", f"{time.time() - t:.0f}s", flush=True)
    last = args.max_iter - 1
    u = UNAGI()
    u.analyse_UNAGI(str(d / str(last) / "stagedata" / "dataset.h5ad"), iteration=last,
                    random_background_sampling_times=args.background, target_dir=None, run_perturbation=True,
                    customized_drug=str(TOOLS / "UNAGI" / "UNAGI" / "data" / "cmap_drug_target_genes.npy"))
    print(time.strftime("%H:%M:%S"), "ANALYSIS DONE", f"{time.time() - t:.0f}s", flush=True)
    out = d / f"{args.run}_{last}"
    a = sc.read(out / "dataset.h5ad")
    a.uns = pickle.load(open(out / "attribute.pkl", "rb"))
    tables = REPO / "results" / "tables"
    get_top_compounds(a, perturb_change=0.5, top_n=50).to_csv(tables / f"unagi_{args.run}_compounds.csv", index=False)
    get_top_pathways(a, perturb_change=0.5, top_n=50).to_csv(tables / f"unagi_{args.run}_pathways.csv", index=False)
    print("saved top compounds and pathways for", args.run, flush=True)


if __name__ == "__main__":
    main()
