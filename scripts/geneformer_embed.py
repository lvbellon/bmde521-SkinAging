"""Geneformer V2-104M zero-shot cell embeddings (2026-12-08, Amendment 1; exploratory).

No fine-tuning, no batch correction, no age labels. Follows Geneformer's own tokenizer / EmbExtractor defaults for V2:

| Step | How |
|---|---|
| Input | combined_full_gur.h5ad (86,522 cells, 16,818 genes in the Geneformer vocabulary; scripts/build_geneformer_input.py) |
| Normalise | counts / cell total * 10,000, then / gene median (gene_median_dictionary_gc104M) |
| Tokens | expressed genes ranked by the scaled value, first 4,094 kept, <cls> + ranks + <eos> (input size 4,096) |
| Embedding | <cls> token of the second-to-last layer (EmbExtractor defaults emb_mode="cls", emb_layer=-1), 768 dimensions |
| For scoring | PCA to 10 dimensions on all cells (same size as the integrated embeddings) -> embeddings_gur/geneformer_d10.npy; the 768-d embedding is kept as geneformer_d768.npy |
Run in the separate environment: ~/.venvs/geneformer/bin/python scripts/geneformer_embed.py [--limit N] [--batch 16]
"""
import argparse
import pickle
import time
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
from transformers import BertModel

ROOT = Path.home() / "bmde521_data"
GF = ROOT / "models" / "Geneformer"
DATA = ROOT / "processed" / "combined_full_gur.h5ad"
EMB = ROOT / "processed" / "embeddings_gur"
MAXLEN = 4096


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tokenize(X, ens):
    tok = pickle.load(open(GF / "geneformer" / "token_dictionary_gc104M.pkl", "rb"))
    med = pickle.load(open(GF / "geneformer" / "gene_median_dictionary_gc104M.pkl", "rb"))
    gene_tok = np.array([tok[e] for e in ens])
    norm = np.array([med[e] for e in ens])
    tot = np.asarray(X.sum(1)).ravel()
    Xn = sp.csr_matrix(sp.diags(1e4 / tot) @ X @ sp.diags(1.0 / norm))
    out = []
    for i in range(Xn.shape[0]):
        row = Xn.getrow(i)
        r = gene_tok[row.indices[np.argsort(-row.data, kind="stable")]][: MAXLEN - 2]
        out.append(np.concatenate([[tok["<cls>"]], r, [tok["<eos>"]]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N cells only (speed test); nothing saved")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    a = ad.read_h5ad(DATA)
    X = sp.csr_matrix(a.X)
    if args.limit:
        X = X[: args.limit]
    log(f"{X.shape[0]:,} cells; tokenizing")
    toks = tokenize(X, a.var["ensembl"].values)
    lens = np.array([len(t) for t in toks])
    log(f"tokens per cell: median {np.median(lens):.0f}, max {lens.max()}")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = BertModel.from_pretrained(GF / "Geneformer-V2-104M", add_pooling_layer=False).to(dev).eval()
    order = np.argsort(-lens)      # long first: similar lengths per batch, early out-of-memory
    embs = np.zeros((len(toks), model.config.hidden_size), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(order), args.batch):
            idx = order[b: b + args.batch]
            L = lens[idx].max()
            ids = np.zeros((len(idx), L), np.int64)
            att = np.zeros((len(idx), L), np.int64)
            for j, i in enumerate(idx):
                ids[j, : lens[i]] = toks[i]
                att[j, : lens[i]] = 1
            out = model(input_ids=torch.from_numpy(ids).to(dev), attention_mask=torch.from_numpy(att).to(dev),
                        output_hidden_states=True)
            embs[idx] = out.hidden_states[-2][:, 0, :].float().cpu().numpy()
            if (b // args.batch) % 200 == 0:
                done = b + len(idx)
                log(f"{done:,}/{len(order):,} cells, {done / (time.time() - t0):.1f} cells/s")
    log(f"done in {time.time() - t0:.0f}s")
    if args.limit:
        return
    np.save(EMB / "geneformer_d768.npy", embs)
    from sklearn.decomposition import PCA
    z = PCA(n_components=10, random_state=0).fit_transform((embs - embs.mean(0)) / (embs.std(0) + 1e-8))
    for name, m in (("geneformer_d768", embs), ("geneformer_d10", z.astype(np.float32))):
        np.save(EMB / f"{name}.npy", m)
        np.save(EMB / f"{name}.obs_names.npy", np.asarray(a.obs_names, dtype=str))
    log("saved geneformer_d10 / geneformer_d768")


if __name__ == "__main__":
    main()
