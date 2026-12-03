# Agent ideas: what goes in the report, and why we did not run them now

Written 2026-12-03 (branch `eval/nonlinear-probe`). For the report's Phase 2 / outlook section and one sentence in the
methods. Related: the probe check in `docs/notes_weak_age_signal.md` (option 3 of the same discussion, which we ran).

## 1. LLM agent that predicts donor age (Phase 2 idea; not run)

| Aspect | Note |
|---|---|
| Idea | An LLM agent reads each donor's pseudobulk expression (or top genes per fibroblast subtype) and reasons from known ageing biology (collagen / ECM loss, SASP genes, CDKN2A, loss of fibroblast priming) to an age estimate, with an explanation. |
| Why it is interesting | Knowledge-based: brings in prior biology none of our models use. Gives a human-readable rationale per donor. Fits Dr. Ding's "positive evidence" request (marker overlap, pathways) and the virtual-cell framing of lecture 9: an agent that can reason about intervention (which genes to change to make a donor "younger"), linking to the UNAGI in-silico perturbation pilot. |
| Why not now | (a) **Leakage**: Gur 2022 and the other datasets, their donor ages and marker lists are in published papers, so an LLM may effectively know the answers; any result would need datasets published after the model's training cutoff or donor identities hidden. (b) **Does not test integration**: it predicts age from expression, so it says nothing about whether scVI-Age / scCobra-Age keep age after batch correction (our question). (c) **Scale and statistics**: works per donor, not per cell; Gur has 91 donors. (d) **Reproducibility**: output not deterministic; needs fixed prompts, temperature 0, repeated runs. |
| How it could be done in Phase 2 | Use it as a knowledge-based baseline next to the embedding probes; evaluate only on unpublished or post-cutoff donors; compare its age reasoning (named genes / pathways) with the ageing-marker overlap and pathway enrichment we already compute (`scripts/run_markers_pathways.py`); combine with UNAGI's in-silico perturbation (agent proposes interventions, UNAGI simulates them). |

Suggested report text (outlook, ~3 sentences): "A natural extension is a knowledge-based age reasoner: an LLM agent that
estimates donor age from pseudobulk expression using known ageing biology, and proposes interventions to be tested in
the UNAGI virtual-ageing model. Its main risk is leakage, since the public datasets and their donor ages may be part of
the model's training data; it would need evaluation on donors published after the model's training cutoff. It would
complement, not replace, the embedding-based age probes, which test whether integration preserves age."

## 2. Agent that runs the experiments (rejected)

| Aspect | Note |
|---|---|
| Idea | An agent that searches lambda values / architectures, evaluates and iterates automatically. |
| Why rejected | It would search against the held-out-donor and Gur age metrics and so overfit them (garden of forking paths). Our selection rule (largest lambda_age whose iLISI and KMeans ARI stay within 0.02 of the lambda = 0 run) was fixed before looking at any age metric; that is what makes the results defensible. |

Suggested report text (methods, 1 sentence): "Hyperparameters were not tuned on age metrics: lambda was chosen by a rule
fixed in advance that uses only integration metrics, and age was evaluated only on donors and studies never seen by
the age loss."
