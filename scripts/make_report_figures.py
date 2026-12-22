"""Report figures 2-4 (2026-12-08), drawn only from result tables (no model runs).

| Figure | Panels | Source tables |
|---|---|---|
| fig_report2_gur.png | women-only Gur donor AUC with 95 % person-level CI, linear and kNN probe, per method family | gur_person_ci.csv |
| fig_report3_age_module.png | (a) difference to scVI with 95 % CI per age-module version; (b) person structure vs age-loss strength (v1) | gur_person_ci_diff.csv, person_structure.csv |
| fig_report5_unagi.png | (a) UNAGI pathway scores, real vs shuffled ages; (b) agreement real-vs-shuffled vs shuffled-vs-shuffled | unagi_gur_pathways_all.csv, unagi_gur_shuffled_pathways_all.csv, unagi_null_pairs.csv |
| fig_report4_people.png | (a) GTEx power vs number of old people (17 young); (b) person structure vs Gur cells kept next to their cell type | gtex_power.csv, person_structure.csv, scvi_age_newversions_gur.csv, gur_external.csv |
| fig_report6_blood_confounding.png | A15: within-dataset person AUC (linear) per method vs designed confounding level, by sex | blood_conf.csv (eval/blood-confounding) |
| fig_report7_protection.png | protection strategies: difference vs baseline and vs own shuffled control, skin and blood (A15, A17, A18) | values copied from the decision tables named in PROTECT |
Colours: reference categorical palette slots 1-4 (blue, orange, aqua; validated set) + grey for references; every
colour is paired with a marker shape, so identity never relies on colour alone.
Usage: python scripts/make_report_figures.py [fig2 fig3 fig4 fig5 fig6 fig7]   (default: all)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

T, F = config.TABLE_DIR, config.FIG_DIR if hasattr(config, "FIG_DIR") else Path("results/figures")
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
YELLOW = "#f2a600"  # categorical slot 4 of the same validated palette
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

# family -> (label in figure, group)
FAM2 = [("Gur alone (reference)", "Gur alone, 50 PCs", "ref"),
        ("Gur alone, 10 PCs (same size as integrated)", "Gur alone, 10 PCs", "ref"),
        ("No integration (PCA)", "No integration (PCA)", "int"),
        ("Harmony", "Harmony", "int"), ("CellANOVA", "CellANOVA", "int"), ("scCobra", "scCobra", "int"),
        ("scVI", "scVI", "int"),
        ("scVI, Gur projected (true external)", "scVI, Gur never seen", "int"),
        ("scVI-Age v2", "scVI-Age v2", "age"), ("scVI-Age v2, shuffled ages", "scVI-Age v2, shuffled ages", "shuf")]
STYLE = {"ref": (GREY, "s"), "int": (BLUE, "o"), "age": (ORANGE, "D"), "shuf": (AQUA, "v")}


def fig2():
    c = pd.read_csv(T / "gur_person_ci.csv").set_index(["family", "probe"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    y = np.arange(len(FAM2))[::-1]
    for ax, probe, title in zip(axes, ("linear", "knn"), ("Linear probe (main)", "kNN probe (sensitivity)")):
        for yi, (fam, lab, grp) in zip(y, FAM2):
            if (fam, probe) not in c.index:
                continue
            r = c.loc[(fam, probe)]
            col, mk = STYLE[grp]
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=col, lw=2, solid_capstyle="round")
            ax.plot(r.auc_women, yi, mk, color=col, ms=7, mec="white", mew=1.5)
            ax.text(1.02, yi, f"{r.auc_women:.2f}", va="center", fontsize=8, color=INK, transform=ax.get_yaxis_transform())
        ax.axvline(0.5, color=INK2, lw=1, ls="--")
        ax.set_xlim(0.2, 1.0)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].set_yticks(y, [lab for _, lab, _ in FAM2])
    handles = [plt.Line2D([], [], marker=STYLE[g][1], color=STYLE[g][0], lw=2, ms=7, mec="white", label=lab)
               for g, lab in (("ref", "Gur alone"), ("int", "Integration"), ("age", "Age module"),
                              ("shuf", "Age module, shuffled ages"))]
    for ax in axes:
        ax.set_xlabel("Donor AUC, old vs young women\n(95 % CI over people)")
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.12))
    fig.savefig(F / "fig_report2_gur.png")
    plt.close(fig)


def fig3():
    d = pd.read_csv(T / "gur_person_ci_diff.csv").set_index(["comparison", "probe"])
    vers = [("scVI-Age lambda 0 - scVI", "lambda 0 (no age loss)"), ("scVI-Age v2 - scVI", "v2"),
            ("scVI-Age v3 - scVI", "v3 (cross-fitted)"), ("scVI-Age v3b - scVI", "v3b"),
            ("scVI-Age v2m - scVI", "v2m (similar-age mixing)"), ("scVI-Age v4 - scVI", "v4 (structure, no ages)"),
            ("scVI-Age v4g - scVI", "v4g (structure + Gur)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(vers))[::-1]
    for probe, off, col, mk in (("linear", 0.15, ORANGE, "D"), ("knn", -0.15, BLUE, "o")):
        for yi, (comp, _) in zip(y, vers):
            if (comp, probe) not in d.index:
                continue
            r = d.loc[(comp, probe)]
            a.plot([r.ci_low, r.ci_high], [yi + off] * 2, color=col, lw=2, solid_capstyle="round")
            a.plot(r["diff"], yi + off, mk, color=col, ms=6, mec="white", mew=1.2)
    a.axvline(0, color=INK2, lw=1, ls="--")
    a.set_yticks(y, [lab for _, lab in vers])
    a.set_xlabel("Difference in donor AUC vs scVI (95 % CI)")
    a.set_title("a  Age module vs plain scVI (Gur, women)", fontsize=9, loc="left", color=INK)
    a.legend(handles=[plt.Line2D([], [], marker="D", color=ORANGE, lw=2, label="linear"),
                      plt.Line2D([], [], marker="o", color=BLUE, lw=2, label="kNN")], loc="lower center",
             ncol=2, bbox_to_anchor=(0.5, -0.32))

    p = pd.read_csv(T / "person_structure.csv")
    m = p.method.str.extract(r"^scvi_age_la(\d+)_ad0(_shuffled)?(?:_s\d)?$")
    p = p.assign(lam=pd.to_numeric(m[0]), shuf=m[1].notna()).dropna(subset=["lam"])
    for shuf, col, mk, lab in ((False, ORANGE, "D", "real ages"), (True, AQUA, "v", "shuffled ages")):
        q = p[p.shuf == shuf].groupby("lam").rho_skin_explorer.agg(["mean", "std"]).reset_index()
        x = q.lam.replace(0, 0.3)
        b.plot(x, q["mean"], "-" if not shuf else "", marker=mk, color=col, lw=2, ms=7, mec="white", label=lab)
    sv = pd.read_csv(T / "person_structure.csv")
    sv = sv[sv.method.str.match(r"^scvi_seed\d$")].rho_skin_explorer
    b.axhspan(sv.mean() - sv.std(), sv.mean() + sv.std(), color="#eeeeee", zorder=0)
    b.text(40, sv.mean() + 0.002, "plain scVI\n(10 seeds, ±1 SD)", fontsize=7.5, color=INK2, va="center")
    b.set_xscale("log")
    b.set_xticks([0.3, 3, 10, 30, 100, 1000], ["0", "3", "10", "30", "100", "1000"])
    b.set_xlabel("Age-loss strength (lambda, v1)")
    b.set_ylabel("Person structure kept (Spearman)")
    b.set_title("b  The age loss reshapes people", fontsize=9, loc="left", color=INK)
    b.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(F / "fig_report3_age_module.png")
    plt.close(fig)


def fig4():
    g = pd.read_csv(T / "gtex_power.csv")
    g = g[(g.young_women == 17) & (g.young_men == 0)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for tis, col, mk in (("sun-exposed (lower leg)", BLUE, "o"), ("not sun-exposed (suprapubic)", ORANGE, "D")):
        q = g[g.tissue == tis].sort_values("old_women")
        short = "sun-exposed" if tis.startswith("sun") else "not sun-exposed"
        a.plot(q.old_women, q.power, "-", marker=mk, color=col, lw=2, ms=6, mec="white", label=short)
    a.axhline(0.8, color=INK2, lw=1, ls="--")
    a.axvline(7, color=GREY, lw=1, ls=":")
    a.text(7.4, 0.93, "Gur: 7 old women", fontsize=7.5, color=INK2)
    a.set_ylim(0, 1)
    a.set_xlabel("Old people (with 17 young)")
    a.set_ylabel("Power (donor AUC, permutation p < 0.05)")
    a.set_title("a  GTEx skin: how many old people?", fontsize=9, loc="left", color=INK)
    a.legend(loc="center right")

    p = pd.read_csv(T / "person_structure.csv")
    ck = pd.concat([pd.read_csv(T / f)[["method", "gur_celltype_kept"]]
                    for f in ("scvi_age_newversions_gur.csv", "gur_external.csv", "gur_seeds_all.csv")]) \
        .drop_duplicates("method", keep="last")
    p = p.merge(ck, on="method", how="inner")
    fams = [("No integration (PCA)", r"^unintegrated_pca_d10$"), ("Harmony", r"^harmony_d10(_s\d)?$"),
            ("CellANOVA", r"^cellanova_d10$"), ("scCobra", r"^sccobra(_s\d)?$"), ("scVI", r"^scvi(_seed\d)?$"),
            ("scVI-Age v2", r"^scvi_age2_la10_ad0(_s\d)?$")]
    for lab, rx in fams:
        q = p[p.method.str.match(rx)]
        if q.empty:
            continue
        col, mk = (ORANGE, "D") if "Age" in lab else (BLUE, "o")
        x, yv = q.gur_celltype_kept.mean(), q.rho_gur.mean()
        b.plot(x, yv, mk, color=col, ms=8, mec="white", mew=1.5)
        b.annotate(lab, (x, yv), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=INK)
    b.set_xlim(-0.05, 1.1)
    b.set_xlabel("Gur cells next to their own cell type")
    b.set_ylabel("Gur person structure kept (Spearman)")
    b.set_title("b  Keeping people and cell types", fontsize=9, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(F / "fig_report4_people.png")
    plt.close(fig)


def fig5():
    real = pd.read_csv(T / "unagi_gur_pathways_all.csv").set_index("item")
    shuf = pd.read_csv(T / "unagi_gur_shuffled_pathways_all.csv").set_index("item")
    j = real[["perturbation score", "pval_adjusted"]].join(shuf[["perturbation score"]], rsuffix="_shuf", how="inner")
    sig = j.pval_adjusted < 0.05
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
    a.plot(j["perturbation score"][~sig], j["perturbation score_shuf"][~sig], "o", color=GREY, ms=2.5, alpha=0.5,
           mew=0, label="other pathways")
    a.plot(j["perturbation score"][sig], j["perturbation score_shuf"][sig], "o", color=BLUE, ms=3.5, mec="white",
           mew=0.4, label="significant with real ages")
    lo, hi = j[["perturbation score", "perturbation score_shuf"]].min().min(), j[["perturbation score",
                                                                                 "perturbation score_shuf"]].max().max()
    a.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    rho = j["perturbation score"].corr(j["perturbation score_shuf"], method="spearman")
    a.text(0.04, 0.93, f"Spearman {rho:.2f}, {len(j):,} pathways", transform=a.transAxes, fontsize=7.5, color=INK)
    a.set_xlabel("Perturbation score, real ages")
    a.set_ylabel("Perturbation score, shuffled ages")
    a.set_title("a  UNAGI pathways: real vs shuffled ages", fontsize=9, loc="left", color=INK)
    a.legend(loc="lower right", fontsize=7, markerscale=1.5)

    pr = pd.read_csv(T / "unagi_null_pairs.csv")
    rows = [("Compounds, Spearman", "compounds", "spearman_scores"), ("Pathways, Spearman", "pathways", "spearman_scores"),
            ("Pathways, size removed", "pathways", "partial_spearman_size"),
            ("Significant pathways, Jaccard", "pathways", "sig_jaccard"), ("Top-20 pathways, Jaccard", "pathways",
                                                                           "top20_jaccard")]
    for i, (lab, kind, col) in enumerate(rows):
        for typ, c, mk, off in (("real_vs_shuffled", BLUE, "o", -0.13), ("shuffled_vs_shuffled", ORANGE, "D", 0.13)):
            v = pr[(pr.kind == kind) & (pr.type == typ)][col]
            b.plot(v, np.full(len(v), i + off), mk, color=c, ms=5, mec="white", mew=0.8, alpha=0.9)
            b.plot([v.mean()], [i + off], "|", color=c, ms=12, mew=2.2)
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    b.invert_yaxis()
    b.set_xlim(0.5, 1.0)
    b.set_xlabel("Agreement between two runs")
    b.plot([], [], "o", color=BLUE, ms=5, label="real vs shuffled (4 pairs)")
    b.plot([], [], "D", color=ORANGE, ms=5, label="shuffled vs shuffled (6 pairs)")
    b.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3)
    b.set_title("b  Agreement between two UNAGI runs", fontsize=9, loc="left",
                color=INK, pad=22)
    fig.tight_layout()
    fig.savefig(F / "fig_report5_unagi.png")
    plt.close(fig)


BLOOD_CONF = Path(__file__).resolve().parents[2] / "wt-blood-conf" / "results" / "tables" / "blood_conf.csv"


def fig6():
    """A15: age AUC vs designed confounding level, women and men (linear probe, 5 draws)."""
    src = T / "blood_conf.csv" if (T / "blood_conf.csv").exists() else BLOOD_CONF
    d = pd.read_csv(src)
    d = d[d.probe == "linear"]
    levels = ["balanced", "partial", "strong"]
    xlab = ["50 / 50", "75 / 25", "90 / 10"]
    series = [("Each dataset alone (PCA 50)", "Each dataset alone", GREY, "s", "--"),
              ("No integration (PCA)", "No integration", BLUE, "o", "-"),
              ("Harmony", "Harmony", ORANGE, "D", "-"),
              ("scVI", "scVI", AQUA, "^", "-"),
              ("scCobra", "scCobra", YELLOW, "v", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, sex, title in zip(axes, ["female", "male"], ["Women", "Men"]):
        for i, (fam, lab, col, mk, ls) in enumerate(series):
            r = d[(d.sex == sex) & (d.family == fam)].set_index("level").loc[levels]
            x = np.arange(3) + (i - 2) * 0.07
            ax.errorbar(x, r.auc, yerr=[r.auc - r.ci_lo, r.ci_hi - r.auc], color=col, marker=mk, ms=5, lw=1.5,
                        ls=ls, elinewidth=1, capsize=0, mec="white", mew=0.6, label=lab)
        ax.set_xticks(range(3), xlab)
        ax.set_xlabel("Old people in dataset 1 / dataset 2 (%)")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlim(-0.35, 2.35)
    axes[0].set_ylabel("Within-dataset age AUC\n(person level, 95 % CI)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(F / "fig_report6_blood_confounding.png")
    plt.close(fig)


# (label, diff, lo, hi, kind, group). kind: "base" = vs scVI / plain model, "shuf" = vs own shuffled-label control.
# Sources: skin = gur_person_ci_diff.csv (scorecard, women, linear); blood age = blood_conf_decision.md (A15, strong,
# Bonferroni CI for vs scVI); scCobra-CA = blood_sccobra_ca_decision.md (A17, 2 draws, Bonferroni CI vs adversary);
# sex head = a18_decision.md (A18, Gur sex AUC).
PROTECT = [
    ("Skin, women: scVI-Age v2", 0.04, -0.06, 0.15, "base", "Age head (scVI-Age)"),
    ("Skin, women: scVI-Age v2", 0.18, 0.04, 0.36, "shuf", "Age head (scVI-Age)"),
    ("Blood, women: scVI-Age v2", 0.021, -0.022, 0.067, "base", "Age head (scVI-Age)"),
    ("Blood, women: scVI-Age v2", 0.034, 0.006, 0.068, "shuf", "Age head (scVI-Age)"),
    ("Blood, men: scVI-Age v2", 0.075, -0.007, 0.168, "base", "Age head (scVI-Age)"),
    ("Blood, men: scVI-Age v2", 0.074, 0.007, 0.144, "shuf", "Age head (scVI-Age)"),
    ("Blood, women: scCobra-CA", 0.007, -0.011, 0.038, "base", "Age-conditioned adversary"),
    ("Blood, women: scCobra-CA", 0.005, -0.003, 0.014, "shuf", "Age-conditioned adversary"),
    ("Blood, men: scCobra-CA", 0.002, -0.027, 0.029, "base", "Age-conditioned adversary"),
    ("Blood, men: scCobra-CA", 0.013, -0.002, 0.033, "shuf", "Age-conditioned adversary"),
    ("Skin: scVI-Sex (sex AUC)", -0.074, -0.143, -0.023, "base", "Same head on sex (positive control)"),
    ("Skin: scVI-Sex (sex AUC)", -0.016, -0.111, 0.074, "shuf", "Same head on sex (positive control)"),
]


def fig7():
    """Forest plot: each protection strategy vs its baseline and vs its own shuffled-label control."""
    rows = pd.DataFrame(PROTECT, columns=["label", "diff", "lo", "hi", "kind", "group"])
    labels = list(dict.fromkeys(rows.label))
    groups = list(dict.fromkeys(rows.group))
    y, ypos, yt, gy = 0.0, {}, [], {}
    for g in groups:
        gy[g] = y
        y += 0.9
        for lab in dict.fromkeys(rows[rows.group == g].label):
            ypos[lab] = y
            yt.append((y, lab.split(": ")[0] + ": " + lab.split(": ")[1]))
            y += 1
        y += 0.3
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    off = {"base": -0.17, "shuf": 0.17}
    sty = {"base": (BLUE, "o", "vs baseline (scVI, or plain adversary)"),
           "shuf": (ORANGE, "D", "vs own shuffled-label control")}
    for kind, (col, mk, lab) in sty.items():
        r = rows[rows.kind == kind]
        yy = [ypos[l] + off[kind] for l in r.label]
        ax.errorbar(r["diff"], yy, xerr=[r["diff"] - r.lo, r.hi - r["diff"]], fmt=mk, color=col, ms=5,
                    elinewidth=1.3, capsize=0, mec="white", mew=0.6, label=lab)
    ax.axvline(0, color=INK2, lw=0.9, ls="--", zorder=0)
    ax.set_yticks([p for p, _ in yt], [l for _, l in yt], fontsize=8)
    for g, p in gy.items():
        ax.text(-0.155, p, g, fontsize=8.5, fontweight="bold", color=INK, va="center", ha="left", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_ylim(y - 0.2, -0.6)
    ax.set_xlim(-0.16, 0.38)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in person-level AUC (95 % CI)")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(F / "fig_report7_protection.png")
    plt.close(fig)


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["fig2", "fig3", "fig4", "fig5"]
    for name in todo:
        globals()[name]()
    print("written:", *sorted(f.name for f in F.glob("fig_report*.png")))
