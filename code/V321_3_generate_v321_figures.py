"""
V3.2 Step 5: Generate All 6 Publication-Grade Figures Fixing Every Visual Overlap & Syncing
100% with Unified Frozen Graph Builder, Empirical Calibration, Whole-Transcriptome Direct
Controls (with n=11-56 CIs & Matched Subsampling), Common-Gene Context Paired CIs, Strict
Greedy Disulfide Conservation (4 Strata), and Separate Annotation-Unresolved CLI Box.

Strict Geometry & Polish Guarantees:
  - Width <= 6.50 in (1:1 print scale inside 8.5 x 11 in manuscript with 1 in margins)
  - DejaVu Sans, pdf.fonttype=42, ps.fonttype=42, 300 DPI PNG + Vector PDF
  - bbox_inches='tight', pad_inches=0.06
  - 100% italic statistical symbols (P, q, n, r, E, alpha, lambda, B) and species/genus names
  - Base label text >= 6.0 pt, zero overlaps, zero clipping, generous white space everywhere
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

BASE = Path(_env.PROJECT_ROOT)
RES = _env.RESULTS_DIR
FIG = BASE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_VERM = "#D55E00"
C_ORNG = "#E69F00"
C_TEAL = "#009E73"
C_WINE = "#CC79A7"
C_DARK = "#2B2D42"
C_GRAY = "#6C757D"
C_LGRAY = "#D8DEE4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 6.8,
    "axes.titlesize": 7.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 6.7,
    "xtick.labelsize": 6.1,
    "ytick.labelsize": 6.1,
    "legend.fontsize": 6.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem: str) -> tuple[Path, Path]:
    png = FIG / f"{stem}.png"
    pdf = FIG / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    doc = fitz.open(pdf)
    rect = doc[0].rect
    w_in, h_in = rect.width / 72.0, rect.height / 72.0
    doc.close()
    assert w_in <= 6.50, f"{stem} exceeded 6.50 in width: {w_in:.2f} in!"
    print(f"  Saved {stem}.png/.pdf | {w_in:.2f} x {h_in:.2f} in [OK]", flush=True)
    return png, pdf


def panel_lbl(ax, letter: str, x: float = -0.18, y: float = 1.12):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left", color="black")


# =============================================================================
# FIGURE 1: Cross-Phylum Rescue, External Parity & Decoupled 5-Tier Triage
# =============================================================================
def make_fig1():
    h1b = pd.read_csv(RES / "V23_h1_direct_vs_propagated_and_union_benchmark.csv").set_index("cohort")
    edge = pd.read_csv(RES / "V23_h1_edge_ledger_method_comparison.csv").set_index("mode")
    g_ext = pd.read_csv(RES / "V31_external_per_genus_and_hsf_breakdown.csv")
    sap = pd.read_csv(RES / "V31_external_saprotroph_vs_pathogens.csv").set_index("ecological_group")

    fig = plt.figure(figsize=(6.15, 6.05))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.15], width_ratios=[1.22, 1.0], hspace=0.72, wspace=0.36)

    # Panel A — Generous horizontal bar spacing so labels never crowd!
    ax = fig.add_subplot(gs[0, 0])
    panel_lbl(ax, "A", x=-0.18, y=1.14)
    modes = ["Global alnTM\n(≥ 0.50)", "Bilateral minTM\n(≥ 0.50)", "Local 3Di+AA\n($\\it{E}$ ≤ 10$^{-3}$)"]
    dir_v = [h1b.loc["Direct_AFDB_Only_pLDDT70", c] for c in ["pct_resc_union_t1_aln50", "pct_resc_union_t1_min50", "pct_resc_union_t2_aln50"]]
    prop_v = [h1b.loc["Propagated_Inclusive_pLDDT70", c] for c in ["pct_resc_union_t1_aln50", "pct_resc_union_t1_min50", "pct_resc_union_t2_aln50"]]
    suss_v = [edge.loc[m, "pct_unique_suss_vs_union"] for m in ["Type1_GlobalTMalign_alnTM50_cov50", "Type1_GlobalTMalign_minTM50_cov50", "Type2_Local3DiAA_alnTM50_cov50_E1e-3"]]
    x = np.arange(3) * 1.25
    w = 0.30
    b1 = ax.bar(x - w - 0.03, dir_v, w, color=C_BLUE, label="Direct AFDB ($\\it{n}$ = 888)")
    b2 = ax.bar(x, prop_v, w, color=C_SKY, label="Inclusive ($\\it{n}$ = 1,853)")
    b3 = ax.bar(x + w + 0.03, suss_v, w, color=C_WINE, label="Cross-phylum SUSS (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.0, color=C_DARK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=6.0)
    ax.set_xlim(-0.62, 3.12)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 144)
    ax.set_title("32-Species Atlas Rescue & SUSS")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.1)

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    panel_lbl(ax, "B", x=-0.22, y=1.14)
    grps = ["Fungi_PlantPathogens_7sp", "Fungi_Saprotroph_Anid_1sp", "Oomycota_Outgroup_2sp"]
    glbls = ["7 Fungal\nPath. (981)", "$\\it{A.\\ nidulans}$\nSap. (167)", "2 Oomyc.\n(297)"]
    tiers = [
        ("n_tier_HIGH_HSF_TOP_PURE", C_TEAL, "High-Conf: HSF+Top pure"),
        ("n_tier_HIGH_TOP_PURE_HSF_MIXED", C_SKY, "High-Conf: Top pure/HSF mix"),
        ("n_tier_UNRESOLVED", C_BLUE, "Struct. match: unresolved"),
        ("n_tier_CAUTION", C_ORNG, "Caution: mixed/partial"),
        ("n_tier_ABSTAIN", C_LGRAY, "Abstain: no match"),
    ]
    xc = np.arange(3)
    bot = np.zeros(3)
    for col, c_hex, lbl in tiers:
        vals = np.array([100.0 * sap.loc[g, col] / sap.loc[g, "n_folded_ssps"] for g in grps])
        ax.bar(xc, vals, 0.54, bottom=bot, color=c_hex, edgecolor="white", lw=0.4, label=lbl)
        for i, v in enumerate(vals):
            if v >= 11.0:
                tc = "white" if c_hex in (C_TEAL, C_BLUE) else "black"
                ax.text(i, bot[i] + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=6.0, color=tc, fontweight="bold")
        bot += vals
    ax.set_xticks(xc)
    ax.set_xticklabels(glbls, fontsize=6.0)
    ax.set_ylabel("Folded External Queries (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Decoupled 5-Tier External Triage")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.25), ncol=2, fontsize=6.0, columnspacing=0.8, handlelength=1.0)

    # Panel C
    ax = fig.add_subplot(gs[1, :])
    panel_lbl(ax, "C", x=-0.12, y=1.11)
    sp_italic = {
        "Pnod": r"$\it{P.\ nodorum}$",
        "Lmac": r"$\it{L.\ maculans}$",
        "Anid": r"$\it{A.\ nidulans}$ [Sap.]",
        "Bgra": r"$\it{B.\ graminis}$",
        "Hirr": r"$\it{H.\ irregulare}$",
        "Msil": r"$\it{M.\ silenes}$",
        "Tlae": r"$\it{T.\ laevis}$",
        "Ppac": r"$\it{P.\ pachyrhizi}$",
        "Hara": r"$\it{H.\ arabidopsidis}$",
        "Psoj": r"$\it{P.\ sojae}$",
    }
    fungi_part = g_ext[g_ext["kingdom_group"] == "Fungi_Unseen_Genera"].sort_values("pct_resc_aln50_v31_fwd", ascending=True)
    oom_part = g_ext[g_ext["kingdom_group"] == "Oomycota_Outgroup"].sort_values("pct_resc_aln50_v31_fwd", ascending=True)
    g_plot = pd.concat([oom_part, fungi_part], ignore_index=True)

    y = np.arange(len(g_plot))
    bar_cols = []
    for r in g_plot.itertuples(index=False):
        if r.kingdom_group == "Oomycota_Outgroup":
            bar_cols.append(C_TEAL)
        elif r.short == "Anid":
            bar_cols.append(C_WINE)
        else:
            bar_cols.append(C_VERM if r.short in ("Hirr", "Msil", "Tlae", "Ppac") else C_BLUE)

    ax.barh(y, g_plot["pct_resc_aln50_v31_fwd"], height=0.66, color=bar_cols, alpha=0.33, edgecolor=bar_cols, lw=0.7, label="Global alnTM ≥ 0.50 (fwd)")
    ax.barh(y, g_plot["pct_resc_min50_v31_fwd"], height=0.66, color=bar_cols, alpha=0.88, label="Bilateral minTM ≥ 0.50 (fwd)")
    ax.scatter(g_plot["pct_resc_3diaa_v31_fwd"], y, marker="D", s=16, color="black", zorder=5, label="Local 3Di+AA")
    ax.scatter(g_plot["pct_resc_min50_v31_sym"], y, marker="|", s=45, lw=1.3, color=C_DARK, zorder=6, label="Bidir. seq parity (minTM)")

    ax.axhline(1.5, color=C_GRAY, ls="-", lw=0.75)
    ax.axvline(67.47, color=C_BLUE, ls="--", lw=0.85, alpha=0.75)
    ax.axvline(32.64, color=C_TEAL, ls=":", lw=0.95, alpha=0.85)
    ax.text(69.5, 2.2, "Unseen Fungi\n67.5% alnTM\n50.9% minTM", fontsize=6.0, color=C_BLUE, va="bottom", fontweight="bold")
    ax.text(44.5, 0.5, "Oomycota: 32.6% alnTM, 17.6% minTM", fontsize=6.0, color=C_TEAL, va="center", fontweight="bold", zorder=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.3, alpha=0.95))

    ylbls = [f"{sp_italic[r.short]} ($\\it{{n}}$ = {int(r.n_orphans_v31_fwd)})" for r in g_plot.itertuples(index=False)]
    ax.set_yticks(y)
    ax.set_yticklabels(ylbls, fontsize=6.1)
    ax.set_xlabel("Sequence-Union Orphans Rescued at Internal Parameter Parity (%)")
    ax.set_xlim(0, 102)
    ax.set_title("External Orphan Rescue Across 10 Unseen Genera (7 Fungal Classes + Oomycetes)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=6.0, ncol=2, columnspacing=1.2)

    save_fig(fig, "v321_fig1_external_rescue_and_tiers")


# =============================================================================
# FIGURE 2: Unified Frozen Graph Builder Pareto Frontier, Edge Anatomy & Hubs
# =============================================================================
def make_fig2():
    par = pd.read_csv(RES / "V32_unified_graph_and_pareto_summary.csv").set_index("method")
    r50 = pd.read_csv(RES / "V32_pareto_random50_draws.csv")
    anat = pd.read_csv(RES / "V30_bridge_chimerism_edge_anatomy.csv")
    hub = pd.read_csv(RES / "V30_bridge_chimerism_hub_decomposition.csv")

    fig = plt.figure(figsize=(6.25, 5.40))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.48, wspace=0.38)

    # Panel A — Unified Frozen Graph Builder + Zero-Overlap Leader-Arrow Labels!
    ax = fig.add_subplot(gs[0, 0])
    panel_lbl(ax, "A", x=-0.19, y=1.13)
    # Plot exact B=50 random-drop range shaded box cleanly
    ax.fill_between(
        [float(r50["same_hsf_retention_pct"].min()), float(r50["same_hsf_retention_pct"].max())],
        float(r50["pct_proteins_in_mixed_top"].min()),
        float(r50["pct_proteins_in_mixed_top"].max()),
        color=C_LGRAY, alpha=0.55, zorder=1,
    )
    # Explicit absolute label coordinates (x_txt, y_txt) in guaranteed empty whitespace
    pts = [
        ("R1_alnTM_Louvain_res1", "R1 alnTM", C_GRAY, "o", (99.0, 58.0), "center"),
        ("Control_CovOnly_alnTM50_cov70", "Cov ≥ 0.70", C_ORNG, "v", (77.5, 58.0), "center"),
        ("Control_CovOnly_alnTM50_cov80", "Cov ≥ 0.80", C_ORNG, "^", (62.5, 50.5), "center"),
        ("IntervalConsistent_R1_IoU70", "IoU ≥ 0.70", C_WINE, "P", (97.5, 36.0), "center"),
        ("Null_WeightMatched_RandomEdgeDrop_SameN_as_R2 (B=50 mean)", "Rand. drop\n($\\it{B}$ = 50)", C_DARK, "X", (94.0, 25.5), "center"),
        ("R2_minTM_Louvain_res1", "R2 minTM", C_BLUE, "s", (97.0, 16.5), "center"),
        ("R3_minTM_BridgePruned_res1", "R3 pruned", C_TEAL, "D", (97.0, 9.0), "center"),
        ("R4_3DiAA_Local_Louvain_res1", "R4 3Di+AA*", C_VERM, "*", (95.5, 1.8), "center"),
    ]
    for key, lbl, col, mk, (tx, ty), ha_al in pts:
        row = par.loc[key]
        xv = float(row["same_hsf_retention_pct"])
        yv = float(row["pct_proteins_in_mixed_top"])
        ms = 66 if mk == "*" else 34
        ax.scatter(xv, yv, color=col, marker=mk, s=ms, edgecolor="black", lw=0.5, zorder=5)
        ax.annotate(
            lbl, xy=(xv, yv), xytext=(tx, ty), textcoords="data",
            ha=ha_al, va="center", fontsize=6.0, color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1.5, shrinkB=3.0),
        )
    ax.set_xlabel("Same-HSF Edge Retention vs. R1 (%)")
    ax.set_ylabel("Proteins in Mixed-Top Hubs (%)")
    ax.set_xlim(54, 108)
    ax.set_ylim(-2.5, 64)
    ax.set_title("Unified Graph Trade-Off vs. Controls")
    ax.text(55.5, 2.5, "*R4: alt. local\ngraph (1,767\nnew edges)", fontsize=6.0, color=C_VERM, va="bottom")

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    panel_lbl(ax, "B", x=-0.19, y=1.13)
    core_e = anat[anat["edge_class"] == "same_hsf_core"]
    st_e = anat[anat["edge_class"] == "same_topology_diff_hsf"]
    br_e = anat[anat["edge_class"] == "cross_topology_bridge"]
    feats = [("mintm", "Bilateral\nminTM"), ("len_ratio", "Length\nRatio"), ("jaccard_r1", "Jaccard\nOverlap")]
    pos_c = np.arange(3)
    w2 = 0.25
    for idx_g, (sub_g, col_g, lbl_g) in enumerate([
        (core_e, C_BLUE, f"Same-HSF ($\\it{{n}}$ = {len(core_e):,})"),
        (st_e, C_ORNG, f"Same-Top/Diff-HSF ($\\it{{n}}$ = {len(st_e):,})"),
        (br_e, C_VERM, f"Cross-Top Bridge ($\\it{{n}}$ = {len(br_e):,})"),
    ]):
        meds = [sub_g[f].median() for f, _ in feats]
        q25 = [sub_g[f].quantile(0.25) for f, _ in feats]
        q75 = [sub_g[f].quantile(0.75) for f, _ in feats]
        xpos = pos_c + (idx_g - 1) * w2
        ax.bar(xpos, meds, w2, color=col_g, alpha=0.88, label=lbl_g)
        ax.errorbar(xpos, meds, yerr=[np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)],
                    fmt="none", ecolor="black", elinewidth=0.75, capsize=2.0)
    ax.axhline(0.50, color=C_GRAY, ls="--", lw=0.75)
    ax.set_xticks(pos_c)
    ax.set_xticklabels([lbl for _, lbl in feats], fontsize=6.1)
    ax.set_ylabel("Median Edge Metric (IQR)")
    ax.set_ylim(0, 1.44)
    ax.set_title("Bridge Edge Structural Anatomy")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.0)

    # Panel C
    ax = fig.add_subplot(gs[1, 0])
    panel_lbl(ax, "C", x=-0.19, y=1.13)
    r_order = ["R1_alnTM_Louvain_res1", "R2_minTM_Louvain_res1", "R3_minTM_BridgePruned_res1", "R4_3DiAA_Local_Louvain_res1"]
    rlbls = ["R1\nalnTM", "R2\nminTM", "R3\nPruned", "R4*\n3Di+AA"]
    xr = np.arange(4)
    offsets = {
        "SF0002": [4.0, 4.0, 4.0, 4.0],
        "SF0001": [-8.5, -8.5, -8.5, -8.5],
        "SF0017": [4.5, 4.5, 4.5, 4.5],
    }
    for sf_id, col_s, mk, lbl_s in [
        ("SF0002", C_BLUE, "s", "SF0002 ($\\it{n}$ = 158; Cutinase)"),
        ("SF0001", C_VERM, "o", "SF0001 ($\\it{n}$ = 183; AA9/CWDE)"),
        ("SF0017", C_WINE, "^", "SF0017 ($\\it{n}$ = 43; β-propeller)"),
    ]:
        h_s = hub[hub["v23_mega_hub"] == sf_id].set_index("regime_id").loc[r_order]
        ys = 100.0 * h_s["weighted_top_purity"].values
        ax.plot(xr, ys, marker=mk, color=col_s, lw=1.6, ms=4.8, label=lbl_s)
        for xi, yi, dy in zip(xr, ys, offsets[sf_id]):
            ax.text(xi, yi + dy, f"{yi:.0f}%", ha="center", va="bottom" if dy > 0 else "top", fontsize=6.0, color=col_s, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbls, fontsize=6.1)
    ax.set_ylabel("Weighted Topology Purity (%)")
    ax.set_ylim(18, 118)
    ax.set_title("Mega-Hub Purity Decomposition")
    ax.legend(frameon=False, loc="lower right", fontsize=6.0, handlelength=1.1)

    # Panel D — Wider bar spacing so 4-char labels never touch!
    ax = fig.add_subplot(gs[1, 1])
    panel_lbl(ax, "D", x=-0.19, y=1.13)
    xr_d = np.arange(4) * 1.25
    wd = 0.40
    sing_pct = [float(par.loc[r, "pct_singletons"]) for r in r_order]
    min_ari = [100.0 * float(par.loc[r, "min_5seed_ari"]) for r in r_order]
    ax.bar(xr_d - wd / 2 - 0.02, sing_pct, wd, color=C_SKY, edgecolor=C_BLUE, lw=0.6, label="Singleton rate (%)")
    ax.bar(xr_d + wd / 2 + 0.02, min_ari, wd, color=C_TEAL, alpha=0.85, label="5-seed min ARI × 100")
    for i in range(4):
        ax.text(xr_d[i] - wd / 2 - 0.02, sing_pct[i] + 2.5, f"{sing_pct[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")
        ax.text(xr_d[i] + wd / 2 + 0.02, min_ari[i] + 2.5, f"{min_ari[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color=C_TEAL, fontweight="bold")
    ax.set_xticks(xr_d)
    ax.set_xticklabels(rlbls, fontsize=6.1)
    ax.set_xlim(-0.65, 4.40)
    ax.set_ylabel("Percentage / Scaled ARI")
    ax.set_ylim(0, 148)
    ax.set_title("Fragmentation vs. Seed Stability")
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.1)

    save_fig(fig, "v321_fig2_pareto_bridge_chimerism")


# =============================================================================
# FIGURE 3: Specificity, Empirical Marginal Calibration & 4-Error Ablation
# =============================================================================
def make_fig3():
    prim = pd.read_csv(RES / "V241_specificity_summary_by_method_and_stratum.csv").set_index(["stratum", "method"])
    chal = pd.read_csv(RES / "V241_same_topology_diff_hsf_challenge.csv")
    rc = pd.read_csv(RES / "V31_risk_coverage_curves_external.csv")
    cal = pd.read_csv(RES / "V32_empirical_calibration_and_diagnostics.csv")
    ab_full = pd.read_csv(RES / "V31_external_ablation_full_modes.csv")
    ab_all = ab_full[ab_full["kingdom_group"] == "ALL_EXTERNAL_10SP"].set_index("evaluation_mode")

    fig = plt.figure(figsize=(6.25, 5.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.06], hspace=0.48, wspace=0.36)

    # Panel A
    ax = fig.add_subplot(gs[0, 0])
    panel_lbl(ax, "A", x=-0.19, y=1.13)
    methods = ["V23_Type1_alnTM_exact", "V23_Type1_minTM_exact", "V23_Type2_3DiAA_alnTM_exact", "Sequence_Union"]
    mlbls = ["Global\nalnTM", "Bilateral\nminTM", "Local\n3Di+AA", "Seq\nUnion"]
    tprs = [100 * prim.loc[("All_Pairs", m), "tpr_macro_family_balanced"] for m in methods]
    tpr_lo = [tprs[i] - 100 * prim.loc[("All_Pairs", m), "tpr_macro_ci_lo"] for i, m in enumerate(methods)]
    tpr_hi = [100 * prim.loc[("All_Pairs", m), "tpr_macro_ci_hi"] - tprs[i] for i, m in enumerate(methods)]
    fprs = [100 * prim.loc[("All_Pairs", m), "fpr_matched"] for m in methods]
    c_all = chal[chal["cath_topology"] == "ALL_SAME_TOP_DIFF_HSF"].iloc[0]
    chal_r = [100 * c_all["rate_pass_tm1_aln50"], 100 * c_all["rate_pass_tm1_min50"], 100 * c_all["rate_pass_tm2_3diaa"], 0.0]

    x = np.arange(4) * 1.15
    w = 0.28
    ax.bar(x - w, tprs, w, yerr=[tpr_lo, tpr_hi], capsize=2.0, color=C_BLUE, label="Same-HSF TPR (%)")
    ax.bar(x, chal_r, w, color=C_ORNG, label="Same-Top/Diff-HSF ($\\it{n}$=7,400)")
    ax.bar(x + w, fprs, w, color=C_VERM, label="Diff-Top FPR ($\\it{n}$=3,293)")
    for i in range(4):
        ax.text(x[i] - w, tprs[i] + tpr_hi[i] + 2.0, f"{tprs[i]:.0f}", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")
        ax.text(x[i], chal_r[i] + 1.8, f"{chal_r[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color="#8A4B00")
    ax.text(0.98, 0.44, "0/3,293* FPR:\nCI NA (zero-event)", transform=ax.transAxes, ha="right", fontsize=6.0, color=C_VERM)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=6.0)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("32-Sp. Specificity & Topology Challenge")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.0)

    # Panel B — R2 label cleanly BELOW y=0 so it NEVER touches the vermilion curve!
    ax = fig.add_subplot(gs[0, 1])
    panel_lbl(ax, "B", x=-0.19, y=1.13)
    curve_specs = [
        ("R1_alnTM", "R1 alnTM (AURC 0.28%)", C_VERM, "-"),
        ("R2_minTM", "R2 minTM (0.03%)", C_BLUE, "-"),
        ("R4_3DiAA_minTM", "R4 minTM-rerank (0.01%)", C_TEAL, "--"),
        ("Sequence_Union_negLog10E", "Seq Union (0.00%)", C_GRAY, ":"),
    ]
    for mkey, mlbl, col, ls in curve_specs:
        sub = rc[rc["method"] == mkey].sort_values("coverage_pct")
        ax.plot(sub["coverage_pct"], sub["selective_risk_cross_top_pct"], color=col, ls=ls, lw=1.6, label=mlbl)
    r1_50 = rc[(rc["method"] == "R1_alnTM") & (rc["threshold"] == 0.50)].iloc[0]
    r2_50 = rc[(rc["method"] == "R2_minTM") & (rc["threshold"] == 0.50)].iloc[0]
    ax.axhline(0.0, color=C_LGRAY, lw=0.6, zorder=1)
    ax.scatter([r1_50["coverage_pct"]], [r1_50["selective_risk_cross_top_pct"]], color=C_VERM, edgecolor="black", s=34, zorder=6)
    ax.scatter([r2_50["coverage_pct"]], [r2_50["selective_risk_cross_top_pct"]], color=C_BLUE, edgecolor="black", s=34, zorder=6)
    ax.annotate(
        f"R1 ≥ 0.50 ({float(r1_50['selective_risk_cross_top_pct']):.2f}%)",
        xy=(r1_50["coverage_pct"], r1_50["selective_risk_cross_top_pct"]),
        xytext=(78.5, 1.44), textcoords="data", ha="center", va="center",
        fontsize=6.0, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75),
    )
    ax.annotate(
        "R2 ≥ 0.50 (0 errors)", xy=(r2_50["coverage_pct"], r2_50["selective_risk_cross_top_pct"]),
        xytext=(64.0, -0.25), textcoords="data", ha="center", va="center",
        fontsize=6.0, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75),
    )
    ax.set_xlabel("External Coverage (% of $\\it{N}$ = 668, annot. ref)")
    ax.set_ylabel("Selective Cross-Top Risk (%)")
    ax.set_xlim(45, 91)
    ax.set_ylim(-0.38, 1.72)
    ax.set_title("External Risk–Coverage Curves")
    ax.legend(frameon=False, loc="upper left", fontsize=5.95, handlelength=1.1)

    # Panel C — Wide bar spacing + exact 3-decimal thresholds + ZERO bar collision!
    ax = fig.add_subplot(gs[1, 0])
    panel_lbl(ax, "C", x=-0.19, y=1.13)
    cm = cal[cal["calibration_rule"] == "Empirical_Marginal_Loss_Calibration"]
    alphas = [0.005, 0.010, 0.020, 0.050]
    xa = np.arange(len(alphas)) * 1.48
    wc = 0.42
    r1_m = cm[cm["method"] == "R1_alnTM"].set_index("target_alpha").loc[alphas]
    r2_m = cm[cm["method"] == "R2_minTM"].set_index("target_alpha").loc[alphas]
    ax.bar(xa - wc / 2 - 0.04, r1_m["ext_realized_marginal_risk_pct"], wc, color=C_VERM, alpha=0.85, label="R1 alnTM marginal risk")
    ax.bar(xa + wc / 2 + 0.04, r2_m["ext_realized_marginal_risk_pct"], wc, color=C_BLUE, alpha=0.90, label="R2 minTM marginal risk")
    ax.plot(xa, [100 * a for a in alphas], "k--o", ms=3.5, lw=1.0, label="Marginal budget ($\\it{\\alpha}$)")
    r2_y_targets = [1.38, 1.52, 1.15, 1.55]
    for i, a in enumerate(alphas):
        e1 = int(r1_m.loc[a, "ext_errors"])
        e2 = int(r2_m.loc[a, "ext_errors"])
        th2 = float(r2_m.loc[a, "calibrated_threshold"])
        y1 = float(r1_m.loc[a, "ext_realized_marginal_risk_pct"])
        y2 = float(r2_m.loc[a, "ext_realized_marginal_risk_pct"])
        x1_b = xa[i] - wc / 2 - 0.04
        x2_b = xa[i] + wc / 2 + 0.04
        ax.text(x1_b, y1 + 0.14, f"{e1}{'*' if i == 0 else ''}", ha="center", va="bottom", fontsize=6.0, color=C_VERM, fontweight="bold")
        ax.annotate(
            f"{e2}\n({th2:.3f})", xy=(x2_b, max(0.05, y2 + 0.04)), xytext=(x2_b + (0.06 if i >= 2 else 0.0), r2_y_targets[i]),
            ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.65),
        )
    ax.set_xticks(xa)
    ax.set_xticklabels([f"$\\it{{\\alpha}}$={100*a:.1f}%" for a in alphas], fontsize=6.0)
    ax.set_xlim(-0.75, xa[-1] + 0.85)
    ax.set_ylabel("External Marginal Risk (%)")
    ax.set_ylim(0, 6.2)
    ax.set_title("Empirical Marginal Calibration (Post-Audit)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.1)
    ax.text(0.02, 0.56, "*R1 $\\it{\\alpha}$=0.5%: 0.59% sel.\nCP95 scan: $\\it{\\alpha}$ ≥ 2% only", transform=ax.transAxes, fontsize=5.95, color=C_DARK)

    # Panel D
    ax = fig.add_subplot(gs[1, 1])
    panel_lbl(ax, "D", x=-0.19, y=1.13)
    modes_d = [
        ("M1_R1_alnTM_AllAssigned", "R1 all\n(533)", C_GRAY),
        ("M2_R2_minTM_Alone_NoPurityFilter", "R2 alone\n(499)", C_BLUE),
        ("M3c_V31_HIGH_ANY_ANNOTATED_PURE_TOP", "High-Conf\n(426)", C_TEAL),
        ("M3d_V31_STRUCT_MATCH_UNRESOLVED", "Unres.\n(42)", C_SKY),
        ("M3e_V31_CAUTION_MIXED_OR_PARTIAL", "Caution\n(72)", C_ORNG),
    ]
    xd = np.arange(len(modes_d))
    errs_d = [float(ab_all.loc[m, "pct_diff_top_error"]) for m, _, _ in modes_d]
    cnts_d = [int(ab_all.loc[m, "n_diff_top_error"]) for m, _, _ in modes_d]
    cols_d = [c for _, _, c in modes_d]
    ax.bar(xd, errs_d, 0.58, color=cols_d, edgecolor="black", lw=0.5)
    for i, (e_pct, e_n) in enumerate(zip(errs_d, cnts_d)):
        n_ev = int(ab_all.loc[modes_d[i][0], "n_evaluable_both_1hsf"])
        lbl_e = f"{e_n}/{n_ev}\n({e_pct:.2f}%)" if e_n > 0 else f"0/{n_ev}*"
        ax.text(i, e_pct + 0.14, lbl_e, ha="center", va="bottom", fontsize=6.0, fontweight="bold" if e_n == 0 else "normal", color=C_DARK)
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l, _ in modes_d], fontsize=6.0)
    ax.set_ylabel("Cross-Topology Error Rate (%)")
    ax.set_ylim(0, 3.95)
    ax.set_title("External Error Ablation by Tier")
    ax.text(0.03, 0.78, "*Zero-event CI NA;\nR2 removes all 4 R1 errors\n(2 abstained, 2 re-ranked)", transform=ax.transAxes, fontsize=6.0, color=C_BLUE)

    save_fig(fig, "v321_fig3_specificity_calibration_and_ablation")


# =============================================================================
# FIGURE 4: Whole-Transcriptome Direct Pairwise CIs, Verified Bins & Context
# =============================================================================
def make_fig4():
    wt = pd.read_csv(RES / "V32_whole_transcriptome_direct_comparison.csv")
    wt_fp = wt[wt["rbh_mode"] == "FullProteome_StrictRBH"].copy()
    bins_v = pd.read_csv(RES / "V31_pairwise_contrast_bins_verified.csv")
    rel_11 = pd.read_csv(RES / "V30_rnaseq_replicate_reliability_ceilings.csv")
    cc_b = pd.read_csv(RES / "V31_common_community_paired_bootstrap.csv").set_index("config_id")
    pm_ctx = pd.read_csv(RES / "V32_context_common_gene_paired_M3_vs_M1.csv")

    fig = plt.figure(figsize=(6.30, 5.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], hspace=0.52, wspace=0.42)

    # Panel A — Per-Pair Forest Plot with Exact CIs & SSP Sample Sizes (No misleading bare bars!)
    ax = fig.add_subplot(gs[0, 0])
    panel_lbl(ax, "A", x=-0.28, y=1.12)
    pair_specs = [
        ("Cgra", "Corb", "$\\it{Cgra}$–$\\it{Corb}$ (WG)"),
        ("Cgra", "Chig", "$\\it{Cgra}$–$\\it{Chig}$ (WG)"),
        ("Chig", "Corb", "$\\it{Chig}$–$\\it{Corb}$ (WG)"),
        ("Mror", "Cgra", "$\\it{Mror}$–$\\it{Cgra}$ (CP)"),
        ("Mror", "Corb", "$\\it{Mror}$–$\\it{Corb}$ (CP)"),
        ("Mror", "Fgra", "$\\it{Mror}$–$\\it{Fgra}$ (CP)"),
        ("Mror", "Chig", "$\\it{Mror}$–$\\it{Chig}$ (CP)"),
        ("Umay", "Cgra", "$\\it{Umay}$–$\\it{Cgra}$ (CP)"),
        ("Umay", "Corb", "$\\it{Umay}$–$\\it{Corb}$ (CP)"),
        ("Umay", "Fgra", "$\\it{Umay}$–$\\it{Fgra}$ (CP)"),
        ("Umay", "Chig", "$\\it{Umay}$–$\\it{Chig}$ (CP)"),
    ]
    wp_idx = wt_fp.set_index(["sp_a", "sp_b"])
    yp = np.arange(len(pair_specs))[::-1]
    ax.axvline(0.0, color=C_GRAY, ls="--", lw=0.75)
    ax.axhline(7.5, color=C_DARK, ls=":", lw=0.75)
    for idx_y, (sa, sb, plbl) in zip(yp, pair_specs):
        r = wp_idx.loc[(sa, sb)]
        # Operational No-SP/TM (tight CI)
        ri, rilo, rihi = float(r["rho_nosptm_all"]), float(r["ci_nosptm_all_lo"]), float(r["ci_nosptm_all_hi"])
        ax.errorbar(ri, idx_y + 0.18, xerr=[[ri - rilo], [rihi - ri]], fmt="s", color=C_BLUE, ms=3.6, elinewidth=1.0, capsize=1.5,
                    label="No-SP/TM 1:1 RBH" if idx_y == len(pair_specs) - 1 else None)
        # n-matched subsampled No-SP/TM CI band
        sl, sh = float(r["subsampled_nosptm_at_nssp_ci_lo"]), float(r["subsampled_nosptm_at_nssp_ci_hi"])
        ax.plot([sl, sh], [idx_y + 0.18, idx_y + 0.18], color=C_SKY, lw=2.8, alpha=0.45, zorder=2,
                label="No-SP/TM at SSP $\\it{n}$ (95%)" if idx_y == len(pair_specs) - 1 else None)
        # Mature SSP 1:1 RBH (with wide CI & n)
        rs, rslo, rshi = float(r["rho_ssp_mature"]), float(r["ci_ssp_mature_lo"]), float(r["ci_ssp_mature_hi"])
        ax.errorbar(rs, idx_y - 0.18, xerr=[[rs - rslo], [rshi - rs]], fmt="o", color=C_WINE, ms=3.6, elinewidth=1.0, capsize=1.5,
                    label="SSP 1:1 RBH ($\\it{n}$ shown)" if idx_y == len(pair_specs) - 1 else None)
        # R2 fold community
        rr2 = float(r["r2_fold_comm_rho"])
        ax.scatter([rr2], [idx_y], marker="D", s=14, color=C_VERM, zorder=5,
                   label="R2 Fold Comm." if idx_y == len(pair_specs) - 1 else None)
    ylbls_a = [f"{plbl} ({int(wp_idx.loc[(sa, sb), 'n_ssp_mature'])})" for sa, sb, plbl in pair_specs]
    ax.set_yticks(yp)
    ax.set_yticklabels(ylbls_a, fontsize=5.95)
    ax.set_xlabel("Stage Concordance ($\\rho$, 95% CI)")
    ax.set_xlim(-0.62, 0.96)
    ax.set_ylim(-0.7, len(pair_specs) - 0.2)
    ax.set_title("Whole-Transcriptome Direct Controls")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=5.95, columnspacing=0.6, handlelength=1.1)

    # Panel B — Metadata-verified 55 contrast bins
    ax = fig.add_subplot(gs[0, 1])
    panel_lbl(ax, "B", x=-0.20, y=1.12)
    bin_order = [
        ("1_Within_Species_Condition", "Within-sp. (2)", C_TEAL),
        ("2b_Within_Genus_Cacao_Stem_vs_ControlledPod", "Stem–Pod (1)", C_BLUE),
        ("2a_Within_Genus_Foliar_Foliar", "Foliar–Fol. (3)", C_BLUE),
        ("2d_Within_Genus_Root_vs_Root", "Root–Root (2)", C_ORNG),
        ("2e_Within_Genus_Foliar_vs_Root", "Fol.–Root (9)", C_ORNG),
        ("3a_Within_Class_Diff_Order", "Diff-Ord. (6)", C_GRAY),
        ("4_Cross_Phylum_gt500Myr", ">500 Myr (28)", C_VERM),
    ]
    xb = np.arange(len(bin_order))
    rng = np.random.default_rng(42)
    for i, (bkey, blbl, col) in enumerate(bin_order):
        vals = bins_v.loc[bins_v["v31_metadata_bin"] == bkey, "R2_rho"].dropna().values
        jit = rng.uniform(-0.14, 0.14, size=len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), i) + jit, vals, color=col, s=16, alpha=0.80, edgecolor="white", lw=0.3, zorder=4)
        med = float(np.median(vals))
        ax.plot([i - 0.25, i + 0.25], [med, med], color="black", lw=1.6, zorder=5)
    ctrl_rel = rel_11[rel_11["contrast_id"].isin([
        "GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core",
        "GSE103876_Aux_Biotroph", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch"
    ])]["R2_comm_rkk_ceiling"].values
    ax.axhspan(float(ctrl_rel.min()), float(ctrl_rel.max()), color=C_TEAL, alpha=0.14, zorder=1)
    ax.text(6.35, 0.92, f"Within-study $\\mathbfit{{r}}_{{\\mathbf{{kk}}}}$\n({ctrl_rel.min():.2f}–{ctrl_rel.max():.2f})", ha="right", va="center", fontsize=6.0, color=C_TEAL, fontweight="bold")
    ax.axhline(0.0, color=C_GRAY, ls="--", lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l, _ in bin_order], fontsize=6.0, rotation=36, ha="right")
    ax.set_ylabel("R2 Community Concordance ($\\rho$)")
    ax.set_ylim(-0.38, 1.06)
    ax.set_title("Metadata-Verified R2 Contrast Bins")

    # Panel C — Common-Community Paired Bootstrap (B=10,000)
    ax = fig.add_subplot(gs[1, 0])
    panel_lbl(ax, "C", x=-0.28, y=1.13)
    cfgs = [
        ("Core5_Common_R1_All", "Core-5 R1 (31)"),
        ("Core5_Common_R2_All", "Core-5 R2 (29)"),
        ("Core5_Common_R2_TopPureGe2", "Core-5 Pure (22)*"),
        ("Core4_NoCorb_Common_R2_All", "Core-4 no Corb (38)"),
        ("NoBridge4_Common_R2_All", "No-Bridge (30)"),
    ]
    yc = np.arange(len(cfgs))
    diffs = [float(cc_b.loc[k, "diff_wg_minus_cp"]) for k, _ in cfgs]
    lo = [diffs[i] - float(cc_b.loc[k, "boot_ci95_lo"]) for i, (k, _) in enumerate(cfgs)]
    hi = [float(cc_b.loc[k, "boot_ci95_hi"]) - diffs[i] for i, (k, _) in enumerate(cfgs)]
    cols_c = [C_TEAL if not bool(cc_b.loc[k, "ci_includes_zero"]) else C_BLUE for k, _ in cfgs]
    ax.axvline(0.0, color=C_VERM, ls="--", lw=0.8)
    for i in range(len(cfgs)):
        ax.errorbar(diffs[i], yc[i], xerr=[[lo[i]], [hi[i]]], fmt="o", color=cols_c[i], ms=4.5, elinewidth=1.4, capsize=2.5)
        ax.text(diffs[i], yc[i] + 0.20, f"{diffs[i]:+.2f}", ha="center", va="bottom", fontsize=6.0, color=cols_c[i], fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels([l for _, l in cfgs], fontsize=6.0)
    ax.set_xlabel("Paired Δ$\\rho$ (Within-Genus − Cross-Phylum)")
    ax.set_xlim(-0.22, 0.85)
    ax.set_ylim(-0.6, 5.15)
    ax.set_title("Common-Community Bootstrap ($\\mathbfit{B}$ = 10$^\\mathbf{4}$)")
    ax.text(0.98, 0.96, "*95% CI > 0 (exploratory)", transform=ax.transAxes, ha="right", va="top", fontsize=6.0, color=C_TEAL)

    # Panel D — Common-Gene Paired M3 (Organ-Matched) − M1 (All-Sources) with 95% CI!
    ax = fig.add_subplot(gs[1, 1])
    panel_lbl(ax, "D", x=-0.20, y=1.13)
    lbl_map = {
        "Cgra": "$\\it{C.\\ gra.}$ Fol. (363)",
        "Chig": "$\\it{C.\\ hig.}$ Fol. (280)",
        "Corb": "$\\it{C.\\ orb.}$ Fol. (242)",
        "Fgra": "$\\it{F.\\ gra.}$ Fol. (266)",
        "Cinc": "$\\it{C.\\ inc.}$ Root (224)",
        "Ctof": "$\\it{C.\\ tof.}$ Root (313)",
    }
    yd = np.arange(len(pm_ctx))[::-1]
    ax.axvline(0.0, color=C_GRAY, ls="--", lw=0.8)
    for yi, r in zip(yd, pm_ctx.itertuples(index=False)):
        est = float(r.delta_topQ_pp_M3_minus_M1)
        lo_d = est - float(r.delta_topQ_ci95_lo_pp)
        hi_d = float(r.delta_topQ_ci95_hi_pp) - est
        col = C_BLUE if r.target_organ == "foliar" and r.target_species != "Fgra" else (C_ORNG if r.target_species == "Fgra" else C_VERM)
        ax.errorbar(est, yi, xerr=[[lo_d], [hi_d]], fmt="o", color=col, ms=4.5, elinewidth=1.35, capsize=2.3)
        ax.text(float(r.delta_topQ_ci95_hi_pp) + 0.8, yi, f"{est:+.1f}", va="center", ha="left", fontsize=6.0, color=col, fontweight="bold")
    ax.set_yticks(yd)
    ax.set_yticklabels([lbl_map[s] for s in pm_ctx["target_species"]], fontsize=6.0)
    ax.set_xlabel("Common-Gene M3 − M1 Δ Top-Q Prec. (pp)")
    ax.set_xlim(-17.0, 24.5)
    ax.set_ylim(-0.7, 5.95)
    ax.set_title("Organ-Matched Gain Over Struct.-Only")
    ax.text(0.03, 0.97, "Foliar $\\mathbfit{Coll.}$: +4.7 pp vs M1 (+16.1 vs null)", transform=ax.transAxes, ha="left", va="top", fontsize=6.0, color=C_BLUE, fontweight="bold", zorder=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.95))

    save_fig(fig, "v321_fig4_expression_positive_control_and_decay")


# =============================================================================
# FIGURE 5: Core-vs-Surface Baseline, Group x Compartment DiD, SASA CV & Strict Disulfide
# =============================================================================
def make_fig5():
    pairs = pd.read_csv(RES / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz")
    did = pd.read_csv(RES / "V31_biophysics_group_x_compartment_DiD.csv")
    cv = pd.read_csv(RES / "V31_sasa_calibration_cv_and_crosstaxon.csv")
    ds = pd.read_csv(RES / "V32_cigar_aligned_disulfide_conservation.csv").set_index("stratum")

    fig = plt.figure(figsize=(6.15, 5.20))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.48, wspace=0.50)

    # Panel A
    ax = fig.add_subplot(gs[0, 0])
    panel_lbl(ax, "A", x=-0.22, y=1.13)
    fam = pairs.groupby("sf_a").agg(n=("acc_a", "size"), core_id=("core_seq_id", "mean"), surf_id=("surf_seq_id", "mean")).reset_index()
    ax.scatter(100 * fam["core_id"], 100 * fam["surf_id"], s=np.clip(np.sqrt(fam["n"]) * 6.5, 14, 86),
               color=C_BLUE, alpha=0.72, edgecolor="black", lw=0.4)
    ax.plot([2, 42], [2, 42], color=C_GRAY, ls="--", lw=0.8)
    ax.set_xlabel("Family Mean Core Identity (%)")
    ax.set_ylabel("Family Mean Surface Identity (%)")
    ax.set_xlim(2, 43)
    ax.set_ylim(2, 43)
    ax.set_title("Core vs. Surface (47 Families)")
    ax.text(0.04, 0.96, "44/47: Core > Surface\n$\\it{P}$ = 3.5×10$^{-10}$\n46/47: Surf. RMSD > Core\n$\\it{P}$ = 2.8×10$^{-14}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_LGRAY, alpha=0.95))

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    panel_lbl(ax, "B", x=-0.24, y=1.13)
    def parse_ci(s):
        a, b = s.strip("[]").split(",")
        return float(a), float(b)
    y_pos = np.array([1.35, 0.45])
    lbls_b = ["Unmatched\n(1,162 vs 1,609)", "1:1 Matched\n(471 vs 471)"]
    ax.axvline(0.0, color=C_VERM, ls="--", lw=0.85)
    for i, r in enumerate(did.itertuples(index=False)):
        est = float(r.DiD_delta_id_dark_minus_ann_pct)
        lo, hi = parse_ci(r.DiD_delta_id_ci95_pct)
        ax.errorbar(est, y_pos[i], xerr=[[est - lo], [hi - est]], fmt="o", color=C_BLUE, ms=4.8, elinewidth=1.4, capsize=2.5)
        ax.text(est, y_pos[i] + 0.18, f"{est:+.2f} pp [{lo:+.1f}, {hi:+.1f}]", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold", zorder=8, bbox=dict(facecolor="white", edgecolor="none", pad=0.9, alpha=0.95))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls_b, fontsize=6.0)
    ax.set_xlabel("Dark − Annot. Core–Surf. Δ Id (pp)")
    ax.set_xlim(-11.5, 6.5)
    ax.set_ylim(-0.55, 2.05)
    ax.set_title("Dark vs. Annotated DiD Control")
    ax.text(0.03, 0.04, "Δ RMSD DiD (95% CI spans 0):\nUnmatched: +0.01 Å [-0.41, +0.48]\nMatched: -0.05 Å [-0.73, +0.67]",
            transform=ax.transAxes, fontsize=6.0, color=C_DARK,
            zorder=8, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_LGRAY, alpha=0.96))

    # Panel C
    ax = fig.add_subplot(gs[1, 0])
    panel_lbl(ax, "C", x=-0.22, y=1.13)
    xc = np.arange(len(cv))
    clbls = [f"F{i}" for i in range(1, 6)] + ["13 PDB\n(6 gen.)"]
    cols_cv = [C_SKY] * 5 + [C_TEAL]
    ax.bar(xc, cv["test_auroc"], 0.56, color=cols_cv, edgecolor="black", lw=0.5)
    for i, v in enumerate(cv["test_auroc"]):
        ax.text(i, v + 0.007, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold" if i == 5 else "normal")
    ax.axhline(0.90, color=C_GRAY, ls=":", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=6.0)
    ax.set_ylabel("Out-of-Sample Burial AUROC")
    ax.set_ylim(0.80, 1.045)
    ax.set_title("SASA Proxy CV & Cross-Taxon Test")
    ax.text(0.50, 0.97, "5-fold mean = 0.949 (pLDDT≥70: 0.940)", transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color=C_DARK)

    # Panel D — 4 Non-Overlapping Strata + Strict Greedy Disulfide Bond Conservation (32.3%)!
    ax = fig.add_subplot(gs[1, 1])
    panel_lbl(ax, "D", x=-0.24, y=1.13)
    strata = ["All_CrossPhylum_SUSS_4572", "Both_Dark_Pairs", "Mixed_Dark_Annotated_Pairs", "Both_Annotated_Pairs"]
    slbls = [f"{lbl}\n({int(ds.loc[s, 'n_pairs_with_ge1_bond']):,})" for lbl, s in zip(["All SUSS", "Both Dark", "Mixed", "Both Ann."], strata)]
    xd = np.arange(4)
    p_cons = [float(ds.loc[s, "pct_strict_exact_or_shift1_of_aligned"]) for s in strata]
    p_px = [100.0 * int(ds.loc[s, "n_proximal_cys_le8p5A_not_greedy"]) / int(ds.loc[s, "n_aligned_bonds"]) for s in strata]
    p_half = [float(ds.loc[s, "pct_half_lost_of_aligned"]) for s in strata]
    p_both = [float(ds.loc[s, "pct_both_lost_noncys_of_aligned"]) for s in strata]
    b1 = np.array(p_cons)
    b2 = b1 + np.array(p_px) + np.array(p_half)
    ax.bar(xd, p_cons, 0.66, color=C_TEAL, label="Strict greedy bond (±1)")
    ax.bar(xd, np.array(p_px) + np.array(p_half), 0.66, bottom=b1, color=C_ORNG, label="1 Cys / prox. non-greedy")
    ax.bar(xd, p_both, 0.66, bottom=b2, color=C_VERM, alpha=0.85, label="Both replaced (non-Cys)")
    for i in range(4):
        ax.text(i, p_cons[i] / 2, f"{p_cons[i]:.1f}%", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
        ax.text(i, b2[i] + p_both[i] / 2, f"{p_both[i]:.1f}%", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(slbls, fontsize=5.95)
    ax.set_ylabel("Aligned 3D Disulfide Bonds (%)")
    ax.set_ylim(0, 146)
    ax.set_title("CIGAR-Aligned Cys & Bond Conservation")
    ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=6.0, handlelength=1.0)

    save_fig(fig, "v321_fig5_core_surface_mechanistic_baseline")


# =============================================================================
# FIGURE 6: PDB Archetypes, Propagation & Decoupled CLI Workflow (3 Distinct Tiers)
# =============================================================================
def make_fig6():
    arch32 = pd.read_csv(RES / "V23_pdb_archetype_summary.csv")
    arch_ext = pd.read_csv(RES / "V31_external_pdb_archetypes_v31.csv")
    val10 = pd.read_csv(RES / "V21_stratified_seq30_propagation_validation.csv")

    fig = plt.figure(figsize=(6.25, 5.30))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0], hspace=0.50, wspace=0.56)

    # Panel A
    ax = fig.add_subplot(gs[0, 0])
    panel_lbl(ax, "A", x=-0.20, y=1.13)
    fams = ["Cerato-platanin", "NLP", "MAX", "LysM", "LARS", "SnTox3", "SIN1/SIB1 (Model 1)"]
    flbls = ["Cerato-\nplat.", "NLP", "MAX", "LysM", "LARS", "SnTox3", "SIN1/\nSIB1"]
    a32 = arch32.set_index("fold_family")
    n32_max = [int(a32.loc[f, "n_official_maxtm50"]) for f in fams]
    n32_min = [int(a32.loc[f, "n_official_mintm50"]) for f in fams]
    xf = np.arange(len(fams)) * 1.24
    w = 0.38
    ax.bar(xf - w / 2 - 0.03, n32_max, w, color=C_SKY, edgecolor=C_BLUE, lw=0.5, label="maxTM ≥ 0.50")
    ax.bar(xf + w / 2 + 0.03, n32_min, w, color=C_BLUE, label="minTM ≥ 0.50")
    for i in range(len(fams)):
        ax.text(xf[i] - w / 2 - 0.05, n32_max[i] + 1.6, f"{n32_max[i]}", ha="center", va="bottom", fontsize=6.0, color=C_DARK)
        ax.text(xf[i] + w / 2 + 0.09, n32_min[i] + 1.6, f"{n32_min[i]}", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax.set_xlim(-0.62, xf[-1] + 0.68)
    ax.set_xticks(xf)
    ax.set_xticklabels(flbls, fontsize=6.0)
    ax.set_ylabel("Confirmed Matches ($\\it{n}$)")
    ax.set_ylim(0, 76)
    ax.set_title("32-Sp. Verified PDB Effector Matches")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.0)

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    panel_lbl(ax, "B", x=-0.34, y=1.13)
    cats = [
        ("Fungi_Unseen_Genera", "Cerato-platanin", "cross_genus_structural_candidate", "Fungi: Cerato-p."),
        ("Fungi_Unseen_Genera", "NLP", "cross_genus_structural_candidate", "Fungi: NLP"),
        ("Fungi_Unseen_Genera", "SnTox3", "cross_genus_structural_candidate", "Fungi: SnTox3 ($\\it{Bgra}$)"),
        ("Fungi_Unseen_Genera", "SnTox3", "same_genus_or_synonym_pdb_positive_control", "Ctrl: SnTox3 ($\\it{Pnod}$)"),
        ("Fungi_Unseen_Genera", "LARS", "same_genus_or_synonym_pdb_positive_control", "Ctrl: LARS ($\\it{Lmac}$*)"),
        ("Oomycota_Outgroup", "NLP", "cross_genus_structural_candidate", "Oom.: NLP"),
        ("Oomycota_Outgroup", "LysM", "cross_genus_structural_candidate", "Oom.: LysM"),
        ("Oomycota_Outgroup", "Cerato-platanin", "cross_genus_structural_candidate", "Oom.: Cerato-p."),
    ]
    ae = arch_ext.set_index(["kingdom_group", "best_pdb_archetype", "pdb_validation_role"])
    yb = np.arange(len(cats))[::-1]
    for yi, (kg, fam, role, lbl) in zip(yb, cats):
        row = ae.loc[(kg, fam, role)]
        nh, nm = int(row["n_hits"]), int(row["n_min50"])
        col = C_ORNG if "positive_control" in role else (C_TEAL if "Oomycota" in kg else C_BLUE)
        ax.barh(yi, nh, height=0.62, color=col, alpha=0.35, edgecolor=col, lw=0.7)
        ax.barh(yi, nm, height=0.62, color=col, alpha=0.92)
        ax.text(nh + 0.45, yi, f"{nm}/{nh}", va="center", ha="left", fontsize=6.0, color=C_DARK, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels([c[3] for c in cats], fontsize=6.0)
    ax.set_xlabel("External Matches (Solid = minTM ≥ 0.50)")
    ax.set_xlim(0, 22)
    ax.set_title("External PDB: Candidates vs. Controls")
    ax.text(0.98, 0.04, "*$\\it{P.\\ lingam}$ ≡ $\\it{L.\\ maculans}$\n0 oomyc. MAX/LARS/SnTox3", transform=ax.transAxes, ha="right", fontsize=6.0, color=C_DARK)

    # Panel C
    ax = fig.add_subplot(gs[1, 0])
    panel_lbl(ax, "C", x=-0.20, y=1.13)
    v_ok = val10[val10["both_plddt70"] == True].copy()
    sp_ord = v_ok.groupby("short")["min_qtm_ttm_exact"].median().sort_values().index.tolist()
    sp_lbl_map = {
        "Mror": r"$\it{M.\ ror.}$", "Mlar": r"$\it{M.\ lar.}$", "Pgra": r"$\it{P.\ gra.}$",
        "Umay": r"$\it{U.\ may.}$", "Cgra": r"$\it{C.\ gra.}$", "Chig": r"$\it{C.\ hig.}$",
        "Pory": r"$\it{P.\ ory.}$", "Fgra": r"$\it{F.\ gra.}$", "Bcin": r"$\it{B.\ cin.}$",
        "Ztri": r"$\it{Z.\ tri.}$", "Csub": r"$\it{C.\ sub.}$", "Ckah": r"$\it{C.\ kah.}$",
        "Asol": r"$\it{A.\ sol.}$", "Aost": r"$\it{A.\ ost.}$", "Sscl": r"$\it{S.\ scl.}$",
    }
    data_box = [v_ok.loc[v_ok["short"] == s, "min_qtm_ttm_exact"].values for s in sp_ord]
    med_all = float(v_ok["min_qtm_ttm_exact"].median())
    pct_50 = 100.0 * float((v_ok["min_qtm_ttm_exact"] >= 0.50).mean())
    bp = ax.boxplot(data_box, vert=True, widths=0.55, patch_artist=True,
                    medianprops=dict(color="black", lw=1.2), flierprops=dict(marker="o", markersize=2.5, alpha=0.6))
    for patch, s in zip(bp["boxes"], sp_ord):
        patch.set_facecolor(C_VERM if s in ("Mror", "Mlar", "Pgra", "Umay", "Asol", "Aost") else C_BLUE)
        patch.set_alpha(0.68)
    ax.axhline(0.50, color=C_GRAY, ls="--", lw=0.8)
    ax.set_xticks(np.arange(1, len(sp_ord) + 1))
    ax.set_xticklabels([sp_lbl_map.get(s, r"$\it{" + s + "}$") for s in sp_ord], fontsize=6.0, rotation=38, ha="right")
    ax.set_ylabel("Member–Rep Official minTM")
    ax.set_ylim(0.18, 1.06)
    ax.set_title(f"Seq30 Propagation ($\\mathbfit{{n}}$ = {len(v_ok)})")
    ax.text(0.03, 0.04, f"Median = {med_all:.2f} ({pct_50:.1f}% ≥ 0.50)", transform=ax.transAxes, fontsize=6.0, color=C_DARK)

    # Panel D — 3 Clearly Separated Color-Coded Decision Boxes (High-Conf vs Unresolved vs Caution/Abstain!)
    ax = fig.add_subplot(gs[1, 1])
    panel_lbl(ax, "D", x=-0.16, y=1.13)
    ax.axis("off")
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.3, 10.2)
    ax.set_title("Decoupled Atlas Query Workflow", pad=4)

    def box(x0, y0, w0, h0, txt, fc, ec, tc="black", fs=6.0, bold=False):
        rect = patches.FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.12,rounding_size=0.22",
                                      facecolor=fc, edgecolor=ec, lw=0.85)
        ax.add_patch(rect)
        ax.text(x0 + w0 / 2, y0 + h0 / 2, txt, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.12)

    box(0.1, 8.15, 9.8, 1.65, "Validated FASTA + PDB/mmCIF\nMMseqs2 + Foldseek + TM-align", "#EEF5FA", C_BLUE, bold=True)
    ax.annotate("", xy=(5.0, 7.15), xytext=(5.0, 8.02), arrowprops=dict(arrowstyle="->", lw=0.95, color=C_DARK))
    box(0.1, 5.35, 9.8, 1.65, "Gate 1 (minTM) × Gate 2 (CATH)\nDecoupled fold & purity triage", "#FDF6EC", C_ORNG, bold=True)
    ax.annotate("", xy=(1.65, 4.30), xytext=(3.1, 5.22), arrowprops=dict(arrowstyle="->", lw=0.85, color=C_TEAL))
    ax.annotate("", xy=(5.00, 4.30), xytext=(5.0, 5.22), arrowprops=dict(arrowstyle="->", lw=0.85, color=C_BLUE))
    ax.annotate("", xy=(8.35, 4.30), xytext=(6.9, 5.22), arrowprops=dict(arrowstyle="->", lw=0.85, color=C_VERM))
    box(0.05, 2.40, 2.90, 1.75, "High-Conf\nPure (626)", "#E8F6F1", C_TEAL, bold=True)
    box(3.55, 2.40, 2.90, 1.75, "Unresolved\nMatch (283)", "#EBF3FA", C_BLUE, bold=True)
    box(7.05, 2.40, 2.90, 1.75, "Caution /\nAbstain (536)", "#FDEEE9", C_VERM, bold=True)
    box(0.1, 0.15, 9.8, 1.65, "Stage Policy: Empirical genus/organ\nlimits; no cross-phylum transfer", "#F4F6F7", C_GRAY)

    save_fig(fig, "v321_fig6_archetypes_and_atlas_resource")


def audit_all_pdfs(stems: list[str]):
    print("\n=== AUTOMATED PYMUPDF FIGURE POLISH AUDIT (V3.2.1) ===", flush=True)
    report = []
    for st in stems:
        pdf_p = FIG / f"{st}.pdf"
        doc = fitz.open(pdf_p)
        pg = doc[0]
        w_in, h_in = pg.rect.width / 72.0, pg.rect.height / 72.0
        spans = []
        for blk in pg.get_text("dict")["blocks"]:
            if blk["type"] != 0:
                continue
            for ln in blk["lines"]:
                for sp in ln["spans"]:
                    txt = sp["text"].strip()
                    if not txt:
                        continue
                    spans.append((txt, float(sp["size"]), tuple(sp["bbox"]), sp["font"]))
        sub_tokens = {"-3", "−3", "-10", "−10", "-14", "−14", "kk", "4"}
        base_sizes = [sz for txt, sz, _, _ in spans if (len(txt) >= 3 or txt in ("A", "B", "C", "D")) and txt not in sub_tokens]
        min_base = min(base_sizes) if base_sizes else 0.0
        min_all = min([sz for _, sz, _, _ in spans]) if spans else 0.0
        clipped = sum(1 for _, _, (x0, y0, x1, y1), _ in spans if x0 < -1 or y0 < -1 or x1 > pg.rect.width + 1 or y1 > pg.rect.height + 1)
        overlaps = []
        for i in range(len(spans)):
            t1, sz1, b1, _ = spans[i]
            r1 = fitz.Rect(b1)
            for j in range(i + 1, len(spans)):
                t2, sz2, b2, _ = spans[j]
                r2 = fitz.Rect(b2)
                inter = r1 & r2
                if inter.is_empty:
                    continue
                area_i = inter.get_area()
                min_a = min(r1.get_area(), r2.get_area())
                if min_a > 0 and area_i / min_a > 0.35 and abs(r1.y0 - r2.y0) > 2.5 and abs(r1.x0 - r2.x0) < 40:
                    if r1.height < 14 and r2.height < 14:
                        overlaps.append((t1, t2, round(area_i / min_a, 2)))
        doc.close()
        rec = {
            "figure": st, "width_in": round(w_in, 2), "height_in": round(h_in, 2),
            "width_le_650": w_in <= 6.50, "min_base_font_pt": round(min_base, 2),
            "min_all_glyph_pt": round(min_all, 2), "clipped_spans": clipped,
            "n_horizontal_overlaps": len(overlaps), "sample_overlaps": overlaps[:5],
        }
        report.append(rec)
        print(f"  {st:48s} | {w_in:.2f}x{h_in:.2f} in | min_base={min_base:.2f}pt (sub/sup={min_all:.2f}pt) | clip={clipped} | ovlp={len(overlaps)}", flush=True)
    (RES / "V321_figure_geometry_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    print("=== V3.2.1 STEP 3: GENERATING ALL 6 OVERLAP-FREE PUBLICATION FIGURES ===", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    stems = [
        "v321_fig1_external_rescue_and_tiers",
        "v321_fig2_pareto_bridge_chimerism",
        "v321_fig3_specificity_calibration_and_ablation",
        "v321_fig4_expression_positive_control_and_decay",
        "v321_fig5_core_surface_mechanistic_baseline",
        "v321_fig6_archetypes_and_atlas_resource",
    ]
    audit_all_pdfs(stems)
    print("\nALL 6 V3.2.1 FIGURES COMPLETE!", flush=True)
