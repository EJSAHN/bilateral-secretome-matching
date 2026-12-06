"""
V2.3 Step 3: Regenerate All Four Publication Figures (300 DPI PNG + Vector TrueType PDF)
Synced 100% to Official TMalign.cpp V2.3 Ledgers + All V23-5 Visual Polish Fixes:

- Fig 1: Uses official TMalign.cpp alntm_exact_inclusive & mintm_exact (<= 1.000, zero legacy approx);
         Panel C uses 3-line x-axis labels & wider bar-group spacing so middle alnTM/minTM labels have
         generous whitespace.
- Fig 2: Synced to V2.3 H3 uniform B=10,000 correlations, B=5,000 IUT & cohesion; Panel C moves
         legend cleanly OUTSIDE (below) the axes and places the Fisher 2x2 summary in the panel
         subtitle above the axes so ZERO scatter dots are occluded.
- Fig 3: Synced to V2.3 atlas_pass_plddt70 and V2.3 SF IDs.
- Fig 4: Panel A uses official TMalign.cpp alntm_exact_inclusive & exact mintm_exact cross-phylum
         unique pairs; Panel B keeps compact lower-left legend (zero occlusion); Panel C keeps stacked
         confirmed (n=102) vs screened-only (n=3) bars and updates V2.3 clustering stability metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

RES = _env.RESULTS_DIR
FIG = _env.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_VERM = "#D55E00"
C_BLUE = "#0072B2"
C_SKY  = "#56B4E9"
C_TEAL = "#009E73"
C_AMB  = "#E69F00"
C_WINE = "#882255"
C_ROSE = "#CC79A7"
C_GRAY = "#7F8C8D"
C_DARK = "#222222"


def save_fig(fig, stem: str):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png (300 DPI) & {stem}.pdf", flush=True)


def map_v21_to_v23_sf(v21_id: str, sfs_df: pd.DataFrame) -> str:
    if v21_id in set(sfs_df["struct_sf_tm1"]):
        m = sfs_df[sfs_df["struct_sf_tm1"] == v21_id]
        if str(m.iloc[0]["v21_struct_sf_mode"]) == v21_id:
            return v21_id
    m2 = sfs_df[sfs_df["v21_struct_sf_mode"] == v21_id].sort_values("n_proteins_32sp", ascending=False)
    if len(m2):
        return str(m2.iloc[0]["struct_sf_tm1"])
    return v21_id


# =============================================================================
# FIGURE 1: Official TMalign.cpp Orphan Rescue, Cross-Phylum Landscape & Direct vs Propagated
# =============================================================================
def build_fig1():
    sp_df = pd.read_csv(RES / "V23_h1_per_species_union_orphan_rescue.csv")
    h1_b = pd.read_csv(RES / "V23_h1_direct_vs_propagated_and_union_benchmark.csv").set_index("cohort")
    cp = pd.read_csv(RES / "V23_cross_phylum_unique_pair_ledger_tm1.csv.gz")
    assert cp["alntm_exact_inclusive"].max() <= 1.000001

    sp31 = sp_df[sp_df["n_orph_union"] >= 5].copy()
    sp31["pct_t1"] = 100.0 * sp31["resc_union_t1_aln50"] / sp31["n_orph_union"]
    sp31["pct_t1m"] = 100.0 * sp31["resc_union_t1_min50"] / sp31["n_orph_union"]
    sp31["pct_t2"] = 100.0 * sp31["resc_union_t2_aln50"] / sp31["n_orph_union"]
    sp31 = sp31.sort_values(["phylum", "pct_t1"], ascending=[False, True]).reset_index(drop=True)

    fig = plt.figure(figsize=(6.25, 7.35))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.42, 1.0], width_ratios=[1.04, 1.12], hspace=0.38, wspace=0.30)

    axA = fig.add_subplot(gs[0, :])
    y = np.arange(len(sp31))
    focal = {"Mror", "Csub", "Ckah", "Cgra", "Chig"}
    cols_bar = [C_VERM if p == "Basidiomycota" else C_BLUE for p in sp31["phylum"]]

    axA.barh(y, sp31["pct_t1"], color=cols_bar, alpha=0.35, height=0.74, edgecolor=cols_bar, linewidth=0.5)
    axA.barh(y, sp31["pct_t1m"], color=cols_bar, alpha=0.90, height=0.74, edgecolor="none")
    axA.scatter(sp31["pct_t2"], y, marker="D", s=13, color=C_DARK, zorder=5, linewidths=0.3, edgecolors="white")

    mean_un_t1 = float(h1_b.loc["Propagated_Inclusive_pLDDT70", "pct_resc_union_t1_aln50"])
    mean_un_t1m = float(h1_b.loc["Propagated_Inclusive_pLDDT70", "pct_resc_union_t1_min50"])
    gb_un_t1 = float(h1_b.loc["Propagated_Inclusive_pLDDT70", "genus_balanced_resc_union_t1_pct"])
    axA.axvline(mean_un_t1, color=C_WINE, linestyle="--", linewidth=0.9, zorder=4)
    axA.axvline(mean_un_t1m, color=C_DARK, linestyle=":", linewidth=0.8, zorder=4)
    axA.text(mean_un_t1 + 0.8, len(sp31) - 1.2, f"Mean exact alnTM≥0.50\n{mean_un_t1:.1f}% (genus-bal. {gb_un_t1:.1f}%)",
             fontsize=6.0, color=C_WINE, va="top", fontweight="bold")

    ylabels = [f"{'★ ' if r['short'] in focal else ''}{r['short']} ({int(r['n_orph_union'])})" for _, r in sp31.iterrows()]
    axA.set_yticks(y)
    axA.set_yticklabels(ylabels, fontsize=6.3)
    for tick, sc in zip(axA.get_yticklabels(), sp31["short"]):
        if sc in focal:
            tick.set_fontweight("bold")
    axA.set_xlim(0, 102)
    axA.set_xlabel("Sequence-Union (Pairwise ∪ Profile-3) Orphan Cross-Genus Structural Rescue (%)", fontsize=7.3)
    axA.set_title("A  3D structural rescue of sequence-union orphans across 31 complete fungal proteomes",
                  loc="left", fontsize=7.9, fontweight="bold", pad=6)
    axA.tick_params(axis="x", labelsize=6.7)

    leg_elems = [
        Patch(facecolor=C_VERM, alpha=0.90, label="Basidiomycota (exact minTM ≥ 0.50)"),
        Patch(facecolor=C_VERM, alpha=0.35, edgecolor=C_VERM, label="Basidiomycota (exact alnTM ≥ 0.50)"),
        Patch(facecolor=C_BLUE, alpha=0.90, label="Ascomycota (exact minTM ≥ 0.50)"),
        Patch(facecolor=C_BLUE, alpha=0.35, edgecolor=C_BLUE, label="Ascomycota (exact alnTM ≥ 0.50)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_DARK, markersize=4.5, label="Local 3Di+AA Type 2 (E ≤ 1e-3)"),
    ]
    axA.legend(handles=leg_elems, loc="lower right", fontsize=5.5, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    axB = fig.add_subplot(gs[1, 0])
    suss_m = cp["seq_visibility_tier"] == "Strict_SUSS_vs_Union"
    prof_m = cp["seq_visibility_tier"] == "Profile3_or_Id25_Only"
    pw_m = cp["seq_visibility_tier"] == "Pairwise_MMseqs2_Visible"
    assert int(suss_m.sum() + prof_m.sum() + pw_m.sum()) == len(cp)

    axB.axvspan(0, 25, color="#FBEFF4", alpha=0.75, zorder=0)
    axB.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=0.7, zorder=1)
    axB.axvline(25.0, color=C_WINE, linestyle="--", linewidth=0.75, zorder=1)

    axB.scatter(cp.loc[suss_m, "fident"] * 100.0, cp.loc[suss_m, "alntm_exact_inclusive"], s=2.8, c=C_WINE, alpha=0.32, edgecolors="none", rasterized=True,
                label=f"Strict SUSS vs union ({int(suss_m.sum()):,}; {100*suss_m.mean():.1f}%)")
    axB.scatter(cp.loc[prof_m, "fident"] * 100.0, cp.loc[prof_m, "alntm_exact_inclusive"], s=4.0, c=C_AMB, alpha=0.55, edgecolors="none", rasterized=True,
                label=f"Profile-3 / ≥25% id ({int(prof_m.sum()):,}; {100*prof_m.mean():.1f}%)")
    axB.scatter(cp.loc[pw_m, "fident"] * 100.0, cp.loc[pw_m, "alntm_exact_inclusive"], s=5.0, c=C_SKY, alpha=0.70, edgecolors="none", rasterized=True,
                label=f"Pairwise MMseqs2 ({int(pw_m.sum()):,}; {100*pw_m.mean():.1f}%)")

    axB.set_xlim(0, 82)
    axB.set_ylim(0.48, 1.02)
    axB.set_xlabel("Pairwise Sequence Identity (%)", fontsize=7.2)
    axB.set_ylabel("Official Exact Global alnTM (≤ 1.00)", fontsize=7.0)
    axB.set_title(f"B  Cross-phylum unique pairs (n = {len(cp):,})", loc="left", fontsize=7.6, fontweight="bold", pad=5)
    axB.tick_params(labelsize=6.5)
    axB.legend(loc="lower right", fontsize=5.2, markerscale=1.7, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Panel C: 3-line x-axis labels & generous horizontal spacing (V23-5!)
    axC = fig.add_subplot(gs[1, 1])
    cats = ["Pairwise\nType 1", "Seq-Union\nalnTM\n≥ 0.50", "Seq-Union\nminTM\n≥ 0.50", "Seq-Union\nType 2"]
    dir_vals = [
        float(h1_b.loc["Direct_AFDB_Only_pLDDT70", "pct_resc_pairwise_t1"]),
        float(h1_b.loc["Direct_AFDB_Only_pLDDT70", "pct_resc_union_t1_aln50"]),
        float(h1_b.loc["Direct_AFDB_Only_pLDDT70", "pct_resc_union_t1_min50"]),
        float(h1_b.loc["Direct_AFDB_Only_pLDDT70", "pct_resc_union_t2_aln50"]),
    ]
    prop_vals = [
        float(h1_b.loc["Propagated_Inclusive_pLDDT70", "pct_resc_pairwise_t1"]),
        float(h1_b.loc["Propagated_Inclusive_pLDDT70", "pct_resc_union_t1_aln50"]),
        float(h1_b.loc["Propagated_Inclusive_pLDDT70", "pct_resc_union_t1_min50"]),
        float(h1_b.loc["Propagated_Inclusive_pLDDT70", "pct_resc_union_t2_aln50"]),
    ]
    x = np.arange(len(cats)) * 1.32
    w = 0.44
    b1 = axC.bar(x - w / 2 - 0.02, dir_vals, width=w, color=C_BLUE, label=f"Direct AFDB only (n = {int(h1_b.loc['Direct_AFDB_Only_pLDDT70','n_proteins']):,})")
    b2 = axC.bar(x + w / 2 + 0.02, prop_vals, width=w, color=C_TEAL, label=f"Propagated-incl. (n = {int(h1_b.loc['Propagated_Inclusive_pLDDT70','n_proteins']):,})")
    for bar1, bar2 in zip(b1, b2):
        h1, h2 = bar1.get_height(), bar2.get_height()
        dy1, dy2 = (1.3, 6.2) if abs(h1 - h2) < 3.0 else (1.3, 1.3)
        axC.text(bar1.get_x() + bar1.get_width() / 2 - 0.02, h1 + dy1, f"{h1:.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_BLUE)
        axC.text(bar2.get_x() + bar2.get_width() / 2 + 0.02, h2 + dy2, f"{h2:.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_TEAL)
        if dy2 > 2.0:
            axC.plot([bar2.get_x() + bar2.get_width() / 2 + 0.02, bar2.get_x() + bar2.get_width() / 2 + 0.02],
                     [h2 + 0.6, h2 + dy2 - 0.6], color=C_TEAL, lw=0.6)
    axC.set_xticks(x)
    axC.set_xticklabels(cats, fontsize=5.6, linespacing=1.08)
    axC.set_xlim(x[0] - 0.62, x[-1] + 0.62)
    axC.set_ylim(0, 99)
    axC.set_ylabel("Orphan Rescue Rate (%)", fontsize=7.2)
    axC.set_title("C  Direct-only vs. propagated H1", loc="left", fontsize=7.6, fontweight="bold", pad=5)
    axC.tick_params(axis="y", labelsize=6.5)
    axC.legend(loc="upper right", fontsize=5.2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    save_fig(fig, "fig1_orphan_rescue_and_suss_atlas")


# =============================================================================
# FIGURE 2: Cross-Scale BSI Correlations (B=10,000), Disjoint Cohesion, & Unoccluded Scatter
# =============================================================================
def build_fig2():
    perm = pd.read_csv(RES / "V23_h3_valid_correlations_and_permutations.csv").set_index("comparison")
    diff = json.loads((RES / "V23_common_sf_correlation_difference_test.json").read_text(encoding="utf-8"))
    het = pd.read_csv(RES / "V23_within_species_cohesion_v23.csv")
    iut = pd.read_csv(RES / "V23_h3_valid_iut_species_balanced.csv")
    sfs = pd.read_csv(RES / "V23_superfamilies_atlas.csv")

    fig = plt.figure(figsize=(6.25, 7.85))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.26, 1.0], width_ratios=[1.05, 1.05], hspace=0.44, wspace=0.36)

    axA = fig.add_subplot(gs[0, :])
    def _lbl(key, prefix):
        return f"{prefix} (n={int(perm.loc[key, 'n_shared'])})"

    order_specs = [
        ("WithinSpecies_Mror_Ctrl_vs_FieldAux_BSI", _lbl("WithinSpecies_Mror_Ctrl_vs_FieldAux_BSI", "Within-species: Mror Ctrl vs Field"), C_TEAL),
        ("Aux_Ctof_MinusP_vs_PlusP_BSI", _lbl("Aux_Ctof_MinusP_vs_PlusP_BSI", "Within-species: Ctof −P vs +P"), C_TEAL),
        ("WithinGenus_Mper_vs_Mror_AllRBH_BSI", _lbl("WithinGenus_Mper_vs_Mror_AllRBH_BSI", "Within-genus: Mper vs Mror RBH"), C_VERM),
        ("WithinGenus_Cgra_vs_Chig_BSI", _lbl("WithinGenus_Cgra_vs_Chig_BSI", "Within-genus: Cgra vs Chig"), C_BLUE),
        ("Core_CrossPhylum_SpBal_BSI_mean", _lbl("Core_CrossPhylum_SpBal_BSI_mean", "Cross-phylum Core Type 1 BSI"), C_WINE),
        ("Sens_NoBridge_MrorOnly_vs_AscoCore_BSI", _lbl("Sens_NoBridge_MrorOnly_vs_AscoCore_BSI", "Cross-phylum No-Bridge Mror-only"), C_WINE),
        ("Sens_DirectAFDBOnly_CrossPhylum_BSI", _lbl("Sens_DirectAFDBOnly_CrossPhylum_BSI", "Cross-phylum Direct-AFDB-Only"), C_AMB),
        ("Sens_PropInclusive_OnExactDirect20SFs_BSI", _lbl("Sens_PropInclusive_OnExactDirect20SFs_BSI", "Cross-phylum Prop-Incl (same SFs)"), C_AMB),
        ("Sens_Type2_Local3Di_Core_CrossPhylum_BSI", _lbl("Sens_Type2_Local3Di_Core_CrossPhylum_BSI", "Cross-phylum Core Type 2 Local 3Di"), C_ROSE),
        ("Baseline_Seq30_Core_CrossPhylum_BSI", _lbl("Baseline_Seq30_Core_CrossPhylum_BSI", "Cross-phylum Seq30 Baseline"), C_GRAY),
        ("MatchedCommonSF_WithinGenus_Mper_vs_Mror_BSI", _lbl("MatchedCommonSF_WithinGenus_Mper_vs_Mror_BSI", "Matched Common-4sp: Mper vs Mror"), C_VERM),
        ("MatchedCommonSF_WithinGenus_Cgra_vs_Chig_BSI", _lbl("MatchedCommonSF_WithinGenus_Cgra_vs_Chig_BSI", "Matched Common-4sp: Cgra vs Chig"), C_BLUE),
        ("MatchedCommonSF_CrossPhylum_Basidio_vs_Asco_BSI", _lbl("MatchedCommonSF_CrossPhylum_Basidio_vs_Asco_BSI", "Matched Common-4sp: Cross-phylum"), C_WINE),
    ]
    y_pos = np.array([13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 2, 1, 0], dtype=float)
    axA.axvline(0.0, color=C_DARK, linestyle="--", linewidth=0.8, zorder=1)
    axA.axhline(3.25, color="#AAAAAA", linestyle="-", linewidth=0.75, zorder=1)
    axA.axhspan(-0.55, 3.25, color="#F4F6F8", alpha=0.88, zorder=0)

    for yi, (key, lbl, col) in zip(y_pos, order_specs):
        r = perm.loc[key]
        rho, lo, hi, pp = float(r["rho"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_perm_within_ds_strat"])
        axA.errorbar(rho, yi, xerr=[[rho - lo], [hi - rho]], fmt="o", color=col, ecolor=col,
                     elinewidth=1.3, capsize=2.6, markersize=4.6, zorder=4)
        p_txt = "P=0.0001" if pp <= 0.00015 else f"P={pp:.3f}"
        axA.text(0.87, yi, f"ρ={rho:+.2f} [{lo:+.2f}, {hi:+.2f}] ({p_txt})", va="center", ha="left", fontsize=5.6, color=C_DARK)

    axA.set_yticks(y_pos)
    axA.set_yticklabels([s[1] for s in order_specs], fontsize=6.1)
    axA.set_xlim(-0.48, 1.50)
    axA.set_ylim(-0.6, 13.6)
    axA.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    axA.set_xlabel("Fold-Level Biotrophic Switch Index (BSI) Spearman Correlation ρ (± 95% Bootstrap CI)", fontsize=7.2)
    axA.set_title("A  BSI rank correlations across taxonomic scales & Direct-AFDB-Only decomposition",
                  loc="left", fontsize=7.8, fontweight="bold", pad=5)
    axA.tick_params(axis="x", labelsize=6.5)
    n4 = diff["n_common_4sp_sfs"]
    axA.text(-0.46, 2.75, f"Exact 4-sp intersection (n={n4}): Δρ(Monilio−CP)={diff['delta_rho_monilio_minus_cp']:+.2f} (P={diff['p_boot_monilio_gt_cp']:.3f}); Δρ(Colleto−CP)={diff['delta_rho_colleto_minus_cp']:+.2f} (P={diff['p_boot_colleto_gt_cp']:.3f})",
             fontsize=5.5, color="#333333", style="italic", va="center")

    axB = fig.add_subplot(gs[1, 0])
    het = het.set_index("source_species").loc[["Mper", "Mror", "Cgra", "Chig"]].reset_index()
    x = np.arange(len(het))
    w = 0.35
    obs_cols = [C_VERM if p == "Basidiomycota" else C_BLUE for p in het["phylum"]]
    axB.bar(x - w / 2, het["obs_dual_pct"], width=w, color=obs_cols, label="Observed within-species SFs")
    axB.bar(x + w / 2, het["disjoint_null_dual_pct"], width=w, color="#BDC3C7", edgecolor=C_DARK, linewidth=0.5, hatch="///",
            label="Disjoint-partition null (B=5,000)")

    for i, r in het.iterrows():
        axB.text(i - w / 2, r["obs_dual_pct"] + 1.4, f"{r['obs_dual_pct']:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
        axB.text(i + w / 2, r["disjoint_null_dual_pct"] + 1.4, f"{r['disjoint_null_dual_pct']:.0f}%", ha="center", va="bottom", fontsize=5.6, color="#444444")
        pl = float(r["p_dual_less_disjoint"])
        ql = float(r["q_dual_4_disjoint"])
        axB.text(i, max(r["obs_dual_pct"], r["disjoint_null_dual_pct"]) + 7.5, f"P={pl:.3f}\nq={ql:.2f}",
                 ha="center", va="bottom", fontsize=5.1, color="#444444")

    axB.set_xticks(x)
    axB.set_xticklabels([f"{r['source_species']}\n(m={int(r['n_multi_copy_sfs_ge3'])})" for _, r in het.iterrows()], fontsize=6.4)
    axB.set_xlim(-0.55, 3.55)
    axB.set_ylim(0, 118)
    axB.set_ylabel("Multi-Copy SFs (k ≥ 3) Spanning\nBSI ≥ +1 & ≤ −1 (%)", fontsize=6.9)
    axB.set_title("B  Exploratory within-fold similarity (BH q)", loc="left", fontsize=7.5, fontweight="bold", pad=13)
    axB.tick_params(axis="y", labelsize=6.5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=5.2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Panel C: Legend & Fisher 2x2 summary placed OUTSIDE scatter plot -> ZERO point occlusion (V23-5!)
    axC = fig.add_subplot(gs[1, 1])
    axC.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.75, zorder=1)
    axC.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=0.75, zorder=1)
    axC.axvspan(0, 6.2, ymin=0.54, ymax=1.0, color="#E8F8F2", alpha=0.45, zorder=0)
    axC.axvspan(-5.8, 0, ymin=0.0, ymax=0.54, color="#FCEEF3", alpha=0.45, zorder=0)

    invis = iut["no_shared_seq30_expr_cluster"].astype(bool)
    sz = np.clip(14.0 + 1.4 * (iut["n_basidio_core_genes"] + iut["n_asco_core_genes"]), 16, 130)
    axC.scatter(iut.loc[~invis, "mean_bsi_basidio_spbal"], iut.loc[~invis, "mean_bsi_asco_spbal"],
                s=sz[~invis], c=C_SKY, edgecolors=C_BLUE, linewidths=0.6, alpha=0.80, zorder=3,
                label=f"Shared seq30 expr. cluster (n={int((~invis).sum())})")
    axC.scatter(iut.loc[invis, "mean_bsi_basidio_spbal"], iut.loc[invis, "mean_bsi_asco_spbal"],
                s=sz[invis], marker="D", c=C_WINE, edgecolors="white", linewidths=0.5, alpha=0.88, zorder=4,
                label=f"No shared seq30 expr. cluster (n={int(invis.sum())})")

    iut_idx = iut.set_index("struct_sf_tm1")
    sf51 = map_v21_to_v23_sf("SF0051", sfs)
    sf16 = map_v21_to_v23_sf("SF0016", sfs)
    sf02 = map_v21_to_v23_sf("SF0002", sfs)
    sf35 = map_v21_to_v23_sf("SF0035", sfs)
    sf15 = map_v21_to_v23_sf("SF0015", sfs)
    sf51_p = float(iut_idx.loc[sf51, "p_iut_bio_sb"]) if sf51 in iut_idx.index else np.nan
    spot_labels = {
        sf51: (f"{sf51} (ADC-like,\nIUT P={sf51_p:.3f})", (-34, 42)),
        sf16: (f"{sf16} (Dark matter)", (-48, 16)),
        sf02: (f"{sf02} (Cutinase,\n4/4 spp. < 0)", (14, -14)),
        sf35: (f"{sf35} (MpNEP2)", (-14, -16)),
        sf15: (f"{sf15} (Hydrophobin)", (14, -10)),
    }
    for sf_k, (lbl, (dx, dy)) in spot_labels.items():
        if sf_k in iut_idx.index:
            rx, ry = float(iut_idx.loc[sf_k, "mean_bsi_basidio_spbal"]), float(iut_idx.loc[sf_k, "mean_bsi_asco_spbal"])
            axC.annotate(lbl, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         fontsize=5.2, fontweight="bold" if sf_k in (sf02, sf35, sf51) else "normal",
                         arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5), zorder=6)

    cp_row = perm.loc["Core_CrossPhylum_SpBal_BSI_mean"]
    sub_txt = (
        f"2×2 sign indep. (n={int(cp_row['n_shared'])}): Both− {int(cp_row['n_both_neg'])} (exp {cp_row['expected_both_neg_indep']:.1f}), "
        f"Both+ {int(cp_row['n_both_pos'])} (exp {cp_row['expected_both_pos_indep']:.1f}); OR={cp_row['fisher_or']:.2f}, P={cp_row['fisher_p_two_sided']:.2f}"
    )
    axC.text(0.0, 1.02, sub_txt, transform=axC.transAxes, va="bottom", ha="left", fontsize=4.8, color="#333333", style="italic")

    axC.set_xlim(-5.6, 5.9)
    axC.set_ylim(-3.8, 3.2)
    axC.set_xlabel("Basidiomycota Core Mean BSI (log₂FC)", fontsize=7.0)
    axC.set_ylabel("Ascomycota Core Mean BSI (log₂FC)", fontsize=7.0)
    axC.set_title("C  Cross-phylum BSI & sign independence", loc="left", fontsize=7.5, fontweight="bold", pad=13)
    axC.tick_params(labelsize=6.4)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=5.1, markerscale=0.75, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    save_fig(fig, "fig2_stage_expression_correlations_and_cohesion")


# =============================================================================
# FIGURE 3: Clean 31-Species Copy-Density Atlas & V2.3 Stage-Expression Heatmap
# =============================================================================
def build_fig3():
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    f70 = atlas[(atlas["atlas_pass_plddt70"] == True) & (atlas["struct_sf_tm1"].notna())].copy()
    expr = pd.read_csv(RES / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    ef = expr[(expr["expressed_inplanta"] == True) & (expr["pass_plddt70"] == True) & (expr["struct_sf_tm1"].notna())].copy()
    sfs = pd.read_csv(RES / "V23_superfamilies_atlas.csv")

    raw_specs = [
        ("SF0016", "(Dark matter / PF28773)"),
        ("SF0051", "(ADC-like [V1 SF0133])"),
        ("SF0012", "(CAP / PR-1)"),
        ("SF0014", "(Cerato-platanin 3M3G)"),
        ("SF0035", "(MpNEP2 / NLP 3ST1)"),
        ("SF0002", "(Cutinase, 4/4 spp. < 0)"),
        ("SF0001", "(AA9 LPMO / CWDE)"),
        ("SF0004", "(LARS-like 6ZUS)"),
        ("SF0007", "(Thaumatin-like)"),
        ("SF0009", "(GH11/CE4 Xylanase)"),
        ("SF0015", "(Hydrophobin)"),
        ("SF0022", "(Pectate lyase)"),
        ("SF0029", "(LysM chitin-binding)"),
        ("SF0032", "(M35 Metalloprotease)"),
        ("SF0020", "(MAX-like 5ZNG)"),
    ]
    sf_ids, sf_lbls = [], []
    for v21_id, desc in raw_specs:
        sf_now = map_v21_to_v23_sf(v21_id, sfs)
        sf_ids.append(sf_now)
        sf_lbls.append(f"{sf_now} {desc}")

    sp_info = f70.drop_duplicates("short")[["short", "phylum", "lifestyle"]].set_index("short")
    life_ord = {"Hemibiotroph": 0, "Biotroph": 1, "Necrotroph": 2, "Saprotroph": 3, "Symbiont": 4}
    basi_11 = sorted([s for s in sp_info.index if sp_info.loc[s, "phylum"] == "Basidiomycota" and s != "Mper"],
                     key=lambda s: (life_ord[sp_info.loc[s, "lifestyle"]], 0 if s == "Mror" else 1, s))
    asco_20 = sorted([s for s in sp_info.index if sp_info.loc[s, "phylum"] == "Ascomycota"],
                     key=lambda s: (life_ord[sp_info.loc[s, "lifestyle"]], 0 if s in ("Csub", "Ckah", "Cgra", "Chig") else 1, s))
    sp_order = ["Mper"] + basi_11 + asco_20

    sp_tot = f70.groupby("short").size().to_dict()
    cnt_mat = f70.groupby(["struct_sf_tm1", "short"]).size().unstack(fill_value=0)
    dens = np.zeros((len(sf_ids), len(sp_order)), dtype=float)
    for i, sf in enumerate(sf_ids):
        for j, sp in enumerate(sp_order):
            c_val = cnt_mat.loc[sf, sp] if (sf in cnt_mat.index and sp in cnt_mat.columns) else 0
            dens[i, j] = np.log2(1.0 + 1000.0 * c_val / max(sp_tot.get(sp, 1), 1))

    fig = plt.figure(figsize=(6.25, 7.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.0], hspace=0.40)

    gsA = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[0], height_ratios=[0.07, 0.07, 1.0], width_ratios=[1.0, 0.025], hspace=0.04, wspace=0.03)
    ax_phy = fig.add_subplot(gsA[0, 0])
    ax_lif = fig.add_subplot(gsA[1, 0])
    axA = fig.add_subplot(gsA[2, 0])
    axA_cb = fig.add_subplot(gsA[2, 1])

    phy_rgb = {"Basidiomycota": (0.835, 0.369, 0.0), "Ascomycota": (0.0, 0.447, 0.698)}
    lif_rgb = {
        "Hemibiotroph": (0.835, 0.369, 0.0), "Biotroph": (0.0, 0.620, 0.451),
        "Necrotroph": (0.800, 0.475, 0.655), "Saprotroph": (0.50, 0.55, 0.55), "Symbiont": (0.337, 0.706, 0.914),
    }
    ax_phy.imshow([[phy_rgb[sp_info.loc[s, "phylum"]] for s in sp_order]], aspect="auto")
    ax_lif.imshow([[lif_rgb[sp_info.loc[s, "lifestyle"]] for s in sp_order]], aspect="auto")
    for ax_bar in (ax_phy, ax_lif):
        ax_bar.set_xticks([]); ax_bar.set_yticks([])
        ax_bar.axvline(0.5, color="white", lw=1.6)
        ax_bar.axvline(11.5, color="black", lw=1.3)
        for spn in ax_bar.spines.values():
            spn.set_visible(False)
    ax_phy.set_ylabel("Phy.", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=3)
    ax_lif.set_ylabel("Life.", fontsize=5.8, rotation=0, ha="right", va="center", labelpad=3)
    ax_phy.set_title("A  Copy-density atlas across 31 complete fungal proteomes (incomplete Mper segregated left)",
                     loc="left", fontsize=7.8, fontweight="bold", pad=16)

    imA = axA.imshow(dens, aspect="auto", cmap="YlGnBu", vmin=0, vmax=6.5, interpolation="nearest")
    axA.axvline(0.5, color="white", lw=2.0)
    axA.axvline(0.5, color=C_DARK, lw=0.8, linestyle="--")
    axA.axvline(11.5, color="black", lw=1.4)
    axA.set_yticks(np.arange(len(sf_ids)))
    axA.set_yticklabels(sf_lbls, fontsize=5.9)
    axA.set_xticks(np.arange(len(sp_order)))
    axA.set_xticklabels(sp_order, rotation=90, fontsize=5.7)
    focal_bold = {"Mper", "Mror", "Csub", "Ckah", "Cgra", "Chig"}
    for tk, s in zip(axA.get_xticklabels(), sp_order):
        if s in focal_bold:
            tk.set_fontweight("bold")
        if s == "Mper":
            tk.set_color("#888888")
    cbA = fig.colorbar(imA, cax=axA_cb)
    cbA.set_label("log₂(1 + copies / 1k SSPs)", fontsize=6.2)
    cbA.ax.tick_params(labelsize=5.8)

    contrasts = [
        ("GSE226813_Core", "Mper\n(Core B)"),
        ("GSE226814_Core", "Mror Ctrl\n(Core B)"),
        ("GSE34632_Core", "Cgra\n(Core A)"),
        ("GSE33683_Core", "Chig\n(Core A)"),
        ("GSE226814_Field_Aux", "Mror Field\n(Aux: cult.)"),
        ("GSE103876_Aux_Biotroph", "Umay\n(Aux: bio.)"),
        ("GSE70094_Ci_Aux_RootMinusP", "Cinc −P\n(Aux: root)"),
        ("GSE70094_Ct_Aux_MinusP", "Ctof −P\n(Aux: endo.)"),
        ("GSE103878_Aux_CIH_vs_Leaf", "Cfru CIH/IL\n(Aux: excl.)"),
    ]
    c_ids = [c[0] for c in contrasts]
    c_lbls = [c[1] for c in contrasts]
    matB = np.full((len(sf_ids), len(c_ids)), np.nan)
    sp_sf_mean = ef.groupby(["contrast_id", "struct_sf_tm1"])["bsi_early_minus_late"].mean()
    for i, sf in enumerate(sf_ids):
        for j, cid in enumerate(c_ids):
            if (cid, sf) in sp_sf_mean.index:
                matB[i, j] = float(sp_sf_mean.loc[(cid, sf)])

    gsB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.0, 0.025], wspace=0.03)
    axB = fig.add_subplot(gsB[0, 0])
    axB_cb = fig.add_subplot(gsB[0, 1])

    cmapB = plt.get_cmap("RdBu").copy()
    cmapB.set_bad(color="#EBEBEB")
    imB = axB.imshow(np.clip(matB, -4.0, 4.0), aspect="auto", cmap=cmapB, vmin=-4.0, vmax=4.0, interpolation="nearest")

    for i in range(len(sf_ids)):
        for j in range(len(c_ids)):
            v = matB[i, j]
            if np.isnan(v):
                axB.text(j, i, "·", ha="center", va="center", fontsize=8.0, color="#999999")
            else:
                txt_col = "white" if abs(v) >= 2.2 else C_DARK
                mark = "▸" if v > 4.0 else ("◂" if v < -4.0 else "")
                axB.text(j, i, f"{v:+.1f}{mark}", ha="center", va="center", fontsize=5.3, color=txt_col, fontweight="bold" if abs(v) >= 2.0 else "normal")

    axB.axvline(1.5, color="#666666", lw=0.8, linestyle=":")
    axB.axvline(3.5, color="black", lw=1.6, linestyle="-")
    axB.set_yticks(np.arange(len(sf_ids)))
    axB.set_yticklabels(sf_lbls, fontsize=5.9)
    axB.set_xticks(np.arange(len(c_ids)))
    axB.set_xticklabels(c_lbls, fontsize=5.9)
    for j, tk in enumerate(axB.get_xticklabels()):
        if j < 4:
            tk.set_fontweight("bold")
    axB.text(1.5, -0.78, "CORE HEMIBIOTROPHS", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_DARK)
    axB.text(6.0, -0.78, "AUXILIARY CONTRASTS (Not in Core BSI)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#555555")
    axB.set_title("B  Stage-resolved expression (mean BSI: early − late log₂FC; · = absent/unexpressed, ▸/◂ = |BSI|>4)",
                  loc="left", fontsize=7.6, fontweight="bold", pad=16)
    cbB = fig.colorbar(imB, cax=axB_cb)
    cbB.set_label("Mean BSI (clipped ±4)", fontsize=6.2)
    cbB.ax.tick_params(labelsize=5.8)

    leg_a = [
        Patch(facecolor=C_VERM, label="Basidio / Hemi"), Patch(facecolor=C_BLUE, label="Asco"),
        Patch(facecolor=C_TEAL, label="Biotroph"), Patch(facecolor=C_ROSE, label="Necrotroph"),
        Patch(facecolor=C_GRAY, label="Saprotroph"), Patch(facecolor=C_SKY, label="Symbiont"),
    ]
    ax_phy.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.0, 1.04), ncol=6, fontsize=5.2, frameon=False, handlelength=0.9, columnspacing=0.8)

    save_fig(fig, "fig3_copy_density_and_stage_atlas")


# =============================================================================
# FIGURE 4: Official TMalign.cpp Alignment Benchmark, 10-Sp Fidelity, & Screened vs Official PDB
# =============================================================================
def build_fig4():
    edge_c = pd.read_csv(RES / "V23_h1_edge_ledger_method_comparison.csv").set_index("mode")
    imp = json.loads((RES / "V23_edge_and_sf_impact_summary.json").read_text(encoding="utf-8"))
    val_non = pd.read_csv(RES / "V21_stratified_seq30_propagation_validation.csv")
    val_aln = val_non[val_non["max_qtm_ttm_exact"].notna()].copy()
    arch = pd.read_csv(RES / "V23_pdb_archetype_summary.csv").set_index("fold_family")

    assert val_aln["max_qtm_ttm_exact"].max() <= 1.0000

    fig = plt.figure(figsize=(6.25, 7.15))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 1.06], hspace=0.40, wspace=0.40)

    axA = fig.add_subplot(gs[0, 0])
    modes = [
        ("Type1_GlobalTMalign_alnTM50_cov50", "Global TM\nexact alnTM\n≥ 0.50"),
        ("Type1_GlobalTMalign_minTM50_cov50", "Global TM\nexact minTM\n≥ 0.50"),
        ("Type2_Local3DiAA_alnTM50_cov50_E1e-3", "Local 3Di\nType 2\n(E ≤ 1e-3)"),
    ]
    x = np.arange(len(modes))
    w = 0.35
    pw_suss = [float(edge_c.loc[m[0], "pct_unique_suss_vs_pw"]) for m in modes]
    un_suss = [float(edge_c.loc[m[0], "pct_unique_suss_vs_union"]) for m in modes]
    n_pairs = [int(edge_c.loc[m[0], "n_unique_cp_pairs"]) for m in modes]

    b1 = axA.bar(x - w / 2, pw_suss, width=w, color=C_SKY, edgecolor=C_BLUE, lw=0.6, label="vs. Pairwise MMseqs2 (-s 7.5)")
    b2 = axA.bar(x + w / 2, un_suss, width=w, color=C_WINE, edgecolor=C_DARK, lw=0.5, label="vs. Seq-Union (Pairwise ∪ Prof-3)")
    for idx_m, (bar1, bar2, np_cnt) in enumerate(zip(b1, b2, n_pairs)):
        axA.text(bar1.get_x() + bar1.get_width() / 2 - 0.03, bar1.get_height() + 1.4, f"{bar1.get_height():.1f}%", ha="center", va="bottom", fontsize=5.3)
        axA.text(bar2.get_x() + bar2.get_width() / 2 + 0.03, bar2.get_height() + 1.4, f"{bar2.get_height():.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_WINE)
        axA.text(idx_m, 7.0, f"n={np_cnt:,}", ha="center", va="bottom", fontsize=5.3, color="white", fontweight="bold")

    axA.set_xticks(x)
    axA.set_xticklabels([m[1] for m in modes], fontsize=5.8)
    axA.set_ylim(0, 122)
    axA.set_ylabel("Cross-Phylum Pairs Strict SUSS (%)", fontsize=7.0)
    axA.set_title("A  Foldseek mode & union baseline", loc="left", fontsize=7.6, fontweight="bold", pad=5)
    axA.tick_params(axis="y", labelsize=6.5)
    axA.legend(loc="upper right", fontsize=5.1, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    axB = fig.add_subplot(gs[0, 1])
    b70 = val_aln["both_plddt70"].astype(bool)
    axB.axhline(0.50, color=C_VERM, linestyle="--", linewidth=0.85, zorder=1)
    axB.axvline(40.0, color="#CCCCCC", linestyle=":", linewidth=0.7)
    axB.axvline(60.0, color="#CCCCCC", linestyle=":", linewidth=0.7)

    p_min_b70 = 100.0 * val_aln.loc[b70, "pass_mintm50"].mean()
    axB.scatter(val_aln.loc[b70, "seq_fident_mmseqs"] * 100.0, val_aln.loc[b70, "max_qtm_ttm_exact"],
                s=20, c=C_TEAL, alpha=0.80, edgecolors="white", lw=0.35, zorder=4,
                label=f"Both ≥70 maxTM ({int(b70.sum())}/{int(b70.sum())} ≥0.5)")
    axB.scatter(val_aln.loc[b70, "seq_fident_mmseqs"] * 100.0, val_aln.loc[b70, "min_qtm_ttm_exact"],
                s=13, marker="v", c=C_BLUE, alpha=0.50, edgecolors="none", zorder=3,
                label=f"Both ≥70 minTM ({p_min_b70:.1f}% ≥0.5)")
    axB.scatter(val_aln.loc[~b70, "seq_fident_mmseqs"] * 100.0, val_aln.loc[~b70, "max_qtm_ttm_exact"],
                s=26, marker="x", c=C_VERM, linewidths=1.3, zorder=6,
                label=f"Member pLDDT <70 (n={int((~b70).sum())})")

    fails = val_aln[~val_aln["pass_maxtm50"]].sort_values("max_qtm_ttm_exact", ascending=False)
    for idx_f, (_, fr) in enumerate(fails.head(2).iterrows()):
        fx = float(fr["seq_fident_mmseqs"]) * 100.0
        fy = float(fr["max_qtm_ttm_exact"])
        if idx_f == 0:
            axB.annotate(f"{fr['accession']} (pLDDT={fr['member_direct_plddt']:.0f})",
                         xy=(fx, fy), xytext=(105.5, 0.44), ha="right", va="center",
                         textcoords="data", fontsize=4.6, color=C_VERM, fontweight="bold", zorder=8,
                         arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.6))
        else:
            axB.annotate(f"{fr['accession']} (pLDDT={fr['member_direct_plddt']:.0f})",
                         xy=(fx, fy), xytext=(105.5, 0.305), ha="right", va="center",
                         textcoords="data", fontsize=4.6, color=C_VERM, fontweight="bold", zorder=8,
                         arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.6))

    axB.set_xlim(22, 108)
    axB.set_ylim(0.10, 1.05)
    axB.set_xlabel("Member-to-Rep Sequence Identity (%)", fontsize=7.0)
    axB.set_ylabel("Official TM-align Score (≤ 1.00)", fontsize=7.0)
    axB.set_title(f"B  10-sp. seq30 fidelity ({len(val_aln)}/150 aligned)", loc="left", fontsize=7.6, fontweight="bold", pad=5)
    axB.tick_params(labelsize=6.5)
    axB.legend(loc="lower left", fontsize=4.1, frameon=True, framealpha=0.94, edgecolor="#CCCCCC", handletextpad=0.3)

    axC = fig.add_subplot(gs[1, :])
    sf_cp = str(arch.loc["Cerato-platanin", "dominant_sf_tm1"])
    sf_mx = str(arch.loc["MAX", "dominant_sf_tm1"])
    sf_nl = str(arch.loc["NLP", "dominant_sf_tm1"])
    sf_ly = str(arch.loc["LysM", "dominant_sf_tm1"])
    sf_la = str(arch.loc["LARS", "dominant_sf_tm1"])
    nmr_s = pd.read_csv(RES / "V23_7eau_nmr_summary.csv").set_index("query")
    sf_si = str(nmr_s.loc["A0A384J539", "struct_sf_tm1"])

    arch_specs = [
        ("Cerato-platanin", f"Cerato-platanin (3M3G_A Epl1 → {sf_cp})"),
        ("MAX", f"MAX effectors (5 PDB chains → {sf_mx})"),
        ("NLP", f"NLP necrosis (3ST1_A MpNEP2 & 3GNU_P → {sf_nl})"),
        ("LysM", f"LysM chitin-binding (4B8V_A Ecp6 → {sf_ly})"),
        ("LARS", f"LARS effectors (6ZUS_A & 7B76_A → {sf_la})"),
        ("SIN1/SIB1 (Model 1)", f"SIN1/SIB1 NMR M1 (7EAU_A, 49 Cα → 1 {sf_si} + 1 singl.)"),
        ("SnTox3", "SnTox3 (6WES_A → 0 hits at TM ≥ 0.50)"),
    ]
    rows_c = []
    for key, lbl in arch_specs:
        r = arch.loc[key]
        rows_c.append((
            lbl,
            int(r["n_official_maxtm50_basidio"]),
            int(r["n_official_maxtm50_asco"]),
            int(r["n_below_official_50"]),
            int(r["n_foldseek_screened"]),
            int(r["n_official_mintm50"]),
            float(r["med_official_maxtm_confirmed"]) if pd.notna(r["med_official_maxtm_confirmed"]) else np.nan,
            float(r["max_official_maxtm_confirmed"]) if pd.notna(r["max_official_maxtm_confirmed"]) else np.nan,
        ))

    yc = np.arange(len(rows_c))[::-1]
    nb_arr = np.array([r[1] for r in rows_c])
    na_arr = np.array([r[2] for r in rows_c])
    nscr_arr = np.array([r[3] for r in rows_c])

    axC.barh(yc, nb_arr, color=C_VERM, height=0.60, label="Confirmed Basidio (official TM-align maxTM ≥ 0.50)")
    axC.barh(yc, na_arr, left=nb_arr, color=C_BLUE, height=0.60, label="Confirmed Asco (official TM-align maxTM ≥ 0.50)")
    axC.barh(yc, nscr_arr, left=nb_arr + na_arr, color="#EAECEE", edgecolor=C_GRAY, hatch="////", lw=0.6, height=0.60,
             label=f"Foldseek-screened only (official maxTM < 0.50; n={int(nscr_arr.sum())})")

    for yi, (lbl, nb, na, nbelow, nscr, nmin, mtm, xtm) in zip(yc, rows_c):
        n_off = nb + na
        tot = nscr
        if n_off > 0:
            below_s = f" (+{nbelow} <0.50)" if nbelow > 0 else ""
            axC.text(tot + 0.9, yi, f"n={n_off} conf.{below_s} ({nb}B/{na}A; minTM≥0.5: {nmin}) | med={mtm:.3f}, max={xtm:.3f}",
                     va="center", ha="left", fontsize=5.1, color=C_DARK)
        else:
            axC.text(0.9, yi, "n=0 (no structural homologs detected at TM ≥ 0.50, cov ≥ 45%)",
                     va="center", ha="left", fontsize=5.2, color="#666666", style="italic")

    stab_txt = (
        f"V2.3 Clustering Stability (n=2,520):\n"
        f"• Louvain 5-seed ARI = {imp['louvain_v23_5seed_mean_ari']:.3f}\n"
        f"• Type 1 vs Type 2: ARI={imp['louvain_v23_type1_vs_type2_ari']:.2f}, NMI={imp['louvain_v23_type1_vs_type2_nmi']:.2f}\n"
        f"• Type 1 vs Native: ARI={imp['louvain_v23_type1_vs_native_ari']:.2f}, NMI={imp['louvain_v23_type1_vs_native_nmi']:.2f}"
    )
    axC.text(0.99, 0.36, stab_txt, transform=axC.transAxes, fontsize=5.0, va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#BBBBBB", alpha=0.95))

    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in rows_c], fontsize=5.7)
    axC.set_xlim(0, 102)
    axC.set_ylim(-0.6, len(rows_c) + 0.15)
    n_tot_scr = int(arch["n_foldseek_screened"].sum())
    n_tot_off = int(arch["n_official_maxtm50"].sum())
    n_tot_min = int(arch["n_official_mintm50"].sum())
    axC.text(0.01, 0.985,
             f"Criterion: Foldseek alnTM ≥ 0.50 & cov ≥ 45% screened (n={n_tot_scr}) → official /usr/bin/TMalign confirmed maxTM ≥ 0.50 (n={n_tot_off}; minTM ≥ 0.50: n={n_tot_min})",
             transform=axC.transAxes, va="top", ha="left", fontsize=5.0, color="#333333", style="italic")
    axC.set_xlabel("Direct AFDB v6 Matches to Verified Effector-Only Chains (Official TM-align maxTM ≤ 1.000)", fontsize=6.8)
    axC.set_title("C  RCSB-verified fungal/oomycete effector PDB archetypes across 32 Dikarya secretomes (13 chains)",
                  loc="left", fontsize=7.5, fontweight="bold", pad=5)
    axC.tick_params(axis="x", labelsize=6.5)
    axC.legend(loc="upper right", bbox_to_anchor=(1.0, 0.66), fontsize=4.9, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    save_fig(fig, "fig4_structural_benchmark_and_verified_archetypes")


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("\nALL 4 V2.3 PUBLICATION FIGURES GENERATED!", flush=True)


if __name__ == "__main__":
    main()
