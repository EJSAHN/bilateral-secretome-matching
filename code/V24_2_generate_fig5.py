"""
V2.4 Step 2: Generate Publication Figure 5 (300 DPI PNG + Vector TrueType PDF):
Non-Circular Covariate-Matched Structural Specificity, 18-Genus LOGO Holdout,
and Exhaustive Official TMalign.cpp Continuous Score Benchmark.

Reads strictly from frozen results/V24_* ledgers. Leaves figures/fig1-4 untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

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


def build_fig5():
    prim = pd.read_csv(RES / "V24_specificity_summary_by_method_and_stratum.csv")
    ortho = pd.read_csv(RES / "V24_scope_and_cathtop_orthogonal_validation.csv")
    logo = pd.read_csv(RES / "V24_specificity_family_and_genus_holdout.csv")
    smd = pd.read_csv(RES / "V24_covariate_balance_audit.csv")
    panel = pd.read_csv(RES / "V24_exhaustive_tmalign_continuous_panel.csv")
    js = json.loads((RES / "V24_specificity_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.65, 8.75))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], width_ratios=[1.14, 1.0], hspace=0.58, wspace=0.36)

    # =========================================================================
    # PANEL A: Fixed-Threshold Non-Circular Specificity Across Strata (CATH_HSF + SCOPe_SSF markers)
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    strata_order = [
        ("All_Pairs", "All CATH HSF\nn=3,293\n(89 fams)"),
        ("Remote_SeqUnion_Missed", "Remote\n(Seq-missed)\nn=2,852"),
        ("Cross_Phylum", "Cross-Phylum\nn=1,555\n(60 fams)"),
        ("Short_CysRich_SSPs", "Short Cys\n≤160aa, ≥2%C\nn=165"),
    ]
    methods = [
        ("V23_Type1_alnTM_exact", "Global alnTM ≥0.50", C_WINE),
        ("V23_Type1_minTM_exact", "Global minTM ≥0.50", C_BLUE),
        ("V23_Type2_3DiAA_alnTM_exact", "Local 3Di+AA (E≤1e-3)", C_TEAL),
        ("Sequence_Union", "Sequence Union", C_GRAY),
    ]

    x = np.arange(len(strata_order))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    scope_sub = ortho[ortho["ontology"] == "SCOPe_SSF"].set_index(["stratum", "method"])
    p_idx = prim.set_index(["stratum", "method"])

    for m_i, (m_key, m_lbl, col) in enumerate(methods):
        vals, err_lo, err_hi, fprs, sc_vals = [], [], [], [], []
        for s_key, _ in strata_order:
            r = p_idx.loc[(s_key, m_key)]
            v = 100.0 * float(r["tpr_macro_family_balanced"])
            lo = 100.0 * float(r["tpr_macro_ci_lo"])
            hi = 100.0 * float(r["tpr_macro_ci_hi"])
            vals.append(v)
            err_lo.append(max(0.0, v - lo))
            err_hi.append(max(0.0, hi - v))
            fprs.append(100.0 * float(r["fpr_matched"]))
            if (s_key, m_key) in scope_sub.index:
                sc_vals.append(100.0 * float(scope_sub.loc[(s_key, m_key), "tpr_macro_family_balanced"]))
            else:
                sc_vals.append(np.nan)
        xpos = x + offsets[m_i]
        axA.bar(
            xpos, vals, width=w * 0.90, color=col, alpha=0.88, edgecolor="white", linewidth=0.5,
            label=m_lbl, zorder=3,
        )
        axA.errorbar(
            xpos, vals, yerr=[err_lo, err_hi], fmt="none", ecolor=C_DARK,
            elinewidth=0.75, capsize=1.6, capthick=0.7, zorder=4,
        )
        # Overlay SCOPe_SSF orthogonal replication diamonds
        sc_arr = np.array(sc_vals, dtype=float)
        ok = ~np.isnan(sc_arr)
        axA.scatter(
            xpos[ok], sc_arr[ok], marker="D", s=15, facecolor="white",
            edgecolor=C_DARK, linewidth=0.75, zorder=5,
            label="SCOPe SSF replication" if m_i == 0 else None,
        )

    axA.set_xticks(x)
    axA.set_xticklabels([lbl for _, lbl in strata_order], fontsize=6.2)
    axA.set_ylabel("Family-balanced sensitivity (%)\n(95% family-cluster bootstrap CI)", fontsize=7.8)
    axA.set_ylim(0, 115)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.yaxis.grid(True, linestyle=":", alpha=0.45, zorder=0)
    axA.set_axisbelow(True)
    axA.tick_params(axis="y", labelsize=7.4)

    # Compact matched-negative FPR summary strip strictly inside top of Panel A
    axA.text(
        0.50, 0.975,
        "1:1 Matched-Neg FPR (All / Short Cys):\n"
        "alnTM 0.12%/0.00% | minTM 0.06%/0.00% | 3Di 0.00%",
        transform=axA.transAxes, ha="center", va="top", fontsize=5.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.6),
    )
    axA.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.9, handletextpad=0.4,
    )
    axA.set_title("A  CATH HSF & SCOPe SSF sensitivity", loc="left", fontsize=8.6, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL B: 18-Genus Leave-One-Genus-Out (LOGO) Holdout & Covariate Balance
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    m_keys = [m[0] for m in methods]
    m_short = ["Global\nalnTM", "Global\nminTM", "Local\n3Di+AA", "Seq\nUnion"]
    m_cols = [m[2] for m in methods]

    rng = np.random.default_rng(20261203)
    for i, (mk, col) in enumerate(zip(m_keys, m_cols)):
        sub = logo[logo["method"] == mk].sort_values("heldout_genus")
        y_all = 100.0 * sub["tpr_micro"].to_numpy()
        # Boxplot for all-pair LOGO TPR
        axB.boxplot(
            [y_all], positions=[i], widths=0.44, patch_artist=True, showfliers=False,
            medianprops=dict(color=C_DARK, linewidth=1.3),
            boxprops=dict(facecolor=col, alpha=0.30, edgecolor=col, linewidth=0.9),
            whiskerprops=dict(color=col, linewidth=0.8),
            capprops=dict(color=col, linewidth=0.8),
            zorder=2,
        )
        # Jittered genus points (highlight Colletotrichum & Moniliophthora!)
        jit = rng.uniform(-0.14, 0.14, size=len(sub))
        for j_idx, (_, row) in enumerate(sub.iterrows()):
            g = row["heldout_genus"]
            val = 100.0 * float(row["tpr_micro"])
            if g == "Moniliophthora":
                axB.scatter(i + jit[j_idx], val, s=34, marker="*", color=C_VERM, edgecolor=C_DARK, linewidth=0.4, zorder=6)
            elif g == "Colletotrichum":
                axB.scatter(i + jit[j_idx], val, s=24, marker="^", color=C_BLUE, edgecolor=C_DARK, linewidth=0.4, zorder=6)
            else:
                axB.scatter(i + jit[j_idx], val, s=12, color=col, alpha=0.75, edgecolor="none", zorder=4)
        # Overlay remote-only macro mean bar
        if mk != "Sequence_Union":
            rm = 100.0 * float(sub["tpr_remote_seq_missed"].mean())
            axB.hlines(rm, i - 0.22, i + 0.22, colors=C_DARK, linestyles="--", linewidth=1.1, zorder=5)

        # Annotate max LOGO matched-negative FPR cleanly above top whisker
        max_fpr = 100.0 * float(sub["fpr_matched"].max())
        top_y = max(float(np.max(y_all)), 5.0)
        axB.text(i, min(top_y + 3.8, 86.0), f"max FPR\n{max_fpr:.2f}%", ha="center", va="bottom", fontsize=5.8, color=C_DARK)

    axB.set_xticks(range(len(m_short)))
    axB.set_xticklabels(m_short, fontsize=7.0)
    axB.set_ylabel("Held-out genus sensitivity (%)\n(18-genus LOGO, CATH HSF)", fontsize=7.8)
    axB.set_ylim(-2, 115)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.yaxis.grid(True, linestyle=":", alpha=0.45, zorder=0)
    axB.set_axisbelow(True)
    axB.tick_params(axis="y", labelsize=7.4)

    # Compact covariate SMD & AF2 caveat strictly inside top of Panel B
    smd_max_all = js["max_abs_smd_post_match_cath_hsf_all"]
    smd_max_sc = js["max_abs_smd_post_match_cath_hsf_short_cys"]
    axB.text(
        0.50, 0.975,
        f"Match |SMD| ≤ {smd_max_all:.3f} (All), ≤ {smd_max_sc:.3f} (Short)\n"
        f"Cross-genus test (not AF2-PDB independent)",
        transform=axB.transAxes, ha="center", va="top", fontsize=5.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF9E6", edgecolor="#D4B86A", linewidth=0.6),
    )
    from matplotlib.lines import Line2D
    handles_b = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_VERM, markeredgecolor=C_DARK, markersize=7.5, label="Moniliophthora"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_BLUE, markeredgecolor=C_DARK, markersize=5.8, label="Colletotrichum"),
        Line2D([0], [0], color=C_DARK, linestyle="--", linewidth=1.1, label="Remote mean TPR"),
    ]
    axB.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=2, frameon=False, fontsize=6.4, columnspacing=0.8)
    axB.set_title("B  18-genus LOGO holdout", loc="left", fontsize=8.6, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL C: Exhaustive Prefilter-Free Official TMalign.cpp Panel (586 pos / 586 neg)
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    pos_all = panel[panel["label"] == 1]
    neg_all = panel[panel["label"] == 0]
    pos_sc = pos_all[pos_all["is_short_cys_rich"] == 1]
    neg_sc = neg_all[neg_all["is_short_cys_rich"] == 1]

    bins = np.linspace(0.10, 1.00, 31)
    axC.hist(neg_all["tmalign_mintm"], bins=bins, density=True, color=C_GRAY, alpha=0.50, edgecolor="white", linewidth=0.4, label="Matched distinct-fold neg (n=586)")
    axC.hist(pos_all["tmalign_mintm"], bins=bins, density=True, color=C_BLUE, alpha=0.55, edgecolor="white", linewidth=0.4, label="Same CATH HSF pos (n=586)")
    axC.hist(pos_sc["tmalign_mintm"], bins=bins, density=True, histtype="step", color=C_VERM, linewidth=1.45, label="Short Cys-rich pos (n=165)")
    axC.hist(neg_sc["tmalign_mintm"], bins=bins, density=True, histtype="step", color=C_DARK, linestyle="--", linewidth=1.1, label="Short Cys-rich neg (n=165)")

    axC.axvline(0.50, color=C_WINE, linestyle="--", linewidth=1.2, zorder=5)
    axC.text(0.518, axC.get_ylim()[1] * 0.92, "Fixed TM = 0.50\nMatched FPR = 0.00%\n(0/586; 0/165 short)", fontsize=6.4, color=C_WINE, va="top", fontweight="bold")
    axC.set_xlabel("Exhaustive official TM-align min(qTM, tTM)", fontsize=7.8)
    axC.set_ylabel("Probability density", fontsize=7.8)
    axC.set_xlim(0.10, 1.01)
    axC.tick_params(labelsize=7.3)
    axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, fontsize=6.5)
    axC.set_title("C  Prefilter-free official TM-align scores", loc="left", fontsize=8.6, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL D: Continuous ROC Curves (Exhaustive Official TMalign.cpp, Family-Cluster 95% CIs)
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    cs = js["exhaustive_tmalign_continuous_panel"]

    curves = [
        ("Short_CysRich_SSPs", "tmalign_mintm", panel["is_short_cys_rich"] == 1, C_VERM, "-", "Short Cys-rich minTM"),
        ("All_Panel", "tmalign_maxtm", np.ones(len(panel), dtype=bool), C_WINE, "-", "All panel maxTM"),
        ("All_Panel", "tmalign_mintm", np.ones(len(panel), dtype=bool), C_BLUE, "-", "All panel minTM"),
        ("Remote_SeqUnion_Missed", "tmalign_mintm", None, C_TEAL, "--", "Remote missed minTM"),
    ]
    rem_ids = set(panel.loc[(panel["label"] == 1) & (panel["call_seq_union"] == 0), "matched_pos_idx"])

    for s_key, scol, mask, col, ls, lbl in curves:
        if mask is None:
            sub = panel[panel["matched_pos_idx"].isin(rem_ids)]
        else:
            sub = panel[mask]
        fpr, tpr, _ = roc_curve(sub["label"].to_numpy(), sub[scol].to_numpy())
        auc_v = cs[s_key][scol]["auroc"]
        lo_v = cs[s_key][scol]["auroc_ci_lo"]
        hi_v = cs[s_key][scol]["auroc_ci_hi"]
        axD.plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.45, label=f"{lbl}: {auc_v:.3f} [{lo_v:.2f}–{hi_v:.2f}]")
        # Mark pre-specified TM=0.50 operating point!
        op_fpr = cs[s_key][scol]["fpr_at_050"]
        op_tpr = cs[s_key][scol]["tpr_at_050"]
        axD.scatter([op_fpr], [op_tpr], color=col, edgecolor=C_DARK, s=26, linewidth=0.6, zorder=6)

    axD.plot([0, 1], [0, 1], color=C_GRAY, linestyle=":", linewidth=0.9)
    axD.set_xlabel("False positive rate (1:1 matched distinct folds)", fontsize=7.8)
    axD.set_ylabel("True positive rate (sensitivity)", fontsize=7.8)
    axD.set_xlim(-0.02, 1.02)
    axD.set_ylim(-0.02, 1.02)
    axD.tick_params(labelsize=7.3)
    axD.grid(True, linestyle=":", alpha=0.40)
    axD.text(0.97, 0.06, "Circles = fixed TM ≥ 0.50\noperating points", ha="right", va="bottom", fontsize=6.2, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", linewidth=0.6))
    axD.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, fontsize=6.4)
    axD.set_title("D  Prefilter-free ROC (family-cluster CI)", loc="left", fontsize=8.6, fontweight="bold", pad=8)

    stem = "fig5_structural_specificity_and_holdout_benchmark"
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png (300 DPI) & {stem}.pdf", flush=True)


if __name__ == "__main__":
    build_fig5()
