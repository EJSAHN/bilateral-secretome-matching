"""
V3.2.2 Step 1 (Figures): Copy verified V3.2.1 Figures 1-5 unchanged to v322_fig1..5
(zero drift on approved figures!) and apply the single requested V3.2.2 box-width
polish on Figure 6D (widening 'Caution / Abstain (536)' and 'Unresolved Match (283)'
boxes + tightening the stage-policy box text), then audit all 6 PDFs with PyMuPDF.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401
import V321_3_generate_v321_figures as f321  # noqa: E402

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = _env.RESULTS_DIR
FIG = Path(_env.PROJECT_ROOT) / "figures"


def make_fig6_v322():
    arch32 = pd.read_csv(RES / "V23_pdb_archetype_summary.csv")
    arch_ext = pd.read_csv(RES / "V31_external_pdb_archetypes_v31.csv")
    val10 = pd.read_csv(RES / "V21_stratified_seq30_propagation_validation.csv")

    fig = plt.figure(figsize=(6.25, 5.30))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0], hspace=0.50, wspace=0.56)

    # Panel A (preserved exact V3.2.1 approved layout)
    ax = fig.add_subplot(gs[0, 0])
    f321.panel_lbl(ax, "A", x=-0.20, y=1.13)
    fams = ["Cerato-platanin", "NLP", "MAX", "LysM", "LARS", "SnTox3", "SIN1/SIB1 (Model 1)"]
    flbls = ["Cerato-\nplat.", "NLP", "MAX", "LysM", "LARS", "SnTox3", "SIN1/\nSIB1"]
    a32 = arch32.set_index("fold_family")
    n32_max = [int(a32.loc[f, "n_official_maxtm50"]) for f in fams]
    n32_min = [int(a32.loc[f, "n_official_mintm50"]) for f in fams]
    xf = np.arange(len(fams)) * 1.24
    w = 0.38
    ax.bar(xf - w / 2 - 0.03, n32_max, w, color=f321.C_SKY, edgecolor=f321.C_BLUE, lw=0.5, label="maxTM ≥ 0.50")
    ax.bar(xf + w / 2 + 0.03, n32_min, w, color=f321.C_BLUE, label="minTM ≥ 0.50")
    for i in range(len(fams)):
        ax.text(xf[i] - w / 2 - 0.05, n32_max[i] + 1.6, f"{n32_max[i]}", ha="center", va="bottom", fontsize=6.0, color=f321.C_DARK)
        ax.text(xf[i] + w / 2 + 0.09, n32_min[i] + 1.6, f"{n32_min[i]}", ha="center", va="bottom", fontsize=6.0, color=f321.C_BLUE, fontweight="bold")
    ax.set_xlim(-0.62, xf[-1] + 0.68)
    ax.set_xticks(xf)
    ax.set_xticklabels(flbls, fontsize=6.0)
    ax.set_ylabel("Confirmed Matches ($\\it{n}$)")
    ax.set_ylim(0, 76)
    ax.set_title("32-Sp. Verified PDB Effector Matches")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.0)

    # Panel B
    ax = fig.add_subplot(gs[0, 1])
    f321.panel_lbl(ax, "B", x=-0.34, y=1.13)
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
        col = f321.C_ORNG if "positive_control" in role else (f321.C_TEAL if "Oomycota" in kg else f321.C_BLUE)
        ax.barh(yi, nh, height=0.62, color=col, alpha=0.35, edgecolor=col, lw=0.7)
        ax.barh(yi, nm, height=0.62, color=col, alpha=0.92)
        ax.text(nh + 0.45, yi, f"{nm}/{nh}", va="center", ha="left", fontsize=6.0, color=f321.C_DARK, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels([c[3] for c in cats], fontsize=6.0)
    ax.set_xlabel("External Matches (Solid = minTM ≥ 0.50)")
    ax.set_xlim(0, 22)
    ax.set_title("External PDB: Candidates vs. Controls")
    ax.text(0.98, 0.04, "*$\\it{P.\\ lingam}$ ≡ $\\it{L.\\ maculans}$\n0 oomyc. MAX/LARS/SnTox3", transform=ax.transAxes, ha="right", fontsize=6.0, color=f321.C_DARK)

    # Panel C
    ax = fig.add_subplot(gs[1, 0])
    f321.panel_lbl(ax, "C", x=-0.20, y=1.13)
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
        patch.set_facecolor(f321.C_VERM if s in ("Mror", "Mlar", "Pgra", "Umay", "Asol", "Aost") else f321.C_BLUE)
        patch.set_alpha(0.68)
    ax.axhline(0.50, color=f321.C_GRAY, ls="--", lw=0.8)
    ax.set_xticks(np.arange(1, len(sp_ord) + 1))
    ax.set_xticklabels([sp_lbl_map.get(s, r"$\it{" + s + "}$") for s in sp_ord], fontsize=6.0, rotation=38, ha="right")
    ax.set_ylabel("Member–Rep Official minTM")
    ax.set_ylim(0.18, 1.06)
    ax.set_title(f"Seq30 Propagation ($\\mathbfit{{n}}$ = {len(v_ok)})")
    ax.text(0.03, 0.04, f"Median = {med_all:.2f} ({pct_50:.1f}% ≥ 0.50)", transform=ax.transAxes, fontsize=6.0, color=f321.C_DARK)

    # Panel D — V3.2.2 widened middle boxes with clean symmetric gaps & breathing room!
    ax = fig.add_subplot(gs[1, 1])
    f321.panel_lbl(ax, "D", x=-0.16, y=1.13)
    ax.axis("off")
    ax.set_xlim(-0.55, 10.65)
    ax.set_ylim(-0.3, 10.2)
    ax.set_title("Decoupled Atlas Query Workflow", pad=4)

    def box(x0, y0, w0, h0, txt, fc, ec, tc="black", fs=6.0, bold=False):
        rect = patches.FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.08,rounding_size=0.22",
                                      facecolor=fc, edgecolor=ec, lw=0.85)
        ax.add_patch(rect)
        ax.text(x0 + w0 / 2, y0 + h0 / 2, txt, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.12)

    box(-0.30, 8.15, 10.70, 1.65, "Validated FASTA + PDB/mmCIF\nMMseqs2 + Foldseek + TM-align", "#EEF5FA", f321.C_BLUE, bold=True)
    ax.annotate("", xy=(5.05, 7.15), xytext=(5.05, 8.02), arrowprops=dict(arrowstyle="->", lw=0.95, color=f321.C_DARK))
    box(-0.30, 5.35, 10.70, 1.65, "Gate 1 (minTM) × Gate 2 (CATH)\nDecoupled fold & purity triage", "#FDF6EC", f321.C_ORNG, bold=True)
    ax.annotate("", xy=(1.20, 4.30), xytext=(3.05, 5.22), arrowprops=dict(arrowstyle="->", lw=0.85, color=f321.C_TEAL))
    ax.annotate("", xy=(4.80, 4.30), xytext=(5.05, 5.22), arrowprops=dict(arrowstyle="->", lw=0.85, color=f321.C_BLUE))
    ax.annotate("", xy=(8.65, 4.30), xytext=(7.05, 5.22), arrowprops=dict(arrowstyle="->", lw=0.85, color=f321.C_VERM))
    box(-0.32, 2.40, 3.05, 1.75, "High-Conf\nPure (626)", "#E8F6F1", f321.C_TEAL, bold=True)
    box(3.12, 2.40, 3.36, 1.75, "Unresolved\nMatch (283)", "#EBF3FA", f321.C_BLUE, bold=True)
    box(6.87, 2.40, 3.55, 1.75, "Caution /\nAbstain (536)", "#FDEEE9", f321.C_VERM, bold=True)
    box(-0.30, 0.15, 10.70, 1.65, "Stage Policy: Empirical genus/organ\nlimits; test stage independently", "#F4F6F7", f321.C_GRAY)

    f321.save_fig(fig, "v322_fig6_archetypes_and_atlas_resource")


def main():
    print("=== V3.2.2 FIGURES: PRESERVING APPROVED FIGS 1-5 & POLISHING FIG 6D ===", flush=True)
    stems_1_to_5 = [
        "fig1_external_rescue_and_tiers",
        "fig2_pareto_bridge_chimerism",
        "fig3_specificity_calibration_and_ablation",
        "fig4_expression_positive_control_and_decay",
        "fig5_core_surface_mechanistic_baseline",
    ]
    for st in stems_1_to_5:
        for ext in (".png", ".pdf"):
            shutil.copyfile(FIG / f"v321_{st}{ext}", FIG / f"v322_{st}{ext}")
    make_fig6_v322()

    stems = [f"v322_{s}" for s in stems_1_to_5] + ["v322_fig6_archetypes_and_atlas_resource"]
    report = f321.audit_all_pdfs(stems)
    (RES / "V322_figure_geometry_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\nALL 6 V3.2.2 FIGURES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
