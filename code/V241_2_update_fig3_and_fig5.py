"""
V2.4.1 Step 2: Update Publication Figures 3 and 5 (300 DPI PNG + Vector TrueType PDF):
  - Fig 3: Explicitly labels Louvain groups as operational structural communities, marks
           mixed-topology communities (†) from V241_community_annotation_purity_ledger.csv,
           and adds a bottom footnote clarifying enzyme names are representative/dominant
           annotations rather than per-member functional assignments.
  - Fig 5: Replaces 'holdout' / 'LOGO' with 'endpoint-genus stratified evaluation' (Panel B),
           explicitly shows exact observed FP/denominator ratios (4/3,293; 2/3,293; 0/3,293;
           0/165; 0/586; CI NA) in Panels A and C, and clarifies family-balanced pairwise
           sensitivity vs. non-independent endpoint-genus pair sharing.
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


def build_fig3_v241():
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    f70 = atlas[(atlas["atlas_pass_plddt70"] == True) & (atlas["struct_sf_tm1"].notna())].copy()
    expr = pd.read_csv(RES / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    ef = expr[(expr["expressed_inplanta"] == True) & (expr["pass_plddt70"] == True) & (expr["struct_sf_tm1"].notna())].copy()
    sfs = pd.read_csv(RES / "V23_superfamilies_atlas.csv")
    pur = pd.read_csv(RES / "V241_community_annotation_purity_ledger.csv").set_index("struct_sf_tm1")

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
        is_mixed = (sf_now in pur.index) and (str(pur.loc[sf_now, "purity_status"]) == "mixed_topology")
        dag = "†" if is_mixed else ""
        sf_lbls.append(f"{sf_now}{dag} {desc}")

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

    fig = plt.figure(figsize=(6.35, 7.55))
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
    ax_phy.set_title("A  Copy-density atlas of operational communities across 31 complete proteomes (Mper left)",
                     loc="left", fontsize=7.6, fontweight="bold", pad=16)

    imA = axA.imshow(dens, aspect="auto", cmap="YlGnBu", vmin=0, vmax=6.5, interpolation="nearest")
    axA.axvline(0.5, color="white", lw=2.0)
    axA.axvline(0.5, color=C_DARK, lw=0.8, linestyle="--")
    axA.axvline(11.5, color="black", lw=1.4)
    axA.set_yticks(np.arange(len(sf_ids)))
    axA.set_yticklabels(sf_lbls, fontsize=5.8)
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
    axB.set_yticklabels(sf_lbls, fontsize=5.8)
    axB.set_xticks(np.arange(len(c_ids)))
    axB.set_xticklabels(c_lbls, fontsize=5.8)
    for j, tk in enumerate(axB.get_xticklabels()):
        if j < 4:
            tk.set_fontweight("bold")
    axB.text(1.5, -0.78, "CORE HEMIBIOTROPHS", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_DARK)
    axB.text(6.0, -0.78, "AUXILIARY CONTRASTS (Not in Core BSI)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#555555")
    axB.set_title("B  Stage-resolved expression (mean BSI: early − late log₂FC; · = absent/unexpressed, ▸/◂ = |BSI|>4)",
                  loc="left", fontsize=7.4, fontweight="bold", pad=16)
    cbB = fig.colorbar(imB, cax=axB_cb)
    cbB.set_label("Mean BSI (clipped ±4)", fontsize=6.2)
    cbB.ax.tick_params(labelsize=5.8)

    leg_a = [
        Patch(facecolor=C_VERM, label="Basidio / Hemi"), Patch(facecolor=C_BLUE, label="Asco"),
        Patch(facecolor=C_TEAL, label="Biotroph"), Patch(facecolor=C_ROSE, label="Necrotroph"),
        Patch(facecolor=C_GRAY, label="Saprotroph"), Patch(facecolor=C_SKY, label="Symbiont"),
    ]
    ax_phy.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.0, 1.04), ncol=6, fontsize=5.2, frameon=False, handlelength=0.9, columnspacing=0.8)

    fig.text(
        0.50, 0.02,
        "Row labels denote representative/dominant annotations of operational Louvain structural communities, not per-member functional assignments;\n"
        "† marks communities with >1 unique CATH topology among direct annotated members (see Supplementary Table S28).",
        ha="center", va="top", fontsize=5.6, color="#444444", style="italic",
    )
    save_fig(fig, "fig3_copy_density_and_stage_atlas")


def build_fig5_v241():
    prim = pd.read_csv(RES / "V241_specificity_summary_by_method_and_stratum.csv")
    ortho = pd.read_csv(RES / "V241_scope_and_cathtop_orthogonal_validation.csv")
    gstrat = pd.read_csv(RES / "V241_specificity_genus_stratified_evaluation.csv")
    panel = pd.read_csv(RES / "V24_exhaustive_tmalign_continuous_panel.csv")
    js = json.loads((RES / "V241_specificity_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.70, 8.85))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], width_ratios=[1.14, 1.0], hspace=0.58, wspace=0.37)

    # =========================================================================
    # PANEL A: Fixed-Threshold Non-Circular Specificity Across Strata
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
        vals, err_lo, err_hi, sc_vals = [], [], [], []
        for s_key, _ in strata_order:
            r = p_idx.loc[(s_key, m_key)]
            v = 100.0 * float(r["tpr_macro_family_balanced"])
            lo = 100.0 * float(r["tpr_macro_ci_lo"])
            hi = 100.0 * float(r["tpr_macro_ci_hi"])
            vals.append(v)
            err_lo.append(max(0.0, v - lo))
            err_hi.append(max(0.0, hi - v))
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
        sc_arr = np.array(sc_vals, dtype=float)
        ok = ~np.isnan(sc_arr)
        axA.scatter(
            xpos[ok], sc_arr[ok], marker="D", s=15, facecolor="white",
            edgecolor=C_DARK, linewidth=0.75, zorder=5,
            label="SCOPe SSF replication" if m_i == 0 else None,
        )

    axA.set_xticks(x)
    axA.set_xticklabels([lbl for _, lbl in strata_order], fontsize=6.2)
    axA.set_ylabel("Family-balanced pairwise sensitivity (%)\n(95% family-cluster bootstrap CI)", fontsize=7.6)
    axA.set_ylim(0, 117)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.yaxis.grid(True, linestyle=":", alpha=0.45, zorder=0)
    axA.set_axisbelow(True)
    axA.tick_params(axis="y", labelsize=7.4)

    # V241-1: Show exact observed FP/denominator counts explicitly (no guaranteed-zero claim!)
    axA.text(
        0.50, 0.975,
        "Observed 1:1 diff-top neg FP (All / Short Cys):\n"
        "alnTM 4/3,293 / 0/165 | minTM 2/3,293 / 0/165 | 3Di 0/3,293 / 0/165",
        transform=axA.transAxes, ha="center", va="top", fontsize=5.35, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.6),
    )
    axA.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=2, frameon=False,
        fontsize=6.4, columnspacing=0.9, handletextpad=0.4,
    )
    axA.set_title("A  CATH HSF & SCOPe SSF pairwise sensitivity", loc="left", fontsize=8.4, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL B: V241-2 Endpoint-Genus Stratified Evaluation (NOT independent holdout!)
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    m_keys = [m[0] for m in methods]
    m_short = ["Global\nalnTM", "Global\nminTM", "Local\n3Di+AA", "Seq\nUnion"]
    m_cols = [m[2] for m in methods]

    rng = np.random.default_rng(20261203)
    for i, (mk, col) in enumerate(zip(m_keys, m_cols)):
        sub = gstrat[gstrat["method"] == mk].sort_values("endpoint_genus")
        y_all = 100.0 * sub["tpr_micro"].to_numpy()
        axB.boxplot(
            [y_all], positions=[i], widths=0.44, patch_artist=True, showfliers=False,
            medianprops=dict(color=C_DARK, linewidth=1.3),
            boxprops=dict(facecolor=col, alpha=0.30, edgecolor=col, linewidth=0.9),
            whiskerprops=dict(color=col, linewidth=0.8),
            capprops=dict(color=col, linewidth=0.8),
            zorder=2,
        )
        jit = rng.uniform(-0.14, 0.14, size=len(sub))
        for j_idx, (_, row) in enumerate(sub.iterrows()):
            g = row["endpoint_genus"]
            val = 100.0 * float(row["tpr_micro"])
            if g == "Moniliophthora":
                axB.scatter(i + jit[j_idx], val, s=34, marker="*", color=C_VERM, edgecolor=C_DARK, linewidth=0.4, zorder=6)
            elif g == "Colletotrichum":
                axB.scatter(i + jit[j_idx], val, s=24, marker="^", color=C_BLUE, edgecolor=C_DARK, linewidth=0.4, zorder=6)
            else:
                axB.scatter(i + jit[j_idx], val, s=12, color=col, alpha=0.75, edgecolor="none", zorder=4)
        if mk != "Sequence_Union":
            rm = 100.0 * float(sub["tpr_remote_seq_missed"].mean())
            axB.hlines(rm, i - 0.22, i + 0.22, colors=C_DARK, linestyles="--", linewidth=1.1, zorder=5)

        max_fpr = 100.0 * float(sub["fpr_matched"].max())
        top_y = max(float(np.max(y_all)), 5.0)
        axB.text(i, min(top_y + 3.8, 86.0), f"max obs.\n{max_fpr:.2f}%", ha="center", va="bottom", fontsize=5.7, color=C_DARK)

    axB.set_xticks(range(len(m_short)))
    axB.set_xticklabels(m_short, fontsize=7.0)
    axB.set_ylabel("Endpoint-genus sensitivity (%)\n(18 genera; shared cross-genus pairs)", fontsize=7.5)
    axB.set_ylim(-2, 117)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.yaxis.grid(True, linestyle=":", alpha=0.45, zorder=0)
    axB.set_axisbelow(True)
    axB.tick_params(axis="y", labelsize=7.4)

    smd_max_all = js["max_abs_smd_post_match_cath_hsf_all"]
    smd_max_sc = js["max_abs_smd_post_match_cath_hsf_short_cys"]
    axB.text(
        0.50, 0.975,
        f"Match |SMD| ≤ {smd_max_all:.3f} (All), ≤ {smd_max_sc:.3f} (Short)\n"
        f"Shared endpoint pairs (not independent holdout / AF2)",
        transform=axB.transAxes, ha="center", va="top", fontsize=5.35, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF9E6", edgecolor="#D4B86A", linewidth=0.6),
    )
    handles_b = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_VERM, markeredgecolor=C_DARK, markersize=7.5, label="Moniliophthora"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_BLUE, markeredgecolor=C_DARK, markersize=5.8, label="Colletotrichum"),
        Line2D([0], [0], color=C_DARK, linestyle="--", linewidth=1.1, label="Remote mean TPR"),
    ]
    axB.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=2, frameon=False, fontsize=6.4, columnspacing=0.8)
    axB.set_title("B  Endpoint-genus stratified evaluation", loc="left", fontsize=8.4, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL C: Exhaustive Prefilter-Free Official TMalign.cpp Panel (586 + 586 = 1,172)
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    pos_all = panel[panel["label"] == 1]
    neg_all = panel[panel["label"] == 0]
    pos_sc = pos_all[pos_all["is_short_cys_rich"] == 1]
    neg_sc = neg_all[neg_all["is_short_cys_rich"] == 1]

    bins = np.linspace(0.10, 1.00, 31)
    axC.hist(neg_all["tmalign_mintm"], bins=bins, density=True, color=C_GRAY, alpha=0.50, edgecolor="white", linewidth=0.4, label="Matched diff-top neg (n=586)")
    axC.hist(pos_all["tmalign_mintm"], bins=bins, density=True, color=C_BLUE, alpha=0.55, edgecolor="white", linewidth=0.4, label="Same CATH HSF pos (n=586)")
    axC.hist(pos_sc["tmalign_mintm"], bins=bins, density=True, histtype="step", color=C_VERM, linewidth=1.45, label="Short Cys-rich pos (n=165)")
    axC.hist(neg_sc["tmalign_mintm"], bins=bins, density=True, histtype="step", color=C_DARK, linestyle="--", linewidth=1.1, label="Short Cys-rich neg (n=165)")

    axC.axvline(0.50, color=C_WINE, linestyle="--", linewidth=1.2, zorder=5)
    axC.text(0.518, axC.get_ylim()[1] * 0.92, "Fixed TM = 0.50\nObserved 0/586 neg\n(0/165 short; CI NA)", fontsize=6.2, color=C_WINE, va="top", fontweight="bold")
    axC.set_xlabel("Exhaustive official TM-align min(qTM, tTM)", fontsize=7.8)
    axC.set_ylabel("Probability density", fontsize=7.8)
    axC.set_xlim(0.10, 1.01)
    axC.tick_params(labelsize=7.3)
    axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, fontsize=6.5)
    axC.set_title("C  Prefilter-free official TM-align scores", loc="left", fontsize=8.4, fontweight="bold", pad=8)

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
        op_fpr = cs[s_key][scol]["fpr_at_050"]
        op_tpr = cs[s_key][scol]["tpr_at_050"]
        axD.scatter([op_fpr], [op_tpr], color=col, edgecolor=C_DARK, s=26, linewidth=0.6, zorder=6)

    axD.plot([0, 1], [0, 1], color=C_GRAY, linestyle=":", linewidth=0.9)
    axD.set_xlabel("False positive rate (1:1 diff-top matched neg)", fontsize=7.7)
    axD.set_ylabel("True positive rate (sensitivity)", fontsize=7.8)
    axD.set_xlim(-0.02, 1.02)
    axD.set_ylim(-0.02, 1.02)
    axD.tick_params(labelsize=7.3)
    axD.grid(True, linestyle=":", alpha=0.40)
    axD.text(0.97, 0.06, "Circles = fixed TM ≥ 0.50\noperating points", ha="right", va="bottom", fontsize=6.2, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", linewidth=0.6))
    axD.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, fontsize=6.4)
    axD.set_title("D  Prefilter-free ROC (family-cluster CI)", loc="left", fontsize=8.4, fontweight="bold", pad=8)

    save_fig(fig, "fig5_structural_specificity_and_holdout_benchmark")


def main():
    build_fig3_v241()
    build_fig5_v241()
    print("V2.4.1 Figures 3 and 5 updated!", flush=True)


if __name__ == "__main__":
    main()
