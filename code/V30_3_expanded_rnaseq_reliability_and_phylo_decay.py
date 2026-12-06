"""
V3.0 Module 3: Expanded Multi-Order Stage-Resolved Infection RNA-seq, Exact Biological-Replicate
Reliability Ceilings (Spearman-Brown r_kk), Reliability-Disattenuated Phylogenetic Decay Curve,
and Out-of-Species Sequence-vs-Structure Expression Transfer Benchmark
(Frozen Protocol v3.0: protocol/protocol_v3_0_transferability_upgrade.json).

1. Loads all existing replicated GEO raw count matrices (Mper, Mror, Cgra, Chig, Cinc, Ctof, Umay)
   PLUS two newly curated, 100%-verified replicated in-planta infection datasets:
   - Colletotrichum orbiculare (GSE178879; Nicotiana benthamiana 3 dpi vs 7 dpi, 3+3 reps,
     555/555 exact OLN match, raw STAR counts -> fungal-only log2[CPM+1]).
   - Fusarium graminearum (GSE213960; wheat 24 hpi vs 48 hpi, 3+3 reps, Hypocreales = NEW
     independent Ascomycota order, 613/620 exact FGRAMPH1_01T<->01G match; author TPM ->
     log2[TPM+1], explicitly flagged separately from raw-count CPM contrasts).
2. Computes exact analytical disjoint-replicate-pair single-replicate reliability (r_1) and
   k-replicate Spearman-Brown reliability ceiling (r_kk) at BOTH gene level and structural
   community mean-BSI level (R1_alnTM and pure R2_minTM) for every replicated contrast!
3. Builds the full pairwise Contrast x Contrast phylogenetic decay table across 4 taxonomic
   scales (Within-Species -> Within-Genus -> Within-Class/Different-Order -> Cross-Phylum >500 Myr)
   with both raw Spearman rho and reliability-disattenuated rho_disatt = rho / sqrt(r_kk_A * r_kk_B),
   plus expanded Core-5 cross-phylum B = 10,000 stratified permutations (seed = 20263004).
4. Benchmarks Out-of-Species gene-level BSI transfer (Sequence-Union only vs R1_alnTM vs
   R1_NonMixed vs pure R2_minTM vs Hybrid Seq+R2) on held-out pathogens keeping ALL expressed
   folded SSPs in the honest full denominator (Coverage, Abstention, Spearman rho, MAE, Top-Q recall).
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
GEO_DIR = _env.DATA_RAW / "geo_rnaseq"
RES = _env.RESULTS_DIR
SEED_DECAY = 20263004


def log2_cpm(mat: pd.DataFrame) -> pd.DataFrame:
    x = mat.apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    lib = x.sum(axis=0).replace(0.0, 1.0)
    return np.log2(x.div(lib, axis=1) * 1e6 + 1.0)


def log2_tpm(mat: pd.DataFrame) -> pd.DataFrame:
    x = mat.apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    return np.log2(x + 1.0)


def spearman_brown(r1: float, k: float) -> float:
    if not np.isfinite(r1):
        return np.nan
    if r1 <= 0.0:
        return 0.0
    return float((k * r1) / (1.0 + (k - 1.0) * r1))


def compute_disjoint_replicate_reliability(
    lcpm: pd.DataFrame,
    early_cols: list[str],
    late_cols: list[str],
    gene_to_comm: dict[str, str],
    expressed_genes: set[str],
) -> dict:
    """
    Exact disjoint-replicate-pair reliability of gene-level and community-mean BSI.
    Two single-replicate contrasts (e_i - l_j) and (e_i' - l_j') with i!=i' and j!=j' share
    ZERO biological replicates. Their mean Spearman correlation r_1 gives exact single-replicate
    reliability, and Spearman-Brown r_kk gives k-replicate mean reliability!
    """
    ec = [c for c in early_cols if c in lcpm.columns]
    lc = [c for c in late_cols if c in lcpm.columns]
    genes = sorted(g for g in lcpm.index.astype(str) if g in expressed_genes and g in gene_to_comm)
    if len(ec) < 2 or len(lc) < 2 or len(genes) < 20:
        return {"k_early": len(ec), "k_late": len(lc), "n_genes": len(genes), "n_comms": 0, "gene_r1": np.nan, "gene_rkk": np.nan, "comm_r1": np.nan, "comm_rkk": np.nan}

    sub = lcpm.loc[genes, ec + lc]
    comm_arr = pd.Series([gene_to_comm[g] for g in genes], index=genes)
    n_comms = int(comm_arr.nunique())

    # Precompute single-replicate gene & community BSI vectors for all (i, j) pairs
    # Cap at <= 4 early x 4 late to keep exact enumeration fast (for Umay 9x6, group into 3 bio-rep blocks!)
    if len(ec) > 4 or len(lc) > 4:
        # Group into biological replicate suffixes _1, _2, _3 if present (e.g. Umay!)
        rep_e = {r: [c for c in ec if c.endswith(f"_{r}")] for r in ["1", "2", "3"]}
        rep_l = {r: [c for c in lc if c.endswith(f"_{r}")] for r in ["1", "2", "3"]}
        if all(rep_e.values()) and all(rep_l.values()):
            e_vecs = [sub[rep_e[r]].mean(axis=1) for r in ["1", "2", "3"]]
            l_vecs = [sub[rep_l[r]].mean(axis=1) for r in ["1", "2", "3"]]
        else:
            # Take deterministic 3 balanced chunks
            e_vecs = [sub[ec[i::3]].mean(axis=1) for i in range(3)]
            l_vecs = [sub[lc[i::3]].mean(axis=1) for i in range(3)]
    else:
        e_vecs = [sub[c] for c in ec]
        l_vecs = [sub[c] for c in lc]

    ke, kl = len(e_vecs), len(l_vecs)
    k_eff = 2.0 * ke * kl / (ke + kl)  # harmonic mean replicate count
    g_bsi = {}
    c_bsi = {}
    for i in range(ke):
        for j in range(kl):
            bv = e_vecs[i] - l_vecs[j]
            g_bsi[(i, j)] = bv.values
            c_bsi[(i, j)] = bv.groupby(comm_arr).mean().values

    r1_g_list, r1_c_list = [], []
    pairs = list(g_bsi.keys())
    for a_idx in range(len(pairs)):
        i1, j1 = pairs[a_idx]
        for b_idx in range(a_idx + 1, len(pairs)):
            i2, j2 = pairs[b_idx]
            if i1 == i2 or j1 == j2:
                continue  # MUST share ZERO replicates!
            rg, _ = stats.spearmanr(g_bsi[(i1, j1)], g_bsi[(i2, j2)])
            rc, _ = stats.spearmanr(c_bsi[(i1, j1)], c_bsi[(i2, j2)])
            if np.isfinite(rg):
                r1_g_list.append(float(rg))
            if np.isfinite(rc):
                r1_c_list.append(float(rc))

    r1_g = float(np.mean(r1_g_list)) if r1_g_list else np.nan
    r1_c = float(np.mean(r1_c_list)) if r1_c_list else np.nan
    return {
        "k_early": ke, "k_late": kl, "k_eff": round(k_eff, 2),
        "n_disjoint_pairs": len(r1_g_list),
        "n_genes": len(genes), "n_comms": n_comms,
        "gene_r1": round(r1_g, 4),
        "gene_rkk": round(spearman_brown(r1_g, k_eff), 4),
        "comm_r1": round(r1_c, 4),
        "comm_rkk": round(spearman_brown(r1_c, k_eff), 4),
    }


def load_new_corb_and_fgra(atlas: pd.DataFrame, meta: pd.DataFrame, reg_map: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Load & strictly 1:1 OLN-map C. orbiculare (GSE178879) and F. graminearum (GSE213960)."""
    r1_acc = dict(zip(reg_map["accession"], reg_map["R1_alnTM_Louvain_res1"]))
    r2_acc = dict(zip(reg_map["accession"], reg_map["R2_minTM_Louvain_res1"]))
    r1_pur = dict(zip(reg_map["accession"], reg_map["R1_alnTM_Louvain_res1_purity_status"]))

    new_frames = []
    raw_lcpm_store = {}

    # --- 1. C. orbiculare (GSE178879, local raw STAR counts) ---
    corb_df = pd.read_csv(GEO_DIR / "C_orbiculare_GSE178879_GSE178879_Corb.STAR.subreadscounts.csv.gz", index_col=0)
    corb_df.index = corb_df.index.astype(str).str.replace(r"\.t\d+$", "", regex=True)
    # Collapse duplicate transcripts if any (verify 0 duplicates)
    if corb_df.index.duplicated().any():
        corb_df = corb_df.groupby(corb_df.index).sum()
    ec_co = ["Co_3DPI.1", "Co_3DPI.2", "Co_3DPI.3"]
    lc_co = ["Co_7DPI.1", "Co_7DPI.2", "Co_7DPI.3"]
    cc_co = ["Co_C.1", "Co_C.2", "Co_C.3"]
    lcpm_co = log2_cpm(corb_df[ec_co + lc_co + cc_co])
    raw_lcpm_store["GSE178879_Corb_Core"] = (lcpm_co, ec_co, lc_co)

    # Exact 1:1 OLN mapping for Corb (Cob_v*)
    sub_m = meta[meta["short"] == "Corb"].copy()
    sub_a = atlas[atlas["short"] == "Corb"].set_index("accession")
    rows_co = []
    seen_g, seen_a = set(), set()
    for row in sub_m.itertuples(index=False):
        acc = str(row.accession)
        if acc not in sub_a.index:
            continue
        g_toks = [t for t in str(row.gene_names).split() if t.startswith("Cob_v") and t in lcpm_co.index]
        if len(g_toks) != 1:
            continue
        gid = g_toks[0]
        if gid in seen_g or acc in seen_a:
            continue
        seen_g.add(gid); seen_a.add(acc)
        ar = sub_a.loc[acc]
        em = float(lcpm_co.loc[gid, ec_co].mean())
        lm = float(lcpm_co.loc[gid, lc_co].mean())
        cm = float(lcpm_co.loc[gid, cc_co].mean())
        mx = float(lcpm_co.loc[gid, ec_co + lc_co].max())
        rep = str(ar["seq30_rep"])
        c_r1 = r1_acc.get(acc, r1_acc.get(rep, np.nan))
        c_r2 = r2_acc.get(acc, r2_acc.get(rep, np.nan))
        p_r1 = r1_pur.get(acc, r1_pur.get(rep, "unknown"))
        rows_co.append({
            "contrast_id": "GSE178879_Corb_Core",
            "source_species": "Corb", "phylum": "Ascomycota", "genus": "Colletotrichum",
            "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "contrast_tier": "Core_Hemibiotroph_Expanded",
            "normalization": "fungal_only_log2CPM",
            "source_gene_id": gid, "structural_template_accession": acc,
            "mapping_method": "exact_OLN_stripped_isoform",
            "log2_early": em, "log2_late": lm, "log2_ctrl": cm,
            "max_inplanta_log2": mx, "bsi_early_minus_late": em - lm,
            "expressed_inplanta": mx >= 1.0,
            "pass_plddt70": bool(ar["atlas_pass_plddt70"]),
            "template_mature_len": float(ar["mature_len"]),
            "template_plddt": float(ar["member_direct_plddt"]) if pd.notna(ar["member_direct_plddt"]) else float(ar["representative_plddt"]),
            "struct_sf_tm1": str(ar["struct_sf_tm1"]) if pd.notna(ar["struct_sf_tm1"]) else "",
            "R1_comm": c_r1, "R2_comm": c_r2, "R1_purity_status": p_r1,
            "seq30_rep": rep, "has_pfam_or_ipr": bool(ar["has_pfam_or_ipr"]),
        })
    df_co = pd.DataFrame(rows_co)
    print(f"  [NEW Corb GSE178879] Mapped {len(df_co)} unique 1:1 SSPs -> {int((df_co['expressed_inplanta'] & df_co['pass_plddt70']).sum())} expressed & pLDDT>=70 (median BSI={df_co.loc[df_co['expressed_inplanta'] & df_co['pass_plddt70'], 'bsi_early_minus_late'].median():+.3f})", flush=True)
    new_frames.append(df_co)

    # --- 2. F. graminearum (GSE213960, wheat 0/24/48 hpi TPM xlsx, Hypocreales!) ---
    fg_cache = GEO_DIR / "F_graminearum_GSE213960_PH1_0_24_48hpi_TPM.xlsx"
    if not fg_cache.exists():
        u_fg = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE213nnn/GSE213960/suppl/GSE213960_PH-1.0vs24vs48hpi.all.genes.TPM.xlsx"
        req = urllib.request.Request(u_fg, headers={"User-Agent": "SUSS-Atlas-V30/1.0"})
        fg_cache.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    fg_raw = pd.read_excel(fg_cache, skiprows=1)
    # Columns: ['Gene ID', 'rep1', 'rep2', 'rep3', 'rep1.1', 'rep2.1', 'rep3.1', 'rep1.2', 'rep2.2', 'rep3.2']
    fg_raw.columns = ["gene_id", "0hpi_1", "0hpi_2", "0hpi_3", "24hpi_1", "24hpi_2", "24hpi_3", "48hpi_1", "48hpi_2", "48hpi_3"]
    fg_raw = fg_raw.dropna(subset=["gene_id"]).copy()
    fg_raw["gene_id"] = fg_raw["gene_id"].astype(str).str.strip()
    fg_raw = fg_raw[~fg_raw["gene_id"].duplicated(keep="first")].set_index("gene_id")
    ec_fg = ["24hpi_1", "24hpi_2", "24hpi_3"]
    lc_fg = ["48hpi_1", "48hpi_2", "48hpi_3"]
    cc_fg = ["0hpi_1", "0hpi_2", "0hpi_3"]
    ltpm_fg = log2_tpm(fg_raw[ec_fg + lc_fg + cc_fg])
    raw_lcpm_store["GSE213960_Fgra_EarlySwitch"] = (ltpm_fg, ec_fg, lc_fg)

    sub_mf = meta[meta["short"] == "Fgra"].copy()
    sub_af = atlas[atlas["short"] == "Fgra"].set_index("accession")
    rows_fg = []
    seen_g, seen_a = set(), set()
    for row in sub_mf.itertuples(index=False):
        acc = str(row.accession)
        if acc not in sub_af.index:
            continue
        g_toks = [t.replace("T", "G") for t in str(row.gene_names).split() if t.startswith("FGRAMPH1_") and t.replace("T", "G") in ltpm_fg.index]
        g_toks = sorted(set(g_toks))
        if len(g_toks) != 1:
            continue
        gid = g_toks[0]
        if gid in seen_g or acc in seen_a:
            continue
        seen_g.add(gid); seen_a.add(acc)
        ar = sub_af.loc[acc]
        em = float(ltpm_fg.loc[gid, ec_fg].mean())
        lm = float(ltpm_fg.loc[gid, lc_fg].mean())
        cm = float(ltpm_fg.loc[gid, cc_fg].mean())
        mx = float(ltpm_fg.loc[gid, ec_fg + lc_fg].max())
        rep = str(ar["seq30_rep"])
        c_r1 = r1_acc.get(acc, r1_acc.get(rep, np.nan))
        c_r2 = r2_acc.get(acc, r2_acc.get(rep, np.nan))
        p_r1 = r1_pur.get(acc, r1_pur.get(rep, "unknown"))
        rows_fg.append({
            "contrast_id": "GSE213960_Fgra_EarlySwitch",
            "source_species": "Fgra", "phylum": "Ascomycota", "genus": "Fusarium",
            "class_name": "Sordariomycetes", "order_name": "Hypocreales",
            "contrast_tier": "Expanded_Order_EarlySwitch",
            "normalization": "author_log2TPM_flagged",
            "source_gene_id": gid, "structural_template_accession": acc,
            "mapping_method": "exact_OLN_T_to_G",
            "log2_early": em, "log2_late": lm, "log2_ctrl": cm,
            "max_inplanta_log2": mx, "bsi_early_minus_late": em - lm,
            "expressed_inplanta": mx >= 1.0,
            "pass_plddt70": bool(ar["atlas_pass_plddt70"]),
            "template_mature_len": float(ar["mature_len"]),
            "template_plddt": float(ar["member_direct_plddt"]) if pd.notna(ar["member_direct_plddt"]) else float(ar["representative_plddt"]),
            "struct_sf_tm1": str(ar["struct_sf_tm1"]) if pd.notna(ar["struct_sf_tm1"]) else "",
            "R1_comm": c_r1, "R2_comm": c_r2, "R1_purity_status": p_r1,
            "seq30_rep": rep, "has_pfam_or_ipr": bool(ar["has_pfam_or_ipr"]),
        })
    df_fg = pd.DataFrame(rows_fg)
    print(f"  [NEW Fgra GSE213960] Mapped {len(df_fg)} unique 1:1 SSPs -> {int((df_fg['expressed_inplanta'] & df_fg['pass_plddt70']).sum())} expressed & pLDDT>=70 (median BSI={df_fg.loc[df_fg['expressed_inplanta'] & df_fg['pass_plddt70'], 'bsi_early_minus_late'].median():+.3f})", flush=True)
    new_frames.append(df_fg)
    return pd.concat(new_frames, ignore_index=True), raw_lcpm_store


def load_existing_raw_lcpm() -> dict[str, tuple[pd.DataFrame, list[str], list[str]]]:
    """Load raw replicate log2(CPM+1) matrices for all existing replicated contrasts (exact V2.1 definitions)."""
    out = {}
    df1 = pd.read_csv(GEO_DIR / "M_perniciosa_GSE226813_GSE226813_Mper_expr.txt.gz", sep="\t", index_col=0)
    df1 = df1[df1.index.astype(str).str.startswith("Mper.")]
    out["GSE226813_Core"] = (
        log2_cpm(df1[["Gb_4C", "Gb_6C", "Gb_8C", "Gb_11C", "Nc_17C", "Nc_18C", "Nc_19C", "Nc_20C", "Mp_My_1", "Mp_My_2", "Mp_Myc_3", "Mp_Myc_4"]]),
        ["Gb_4C", "Gb_6C", "Gb_8C", "Gb_11C"], ["Nc_17C", "Nc_18C", "Nc_19C", "Nc_20C"],
    )
    df2 = pd.read_csv(GEO_DIR / "M_roreri_GSE226814_GSE226814_Mror_expr.txt.gz", sep="\t", index_col=0)
    df2 = df2[df2.index.astype(str).str.startswith("MrorC26_")]
    out["GSE226814_Core"] = (
        log2_cpm(df2[["Mr30dpi_A", "Mr30dpi_B", "Mr30dpi_C", "Mr60dpi_A", "Mr60dpi_B", "Mr60dpi_C", "MrC26_My_A", "MrC26_My_B", "MrC26_My_C"]]),
        ["Mr30dpi_A", "Mr30dpi_B", "Mr30dpi_C"], ["Mr60dpi_A", "Mr60dpi_B", "Mr60dpi_C"],
    )
    mal_c = [c for c in df2.columns if "Malform" in c]
    nec_c = [c for c in df2.columns if "Necrotic" in c]
    out["GSE226814_Field_Aux"] = (
        log2_cpm(df2[mal_c + nec_c + ["MrC26_My_A", "MrC26_My_B", "MrC26_My_C"]]),
        mal_c, nec_c,
    )
    df4 = pd.read_csv(GEO_DIR / "C_graminicola_GSE34632_GSE34632_tophatcounts_raw_normalize_ratios.txt.gz", sep="\t", skiprows=1)
    df4 = df4.set_index(df4.columns[0])
    out["GSE34632_Core"] = (
        log2_cpm(df4[["BP1", "BP2", "BP3", "NP1", "NP2", "NP3", "AP1", "AP2", "AP3"]]),
        ["BP1", "BP2", "BP3"], ["NP1", "NP2", "NP3"],
    )
    df5 = pd.read_csv(GEO_DIR / "C_higginsianum_GSE33683_GSE33683_tophat_expression_sum_mat_geo.txt.gz", sep="\t", index_col=0)
    out["GSE33683_Core"] = (
        log2_cpm(df5[["BH1", "BH2", "BH3", "SW1", "SW2", "SW3", "VA1", "VA2", "VA3"]]),
        ["BH1", "BH2", "BH3"], ["SW1", "SW2", "SW3"],
    )
    df3 = pd.read_csv(GEO_DIR / "U_maydis_GSE103876_GSE103876_Counts_Um.txt.gz", sep="\t", index_col=0)
    ec_u = ["hpi24_1", "hpi24_2", "hpi24_3", "dpi2_1", "dpi2_2", "dpi2_3", "dpi4_1", "dpi4_2", "dpi4_3"]
    lc_u = ["dpi8_1", "dpi8_2", "dpi8_3", "dpi12_1", "dpi12_2", "dpi12_3"]
    out["GSE103876_Aux_Biotroph"] = (log2_cpm(df3[ec_u + lc_u + ["axenic_1", "axenic_2", "axenic_3"]]), ec_u, lc_u)
    df6 = pd.read_csv(GEO_DIR / "C_incanum_GSE70094_GSE70094_CountTable_HTSeq_Ci_raw.txt.gz", sep="\t", index_col=0)
    out["GSE70094_Ci_Aux_RootMinusP"] = (
        log2_cpm(df6[["minusP10Ci_Exp2_1", "minusP10Ci_Exp2_2", "minusP10Ci_Exp2_3", "minusP24Ci_Exp2_1", "minusP24Ci_Exp2_2", "minusP24Ci_Exp2_3", "Ci_invitro_1", "Ci_invitro_2", "Ci_invitro_3"]]),
        ["minusP10Ci_Exp2_1", "minusP10Ci_Exp2_2", "minusP10Ci_Exp2_3"], ["minusP24Ci_Exp2_1", "minusP24Ci_Exp2_2", "minusP24Ci_Exp2_3"],
    )
    df7 = pd.read_csv(GEO_DIR / "C_tofieldiae_GSE70094_GSE70094_CountTable_HTSeq_Ct_raw.txt.gz", sep="\t", index_col=0)
    out["GSE70094_Ct_Aux_MinusP"] = (
        log2_cpm(df7[["minusP10Ct_1", "minusP10Ct_2", "minusP10Ct_3", "minusP24Ct_1", "minusP24Ct_2", "minusP24Ct_3", "Ct_invitro_1", "Ct_invitro_2", "Ct_invitro_3"]]),
        ["minusP10Ct_1", "minusP10Ct_2", "minusP10Ct_3"], ["minusP24Ct_1", "minusP24Ct_2", "minusP24Ct_3"],
    )
    out["GSE70094_Ct_Aux_PlusP"] = (
        log2_cpm(df7[["plusP10Ct_1", "plusP10Ct_2", "plusP10Ct_3", "plusP24Ct_1", "plusP24Ct_2", "plusP24Ct_3", "Ct_invitro_1", "Ct_invitro_2", "Ct_invitro_3"]]),
        ["plusP10Ct_1", "plusP10Ct_2", "plusP10Ct_3"], ["plusP24Ct_1", "plusP24Ct_2", "plusP24Ct_3"],
    )
    return out


def main():
    print("=== V3.0 MODULE 3: EXPANDED RNA-SEQ, RELIABILITY CEILING & PHYLOGENETIC DECAY CURVE ===", flush=True)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    meta = pd.read_csv(BASE / "data_curated" / "secretome_metadata_32species.csv.gz", low_memory=False)
    reg_map = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")
    stg_old = pd.read_csv(RES / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)

    r1_acc = dict(zip(reg_map["accession"], reg_map["R1_alnTM_Louvain_res1"]))
    r2_acc = dict(zip(reg_map["accession"], reg_map["R2_minTM_Louvain_res1"]))
    r1_pur = dict(zip(reg_map["accession"], reg_map["R1_alnTM_Louvain_res1_purity_status"]))

    # Standardize existing 9 valid in-planta contrasts (exclude GSE103878 in vitro & GSE226813_TrimOutliers from main decay)
    keep_old = [
        "GSE226813_Core", "GSE226814_Core", "GSE226814_Field_Aux",
        "GSE34632_Core", "GSE33683_Core", "GSE103876_Aux_Biotroph",
        "GSE70094_Ci_Aux_RootMinusP", "GSE70094_Ct_Aux_MinusP", "GSE70094_Ct_Aux_PlusP",
    ]
    sp_tax = {
        "Mper": ("Moniliophthora", "Agaricomycetes", "Agaricales"),
        "Mror": ("Moniliophthora", "Agaricomycetes", "Agaricales"),
        "Umay": ("Ustilago", "Ustilaginomycetes", "Ustilaginales"),
        "Cgra": ("Colletotrichum", "Sordariomycetes", "Glomerellales"),
        "Chig": ("Colletotrichum", "Sordariomycetes", "Glomerellales"),
        "Cinc": ("Colletotrichum", "Sordariomycetes", "Glomerellales"),
        "Ctof": ("Colletotrichum", "Sordariomycetes", "Glomerellales"),
    }
    old_sub = stg_old[stg_old["contrast_id"].isin(keep_old)].copy()
    old_std = pd.DataFrame({
        "contrast_id": old_sub["contrast_id"],
        "source_species": old_sub["source_species"],
        "phylum": old_sub["phylum"],
        "genus": old_sub["source_species"].map(lambda s: sp_tax[s][0]),
        "class_name": old_sub["source_species"].map(lambda s: sp_tax[s][1]),
        "order_name": old_sub["source_species"].map(lambda s: sp_tax[s][2]),
        "contrast_tier": old_sub["contrast_tier"],
        "normalization": "fungal_only_log2CPM",
        "source_gene_id": old_sub["source_gene_id"].astype(str),
        "structural_template_accession": old_sub["structural_template_accession"].astype(str),
        "mapping_method": old_sub["mapping_method"],
        "log2_early": old_sub["log2cpm_early"],
        "log2_late": old_sub["log2cpm_late"],
        "log2_ctrl": old_sub["log2cpm_ctrl"],
        "max_inplanta_log2": old_sub["max_inplanta_log2cpm"],
        "bsi_early_minus_late": old_sub["bsi_early_minus_late"],
        "expressed_inplanta": old_sub["expressed_inplanta"].astype(bool),
        "pass_plddt70": old_sub["pass_plddt70"].astype(bool),
        "template_mature_len": old_sub["template_mature_len"],
        "template_plddt": old_sub["template_plddt"],
        "struct_sf_tm1": old_sub["struct_sf_tm1"].fillna(""),
        "R1_comm": old_sub["structural_template_accession"].map(r1_acc).fillna(old_sub["seq30_rep"].map(r1_acc)),
        "R2_comm": old_sub["structural_template_accession"].map(r2_acc).fillna(old_sub["seq30_rep"].map(r2_acc)),
        "R1_purity_status": old_sub["structural_template_accession"].map(r1_pur).fillna(old_sub["seq30_rep"].map(r1_pur)),
        "seq30_rep": old_sub["seq30_rep"].astype(str),
        "has_pfam_or_ipr": old_sub["has_pfam_or_ipr"].astype(bool),
    })

    new_std, new_lcpm = load_new_corb_and_fgra(atlas, meta, reg_map)
    all_stg = pd.concat([old_std, new_std], ignore_index=True)
    # Zero duplicate (contrast_id, source_gene_id) invariant!
    assert not all_stg.duplicated(subset=["contrast_id", "source_gene_id"]).any(), "Duplicate (contrast, gene)!"
    all_stg.to_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", index=False, compression="gzip")

    # --- STEP 1: Biological-Replicate Split-Half Reliability Ceiling (r_kk) ---
    print("\n=== STEP 1: BIOLOGICAL-REPLICATE RELIABILITY CEILINGS (SPEARMAN-BROWN r_kk) ===", flush=True)
    raw_lcpm = load_existing_raw_lcpm()
    raw_lcpm.update(new_lcpm)

    rel_rows = []
    rel_map_r1, rel_map_r2 = {}, {}
    for cid, (mat, ec, lc) in raw_lcpm.items():
        sub = all_stg[(all_stg["contrast_id"] == cid) & (all_stg["expressed_inplanta"]) & (all_stg["pass_plddt70"])]
        exp_set = set(sub["source_gene_id"])
        g2r1 = dict(zip(sub["source_gene_id"], sub["R1_comm"].dropna()))
        g2r2 = dict(zip(sub["source_gene_id"], sub["R2_comm"].dropna()))
        res_r1 = compute_disjoint_replicate_reliability(mat, ec, lc, g2r1, exp_set)
        res_r2 = compute_disjoint_replicate_reliability(mat, ec, lc, g2r2, exp_set)
        rel_map_r1[cid] = res_r1["comm_rkk"]
        rel_map_r2[cid] = res_r2["comm_rkk"]
        row_meta = sub.iloc[0]
        rel_rows.append({
            "contrast_id": cid, "species": row_meta["source_species"], "phylum": row_meta["phylum"],
            "genus": row_meta["genus"], "order": row_meta["order_name"], "tier": row_meta["contrast_tier"],
            "k_early": res_r1["k_early"], "k_late": res_r1["k_late"], "n_disjoint_pairs": res_r1["n_disjoint_pairs"],
            "n_genes_exp_plddt70": res_r1["n_genes"],
            "gene_r1": res_r1["gene_r1"], "gene_rkk_ceiling": res_r1["gene_rkk"],
            "R1_n_comms": res_r1["n_comms"], "R1_comm_r1": res_r1["comm_r1"], "R1_comm_rkk_ceiling": res_r1["comm_rkk"],
            "R2_n_comms": res_r2["n_comms"], "R2_comm_r1": res_r2["comm_r1"], "R2_comm_rkk_ceiling": res_r2["comm_rkk"],
        })
        print(
            f"  {cid:28s} (k={res_r1['k_early']}+{res_r1['k_late']}) | n_genes={res_r1['n_genes']:3d} | "
            f"Gene r_1={res_r1['gene_r1']:.3f} -> r_kk={res_r1['gene_rkk']:.3f} | "
            f"R1 Comm r_kk={res_r1['comm_rkk']:.3f} | R2 Comm r_kk={res_r2['comm_rkk']:.3f}",
            flush=True,
        )
    rel_df = pd.DataFrame(rel_rows)
    rel_df.to_csv(RES / "V30_rnaseq_replicate_reliability_ceilings.csv", index=False)

    # --- STEP 2: Full Pairwise Phylogenetic Decay Curve (Raw + Reliability-Disattenuated) ---
    print("\n=== STEP 2: 500-MYR PHYLOGENETIC DECAY MATRIX (RAW & DISATTENUATED) ===", flush=True)
    # Use clean primary contrast per species (plus within-species pairs Mror Core vs Field, Ctof -P vs +P)
    cids = sorted(raw_lcpm.keys())
    c_meta = {}
    vec_r1, vec_r2 = {}, {}
    for cid in cids:
        sub = all_stg[(all_stg["contrast_id"] == cid) & (all_stg["expressed_inplanta"]) & (all_stg["pass_plddt70"])]
        c_meta[cid] = sub.iloc[0]
        vec_r1[cid] = sub.dropna(subset=["R1_comm"]).groupby("R1_comm")["bsi_early_minus_late"].mean()
        vec_r2[cid] = sub.dropna(subset=["R2_comm"]).groupby("R2_comm")["bsi_early_minus_late"].mean()

    pair_rows = []
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            c1, c2 = cids[i], cids[j]
            m1, m2 = c_meta[c1], c_meta[c2]
            if m1["source_species"] == m2["source_species"]:
                scale = "1_Within_Species"
            elif m1["genus"] == m2["genus"]:
                scale = "2_Within_Genus"
            elif m1["class_name"] == m2["class_name"] and m1["order_name"] != m2["order_name"]:
                scale = "3_Within_Class_Diff_Order"
            elif m1["phylum"] == m2["phylum"]:
                scale = "3b_Within_Phylum_Diff_Class"
            else:
                scale = "4_Cross_Phylum_gt500Myr"

            # R1_alnTM
            sh1 = sorted(set(vec_r1[c1].index) & set(vec_r1[c2].index))
            rho1, p1 = stats.spearmanr(vec_r1[c1].loc[sh1], vec_r1[c2].loc[sh1]) if len(sh1) >= 8 else (np.nan, np.nan)
            ceil1 = np.sqrt(max(0.01, rel_map_r1[c1] * rel_map_r1[c2]))
            dis1 = float(rho1 / ceil1) if np.isfinite(rho1) else np.nan

            # R2_minTM
            sh2 = sorted(set(vec_r2[c1].index) & set(vec_r2[c2].index))
            rho2, p2 = stats.spearmanr(vec_r2[c1].loc[sh2], vec_r2[c2].loc[sh2]) if len(sh2) >= 8 else (np.nan, np.nan)
            ceil2 = np.sqrt(max(0.01, rel_map_r2[c1] * rel_map_r2[c2]))
            dis2 = float(rho2 / ceil2) if np.isfinite(rho2) else np.nan

            pair_rows.append({
                "contrast_a": c1, "contrast_b": c2,
                "sp_a": m1["source_species"], "sp_b": m2["source_species"],
                "phylum_a": m1["phylum"], "phylum_b": m2["phylum"],
                "taxonomic_scale": scale,
                "both_core_hemibiotroph": (m1["contrast_tier"].startswith("Core_Hemibiotroph") and m2["contrast_tier"].startswith("Core_Hemibiotroph")),
                "R1_n_shared": len(sh1), "R1_rho": round(float(rho1), 4), "R1_p_2sided": round(float(p1), 5),
                "R1_reliability_ceil": round(float(ceil1), 4), "R1_rho_disattenuated": round(float(dis1), 4),
                "R2_n_shared": len(sh2), "R2_rho": round(float(rho2), 4), "R2_p_2sided": round(float(p2), 5),
                "R2_reliability_ceil": round(float(ceil2), 4), "R2_rho_disattenuated": round(float(dis2), 4),
            })

    pdf = pd.DataFrame(pair_rows)
    pdf.to_csv(RES / "V30_phylogenetic_decay_pairwise_matrix.csv", index=False)

    # Summarize decay curve across taxonomic scales!
    decay_sum = []
    # Include Scale 0: Within-Species Replicate Ceiling itself!
    decay_sum.append({
        "taxonomic_scale": "0_Replicate_Reliability_Ceiling",
        "n_pairs": len(rel_df),
        "R1_median_rho": round(float(rel_df["R1_comm_rkk_ceiling"].median()), 4),
        "R1_iqr_lo": round(float(rel_df["R1_comm_rkk_ceiling"].quantile(0.25)), 4),
        "R1_iqr_hi": round(float(rel_df["R1_comm_rkk_ceiling"].quantile(0.75)), 4),
        "R1_median_disattenuated": 1.0000,
        "R2_median_rho": round(float(rel_df["R2_comm_rkk_ceiling"].median()), 4),
        "R2_iqr_lo": round(float(rel_df["R2_comm_rkk_ceiling"].quantile(0.25)), 4),
        "R2_iqr_hi": round(float(rel_df["R2_comm_rkk_ceiling"].quantile(0.75)), 4),
        "R2_median_disattenuated": 1.0000,
    })
    for sc, grp in pdf.groupby("taxonomic_scale", sort=True):
        decay_sum.append({
            "taxonomic_scale": sc,
            "n_pairs": len(grp),
            "R1_median_rho": round(float(grp["R1_rho"].median()), 4),
            "R1_iqr_lo": round(float(grp["R1_rho"].quantile(0.25)), 4),
            "R1_iqr_hi": round(float(grp["R1_rho"].quantile(0.75)), 4),
            "R1_median_disattenuated": round(float(grp["R1_rho_disattenuated"].median()), 4),
            "R2_median_rho": round(float(grp["R2_rho"].median()), 4),
            "R2_iqr_lo": round(float(grp["R2_rho"].quantile(0.25)), 4),
            "R2_iqr_hi": round(float(grp["R2_rho"].quantile(0.75)), 4),
            "R2_median_disattenuated": round(float(grp["R2_rho_disattenuated"].median()), 4),
        })
    decay_df = pd.DataFrame(decay_sum)
    decay_df.to_csv(RES / "V30_phylogenetic_decay_scale_summary.csv", index=False)
    print(decay_df.to_string(index=False), flush=True)

    # Also run expanded Core-5 Hemibiotroph (Mper+Mror vs Cgra+Chig+Corb) B=10,000 stratified permutation!
    spec = importlib.util.spec_from_file_location("v23_2", str(BASE / "code" / "V23_2_update_h2_h3_and_atlas.py"))
    m23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m23)

    core5 = all_stg[
        all_stg["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core"])
        & all_stg["expressed_inplanta"] & all_stg["pass_plddt70"]
    ].copy()
    exp_tests = []
    for label, col, cset in [
        ("Expanded_Core5_Hemibiotroph_R1_alnTM", "R1_comm", None),
        ("Expanded_Core5_Hemibiotroph_R2_minTM", "R2_comm", None),
        ("Expanded_Core5_plus_Fgra_R1_alnTM", "R1_comm", None),
        ("Expanded_Core5_plus_Fgra_R2_minTM", "R2_comm", None),
    ]:
        df_use = core5 if "Fgra" not in label else all_stg[
            all_stg["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch"])
            & all_stg["expressed_inplanta"] & all_stg["pass_plddt70"]
        ].copy()
        df_use = df_use.dropna(subset=[col])
        r = m23.stratified_perm_and_ci(
            df_use[df_use["phylum"] == "Basidiomycota"], df_use[df_use["phylum"] == "Ascomycota"],
            col, "bsi_early_minus_late", agg="mean", B=10000, seed=SEED_DECAY,
        )
        r["comparison"] = label
        exp_tests.append(r)
        print(f"  [{label:38s}] n={r['n_shared']:2d} | rho={r['rho']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] | P_strat={r['p_perm_within_ds_strat']:.4f} | Fisher P={r['fisher_p_two_sided']:.4f}", flush=True)
    pd.DataFrame(exp_tests).to_csv(RES / "V30_expanded_core5_h3_permutations.csv", index=False)

    # --- STEP 3: Out-of-Species Gene-Level Expression Transfer Benchmark (Sequence vs Structure) ---
    print("\n=== STEP 3: OUT-OF-SPECIES GENE-LEVEL EXPRESSION TRANSFER (SEQ vs STRUCTURE, HONEST DENOMINATOR) ===", flush=True)
    # Load pairwise Sequence-Union edges (mmseqs pairwise + profile-3) from data_curated/mmseqs_work/
    seq_nbrs: dict[str, set[str]] = {}
    mm_dir = BASE / "data_curated" / "mmseqs_work"
    for fn in ["all_vs_all_seq.tsv.gz", "all_vs_all_seq_profile3.tsv.gz"]:
        fp = mm_dir / fn
        if not fp.exists():
            fp = mm_dir / fn.replace(".gz", "")
        if fp.exists():
            # Read just query & target columns
            for chunk in pd.read_csv(fp, sep="\t", header=None, usecols=[0, 1], chunksize=250000):
                for q, t in zip(chunk[0].astype(str), chunk[1].astype(str)):
                    if q != t:
                        seq_nbrs.setdefault(q, set()).add(t)
                        seq_nbrs.setdefault(t, set()).add(q)
    print(f"  Loaded Sequence-Union homology graph for {len(seq_nbrs):,} SSPs", flush=True)

    # Primary single-contrast per species for clean leave-one-species-out & leave-one-phylum-out transfer!
    prim_contrasts = [
        "GSE226813_Core", "GSE226814_Core", "GSE103876_Aux_Biotroph",
        "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core",
        "GSE213960_Fgra_EarlySwitch", "GSE70094_Ci_Aux_RootMinusP",
    ]
    prim_df = all_stg[all_stg["contrast_id"].isin(prim_contrasts) & all_stg["expressed_inplanta"] & all_stg["pass_plddt70"]].copy()

    # Evaluate two realistic transfer regimes:
    # (A) Leave-One-Genus-Out within-kingdom (source = all other genera)
    # (B) Cross-Phylum transfer (source = opposite phylum only!)
    xfer_rows = []
    for scope_name in ["Cross_Genus_AllSources", "Cross_Phylum_Only"]:
        for tgt_cid in ["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch"]:
            tgt = prim_df[prim_df["contrast_id"] == tgt_cid].copy()
            tgt_gen = tgt["genus"].iloc[0]
            tgt_phy = tgt["phylum"].iloc[0]
            if scope_name == "Cross_Genus_AllSources":
                src = prim_df[prim_df["genus"] != tgt_gen].copy()
            else:
                src = prim_df[prim_df["phylum"] != tgt_phy].copy()

            # Build source predictors:
            # 1) Seq-Union homolog mean BSI
            src_acc_bsi = src.groupby("structural_template_accession")["bsi_early_minus_late"].mean().to_dict()
            # 2) R1_comm species-balanced mean BSI
            src_r1_bsi = src.dropna(subset=["R1_comm"]).groupby(["contrast_id", "R1_comm"])["bsi_early_minus_late"].mean().groupby("R1_comm").mean().to_dict()
            # 3) R2_comm species-balanced mean BSI
            src_r2_bsi = src.dropna(subset=["R2_comm"]).groupby(["contrast_id", "R2_comm"])["bsi_early_minus_late"].mean().groupby("R2_comm").mean().to_dict()

            # Target truth: top-quartile early-biotrophic genes inside target
            y_true = tgt["bsi_early_minus_late"].values
            q75 = float(np.percentile(y_true, 75))
            is_topq = (y_true >= q75)
            n_tot = len(tgt)

            preds_by_method = {"Sequence_Union_Only": [], "Struct_R1_alnTM": [], "Struct_R1_NonMixed_Abstain": [], "Struct_R2_minTM_Pure": [], "Hybrid_Seq_then_R2": []}
            for row in tgt.itertuples(index=False):
                acc = str(row.structural_template_accession)
                # Seq-Union prediction
                nbrs = seq_nbrs.get(acc, set())
                s_vals = [src_acc_bsi[nb] for nb in nbrs if nb in src_acc_bsi]
                p_seq = float(np.mean(s_vals)) if s_vals else np.nan
                # R1 & R2 predictions
                p_r1 = src_r1_bsi.get(row.R1_comm, np.nan)
                p_r1_nm = p_r1 if row.R1_purity_status != "mixed_topology" else np.nan
                p_r2 = src_r2_bsi.get(row.R2_comm, np.nan)
                p_hyb = p_seq if np.isfinite(p_seq) else p_r2

                preds_by_method["Sequence_Union_Only"].append(p_seq)
                preds_by_method["Struct_R1_alnTM"].append(p_r1)
                preds_by_method["Struct_R1_NonMixed_Abstain"].append(p_r1_nm)
                preds_by_method["Struct_R2_minTM_Pure"].append(p_r2)
                preds_by_method["Hybrid_Seq_then_R2"].append(p_hyb)

            for m_name, p_list in preds_by_method.items():
                p_arr = np.array(p_list, dtype=float)
                mask = np.isfinite(p_arr)
                n_cov = int(mask.sum())
                cov_pct = 100.0 * n_cov / n_tot
                if n_cov >= 10:
                    rho_m, p_m = stats.spearmanr(y_true[mask], p_arr[mask])
                    mae_m = float(np.mean(np.abs(y_true[mask] - p_arr[mask])))
                    # Top-quartile early precision among predicted top-25% of covered genes
                    k_top = max(1, int(round(0.25 * n_cov)))
                    top_idx = np.argsort(p_arr[mask])[::-1][:k_top]
                    prec_topq = float(is_topq[mask][top_idx].mean())
                    # Full-denominator recall of true top-quartile genes (unassigned counted as missed!)
                    rec_full = float(is_topq[mask][top_idx].sum() / is_topq.sum())
                else:
                    rho_m, p_m, mae_m, prec_topq, rec_full = np.nan, np.nan, np.nan, np.nan, 0.0
                xfer_rows.append({
                    "transfer_scope": scope_name, "target_contrast": tgt_cid, "target_species": tgt["source_species"].iloc[0],
                    "method": m_name, "n_total_expressed_folded": n_tot,
                    "n_predicted": n_cov, "coverage_pct": round(cov_pct, 2), "abstention_pct": round(100.0 - cov_pct, 2),
                    "spearman_rho_covered": round(float(rho_m), 4) if np.isfinite(rho_m) else np.nan,
                    "p_2sided": round(float(p_m), 4) if np.isfinite(p_m) else np.nan,
                    "mae_log2fc": round(mae_m, 3) if np.isfinite(mae_m) else np.nan,
                    "topQ_precision_covered": round(prec_topq, 4) if np.isfinite(prec_topq) else np.nan,
                    "topQ_recall_full_denom": round(rec_full, 4),
                })

    xdf = pd.DataFrame(xfer_rows)
    xdf.to_csv(RES / "V30_out_of_species_expression_transfer_benchmark.csv", index=False)
    print("\n  Mean Out-of-Species Expression Transfer Summary (across 6 hemibiotroph targets):", flush=True)
    xsum = xdf.groupby(["transfer_scope", "method"], sort=False).agg(
        mean_cov_pct=("coverage_pct", "mean"),
        mean_rho=("spearman_rho_covered", "mean"),
        mean_mae=("mae_log2fc", "mean"),
        mean_topQ_prec=("topQ_precision_covered", "mean"),
        mean_topQ_rec_full=("topQ_recall_full_denom", "mean"),
    ).reset_index()
    print(xsum.to_string(index=False), flush=True)

    summary = {
        "protocol_version": "3.0_transferability_and_mechanistic_upgrade",
        "n_contrasts_analyzed": len(rel_df),
        "median_gene_rkk_ceiling": round(float(rel_df["gene_rkk_ceiling"].median()), 4),
        "median_R1_comm_rkk_ceiling": round(float(rel_df["R1_comm_rkk_ceiling"].median()), 4),
        "median_R2_comm_rkk_ceiling": round(float(rel_df["R2_comm_rkk_ceiling"].median()), 4),
        "expanded_core5_tests": exp_tests,
    }
    (RES / "V30_rnaseq_phylo_decay_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nV3.0 MODULE 3 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
