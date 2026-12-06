"""
V2.1 Step 3: Species-Balanced IUT (Matching Observed Estimator & Null), Cohesion BH Multiplicity +
Exact Disjoint-Partition Label Permutation, Direct-AFDB-Only 20-SF Decomposition, and Full H3
Re-Analysis on V2.1 Clean RBH Mapping (Bitscore-Only Ties, Full-Source Mper Bridge, Exact OLN).

Closes V2 Audit Exit Criteria 4, 5, and H3 parts of 6 & 10.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

GEO_DIR = _env.DATA_RAW / "geo_rnaseq"
CUR = _env.DATA_CURATED
RES = _env.RESULTS_DIR


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def log2_cpm(mat: pd.DataFrame) -> pd.DataFrame:
    x = mat.apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    lib = x.sum(axis=0).replace(0.0, 1.0)
    return np.log2(x.div(lib, axis=1) * 1e6 + 1.0)


def compute_contrast(
    df_expr: pd.DataFrame,
    early_cols: list[str],
    late_cols: list[str],
    ctrl_cols: list[str],
    dataset: str,
    map_dataset: str,
    short: str,
    phylum: str,
    tier: str,
    contrast_desc: str,
) -> pd.DataFrame:
    all_c = [c for c in (early_cols + late_cols + ctrl_cols) if c in df_expr.columns]
    lcpm = log2_cpm(df_expr[all_c])
    ec = [c for c in early_cols if c in lcpm.columns]
    lc = [c for c in late_cols if c in lcpm.columns]
    cc = [c for c in ctrl_cols if c in lcpm.columns]
    assert len(ec) >= 2 and len(lc) >= 2, f"Missing replicate columns in {dataset}: early={ec}, late={lc}"

    em = lcpm[ec].mean(axis=1)
    ev = lcpm[ec].var(axis=1, ddof=1).fillna(0.0)
    lm = lcpm[lc].mean(axis=1)
    lv = lcpm[lc].var(axis=1, ddof=1).fillna(0.0)
    cm = lcpm[cc].mean(axis=1) if cc else pd.Series(np.nan, index=lcpm.index)

    max_ip = lcpm[ec + lc].max(axis=1)
    bsi = em - lm
    se = np.sqrt((ev + 0.25) / len(ec) + (lv + 0.25) / len(lc))
    t_bsi = bsi / se
    dbio = (em - cm) if cc else pd.Series(np.nan, index=lcpm.index)

    return pd.DataFrame({
        "contrast_id": dataset,
        "map_dataset": map_dataset,
        "source_species": short,
        "phylum": phylum,
        "contrast_tier": tier,
        "contrast_desc": contrast_desc,
        "source_gene_id": lcpm.index.astype(str),
        "log2cpm_early": em.values,
        "log2cpm_late": lm.values,
        "log2cpm_ctrl": cm.values,
        "max_inplanta_log2cpm": max_ip.values,
        "bsi_early_minus_late": bsi.values,
        "se_bsi": se.values,
        "t_bsi": t_bsi.values,
        "delta_early_vs_ctrl": dbio.values,
        "expressed_inplanta": (max_ip.values >= 1.0),
    })


def load_all_contrasts() -> pd.DataFrame:
    frames = []

    df1 = pd.read_csv(GEO_DIR / "M_perniciosa_GSE226813_GSE226813_Mper_expr.txt.gz", sep="\t", index_col=0)
    df1 = df1[df1.index.astype(str).str.startswith("Mper.")].copy()
    frames.append(compute_contrast(
        df1, ["Gb_4C", "Gb_6C", "Gb_8C", "Gb_11C"], ["Nc_17C", "Nc_18C", "Nc_19C", "Nc_20C"],
        ["Mp_My_1", "Mp_My_2", "Mp_Myc_3", "Mp_Myc_4"],
        "GSE226813_Core", "GSE226813", "Mper", "Basidiomycota", "Core_Hemibiotroph",
        "Green Broom (4 reps, 0.85-1.77% fungal) vs Necrotic Dry Broom (4 reps, 4.69-99.17% fungal)",
    ))
    frames.append(compute_contrast(
        df1, ["Gb_4C", "Gb_6C", "Gb_8C", "Gb_11C"], ["Nc_17C", "Nc_19C"],
        ["Mp_My_1", "Mp_My_2", "Mp_Myc_3", "Mp_Myc_4"],
        "GSE226813_TrimOutliers", "GSE226813", "Mper", "Basidiomycota", "Sensitivity_Trimmed",
        "Green Broom (4 reps) vs middle-depth Necrotic Dry Broom (Nc_17C 44.5%, Nc_19C 50.7%)",
    ))

    df2 = pd.read_csv(GEO_DIR / "M_roreri_GSE226814_GSE226814_Mror_expr.txt.gz", sep="\t", index_col=0)
    df2 = df2[df2.index.astype(str).str.startswith("MrorC26_")].copy()
    frames.append(compute_contrast(
        df2, ["Mr30dpi_A", "Mr30dpi_B", "Mr30dpi_C"], ["Mr60dpi_A", "Mr60dpi_B", "Mr60dpi_C"],
        ["MrC26_My_A", "MrC26_My_B", "MrC26_My_C"],
        "GSE226814_Core", "GSE226814", "Mror", "Basidiomycota", "Core_Hemibiotroph",
        "Controlled pod inoculation 30 dpi (biotrophic) vs 60 dpi (necrotrophic)",
    ))
    mal_c = [c for c in df2.columns if "Malform" in c]
    nec_c = [c for c in df2.columns if "Necrotic" in c]
    frames.append(compute_contrast(
        df2, mal_c, nec_c, ["MrC26_My_A", "MrC26_My_B", "MrC26_My_C"],
        "GSE226814_Field_Aux", "GSE226814", "Mror", "Basidiomycota", "Auxiliary_Field_Confounded",
        "Field pods: Malformed (7 reps, Pound7/CATIE1000) vs Necrotic (4 reps, CATIE R7/R4; cultivar-confounded)",
    ))

    df4 = pd.read_csv(GEO_DIR / "C_graminicola_GSE34632_GSE34632_tophatcounts_raw_normalize_ratios.txt.gz", sep="\t", skiprows=1)
    df4 = df4.set_index(df4.columns[0])
    frames.append(compute_contrast(
        df4, ["BP1", "BP2", "BP3"], ["NP1", "NP2", "NP3"], ["AP1", "AP2", "AP3"],
        "GSE34632_Core", "GSE34632", "Cgra", "Ascomycota", "Core_Hemibiotroph",
        "Maize leaf infection: Biotrophic phase (BP, 36 hpi) vs Necrotrophic phase (NP, 60 hpi)",
    ))

    df5 = pd.read_csv(GEO_DIR / "C_higginsianum_GSE33683_GSE33683_tophat_expression_sum_mat_geo.txt.gz", sep="\t", index_col=0)
    frames.append(compute_contrast(
        df5, ["BH1", "BH2", "BH3"], ["SW1", "SW2", "SW3"], ["VA1", "VA2", "VA3"],
        "GSE33683_Core", "GSE33683", "Chig", "Ascomycota", "Core_Hemibiotroph",
        "Arabidopsis leaf infection: Biotrophic hyphae (BH, 40 hpi) vs biotrophy-to-necrotrophy switch (SW, 60 hpi)",
    ))

    df3 = pd.read_csv(GEO_DIR / "U_maydis_GSE103876_GSE103876_Counts_Um.txt.gz", sep="\t", index_col=0)
    frames.append(compute_contrast(
        df3, ["hpi24_1", "hpi24_2", "hpi24_3", "dpi2_1", "dpi2_2", "dpi2_3", "dpi4_1", "dpi4_2", "dpi4_3"],
        ["dpi8_1", "dpi8_2", "dpi8_3", "dpi12_1", "dpi12_2", "dpi12_3"],
        ["axenic_1", "axenic_2", "axenic_3"],
        "GSE103876_Aux_Biotroph", "GSE103876", "Umay", "Basidiomycota", "Auxiliary_Biotroph_EarlyLate",
        "Obligate biotroph maize tumor progression: early/mid biotrophy (1-4 dpi) vs late maturation (8-12 dpi)",
    ))

    df6 = pd.read_csv(GEO_DIR / "C_incanum_GSE70094_GSE70094_CountTable_HTSeq_Ci_raw.txt.gz", sep="\t", index_col=0)
    frames.append(compute_contrast(
        df6, ["minusP10Ci_Exp2_1", "minusP10Ci_Exp2_2", "minusP10Ci_Exp2_3"],
        ["minusP24Ci_Exp2_1", "minusP24Ci_Exp2_2", "minusP24Ci_Exp2_3"],
        ["Ci_invitro_1", "Ci_invitro_2", "Ci_invitro_3"],
        "GSE70094_Ci_Aux_RootMinusP", "GSE70094_Ci", "Cinc", "Ascomycota", "Auxiliary_Root_EarlyLate",
        "Root pathogen (minus-P): early (10 dpi) vs late (24 dpi) root colonization",
    ))

    df7 = pd.read_csv(GEO_DIR / "C_tofieldiae_GSE70094_GSE70094_CountTable_HTSeq_Ct_raw.txt.gz", sep="\t", index_col=0)
    frames.append(compute_contrast(
        df7, ["minusP10Ct_1", "minusP10Ct_2", "minusP10Ct_3"],
        ["minusP24Ct_1", "minusP24Ct_2", "minusP24Ct_3"],
        ["Ct_invitro_1", "Ct_invitro_2", "Ct_invitro_3"],
        "GSE70094_Ct_Aux_MinusP", "GSE70094_Ct", "Ctof", "Ascomycota", "Auxiliary_Endophyte_MinusP",
        "Beneficial root endophyte (phosphate-matched minus-P): early (10 dpi) vs late (24 dpi)",
    ))
    frames.append(compute_contrast(
        df7, ["plusP10Ct_1", "plusP10Ct_2", "plusP10Ct_3"],
        ["plusP24Ct_1", "plusP24Ct_2", "plusP24Ct_3"],
        ["Ct_invitro_1", "Ct_invitro_2", "Ct_invitro_3"],
        "GSE70094_Ct_Aux_PlusP", "GSE70094_Ct", "Ctof", "Ascomycota", "Auxiliary_Endophyte_PlusP",
        "Beneficial root endophyte (plus-P sensitivity): early (10 dpi) vs late (24 dpi)",
    ))

    df8 = pd.read_csv(GEO_DIR / "C_fructicola_GSE103878_GSE103878_1104.genes.count.txt.gz", sep="\t", index_col=0)
    frames.append(compute_contrast(
        df8, ["CIH1", "CIH2", "CIH3"], ["IL1", "IL2", "IL3"], ["CON1", "CON2", "CON3"],
        "GSE103878_Aux_CIH_vs_Leaf", "GSE103878", "Cfru", "Ascomycota", "Auxiliary_InVitro_vs_Leaf",
        "EXCLUDED from core BSI: in vitro cellophane infectious hyphae (36 h) vs infected apple leaf (48 h)",
    ))

    return pd.concat(frames, ignore_index=True)


def species_balanced_sf_vector(df_genes: pd.DataFrame, sf_col: str, val_col: str, agg: str = "mean") -> pd.Series:
    """Two-stage species-balanced aggregation: first per (contrast_id, sf), then unweighted mean across contrasts."""
    if agg == "mean":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].mean().reset_index()
    elif agg == "median":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].median().reset_index()
    elif agg == "max":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].max().reset_index()
    elif agg == "min":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].min().reset_index()
    elif agg == "frac_pos":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].apply(lambda s: float((s > 0).mean())).reset_index()
    else:
        raise ValueError(agg)
    return sp_sf.groupby(sf_col)[val_col].mean()


def stratified_perm_and_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    sf_col: str,
    val_col: str,
    agg: str = "mean",
    common_sfs: list[str] | None = None,
    B: int = 10000,
    seed: int = 20261203,
) -> dict:
    """Species-balanced Spearman rho, 95% SF-bootstrap CI, 2x2 Fisher exact test, and within-dataset
    (template length quartile x template pLDDT median) stratified permutation P-value (replace=False)."""
    va = species_balanced_sf_vector(df_a, sf_col, val_col, agg=agg)
    vb = species_balanced_sf_vector(df_b, sf_col, val_col, agg=agg)
    shared = sorted(set(va.index) & set(vb.index))
    if common_sfs is not None:
        shared = sorted(set(shared) & set(common_sfs))
    n_sh = len(shared)
    if n_sh < 5:
        return {"n_shared": n_sh, "rho": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_perm_within_ds_strat": np.nan}

    xa = va.loc[shared].values
    xb = vb.loc[shared].values
    rho_obs = float(stats.spearmanr(xa, xb).statistic)
    sign_agree = float(100.0 * np.mean(np.sign(xa) == np.sign(xb)))

    n_pp = int(np.sum((xa > 0) & (xb > 0)))
    n_pn = int(np.sum((xa > 0) & (xb < 0)))
    n_np = int(np.sum((xa < 0) & (xb > 0)))
    n_nn = int(np.sum((xa < 0) & (xb < 0)))
    n_tot_nz = n_pp + n_pn + n_np + n_nn
    exp_nn = float((n_np + n_nn) * (n_pn + n_nn) / max(n_tot_nz, 1))
    exp_pp = float((n_pp + n_pn) * (n_pp + n_np) / max(n_tot_nz, 1))
    fisher_or, fisher_p = stats.fisher_exact([[n_pp, n_pn], [n_np, n_nn]])

    rng = np.random.default_rng(seed)
    boot_rhos = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n_sh, size=n_sh)
        r_b = stats.spearmanr(xa[idx], xb[idx]).statistic
        boot_rhos[b] = r_b if np.isfinite(r_b) else 0.0
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])

    # Within-dataset (template_mature_len quartile x template_plddt median) stratified permutation
    sub_b = df_b[df_b[sf_col].isin(shared)].copy().reset_index(drop=True)
    sub_b["len_q"] = pd.qcut(sub_b["template_mature_len"].rank(method="first"), q=4, labels=False)
    sub_b["pl_hi"] = (sub_b["template_plddt"] >= sub_b["template_plddt"].median()).astype(int)
    strata_indices = [g.index.values for _, g in sub_b.groupby(["contrast_id", "len_q", "pl_hi"])]

    sf_to_i = {s: i for i, s in enumerate(shared)}
    ds_list = sorted(sub_b["contrast_id"].unique())
    ds_to_j = {d: j for j, d in enumerate(ds_list)}
    n_ds = len(ds_list)
    sf_idx_arr = sub_b[sf_col].map(sf_to_i).values
    ds_idx_arr = sub_b["contrast_id"].map(ds_to_j).values
    vals_b0 = sub_b[val_col].values.copy()

    cell_id = ds_idx_arr * n_sh + sf_idx_arr
    cell_counts = np.bincount(cell_id, minlength=n_ds * n_sh).reshape(n_ds, n_sh)
    has_cell = cell_counts > 0
    sf_n_ds = has_cell.sum(axis=0).clip(min=1)

    rx_a = stats.rankdata(xa)
    rx_a = (rx_a - rx_a.mean()) / (rx_a.std() + 1e-12)

    ge_cnt = 0
    if agg in ("mean", "frac_pos"):
        src_vals = (vals_b0 > 0).astype(float) if agg == "frac_pos" else vals_b0
        for _ in range(B):
            vp = src_vals.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            sums = np.bincount(cell_id, weights=vp, minlength=n_ds * n_sh).reshape(n_ds, n_sh)
            means = np.divide(sums, np.where(has_cell, cell_counts, 1))
            vb_p = np.where(has_cell, means, 0.0).sum(axis=0) / sf_n_ds
            rx_b = stats.rankdata(vb_p)
            rx_b = (rx_b - rx_b.mean()) / (rx_b.std() + 1e-12)
            r_p = float(np.dot(rx_a, rx_b) / n_sh)
            if r_p >= rho_obs - 1e-12:
                ge_cnt += 1
        p_perm = (ge_cnt + 1.0) / (B + 1.0)
    else:
        B_sub = 2000
        for _ in range(B_sub):
            vp = vals_b0.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            sub_b["_vp"] = vp
            vb_p = species_balanced_sf_vector(sub_b, sf_col, "_vp", agg=agg).loc[shared].values
            r_p = float(stats.spearmanr(xa, vb_p).statistic)
            if r_p >= rho_obs - 1e-12:
                ge_cnt += 1
        p_perm = (ge_cnt + 1.0) / (B_sub + 1.0)

    return {
        "n_shared": n_sh,
        "rho": round(rho_obs, 4),
        "ci_lo": round(float(ci_lo), 4),
        "ci_hi": round(float(ci_hi), 4),
        "sign_agree_pct": round(sign_agree, 2),
        "n_both_pos": n_pp,
        "n_pos_neg": n_pn,
        "n_neg_pos": n_np,
        "n_both_neg": n_nn,
        "expected_both_neg_indep": round(exp_nn, 2),
        "expected_both_pos_indep": round(exp_pp, 2),
        "fisher_or": round(float(fisher_or), 3),
        "fisher_p_two_sided": round(float(fisher_p), 4),
        "p_perm_within_ds_strat": round(float(p_perm), 5),
    }


def species_balanced_perm_one_sided(
    sp_k_dict: dict[str, int],
    sp_pools: dict[str, np.ndarray],
    obs_spbal: float,
    direction: str,
    B: int = 5000,
    seed: int = 1,
) -> float:
    """EXACT species-balanced permutation P-value matching the species-balanced observed estimand!
    For each draw b in 1..B: for each species s present in this SF for this phylum, draw k_{f,s}
    values WITHOUT replacement from species s's OWN expressed folded SSP background pool,
    compute the species mean, and average unweighted across species in S_{f,P}!"""
    rng = np.random.default_rng(seed)
    sp_items = [(s, k, sp_pools[s]) for s, k in sorted(sp_k_dict.items()) if k > 0]
    n_sp = len(sp_items)
    if n_sp == 0:
        return 1.0

    # Vectorized per-species sampling for speed & exactness
    null_means = np.zeros(B, dtype=float)
    for _, k, pool in sp_items:
        n_pool = len(pool)
        if k >= n_pool:
            null_means += float(np.mean(pool))
        else:
            # Exact replace=False draw for each b
            sp_draws = np.empty(B, dtype=float)
            for b in range(B):
                sp_draws[b] = float(np.mean(rng.choice(pool, size=k, replace=False)))
            null_means += sp_draws
    null_means /= n_sp

    if direction == "greater":
        cnt = int(np.sum(null_means >= obs_spbal - 1e-12))
    else:
        cnt = int(np.sum(null_means <= obs_spbal + 1e-12))
    return float((cnt + 1.0) / (B + 1.0))


def valid_iut_species_balanced_atlas(
    df_b_core: pd.DataFrame,
    df_a_core: pd.DataFrame,
    df_endo_minusP: pd.DataFrame,
    atlas_v21: pd.DataFrame,
    sf_col: str = "struct_sf_tm1",
    B: int = 5000,
) -> pd.DataFrame:
    """Exit Criterion 4: Valid Species-Balanced Intersection-Union Test (IUT).
    Observed statistic AND null distribution use the EXACT same species-balanced unweighted estimator!
    Also records per-species means (Mper, Mror, Cgra, Chig) and 4-species-complete indicator,
    and removes invalid gene-as-replicate t-test q_0 claims."""
    va = species_balanced_sf_vector(df_a_core, sf_col, "bsi_early_minus_late", "mean")
    vb = species_balanced_sf_vector(df_b_core, sf_col, "bsi_early_minus_late", "mean")
    da = species_balanced_sf_vector(df_a_core, sf_col, "delta_early_vs_ctrl", "mean")
    db = species_balanced_sf_vector(df_b_core, sf_col, "delta_early_vs_ctrl", "mean")
    ve = species_balanced_sf_vector(df_endo_minusP, sf_col, "bsi_early_minus_late", "mean")

    shared = sorted(set(vb.index) & set(va.index))

    # Species-specific expressed folded SSP background pools!
    b_pools = {sp: grp["bsi_early_minus_late"].values for sp, grp in df_b_core.groupby("source_species")}
    a_pools = {sp: grp["bsi_early_minus_late"].values for sp, grp in df_a_core.groupby("source_species")}

    sf_meta = atlas_v21[atlas_v21["representative_pass_plddt70"] == True].groupby(sf_col).agg(
        n_members_32sp=("accession", "count"),
        pct_dark_matter=("has_pfam_or_ipr", lambda s: round(100.0 * (~s.astype(bool)).mean(), 1)),
        top_pfam=("pfam", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        top_protein_name=("protein_name", lambda s: s.dropna().astype(str).mode().iloc[0][:70] if len(s.dropna()) else ""),
        verified_pdb_hit=("verified_pdb_effector_hit", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        verified_pdb_tmalign_max=("verified_pdb_effector_tmalign_max", "max"),
        v1_struct_sf_mode=("struct_sf", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
    )

    rows = []
    for idx_s, sf in enumerate(shared):
        gb = df_b_core[df_b_core[sf_col] == sf]
        ga = df_a_core[df_a_core[sf_col] == sf]

        # Per-species counts & means
        b_sp_counts = gb.groupby("source_species").size().to_dict()
        a_sp_counts = ga.groupby("source_species").size().to_dict()
        b_sp_means = gb.groupby("source_species")["bsi_early_minus_late"].mean().to_dict()
        a_sp_means = ga.groupby("source_species")["bsi_early_minus_late"].mean().to_dict()

        obs_b_spbal = float(np.mean(list(b_sp_means.values())))
        obs_a_spbal = float(np.mean(list(a_sp_means.values())))
        assert abs(obs_b_spbal - float(vb.loc[sf])) < 1e-10, f"SpBal mismatch B for {sf}"
        assert abs(obs_a_spbal - float(va.loc[sf])) < 1e-10, f"SpBal mismatch A for {sf}"

        # Also record pooled-gene mean purely for diagnostic transparency (comparing V2 vs V2.1!)
        obs_b_pooled = float(gb["bsi_early_minus_late"].mean())
        obs_a_pooled = float(ga["bsi_early_minus_late"].mean())

        # EXACT species-balanced one-sided permutation P-values -> P_IUT = max(P_B, P_A)!
        pb_bio_sb = species_balanced_perm_one_sided(b_sp_counts, b_pools, obs_b_spbal, "greater", B=B, seed=1000 + idx_s)
        pa_bio_sb = species_balanced_perm_one_sided(a_sp_counts, a_pools, obs_a_spbal, "greater", B=B, seed=2000 + idx_s)
        p_iut_bio_sb = max(pb_bio_sb, pa_bio_sb)

        pb_nec_sb = species_balanced_perm_one_sided(b_sp_counts, b_pools, obs_b_spbal, "less", B=B, seed=3000 + idx_s)
        pa_nec_sb = species_balanced_perm_one_sided(a_sp_counts, a_pools, obs_a_spbal, "less", B=B, seed=4000 + idx_s)
        p_iut_nec_sb = max(pb_nec_sb, pa_nec_sb)

        # Descriptive per-species directional consistency across the 4 core species
        all_4_means = [b_sp_means.get("Mper", np.nan), b_sp_means.get("Mror", np.nan),
                       a_sp_means.get("Cgra", np.nan), a_sp_means.get("Chig", np.nan)]
        n_core_sp_present = sum(np.isfinite(m) for m in all_4_means)
        n_core_sp_pos = sum(np.isfinite(m) and m > 0 for m in all_4_means)
        n_core_sp_neg = sum(np.isfinite(m) and m < 0 for m in all_4_means)

        s30_b = set(gb["seq30_rep"])
        s30_a = set(ga["seq30_rep"])
        invis_s30 = len(s30_b & s30_a) == 0

        m_row = sf_meta.loc[sf] if sf in sf_meta.index else {}
        rows.append({
            "struct_sf_tm1": sf,
            "n_members_32sp": int(m_row.get("n_members_32sp", 0)),
            "pct_dark_matter": float(m_row.get("pct_dark_matter", 0.0)),
            "top_pfam": str(m_row.get("top_pfam", "")),
            "top_protein_name": str(m_row.get("top_protein_name", "")),
            "verified_pdb_hit": str(m_row.get("verified_pdb_hit", "")),
            "verified_pdb_tmalign_max": round(float(m_row.get("verified_pdb_tmalign_max", np.nan)), 4) if pd.notna(m_row.get("verified_pdb_tmalign_max", np.nan)) else np.nan,
            "v1_struct_sf_mode": str(m_row.get("v1_struct_sf_mode", "")),
            "invisible_to_seq30_expr": invis_s30,
            "n_basidio_core_genes": len(gb),
            "n_basidio_species": int(gb["source_species"].nunique()),
            "n_basidio_nonbridge_genes": int((~gb["is_cross_species_bridge"]).sum()),
            "n_asco_core_genes": len(ga),
            "n_asco_species": int(ga["source_species"].nunique()),
            "n_core_species_present": n_core_sp_present,
            "n_core_species_pos": n_core_sp_pos,
            "n_core_species_neg": n_core_sp_neg,
            "bsi_Mper": round(b_sp_means["Mper"], 3) if "Mper" in b_sp_means else np.nan,
            "bsi_Mror": round(b_sp_means["Mror"], 3) if "Mror" in b_sp_means else np.nan,
            "bsi_Cgra": round(a_sp_means["Cgra"], 3) if "Cgra" in a_sp_means else np.nan,
            "bsi_Chig": round(a_sp_means["Chig"], 3) if "Chig" in a_sp_means else np.nan,
            "mean_bsi_basidio_spbal": round(obs_b_spbal, 3),
            "mean_bsi_asco_spbal": round(obs_a_spbal, 3),
            "mean_bsi_basidio_pooled_diag": round(obs_b_pooled, 3),
            "mean_bsi_asco_pooled_diag": round(obs_a_pooled, 3),
            "mean_dbio_basidio_spbal": round(float(db.loc[sf]), 3) if sf in db.index else np.nan,
            "mean_dbio_asco_spbal": round(float(da.loc[sf]), 3) if sf in da.index else np.nan,
            "mean_bsi_endo_minusP": round(float(ve.loc[sf]), 3) if sf in ve.index else np.nan,
            "p_basidio_bio_sb": round(pb_bio_sb, 5),
            "p_asco_bio_sb": round(pa_bio_sb, 5),
            "p_iut_bio_sb": round(p_iut_bio_sb, 5),
            "p_basidio_necro_sb": round(pb_nec_sb, 5),
            "p_asco_necro_sb": round(pa_nec_sb, 5),
            "p_iut_necro_sb": round(p_iut_nec_sb, 5),
        })
    res_df = pd.DataFrame(rows)
    res_df["q_iut_bio_sb"] = np.round(bh_fdr(res_df["p_iut_bio_sb"].values), 5)
    res_df["q_iut_necro_sb"] = np.round(bh_fdr(res_df["p_iut_necro_sb"].values), 5)

    # Also compute BH-FDR restricted to 4-species-complete SFs as sensitivity
    m4 = res_df["n_core_species_present"] == 4
    res_df["q_iut_bio_sb_4sp_only"] = np.nan
    res_df["q_iut_necro_sb_4sp_only"] = np.nan
    if m4.sum() > 0:
        res_df.loc[m4, "q_iut_bio_sb_4sp_only"] = np.round(bh_fdr(res_df.loc[m4, "p_iut_bio_sb"].values), 5)
        res_df.loc[m4, "q_iut_necro_sb_4sp_only"] = np.round(bh_fdr(res_df.loc[m4, "p_iut_necro_sb"].values), 5)

    return res_df.sort_values("p_iut_bio_sb").reset_index(drop=True)


def within_species_cohesion_v21(
    df_core: pd.DataFrame, sf_col: str = "struct_sf_tm1", B: int = 5000, seed: int = 20261203
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exit Criterion 5: Strictly within-species expression heterogeneity tested under BOTH:
    (1) Primary Exact Disjoint-Partition Label Permutation (permute species BSI vector ONCE per replicate
        across the exact disjoint multi-copy SF partition -> zero inter-family overlap!), AND
    (2) Sensitivity Independent Size-Matched Random-Set Null (V2 method),
    with explicit BH-FDR multiplicity correction across the 4 dual-phase tests AND all 8 combined tests!"""
    rng_disj = np.random.default_rng(seed)
    rng_indep = np.random.default_rng(seed)
    per_sf_rows = []
    sum_rows = []

    for cid, sp_df in df_core.groupby("contrast_id"):
        sp_name = sp_df["source_species"].iloc[0]
        phylum = sp_df["phylum"].iloc[0]
        assert not sp_df["source_gene_id"].duplicated().any(), f"Duplicate genes inside {cid}!"
        all_bsi = sp_df["bsi_early_minus_late"].dropna().values
        n_tot = len(all_bsi)

        multi_sizes = []
        n_obs_dual = 0
        obs_spans = []
        for sf, grp in sp_df.groupby(sf_col):
            vals = grp["bsi_early_minus_late"].dropna().values
            k = len(vals)
            if k < 3:
                continue
            multi_sizes.append(k)
            is_dual_raw1 = bool((vals.max() >= 1.0) and (vals.min() <= -1.0))
            span = float(vals.max() - vals.min())
            if is_dual_raw1:
                n_obs_dual += 1
            obs_spans.append(span)
            per_sf_rows.append({
                "contrast_id": cid,
                "source_species": sp_name,
                "phylum": phylum,
                "struct_sf_tm1": sf,
                "n_unique_genes_in_species": k,
                "n_genes_bsi_ge_p1": int((vals >= 1.0).sum()),
                "n_genes_bsi_le_m1": int((vals <= -1.0).sum()),
                "is_dual_phase_raw1": is_dual_raw1,
                "raw_bsi_span": round(span, 3),
                "min_bsi": round(float(vals.min()), 3),
                "max_bsi": round(float(vals.max()), 3),
                "median_bsi": round(float(np.median(vals)), 3),
            })

        n_multi = len(multi_sizes)
        if n_multi == 0:
            continue
        assert sum(multi_sizes) <= n_tot, "Disjoint partition size exceeds total expressed folded genes!"
        obs_frac = n_obs_dual / n_multi
        obs_med_span = float(np.median(obs_spans))

        # Precompute disjoint slice boundaries
        bounds = np.cumsum([0] + multi_sizes)

        # (1) PRIMARY: Exact Disjoint-Partition Label Permutation!
        disj_fracs = np.empty(B, dtype=float)
        disj_spans = np.empty(B, dtype=float)
        for b in range(B):
            perm = rng_disj.permutation(all_bsi)
            dual_b = 0
            sp_b = np.empty(n_multi, dtype=float)
            for j in range(n_multi):
                chunk = perm[bounds[j]:bounds[j + 1]]
                mx, mn = chunk.max(), chunk.min()
                if (mx >= 1.0) and (mn <= -1.0):
                    dual_b += 1
                sp_b[j] = mx - mn
            disj_fracs[b] = dual_b / n_multi
            disj_spans[b] = float(np.median(sp_b))

        # (2) SENSITIVITY: Independent Size-Matched Random-Set Null (V2 method)
        ind_fracs = np.empty(B, dtype=float)
        ind_spans = np.empty(B, dtype=float)
        for b in range(B):
            dual_b = 0
            sp_b = np.empty(n_multi, dtype=float)
            for j, k in enumerate(multi_sizes):
                draw = rng_indep.choice(all_bsi, size=k, replace=False)
                mx, mn = draw.max(), draw.min()
                if (mx >= 1.0) and (mn <= -1.0):
                    dual_b += 1
                sp_b[j] = mx - mn
            ind_fracs[b] = dual_b / n_multi
            ind_spans[b] = float(np.median(sp_b))

        sum_rows.append({
            "contrast_id": cid,
            "source_species": sp_name,
            "phylum": phylum,
            "n_expressed_folded_genes": n_tot,
            "n_multi_copy_sfs_ge3": n_multi,
            "n_obs_dual_raw1": n_obs_dual,
            "obs_dual_pct": round(100.0 * obs_frac, 2),
            "disjoint_null_dual_pct": round(100.0 * float(disj_fracs.mean()), 2),
            "p_dual_less_disjoint": round(float((np.sum(disj_fracs <= obs_frac + 1e-12) + 1.0) / (B + 1.0)), 5),
            "p_dual_more_disjoint": round(float((np.sum(disj_fracs >= obs_frac - 1e-12) + 1.0) / (B + 1.0)), 5),
            "obs_median_bsi_span": round(obs_med_span, 3),
            "disjoint_null_median_span": round(float(disj_spans.mean()), 3),
            "p_span_tighter_disjoint": round(float((np.sum(disj_spans <= obs_med_span + 1e-12) + 1.0) / (B + 1.0)), 5),
            "indep_null_dual_pct": round(100.0 * float(ind_fracs.mean()), 2),
            "p_dual_less_indep": round(float((np.sum(ind_fracs <= obs_frac + 1e-12) + 1.0) / (B + 1.0)), 5),
            "indep_null_median_span": round(float(ind_spans.mean()), 3),
            "p_span_tighter_indep": round(float((np.sum(ind_spans <= obs_med_span + 1e-12) + 1.0) / (B + 1.0)), 5),
        })

    sdf = pd.DataFrame(sum_rows)
    # Apply explicit BH-FDR across 4 dual-phase tests, 4 span tests, AND all 8 combined tests!
    sdf["q_dual_4_disjoint"] = np.round(bh_fdr(sdf["p_dual_less_disjoint"].values), 5)
    sdf["q_span_4_disjoint"] = np.round(bh_fdr(sdf["p_span_tighter_disjoint"].values), 5)
    q8_disj = bh_fdr(np.concatenate([sdf["p_dual_less_disjoint"].values, sdf["p_span_tighter_disjoint"].values]))
    sdf["q_dual_all8_disjoint"] = np.round(q8_disj[:len(sdf)], 5)
    sdf["q_span_all8_disjoint"] = np.round(q8_disj[len(sdf):], 5)

    sdf["q_dual_4_indep"] = np.round(bh_fdr(sdf["p_dual_less_indep"].values), 5)
    sdf["q_span_4_indep"] = np.round(bh_fdr(sdf["p_span_tighter_indep"].values), 5)
    q8_ind = bh_fdr(np.concatenate([sdf["p_dual_less_indep"].values, sdf["p_span_tighter_indep"].values]))
    sdf["q_dual_all8_indep"] = np.round(q8_ind[:len(sdf)], 5)
    sdf["q_span_all8_indep"] = np.round(q8_ind[len(sdf):], 5)

    return pd.DataFrame(per_sf_rows), sdf


def decompose_direct_20sf_sensitivity(b_core: pd.DataFrame, a_core: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Exit Criterion 4 / Priority 2: Decompose the Direct_AFDB_Only (n=20 SFs) correlation shift
    into SF-subset selection vs member-propagation effect on the IDENTICAL 20 SF set!"""
    b_dir = b_core[b_core["direct_pass_plddt70"] == True]
    a_dir = a_core[a_core["direct_pass_plddt70"] == True]
    vb_dir = species_balanced_sf_vector(b_dir, "struct_sf_tm1", "bsi_early_minus_late", "mean")
    va_dir = species_balanced_sf_vector(a_dir, "struct_sf_tm1", "bsi_early_minus_late", "mean")
    sfs_20 = sorted(set(vb_dir.index) & set(va_dir.index))

    vb_prop = species_balanced_sf_vector(b_core, "struct_sf_tm1", "bsi_early_minus_late", "mean")
    va_prop = species_balanced_sf_vector(a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean")

    rows = []
    for sf in sfs_20:
        rows.append({
            "struct_sf_tm1": sf,
            "n_basidio_direct": int((b_dir["struct_sf_tm1"] == sf).sum()),
            "n_asco_direct": int((a_dir["struct_sf_tm1"] == sf).sum()),
            "bsi_basidio_direct": round(float(vb_dir.loc[sf]), 4),
            "bsi_asco_direct": round(float(va_dir.loc[sf]), 4),
            "n_basidio_prop_incl": int((b_core["struct_sf_tm1"] == sf).sum()),
            "n_asco_prop_incl": int((a_core["struct_sf_tm1"] == sf).sum()),
            "bsi_basidio_prop_incl": round(float(vb_prop.loc[sf]), 4),
            "bsi_asco_prop_incl": round(float(va_prop.loc[sf]), 4),
            "delta_basidio_prop_minus_dir": round(float(vb_prop.loc[sf] - vb_dir.loc[sf]), 4),
            "delta_asco_prop_minus_dir": round(float(va_prop.loc[sf] - va_dir.loc[sf]), 4),
        })
    ddf = pd.DataFrame(rows)

    res_dir = stratified_perm_and_ci(b_dir, a_dir, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_sfs=sfs_20, B=10000, seed=20261203)
    res_prop_same20 = stratified_perm_and_ci(b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_sfs=sfs_20, B=10000, seed=20261203)
    res_prop_all = stratified_perm_and_ci(b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_sfs=None, B=10000, seed=20261203)

    summary = {
        "n_direct_shared_sfs": len(sfs_20),
        "direct_20sf_ids": sfs_20,
        "direct_only_on_20sfs": res_dir,
        "propagated_inclusive_on_exact_same_20sfs": res_prop_same20,
        "propagated_inclusive_on_all_shared_sfs": res_prop_all,
        "median_abs_shift_basidio_on_20sfs": round(float(ddf["delta_basidio_prop_minus_dir"].abs().median()), 4),
        "median_abs_shift_asco_on_20sfs": round(float(ddf["delta_asco_prop_minus_dir"].abs().median()), 4),
    }
    return ddf, summary


def main():
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v21.csv.gz", low_memory=False)
    rbh_map = pd.read_csv(CUR / "rnaseq_strict_rbh_map_v21.csv.gz")
    expr_all = load_all_contrasts()

    merged = expr_all.merge(
        rbh_map,
        left_on=["map_dataset", "source_gene_id"],
        right_on=["dataset", "source_gene_id"],
        how="inner",
        suffixes=("", "_map"),
    )
    attr_cols = [
        "accession", "species", "mature_len", "mean_plddt", "representative_pass_plddt70",
        "direct_pass_plddt70", "structure_source", "confidence_tier", "seq30_rep",
        "struct_sf_tm1", "struct_sf", "has_pfam_or_ipr", "pfam", "protein_name",
    ]
    merged = merged.merge(
        atlas[attr_cols],
        left_on="structural_template_accession",
        right_on="accession",
        how="left",
    )
    # Explicitly label template structural attributes (for Mper bridge strata transparency!)
    merged["template_mature_len"] = merged["mature_len"]
    merged["template_plddt"] = merged["mean_plddt"]
    merged["pass_plddt70"] = merged["representative_pass_plddt70"]

    assert not merged.duplicated(["contrast_id", "source_gene_id"]).any(), "CRITICAL: Duplicate gene in merged V2.1 H3 table!"
    merged.to_csv(CUR / "rnaseq_stage_profiles_v21_strict_rbh.csv.gz", index=False, compression="gzip")
    merged.to_csv(RES / "V21_rnaseq_per_gene_stage_profiles.csv.gz", index=False, compression="gzip")

    # Dataset summary
    ds_rows = []
    for cid, g in merged.groupby("contrast_id"):
        exp = g[g["expressed_inplanta"] == True]
        f70 = exp[exp["pass_plddt70"] == True]
        ds_rows.append({
            "contrast_id": cid,
            "source_species": g["source_species"].iloc[0],
            "phylum": g["phylum"].iloc[0],
            "contrast_tier": g["contrast_tier"].iloc[0],
            "n_mapped": len(g),
            "n_nonbridge": int((~g["is_cross_species_bridge"]).sum()),
            "n_expressed_inplanta": len(exp),
            "n_expressed_folded70": len(f70),
            "n_bsi_pos": int((f70["bsi_early_minus_late"] > 0).sum()),
            "n_bsi_neg": int((f70["bsi_early_minus_late"] < 0).sum()),
            "median_bsi": round(float(f70["bsi_early_minus_late"].median()), 3),
            "contrast_desc": g["contrast_desc"].iloc[0],
        })
    ds_df = pd.DataFrame(ds_rows)
    ds_df.to_csv(RES / "V21_rnaseq_contrast_summary.csv", index=False)
    print("\n=== V2.1 CONTRAST SUMMARY (BITSCORE-ONLY RBH + FULL-SOURCE MPER BRIDGE + EXACT OLN) ===", flush=True)
    print(ds_df[["contrast_id", "contrast_tier", "n_mapped", "n_expressed_folded70", "n_bsi_pos", "n_bsi_neg", "median_bsi"]].to_string(index=False), flush=True)

    ef = merged[(merged["expressed_inplanta"] == True) & (merged["pass_plddt70"] == True) & (merged["struct_sf_tm1"].notna())].copy()

    b_core = ef[ef["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core"])].copy()
    a_core = ef[ef["contrast_id"].isin(["GSE34632_Core", "GSE33683_Core"])].copy()
    mper_c = ef[ef["contrast_id"] == "GSE226813_Core"].copy()
    mper_trim = ef[ef["contrast_id"] == "GSE226813_TrimOutliers"].copy()
    mper_direct_only = mper_c[~mper_c["is_cross_species_bridge"]].copy()
    mror_c = ef[ef["contrast_id"] == "GSE226814_Core"].copy()
    mror_f = ef[ef["contrast_id"] == "GSE226814_Field_Aux"].copy()
    cgra_c = ef[ef["contrast_id"] == "GSE34632_Core"].copy()
    chig_c = ef[ef["contrast_id"] == "GSE33683_Core"].copy()
    cinc_a = ef[ef["contrast_id"] == "GSE70094_Ci_Aux_RootMinusP"].copy()
    ctof_m = ef[ef["contrast_id"] == "GSE70094_Ct_Aux_MinusP"].copy()
    ctof_p = ef[ef["contrast_id"] == "GSE70094_Ct_Aux_PlusP"].copy()

    common_4sp = sorted(
        set(mper_c["struct_sf_tm1"]) & set(mror_c["struct_sf_tm1"]) & set(cgra_c["struct_sf_tm1"]) & set(chig_c["struct_sf_tm1"])
    )
    b_dir = b_core[b_core["direct_pass_plddt70"] == True]
    a_dir = a_core[a_core["direct_pass_plddt70"] == True]
    direct_20_sfs = sorted(set(b_dir["struct_sf_tm1"]) & set(a_dir["struct_sf_tm1"]))
    print(f"\nCommon 4-species SFs = {len(common_4sp)} | Direct-AFDB-Only shared SFs = {len(direct_20_sfs)}", flush=True)

    tests_spec = [
        ("Core_CrossPhylum_SpBal_BSI_mean", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Core_CrossPhylum_SpBal_BSI_median", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "median", None),
        ("Core_CrossPhylum_SpBal_FracBioPos", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "frac_pos", None),
        ("Core_CrossPhylum_SpBal_MaxBSI", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "max", None),
        ("Core_CrossPhylum_SpBal_DeltaBio", b_core, a_core, "struct_sf_tm1", "delta_early_vs_ctrl", "mean", None),
        ("Sens_NoBridge_MrorOnly_vs_AscoCore_BSI", mror_c, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Sens_TrimOutliers_Basidio_vs_AscoCore_BSI", pd.concat([mper_trim, mror_c]), a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Sens_DirectAFDBOnly_CrossPhylum_BSI", b_dir, a_dir, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Sens_PropInclusive_OnExactDirect20SFs_BSI", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", direct_20_sfs),
        ("Sens_Type2_Local3Di_Core_CrossPhylum_BSI", b_core, a_core, "struct_sf", "bsi_early_minus_late", "mean", None),
        ("Baseline_Seq30_Core_CrossPhylum_BSI", b_core, a_core, "seq30_rep", "bsi_early_minus_late", "mean", None),
        ("MatchedCommonSF_WithinGenus_Mper_vs_Mror_BSI", mper_c, mror_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_4sp),
        ("MatchedCommonSF_WithinGenus_Cgra_vs_Chig_BSI", cgra_c, chig_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_4sp),
        ("MatchedCommonSF_CrossPhylum_Basidio_vs_Asco_BSI", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_4sp),
        ("WithinSpecies_Mror_Ctrl_vs_FieldAux_BSI", mror_c, mror_f, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("WithinGenus_Mper_vs_Mror_AllRBH_BSI", mper_c, mror_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("WithinGenus_MperDirectOnly_vs_Mror_BSI", mper_direct_only, mror_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("WithinGenus_Cgra_vs_Chig_BSI", cgra_c, chig_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Aux_PhosphateMatched_Cinc_vs_CtofMinusP_BSI", cinc_a, ctof_m, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Aux_PhosphateMatched_Cinc_vs_CtofMinusP_DeltaEarly", cinc_a, ctof_m, "struct_sf_tm1", "delta_early_vs_ctrl", "mean", None),
        ("Aux_Ctof_MinusP_vs_PlusP_BSI", ctof_m, ctof_p, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
    ]

    p_rows = []
    for name, da, db, sc, vc, agg, cset in tests_spec:
        res = stratified_perm_and_ci(da, db, sc, vc, agg=agg, common_sfs=cset, B=10000, seed=20261203)
        res["comparison"] = name
        res["sf_type"] = sc
        res["metric"] = vc
        res["agg"] = agg
        p_rows.append(res)

    pdf = pd.DataFrame(p_rows)
    pdf.to_csv(RES / "V21_h3_valid_correlations_and_permutations.csv", index=False)
    print("\n=== V2.1 H3 CORRELATIONS, 95% CIs, FISHER 2x2 & STRATIFIED PERMUTATIONS ===", flush=True)
    print(pdf[["comparison", "n_shared", "rho", "ci_lo", "ci_hi", "n_both_pos", "n_both_neg", "fisher_p_two_sided", "p_perm_within_ds_strat"]].to_string(index=False), flush=True)

    # Direct-AFDB-Only 20-SF decomposition
    d20_df, d20_sum = decompose_direct_20sf_sensitivity(b_core, a_core)
    d20_df.to_csv(RES / "V21_direct_20sf_decomposition.csv", index=False)
    (RES / "V21_direct_20sf_decomposition.json").write_text(json.dumps(d20_sum, indent=2) + "\n", encoding="utf-8")
    print("\n=== DIRECT-AFDB-ONLY 20-SF DECOMPOSITION ===", flush=True)
    print(f"  Direct-only on 20 SFs: rho = {d20_sum['direct_only_on_20sfs']['rho']} "
          f"(95% CI {d20_sum['direct_only_on_20sfs']['ci_lo']} to {d20_sum['direct_only_on_20sfs']['ci_hi']}, P = {d20_sum['direct_only_on_20sfs']['p_perm_within_ds_strat']})", flush=True)
    print(f"  Propagated-inclusive on EXACT SAME 20 SFs: rho = {d20_sum['propagated_inclusive_on_exact_same_20sfs']['rho']} "
          f"(95% CI {d20_sum['propagated_inclusive_on_exact_same_20sfs']['ci_lo']} to {d20_sum['propagated_inclusive_on_exact_same_20sfs']['ci_hi']}, P = {d20_sum['propagated_inclusive_on_exact_same_20sfs']['p_perm_within_ds_strat']})", flush=True)
    print(f"  Propagated-inclusive on ALL shared SFs (n={d20_sum['propagated_inclusive_on_all_shared_sfs']['n_shared']}): rho = {d20_sum['propagated_inclusive_on_all_shared_sfs']['rho']}", flush=True)

    # Paired bootstrap correlation difference on common_4sp SFs
    v_mp = species_balanced_sf_vector(mper_c, "struct_sf_tm1", "bsi_early_minus_late").loc[common_4sp].values
    v_mr = species_balanced_sf_vector(mror_c, "struct_sf_tm1", "bsi_early_minus_late").loc[common_4sp].values
    v_cg = species_balanced_sf_vector(cgra_c, "struct_sf_tm1", "bsi_early_minus_late").loc[common_4sp].values
    v_ch = species_balanced_sf_vector(chig_c, "struct_sf_tm1", "bsi_early_minus_late").loc[common_4sp].values
    v_bc = species_balanced_sf_vector(b_core, "struct_sf_tm1", "bsi_early_minus_late").loc[common_4sp].values
    v_ac = species_balanced_sf_vector(a_core, "struct_sf_tm1", "bsi_early_minus_late").loc[common_4sp].values

    rng = np.random.default_rng(20261203)
    d_mon, d_col = [], []
    n_c4 = len(common_4sp)
    for _ in range(10000):
        idx = rng.integers(0, n_c4, size=n_c4)
        r_cp = stats.spearmanr(v_bc[idx], v_ac[idx]).statistic
        r_m = stats.spearmanr(v_mp[idx], v_mr[idx]).statistic
        r_c = stats.spearmanr(v_cg[idx], v_ch[idx]).statistic
        if np.isfinite(r_cp) and np.isfinite(r_m):
            d_mon.append(r_m - r_cp)
        if np.isfinite(r_cp) and np.isfinite(r_c):
            d_col.append(r_c - r_cp)
    diff_summary = {
        "n_common_4sp_sfs": n_c4,
        "delta_rho_monilio_minus_cp": round(float(stats.spearmanr(v_mp, v_mr).statistic - stats.spearmanr(v_bc, v_ac).statistic), 4),
        "delta_rho_monilio_ci95": [round(float(np.percentile(d_mon, 2.5)), 4), round(float(np.percentile(d_mon, 97.5)), 4)],
        "p_boot_monilio_gt_cp": round(float((np.sum(np.array(d_mon) <= 0) + 1) / (len(d_mon) + 1)), 5),
        "delta_rho_colleto_minus_cp": round(float(stats.spearmanr(v_cg, v_ch).statistic - stats.spearmanr(v_bc, v_ac).statistic), 4),
        "delta_rho_colleto_ci95": [round(float(np.percentile(d_col, 2.5)), 4), round(float(np.percentile(d_col, 97.5)), 4)],
        "p_boot_colleto_gt_cp": round(float((np.sum(np.array(d_col) <= 0) + 1) / (len(d_col) + 1)), 5),
    }
    (RES / "V21_common_sf_correlation_difference_test.json").write_text(json.dumps(diff_summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== PAIRED BOOTSTRAP Δρ ON COMMON 4-SPECIES SFs ===", flush=True)
    print(json.dumps(diff_summary, indent=2), flush=True)

    # Species-Balanced Valid IUT Superfamily Atlas (Exit Criterion 4!)
    iut_df = valid_iut_species_balanced_atlas(b_core, a_core, ctof_m, atlas, sf_col="struct_sf_tm1", B=5000)
    iut_df.to_csv(RES / "V21_h3_valid_iut_species_balanced.csv", index=False)
    print("\n=== TOP 10 SPECIES-BALANCED VALID IUT EARLY-BIOTROPHIC CANDIDATES (ESTIMAND = NULL!) ===", flush=True)
    print(iut_df.head(10)[["struct_sf_tm1", "n_basidio_core_genes", "n_asco_core_genes", "mean_bsi_basidio_spbal", "mean_bsi_asco_spbal", "p_basidio_bio_sb", "p_asco_bio_sb", "p_iut_bio_sb", "q_iut_bio_sb", "top_protein_name"]].to_string(index=False), flush=True)
    print("\n=== TOP 10 SPECIES-BALANCED VALID IUT LATE-NECROTROPHIC CANDIDATES ===", flush=True)
    print(iut_df.sort_values("p_iut_necro_sb").head(10)[["struct_sf_tm1", "n_core_species_neg", "n_core_species_present", "mean_bsi_basidio_spbal", "mean_bsi_asco_spbal", "p_basidio_necro_sb", "p_asco_necro_sb", "p_iut_necro_sb", "q_iut_necro_sb", "top_protein_name"]].to_string(index=False), flush=True)

    # Within-species cohesion with BH multiplicity + Exact Disjoint-Partition Label Permutation (Exit Criterion 5!)
    het_sf, het_sum = within_species_cohesion_v21(pd.concat([b_core, a_core]), sf_col="struct_sf_tm1", B=5000, seed=20261203)
    het_sf.to_csv(RES / "V21_within_species_cohesion_per_sf.csv", index=False)
    het_sum.to_csv(RES / "V21_within_species_cohesion_v21.csv", index=False)
    print("\n=== V2.1 WITHIN-SPECIES COHESION: DISJOINT-PARTITION NULL + BH MULTIPLICITY ===", flush=True)
    print(het_sum[["source_species", "n_multi_copy_sfs_ge3", "obs_dual_pct", "disjoint_null_dual_pct", "p_dual_less_disjoint", "q_dual_4_disjoint", "obs_median_bsi_span", "disjoint_null_median_span", "p_span_tighter_disjoint", "q_span_all8_disjoint"]].to_string(index=False), flush=True)

    # Update master V2.1 superfamilies atlas (all Type 1 SFs with clean TMalign PDB hits & V2.1 species-balanced IUT)
    a_f70 = atlas[atlas["representative_pass_plddt70"] == True].copy()
    sf_all = a_f70.groupby("struct_sf_tm1").agg(
        n_proteins_32sp=("accession", "count"),
        n_direct_afdb_70=("direct_pass_plddt70", "sum"),
        n_species=("short", "nunique"),
        n_genera=("genus", "nunique"),
        n_phyla=("phylum", "nunique"),
        pct_dark_matter=("has_pfam_or_ipr", lambda s: round(100.0 * (~s.astype(bool)).mean(), 1)),
        pct_union_seq_orphan=("union_seq_other_genus_sym", lambda s: round(100.0 * (~s.astype(bool)).mean(), 1)),
        top_pfam=("pfam", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        top_protein_name=("protein_name", lambda s: s.dropna().astype(str).mode().iloc[0][:80] if len(s.dropna()) else ""),
        verified_pdb_hit=("verified_pdb_effector_hit", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        verified_pdb_tmalign_max=("verified_pdb_effector_tmalign_max", "max"),
    ).reset_index()
    sf_all["verified_pdb_tmalign_max"] = sf_all["verified_pdb_tmalign_max"].round(4)
    sf_all = sf_all.merge(
        iut_df[["struct_sf_tm1", "mean_bsi_basidio_spbal", "mean_bsi_asco_spbal", "p_iut_bio_sb", "q_iut_bio_sb", "p_iut_necro_sb", "q_iut_necro_sb"]],
        on="struct_sf_tm1", how="left",
    ).sort_values(["n_phyla", "n_proteins_32sp"], ascending=[False, False]).reset_index(drop=True)
    sf_all.to_csv(RES / "V21_superfamilies_atlas.csv", index=False)
    print(f"\nSaved V21_superfamilies_atlas.csv ({len(sf_all):,} SFs) — V2.1 STEP 3 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
