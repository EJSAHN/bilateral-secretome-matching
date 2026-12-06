"""
V2.2 Step 3: Update H2, H3 Correlations (Uniform B = 10,000 Across ALL 21 Comparisons Including
Median & Max), Direct-20 Paired-Bootstrap Difference CI, Species-Balanced IUT, Disjoint-Partition
Cohesion + BH, and V2.2 Superfamilies Atlas.

Uses the verified V2.1 GEO expression & RBH/OLN table (5,259 rows, 3,655 unique mapped genes,
0 duplicates — already verified to 4.4e-15 against fresh NCBI GEO downloads) and cleanly updates
structural superfamily labels & cohort flags from V2.2 bug-fixed alnTM graphs.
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


def species_balanced_sf_vector(df_genes: pd.DataFrame, sf_col: str, val_col: str, agg: str = "mean") -> pd.Series:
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
    """Species-balanced Spearman rho, 95% SF-bootstrap CI (B=10,000), 2x2 Fisher exact test,
    and UNIFORM B=10,000 one-sided (rho_perm >= rho_obs) within-dataset template-stratified
    permutation test across ALL aggregations (mean, median, frac_pos, max)!"""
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
    elif agg == "max":
        # Vectorized exact cell-wise max via reduceat -> full B=10,000 in ~0.2s!
        order_c = np.argsort(cell_id, kind="mergesort")
        sorted_cids = cell_id[order_c]
        uniq_cids, starts = np.unique(sorted_cids, return_index=True)
        # Verify vectorized formula matches pandas exactly on unpermuted data
        chk_vals = np.zeros(n_ds * n_sh, dtype=float)
        chk_vals[uniq_cids] = np.maximum.reduceat(vals_b0[order_c], starts)
        chk_vb = chk_vals.reshape(n_ds, n_sh).sum(axis=0) / sf_n_ds
        assert np.allclose(chk_vb, xb, atol=1e-12), "Vectorized max mismatch!"

        cell_buf = np.zeros(n_ds * n_sh, dtype=float)
        for _ in range(B):
            vp = vals_b0.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            cell_buf.fill(0.0)
            cell_buf[uniq_cids] = np.maximum.reduceat(vp[order_c], starts)
            vb_p = cell_buf.reshape(n_ds, n_sh).sum(axis=0) / sf_n_ds
            rx_b = stats.rankdata(vb_p)
            rx_b = (rx_b - rx_b.mean()) / (rx_b.std() + 1e-12)
            r_p = float(np.dot(rx_a, rx_b) / n_sh)
            if r_p >= rho_obs - 1e-12:
                ge_cnt += 1
    elif agg == "median":
        # Group active cells by exact cell size k -> vectorized 2D np.median -> full B=10,000 in ~0.3s!
        size_groups: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        tmp_by_k: dict[int, list[tuple[int, np.ndarray]]] = {}
        for cid_u in np.unique(cell_id):
            idxs_c = np.where(cell_id == cid_u)[0]
            tmp_by_k.setdefault(len(idxs_c), []).append((int(cid_u), idxs_c))
        for k, lst in tmp_by_k.items():
            cids_k = np.array([x[0] for x in lst], dtype=int)
            idx_mat_k = np.vstack([x[1] for x in lst])  # shape (n_cells_k, k)
            size_groups[k] = (cids_k, idx_mat_k)

        # Verify vectorized median matches pandas exactly on unpermuted data
        chk_vals = np.zeros(n_ds * n_sh, dtype=float)
        for k, (cids_k, idx_mat_k) in size_groups.items():
            chk_vals[cids_k] = np.median(vals_b0[idx_mat_k], axis=1)
        chk_vb = chk_vals.reshape(n_ds, n_sh).sum(axis=0) / sf_n_ds
        assert np.allclose(chk_vb, xb, atol=1e-12), "Vectorized median mismatch!"

        cell_buf = np.zeros(n_ds * n_sh, dtype=float)
        for _ in range(B):
            vp = vals_b0.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            cell_buf.fill(0.0)
            for k, (cids_k, idx_mat_k) in size_groups.items():
                if k == 1:
                    cell_buf[cids_k] = vp[idx_mat_k[:, 0]]
                elif k == 2:
                    cell_buf[cids_k] = 0.5 * (vp[idx_mat_k[:, 0]] + vp[idx_mat_k[:, 1]])
                else:
                    cell_buf[cids_k] = np.median(vp[idx_mat_k], axis=1)
            vb_p = cell_buf.reshape(n_ds, n_sh).sum(axis=0) / sf_n_ds
            rx_b = stats.rankdata(vb_p)
            rx_b = (rx_b - rx_b.mean()) / (rx_b.std() + 1e-12)
            r_p = float(np.dot(rx_a, rx_b) / n_sh)
            if r_p >= rho_obs - 1e-12:
                ge_cnt += 1
    else:
        raise ValueError(f"Unsupported agg: {agg}")

    p_perm = (ge_cnt + 1.0) / (B + 1.0)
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
        "n_perm_B": int(B),
        "perm_tail": "one_sided_positive_concordance",
    }


def recompute_h2():
    """Recompute H2 31-proteome genus-collapsed lifestyle enrichment from V2.2 H2 matrix."""
    print("=== 1. Recomputing H2 31-Proteome Genus-Collapsed Lifestyle Enrichment (B = 5,000) ===", flush=True)
    cnt_mat = pd.read_csv(RES / "V22_h2_species_sf_counts_matrix.csv", index_col=0)
    sp_meta = pd.read_csv(RES / "V22_h2_species_metadata.csv").set_index("short")
    assert len(sp_meta) == 31 and "Mper" not in sp_meta.index

    path_spp = sp_meta[sp_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph"])].index.tolist()
    nonp_spp = sp_meta[sp_meta["lifestyle"].isin(["Saprotroph", "Symbiont"])].index.tolist()
    gen_meta = sp_meta[sp_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph", "Saprotroph", "Symbiont"])].copy()
    gen_meta["is_path"] = gen_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph"])
    unit_meta = gen_meta.groupby(["phylum", "genus", "is_path"]).size().reset_index()[["phylum", "genus", "is_path"]]
    assert len(unit_meta) == 16

    sp_tot = sp_meta["n_folded_plddt70"].to_dict()
    rng = np.random.default_rng(20261203)
    B_h2 = 5000
    rows = []
    for sf in sorted(cnt_mat.index.tolist()):
        rates = {sp: 1000.0 * (cnt_mat.loc[sf, sp] if sp in cnt_mat.columns else 0) / sp_tot[sp] for sp in sp_meta.index}
        p_vals = np.array([rates[sp] for sp in path_spp])
        n_vals = np.array([rates[sp] for sp in nonp_spp])
        obs_diff = float(p_vals.mean() - n_vals.mean())

        u_rates = []
        for _, ur in unit_meta.iterrows():
            spp_u = gen_meta[(gen_meta["phylum"] == ur["phylum"]) & (gen_meta["genus"] == ur["genus"]) & (gen_meta["is_path"] == ur["is_path"])].index
            u_rates.append(float(np.mean([rates[s] for s in spp_u])))
        u_rates = np.array(u_rates)
        u_is_p = unit_meta["is_path"].values
        u_phy = unit_meta["phylum"].values
        obs_gen_diff = float(u_rates[u_is_p].mean() - u_rates[~u_is_p].mean())

        idx_b = np.where(u_phy == "Basidiomycota")[0]
        idx_a = np.where(u_phy == "Ascomycota")[0]
        ge_cnt = 0
        for _ in range(B_h2):
            perm_p = u_is_p.copy()
            perm_p[idx_b] = rng.permutation(perm_p[idx_b])
            perm_p[idx_a] = rng.permutation(perm_p[idx_a])
            d_b = float(u_rates[perm_p].mean() - u_rates[~perm_p].mean())
            if abs(d_b) >= abs(obs_gen_diff) - 1e-12:
                ge_cnt += 1
        rows.append({
            "struct_sf_tm1": sf,
            "n_total_31sp": int(cnt_mat.loc[sf].sum()),
            "mean_path_per1k": round(float(p_vals.mean()), 2),
            "mean_nonpath_per1k": round(float(n_vals.mean()), 2),
            "diff_sp_per1k": round(obs_diff, 2),
            "diff_genus_collapsed_per1k": round(obs_gen_diff, 2),
            "p_perm_genus_collapsed": round((ge_cnt + 1.0) / (B_h2 + 1.0), 5),
        })
    h2_df = pd.DataFrame(rows).sort_values("p_perm_genus_collapsed").reset_index(drop=True)
    h2_df["q_fdr_genus_collapsed"] = np.round(bh_fdr(h2_df["p_perm_genus_collapsed"].values), 5)
    h2_df.to_csv(RES / "V22_h2_clean_31sp_genus_collapsed.csv", index=False)
    print(f"  H2 complete: n={len(h2_df)} cross-phylum SFs, min P={h2_df['p_perm_genus_collapsed'].min():.5f} "
          f"({h2_df.iloc[0]['struct_sf_tm1']}), min BH q={h2_df['q_fdr_genus_collapsed'].min():.5f}", flush=True)
    return h2_df


def species_balanced_perm_one_sided(sp_k_dict, sp_pools, obs_spbal, direction, B=5000, seed=1) -> float:
    rng = np.random.default_rng(seed)
    sp_items = [(s, k, sp_pools[s]) for s, k in sorted(sp_k_dict.items()) if k > 0]
    n_sp = len(sp_items)
    if n_sp == 0:
        return 1.0
    null_means = np.zeros(B, dtype=float)
    for _, k, pool in sp_items:
        n_pool = len(pool)
        if k >= n_pool:
            null_means += float(np.mean(pool))
        else:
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


def valid_iut_species_balanced_atlas(df_b_core, df_a_core, df_endo_minusP, atlas_v22, sf_col="struct_sf_tm1", B=5000):
    va = species_balanced_sf_vector(df_a_core, sf_col, "bsi_early_minus_late", "mean")
    vb = species_balanced_sf_vector(df_b_core, sf_col, "bsi_early_minus_late", "mean")
    da = species_balanced_sf_vector(df_a_core, sf_col, "delta_early_vs_ctrl", "mean")
    db = species_balanced_sf_vector(df_b_core, sf_col, "delta_early_vs_ctrl", "mean")
    ve = species_balanced_sf_vector(df_endo_minusP, sf_col, "bsi_early_minus_late", "mean")
    shared = sorted(set(vb.index) & set(va.index))

    b_pools = {sp: grp["bsi_early_minus_late"].values for sp, grp in df_b_core.groupby("source_species")}
    a_pools = {sp: grp["bsi_early_minus_late"].values for sp, grp in df_a_core.groupby("source_species")}

    sf_meta = atlas_v22[atlas_v22["atlas_pass_plddt70"] == True].groupby(sf_col).agg(
        n_members_32sp=("accession", "count"),
        pct_dark_matter=("has_pfam_or_ipr", lambda s: round(100.0 * (~s.astype(bool)).mean(), 1)),
        top_pfam=("pfam", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        top_protein_name=("protein_name", lambda s: s.dropna().astype(str).mode().iloc[0][:70] if len(s.dropna()) else ""),
        official_tmalign_pdb_hit=("official_tmalign_pdb_hit", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        official_tmalign_pdb_max_tm=("official_tmalign_pdb_max_tm", "max"),
        v21_struct_sf_mode=("v21_struct_sf_tm1", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
    )

    rows = []
    for idx_s, sf in enumerate(shared):
        gb = df_b_core[df_b_core[sf_col] == sf]
        ga = df_a_core[df_a_core[sf_col] == sf]
        b_sp_counts = gb.groupby("source_species").size().to_dict()
        a_sp_counts = ga.groupby("source_species").size().to_dict()
        b_sp_means = gb.groupby("source_species")["bsi_early_minus_late"].mean().to_dict()
        a_sp_means = ga.groupby("source_species")["bsi_early_minus_late"].mean().to_dict()

        obs_b_spbal = float(np.mean(list(b_sp_means.values())))
        obs_a_spbal = float(np.mean(list(a_sp_means.values())))
        assert abs(obs_b_spbal - float(vb.loc[sf])) < 1e-10
        assert abs(obs_a_spbal - float(va.loc[sf])) < 1e-10

        pb_bio_sb = species_balanced_perm_one_sided(b_sp_counts, b_pools, obs_b_spbal, "greater", B=B, seed=1000 + idx_s)
        pa_bio_sb = species_balanced_perm_one_sided(a_sp_counts, a_pools, obs_a_spbal, "greater", B=B, seed=2000 + idx_s)
        p_iut_bio_sb = max(pb_bio_sb, pa_bio_sb)

        pb_nec_sb = species_balanced_perm_one_sided(b_sp_counts, b_pools, obs_b_spbal, "less", B=B, seed=3000 + idx_s)
        pa_nec_sb = species_balanced_perm_one_sided(a_sp_counts, a_pools, obs_a_spbal, "less", B=B, seed=4000 + idx_s)
        p_iut_nec_sb = max(pb_nec_sb, pa_nec_sb)

        all_4_means = [b_sp_means.get("Mper", np.nan), b_sp_means.get("Mror", np.nan),
                       a_sp_means.get("Cgra", np.nan), a_sp_means.get("Chig", np.nan)]
        n_core_sp_present = sum(np.isfinite(m) for m in all_4_means)
        n_core_sp_pos = sum(np.isfinite(m) and m > 0 for m in all_4_means)
        n_core_sp_neg = sum(np.isfinite(m) and m < 0 for m in all_4_means)

        s30_b = set(gb["seq30_rep"])
        s30_a = set(ga["seq30_rep"])
        no_shared_s30_expr = len(s30_b & s30_a) == 0

        m_row = sf_meta.loc[sf] if sf in sf_meta.index else {}
        rows.append({
            "struct_sf_tm1": sf,
            "v21_struct_sf_mode": str(m_row.get("v21_struct_sf_mode", "")),
            "n_members_32sp": int(m_row.get("n_members_32sp", 0)),
            "pct_dark_matter": float(m_row.get("pct_dark_matter", 0.0)),
            "top_pfam": str(m_row.get("top_pfam", "")),
            "top_protein_name": str(m_row.get("top_protein_name", "")),
            "official_tmalign_pdb_hit": str(m_row.get("official_tmalign_pdb_hit", "")),
            "official_tmalign_pdb_max_tm": round(float(m_row.get("official_tmalign_pdb_max_tm", np.nan)), 4) if pd.notna(m_row.get("official_tmalign_pdb_max_tm", np.nan)) else np.nan,
            "no_shared_seq30_expr_cluster": no_shared_s30_expr,
            "invisible_to_seq30_expr": no_shared_s30_expr,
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
    m4 = res_df["n_core_species_present"] == 4
    res_df["q_iut_bio_sb_4sp_only"] = np.nan
    res_df["q_iut_necro_sb_4sp_only"] = np.nan
    if m4.sum() > 0:
        res_df.loc[m4, "q_iut_bio_sb_4sp_only"] = np.round(bh_fdr(res_df.loc[m4, "p_iut_bio_sb"].values), 5)
        res_df.loc[m4, "q_iut_necro_sb_4sp_only"] = np.round(bh_fdr(res_df.loc[m4, "p_iut_necro_sb"].values), 5)
    return res_df.sort_values("p_iut_bio_sb").reset_index(drop=True)


def within_species_cohesion_v22(df_core, sf_col="struct_sf_tm1", B=5000, seed=20261203):
    rng_disj = np.random.default_rng(seed)
    rng_indep = np.random.default_rng(seed)
    per_sf_rows, sum_rows = [], []

    for cid, sp_df in df_core.groupby("contrast_id"):
        sp_name = sp_df["source_species"].iloc[0]
        phylum = sp_df["phylum"].iloc[0]
        assert not sp_df["source_gene_id"].duplicated().any()
        all_bsi = sp_df["bsi_early_minus_late"].dropna().values
        n_tot = len(all_bsi)
        multi_sizes, n_obs_dual, obs_spans = [], 0, []
        for sf, grp in sp_df.groupby(sf_col):
            vals = grp["bsi_early_minus_late"].dropna().values
            k = len(vals)
            if k < 3:
                continue
            multi_sizes.append(k)
            is_dual = bool((vals.max() >= 1.0) and (vals.min() <= -1.0))
            span = float(vals.max() - vals.min())
            if is_dual:
                n_obs_dual += 1
            obs_spans.append(span)
            per_sf_rows.append({
                "contrast_id": cid, "source_species": sp_name, "phylum": phylum,
                "struct_sf_tm1": sf, "n_unique_genes_in_species": k,
                "n_genes_bsi_ge_p1": int((vals >= 1.0).sum()),
                "n_genes_bsi_le_m1": int((vals <= -1.0).sum()),
                "is_dual_phase_raw1": is_dual, "raw_bsi_span": round(span, 3),
                "min_bsi": round(float(vals.min()), 3), "max_bsi": round(float(vals.max()), 3),
                "median_bsi": round(float(np.median(vals)), 3),
            })

        n_multi = len(multi_sizes)
        obs_frac = n_obs_dual / n_multi
        obs_med_span = float(np.median(obs_spans))
        bounds = np.cumsum([0] + multi_sizes)

        disj_fracs, disj_spans = np.empty(B), np.empty(B)
        for b in range(B):
            perm = rng_disj.permutation(all_bsi)
            dual_b = 0
            sp_b = np.empty(n_multi)
            for j in range(n_multi):
                ch = perm[bounds[j]:bounds[j + 1]]
                mx, mn = ch.max(), ch.min()
                if mx >= 1.0 and mn <= -1.0:
                    dual_b += 1
                sp_b[j] = mx - mn
            disj_fracs[b] = dual_b / n_multi
            disj_spans[b] = float(np.median(sp_b))

        ind_fracs, ind_spans = np.empty(B), np.empty(B)
        for b in range(B):
            dual_b = 0
            sp_b = np.empty(n_multi)
            for j, k in enumerate(multi_sizes):
                draw = rng_indep.choice(all_bsi, size=k, replace=False)
                mx, mn = draw.max(), draw.min()
                if mx >= 1.0 and mn <= -1.0:
                    dual_b += 1
                sp_b[j] = mx - mn
            ind_fracs[b] = dual_b / n_multi
            ind_spans[b] = float(np.median(sp_b))

        sum_rows.append({
            "contrast_id": cid, "source_species": sp_name, "phylum": phylum,
            "n_expressed_folded_genes": n_tot, "n_multi_copy_sfs_ge3": n_multi,
            "n_obs_dual_raw1": n_obs_dual, "obs_dual_pct": round(100.0 * obs_frac, 2),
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
    sdf["q_dual_4_disjoint"] = np.round(bh_fdr(sdf["p_dual_less_disjoint"].values), 5)
    sdf["q_span_4_disjoint"] = np.round(bh_fdr(sdf["p_span_tighter_disjoint"].values), 5)
    q8_d = bh_fdr(np.concatenate([sdf["p_dual_less_disjoint"].values, sdf["p_span_tighter_disjoint"].values]))
    sdf["q_dual_all8_disjoint"] = np.round(q8_d[:len(sdf)], 5)
    sdf["q_span_all8_disjoint"] = np.round(q8_d[len(sdf):], 5)
    sdf["q_dual_4_indep"] = np.round(bh_fdr(sdf["p_dual_less_indep"].values), 5)
    sdf["q_span_4_indep"] = np.round(bh_fdr(sdf["p_span_tighter_indep"].values), 5)
    q8_i = bh_fdr(np.concatenate([sdf["p_dual_less_indep"].values, sdf["p_span_tighter_indep"].values]))
    sdf["q_dual_all8_indep"] = np.round(q8_i[:len(sdf)], 5)
    sdf["q_span_all8_indep"] = np.round(q8_i[len(sdf):], 5)
    return pd.DataFrame(per_sf_rows), sdf


def decompose_direct_20sf_sensitivity(b_core, a_core):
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

    # Paired bootstrap difference CI (rho_direct - rho_prop20) on identical SF set!
    xb_d, xa_d = vb_dir.loc[sfs_20].values, va_dir.loc[sfs_20].values
    xb_p, xa_p = vb_prop.loc[sfs_20].values, va_prop.loc[sfs_20].values
    obs_delta = float(stats.spearmanr(xb_d, xa_d).statistic - stats.spearmanr(xb_p, xa_p).statistic)
    rng = np.random.default_rng(20261203)
    deltas = []
    n20 = len(sfs_20)
    for _ in range(10000):
        idx = rng.integers(0, n20, size=n20)
        rd = stats.spearmanr(xb_d[idx], xa_d[idx]).statistic
        rp = stats.spearmanr(xb_p[idx], xa_p[idx]).statistic
        if np.isfinite(rd) and np.isfinite(rp):
            deltas.append(rd - rp)
    deltas = np.asarray(deltas)
    d_lo, d_hi = np.percentile(deltas, [2.5, 97.5])
    p_two = float(2.0 * min((np.sum(deltas <= 0) + 1) / (len(deltas) + 1), (np.sum(deltas >= 0) + 1) / (len(deltas) + 1)))

    summary = {
        "n_direct_shared_sfs": n20,
        "direct_20sf_ids": sfs_20,
        "direct_only_on_20sfs": res_dir,
        "propagated_inclusive_on_exact_same_20sfs": res_prop_same20,
        "propagated_inclusive_on_all_shared_sfs": res_prop_all,
        "paired_bootstrap_delta_rho_direct_minus_prop20": round(obs_delta, 4),
        "paired_bootstrap_delta_ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
        "paired_bootstrap_delta_p_two_sided": round(min(1.0, p_two), 5),
        "n_sfs_basidio_changed": int((ddf["delta_basidio_prop_minus_dir"].abs() > 1e-9).sum()),
        "n_sfs_asco_changed": int((ddf["delta_asco_prop_minus_dir"].abs() > 1e-9).sum()),
        "median_abs_shift_basidio_on_20sfs": round(float(ddf["delta_basidio_prop_minus_dir"].abs().median()), 4),
        "median_abs_shift_asco_on_20sfs": round(float(ddf["delta_asco_prop_minus_dir"].abs().median()), 4),
    }
    return ddf, summary


def main():
    recompute_h2()

    print("\n=== 2. Updating H3 Per-Gene Stage Profiles with V2.2 Bug-Fixed SF Assignments & Flags ===", flush=True)
    atlas = pd.read_csv(RES / "V22_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    merged = pd.read_csv(RES / "V21_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    assert not merged.duplicated(["contrast_id", "source_gene_id"]).any()

    # Map updated V2.2 SF & cohort flags cleanly onto verified 5,259 GEO rows (ZERO GEO/RBH changes!)
    acc_sf1 = dict(zip(atlas["accession"], atlas["struct_sf_tm1"]))
    acc_sf2 = dict(zip(atlas["accession"], atlas["struct_sf_tm2_v22"]))
    acc_p70 = dict(zip(atlas["accession"], atlas["atlas_pass_plddt70"]))
    acc_rep70 = dict(zip(atlas["accession"], atlas["seq30_rep_plddt_ge70"]))

    merged["v21_struct_sf_tm1"] = merged["struct_sf_tm1"]
    merged["struct_sf_tm1"] = merged["structural_template_accession"].map(acc_sf1)
    merged["struct_sf_tm2_v22"] = merged["structural_template_accession"].map(acc_sf2)
    merged["struct_sf"] = merged["struct_sf_tm2_v22"]
    merged["atlas_pass_plddt70"] = merged["structural_template_accession"].map(acc_p70)
    merged["seq30_rep_plddt_ge70"] = merged["structural_template_accession"].map(acc_rep70)
    merged["pass_plddt70"] = merged["atlas_pass_plddt70"]

    n_changed_sf = int((merged["struct_sf_tm1"].fillna("") != merged["v21_struct_sf_tm1"].fillna("")).sum())
    print(f"  Verified GEO/RBH rows = {len(merged):,} | rows with updated struct_sf_tm1 vs V2.1 = {n_changed_sf}", flush=True)
    merged.to_csv(RES / "V22_rnaseq_per_gene_stage_profiles.csv.gz", index=False, compression="gzip")

    # Contrast summary
    ds_rows = []
    for cid, g in merged.groupby("contrast_id"):
        exp = g[g["expressed_inplanta"] == True]
        f70 = exp[exp["pass_plddt70"] == True]
        ds_rows.append({
            "contrast_id": cid, "source_species": g["source_species"].iloc[0],
            "phylum": g["phylum"].iloc[0], "contrast_tier": g["contrast_tier"].iloc[0],
            "n_mapped": len(g), "n_nonbridge": int((~g["is_cross_species_bridge"]).sum()),
            "n_expressed_inplanta": len(exp), "n_expressed_folded70": len(f70),
            "n_bsi_pos": int((f70["bsi_early_minus_late"] > 0).sum()),
            "n_bsi_neg": int((f70["bsi_early_minus_late"] < 0).sum()),
            "median_bsi": round(float(f70["bsi_early_minus_late"].median()), 3),
            "contrast_desc": g["contrast_desc"].iloc[0],
        })
    pd.DataFrame(ds_rows).to_csv(RES / "V22_rnaseq_contrast_summary.csv", index=False)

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

    common_4sp = sorted(set(mper_c["struct_sf_tm1"]) & set(mror_c["struct_sf_tm1"]) & set(cgra_c["struct_sf_tm1"]) & set(chig_c["struct_sf_tm1"]))
    b_dir = b_core[b_core["direct_pass_plddt70"] == True]
    a_dir = a_core[a_core["direct_pass_plddt70"] == True]
    direct_20_sfs = sorted(set(b_dir["struct_sf_tm1"]) & set(a_dir["struct_sf_tm1"]))

    print(f"\n=== 3. Running ALL 21 H3 Comparisons with UNIFORM B = 10,000 Stratified Permutations ===", flush=True)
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
        ("Sens_Type2_Local3Di_Core_CrossPhylum_BSI", b_core, a_core, "struct_sf_tm2_v22", "bsi_early_minus_late", "mean", None),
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
    assert (pdf["n_perm_B"] == 10000).all(), "All 21 comparisons must use uniform B=10,000!"
    pdf.to_csv(RES / "V22_h3_valid_correlations_and_permutations.csv", index=False)
    print(pdf[["comparison", "n_shared", "rho", "ci_lo", "ci_hi", "p_perm_within_ds_strat", "n_perm_B"]].to_string(index=False), flush=True)

    # Direct-20 decomposition + paired bootstrap difference CI
    d20_df, d20_sum = decompose_direct_20sf_sensitivity(b_core, a_core)
    d20_df.to_csv(RES / "V22_direct_20sf_decomposition.csv", index=False)
    (RES / "V22_direct_20sf_decomposition.json").write_text(json.dumps(d20_sum, indent=2) + "\n", encoding="utf-8")
    print(f"\n  Direct-20 paired bootstrap delta_rho (Direct - Prop20) = {d20_sum['paired_bootstrap_delta_rho_direct_minus_prop20']:+.4f}, "
          f"95% CI {d20_sum['paired_bootstrap_delta_ci95']}, two-sided P = {d20_sum['paired_bootstrap_delta_p_two_sided']:.4f} "
          f"(Basidio changed: {d20_sum['n_sfs_basidio_changed']}/{d20_sum['n_direct_shared_sfs']}, Asco changed: {d20_sum['n_sfs_asco_changed']}/{d20_sum['n_direct_shared_sfs']})", flush=True)

    # Paired bootstrap correlation difference on common 4-species SFs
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
    (RES / "V22_common_sf_correlation_difference_test.json").write_text(json.dumps(diff_summary, indent=2) + "\n", encoding="utf-8")

    # Species-balanced IUT & disjoint-partition cohesion
    print("\n=== 4. Recomputing Species-Balanced IUT & Disjoint-Partition Cohesion + BH ===", flush=True)
    iut_df = valid_iut_species_balanced_atlas(b_core, a_core, ctof_m, atlas, sf_col="struct_sf_tm1", B=5000)
    iut_df.to_csv(RES / "V22_h3_valid_iut_species_balanced.csv", index=False)
    print(f"  IUT complete: n={len(iut_df)} shared core SFs | min q_bio={iut_df['q_iut_bio_sb'].min():.4f}, min q_necro={iut_df['q_iut_necro_sb'].min():.4f}", flush=True)

    het_sf, het_sum = within_species_cohesion_v22(pd.concat([b_core, a_core]), sf_col="struct_sf_tm1", B=5000, seed=20261203)
    het_sf.to_csv(RES / "V22_within_species_cohesion_per_sf.csv", index=False)
    het_sum.to_csv(RES / "V22_within_species_cohesion_v22.csv", index=False)
    print(het_sum[["source_species", "n_multi_copy_sfs_ge3", "obs_dual_pct", "disjoint_null_dual_pct", "p_dual_less_disjoint", "q_dual_4_disjoint", "p_span_tighter_disjoint", "q_span_all8_disjoint"]].to_string(index=False), flush=True)

    # Master V2.2 Superfamilies Atlas
    a_f70 = atlas[atlas["atlas_pass_plddt70"] == True].copy()
    sf_all = a_f70.groupby("struct_sf_tm1").agg(
        v21_struct_sf_mode=("v21_struct_sf_tm1", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        n_proteins_32sp=("accession", "count"),
        n_direct_afdb_70=("direct_pass_plddt70", "sum"),
        n_species=("short", "nunique"),
        n_genera=("genus", "nunique"),
        n_phyla=("phylum", "nunique"),
        pct_dark_matter=("has_pfam_or_ipr", lambda s: round(100.0 * (~s.astype(bool)).mean(), 1)),
        pct_union_seq_orphan=("union_seq_other_genus_sym", lambda s: round(100.0 * (~s.astype(bool)).mean(), 1)),
        top_pfam=("pfam", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        top_protein_name=("protein_name", lambda s: s.dropna().astype(str).mode().iloc[0][:80] if len(s.dropna()) else ""),
        foldseek_screened_pdb_hit=("foldseek_screened_pdb_hit", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        official_tmalign_pdb_hit=("official_tmalign_pdb_hit", lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""),
        official_tmalign_pdb_max_tm=("official_tmalign_pdb_max_tm", "max"),
    ).reset_index()
    sf_all["official_tmalign_pdb_max_tm"] = sf_all["official_tmalign_pdb_max_tm"].round(4)
    sf_all = sf_all.merge(
        iut_df[["struct_sf_tm1", "mean_bsi_basidio_spbal", "mean_bsi_asco_spbal", "p_iut_bio_sb", "q_iut_bio_sb", "p_iut_necro_sb", "q_iut_necro_sb"]],
        on="struct_sf_tm1", how="left",
    ).sort_values(["n_phyla", "n_proteins_32sp"], ascending=[False, False]).reset_index(drop=True)
    sf_all.to_csv(RES / "V22_superfamilies_atlas.csv", index=False)
    print(f"\nSaved V22_superfamilies_atlas.csv ({len(sf_all):,} SFs) — V2.2 STEP 3 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
