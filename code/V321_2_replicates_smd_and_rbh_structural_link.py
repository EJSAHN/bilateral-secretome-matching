"""
V3.2.1 Step 2 (C3, C4, & C6 Diagnostics):
  1. Export complete long-format 6-species full-replicate expression ledger
     (`V321_whole_transcriptome_6sp_full_replicates_long.csv.gz`) with ZERO [:4] truncation
     — preserving ALL 9 early and 6 late samples of U. maydis GSE103876 and all samples of
     the other 5 fungi — and prove exact offline recomputation of:
       * all 69,781 mapped genes' (incl. all 6,754 U. maydis genes) log2_early, log2_late, BSI
       * all 12 primary tier r_kk values (6 species x [NoSPTM_Operational, Secreted_SSP_35_350_Mature_All])
  2. Export full 15-pair x 4-covariate Standardized Mean Difference (SMD) balance audit
     (`V321_whole_transcriptome_matched_covariate_smd.csv`) plus exploratory BH15-adjusted
     q-values (`V321_whole_transcriptome_exploratory_bh15.csv`), transparently disclosing the
     residual mature-length imbalance (8/60 |SMD| > 0.25, max |SMD| = 0.567 on Umay-Fgra).
  3. Quantify the cross-phylum detection-limit bridge directly from existing V2.3/V3.2 ledgers
     (`V321_cross_phylum_rbh_absent_structural_match_audit.csv`): among expressed folded SSPs
     (in the 32-species atlas, pLDDT >= 70) lacking a cross-phylum 1:1 strict RBH match in a
     partner species, what fraction STILL retain a cross-phylum structural match (R1 alnTM>=0.50
     or R2 minTM>=0.50) to an expressed folded SSP in that partner species?
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401
import V30_3_expanded_rnaseq_reliability_and_phylo_decay as m30_3  # noqa: E402
import V32_2_whole_transcriptome_matched_audit as m32_2  # noqa: E402

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

BASE = Path(_env.PROJECT_ROOT)
RES = _env.RESULTS_DIR


def parse_sample_meta(short: str, sample_id: str, phase: str, idx: int) -> tuple[str, str]:
    """Extract human-readable original_timepoint and replicate_or_block from GEO sample names."""
    s = str(sample_id)
    if short == "Umay":
        # Actual GEO GSE103876 names: hpi24_1..3, dpi2_1..3, dpi4_1..3, dpi8_1..3, dpi12_1..3
        # Replicate suffix denotes replicate within each timepoint (not longitudinal tracking).
        m = re.match(r"^(hpi|dpi)(\d+)_(\d+)$", s, re.I)
        if m:
            unit, num, rep = m.group(1).lower(), m.group(2), m.group(3)
            return f"{num}{unit}", f"rep{rep}_within_timepoint"
    m_tp = re.search(r"(\d+\s*(?:hpi|dpi|d))", s, re.I)
    tp = m_tp.group(1).replace(" ", "") if m_tp else phase
    return tp, f"rep{idx}"


def build_full_long_replicates_and_verify():
    print("=== [1/3] EXPORTING FULL LONG-FORMAT 6-SPECIES REPLICATE LEDGER (NO [:4] TRUNCATION) ===", flush=True)
    raw_lcpm = m30_3.load_existing_raw_lcpm()
    corb_df = pd.read_csv(BASE / "data_raw" / "geo_rnaseq" / "C_orbiculare_GSE178879_GSE178879_Corb.STAR.subreadscounts.csv.gz", index_col=0)
    corb_df.index = corb_df.index.astype(str).str.replace(r"\.t\d+$", "", regex=True)
    if corb_df.index.duplicated().any():
        corb_df = corb_df.groupby(corb_df.index).sum()
    ec_co = ["Co_3DPI.1", "Co_3DPI.2", "Co_3DPI.3"]
    lc_co = ["Co_7DPI.1", "Co_7DPI.2", "Co_7DPI.3"]
    cc_co = ["Co_C.1", "Co_C.2", "Co_C.3"]
    raw_lcpm["GSE178879_Corb_Core"] = (m30_3.log2_cpm(corb_df[ec_co + lc_co + cc_co]), ec_co, lc_co)

    fg_raw = pd.read_excel(BASE / "data_raw" / "geo_rnaseq" / "F_graminearum_GSE213960_PH1_0_24_48hpi_TPM.xlsx", skiprows=1)
    fg_raw.columns = ["gene_id", "0hpi_1", "0hpi_2", "0hpi_3", "24hpi_1", "24hpi_2", "24hpi_3", "48hpi_1", "48hpi_2", "48hpi_3"]
    fg_raw = fg_raw.dropna(subset=["gene_id"]).copy()
    fg_raw["gene_id"] = fg_raw["gene_id"].astype(str).str.strip()
    fg_raw = fg_raw[~fg_raw["gene_id"].duplicated(keep="first")].set_index("gene_id")
    ec_fg = ["24hpi_1", "24hpi_2", "24hpi_3"]
    lc_fg = ["48hpi_1", "48hpi_2", "48hpi_3"]
    cc_fg = ["0hpi_1", "0hpi_2", "0hpi_3"]
    raw_lcpm["GSE213960_Fgra_EarlySwitch"] = (m30_3.log2_tpm(fg_raw[ec_fg + lc_fg + cc_fg]), ec_fg, lc_fg)

    gl = pd.read_csv(RES / "V32_whole_proteome_6sp_gene_ledger.csv.gz", low_memory=False)
    mapped = gl[gl["source_gene_id"].notna() & (gl["source_gene_id"].astype(str).str.strip() != "")].copy()
    assert len(mapped) == 69781, f"Expected 69,781 mapped genes, got {len(mapped)}"

    long_chunks = []
    sample_meta_rows = []
    for short, (_, cid, phy, _, _, _) in m32_2.PROTEOMES.items():
        lcpm, ec, lc = raw_lcpm[cid]
        sub = mapped[mapped["short"] == short].copy()
        gids = sub["source_gene_id"].astype(str).tolist()
        accs = sub["accession"].astype(str).tolist()
        for phase, cols in [("early", ec), ("late", lc)]:
            for idx_s, col in enumerate(cols, start=1):
                tp, blk = parse_sample_meta(short, col, phase, idx_s)
                sample_meta_rows.append({
                    "short": short, "contrast_id": cid, "sample_id": col,
                    "phase": phase, "original_timepoint": tp, "replicate_or_block": blk,
                })
                vals = lcpm.loc[gids, col].values.astype(float)
                long_chunks.append(pd.DataFrame({
                    "short": short,
                    "contrast_id": cid,
                    "accession": accs,
                    "source_gene_id": gids,
                    "sample_id": col,
                    "phase": phase,
                    "original_timepoint": tp,
                    "replicate_or_block": blk,
                    "log2_expression": np.round(vals, 6),
                }))
        print(f"  [{short}] mapped={len(sub):,} | early_samples={len(ec)} {ec} | late_samples={len(lc)} {lc}", flush=True)

    long_df = pd.concat(long_chunks, ignore_index=True)
    long_p = RES / "V321_whole_transcriptome_6sp_full_replicates_long.csv.gz"
    long_df.to_csv(long_p, index=False, compression="gzip")
    sm_df = pd.DataFrame(sample_meta_rows)
    sm_df.to_csv(RES / "V321_whole_transcriptome_6sp_sample_metadata.csv", index=False)
    print(f"  Exported {long_p.name} ({len(long_df):,} rows across {len(sm_df)} samples; U. maydis early=9, late=6!)", flush=True)

    # Independent verification directly from long_df -> BSI (all 69,781 mapped genes!) + 12 primary r_kk!
    piv_phase = long_df.groupby(["short", "accession", "phase"])["log2_expression"].mean().unstack("phase").reset_index()
    piv_phase["bsi_from_long"] = piv_phase["early"] - piv_phase["late"]
    chk = mapped[["short", "accession", "log2_early", "log2_late", "bsi"]].merge(piv_phase, on=["short", "accession"])
    assert len(chk) == 69781
    max_db = float((chk["bsi"] - chk["bsi_from_long"]).abs().max())
    um_chk = chk[chk["short"] == "Umay"]
    assert len(um_chk) == 6754
    um_max_db = float((um_chk["bsi"] - um_chk["bsi_from_long"]).abs().max())
    assert max_db < 1e-5 and um_max_db < 1e-5, f"BSI mismatch from long ledger: all={max_db}, umay={um_max_db}"
    print(f"  [PASS] All 69,781 mapped genes (incl. 6,754 U. maydis) BSI recomputed from full long ledger (max |dBSI|={max_db:.2e}; Umay={um_max_db:.2e})", flush=True)

    # Verify all 12 primary tier r_kk values directly from long_df!
    saved_rel = pd.read_csv(RES / "V32_whole_transcriptome_reliability_by_tier.csv")
    max_drkk = 0.0
    n_checked = 0
    for short in m32_2.PROTEOMES:
        sub_l = long_df[long_df["short"] == short]
        mat = sub_l.pivot(index="source_gene_id", columns="sample_id", values="log2_expression")
        ec = sm_df[(sm_df["short"] == short) & (sm_df["phase"] == "early")]["sample_id"].tolist()
        lc = sm_df[(sm_df["short"] == short) & (sm_df["phase"] == "late")]["sample_id"].tolist()
        g_sp = mapped[(mapped["short"] == short) & (mapped["expressed"] == True)]
        for tlbl, tmask in [
            ("NoSPTM_Operational", g_sp["gene_tier_mature"] == "NoSPTM_Operational"),
            ("Secreted_SSP_35_350_Mature_All", g_sp["gene_tier_mature"].isin(["Secreted_SSP_35_350_Mature_Annotated", "Secreted_SSP_35_350_Mature_Unannotated"])),
        ]:
            g2c = {str(g): str(g) for g in g_sp.loc[tmask, "source_gene_id"]}
            ri = m30_3.compute_disjoint_replicate_reliability(mat, ec, lc, g2c, set(g2c.keys()))
            srow = saved_rel[(saved_rel["short"] == short) & (saved_rel["gene_tier"] == tlbl)].iloc[0]
            dr = abs(float(ri["gene_rkk"]) - float(srow["gene_rkk"]))
            max_drkk = max(max_drkk, dr)
            assert dr < 1e-4, f"r_kk mismatch on {short} {tlbl}: {ri['gene_rkk']} vs {srow['gene_rkk']}"
            n_checked += 1
    assert n_checked == 12
    print(f"  [PASS] All 12/12 primary tier r_kk recomputed directly from full long ledger (max |dr_kk|={max_drkk:.2e})", flush=True)


def build_smd_and_bh15():
    print("\n=== [2/3] COMPUTING 15-PAIR COVARIATE MATCHING SMD & EXPLORATORY BH15 SENSITIVITY ===", flush=True)
    pl = pd.read_csv(RES / "V32_whole_transcriptome_rbh_pairs.csv.gz", low_memory=False)
    dc = pd.read_csv(RES / "V32_whole_transcriptome_direct_comparison.csv")
    fp = dc[dc["rbh_mode"] == "FullProteome_StrictRBH"].copy().reset_index(drop=True)

    smd_rows = []
    for row in fp.itertuples(index=False):
        sub = pl[(pl["sp_a"] == row.sp_a) & (pl["sp_b"] == row.sp_b) & (pl["in_full_proteome_rbh"] == True)]
        d_in = sub[sub["consensus_tier_mature"] == "NoSPTM_Operational"].copy()
        d_ss = sub[sub["consensus_tier_mature"].str.startswith("Secreted_SSP_35_350_Mature")].copy()
        d_ma = m32_2.match_1to1_covariates(d_ss, d_in)

        def _vars(d: pd.DataFrame) -> dict[str, np.ndarray]:
            return {
                "fident": d["fident"].values.astype(float),
                "mean_max_expr_log2": 0.5 * (d["max_expr_a"].values + d["max_expr_b"].values),
                "log_mean_mature_len": np.log1p(0.5 * (d["mature_len_a"].values + d["mature_len_b"].values)),
                "mean_abs_bsi": 0.5 * (np.abs(d["bsi_a"].values) + np.abs(d["bsi_b"].values)),
            }

        vs, vi, vm = _vars(d_ss), _vars(d_in), _vars(d_ma)
        for vname in ["fident", "mean_max_expr_log2", "log_mean_mature_len", "mean_abs_bsi"]:
            s_arr, i_arr, m_arr = vs[vname], vi[vname], vm[vname]
            sd_pre = float(np.sqrt(0.5 * (np.var(s_arr, ddof=1) + np.var(i_arr, ddof=1))))
            sd_post = float(np.sqrt(0.5 * (np.var(s_arr, ddof=1) + np.var(m_arr, ddof=1))))
            smd_pre = (float(np.mean(i_arr)) - float(np.mean(s_arr))) / max(sd_pre, 1e-8)
            smd_post = (float(np.mean(m_arr)) - float(np.mean(s_arr))) / max(sd_post, 1e-8)
            smd_rows.append({
                "sp_a": row.sp_a, "sp_b": row.sp_b, "taxonomic_scale": row.taxonomic_scale,
                "n_ssp_mature": len(d_ss), "n_nosptm_matched": len(d_ma),
                "covariate": vname,
                "ssp_mean": round(float(np.mean(s_arr)), 4),
                "unmatched_nosptm_mean": round(float(np.mean(i_arr)), 4),
                "matched_nosptm_mean": round(float(np.mean(m_arr)), 4),
                "smd_before_matching": round(smd_pre, 4),
                "smd_after_matching": round(smd_post, 4),
                "abs_smd_after_gt_025": bool(abs(smd_post) > 0.25),
            })

    smd_df = pd.DataFrame(smd_rows)
    smd_df.to_csv(RES / "V321_whole_transcriptome_matched_covariate_smd.csv", index=False)
    n_gt = int(smd_df["abs_smd_after_gt_025"].sum())
    max_row = smd_df.iloc[smd_df["smd_after_matching"].abs().argmax()]
    print(f"  Covariate balance SMD: {n_gt}/{len(smd_df)} cells |SMD| > 0.25 (all covariate={smd_df[smd_df['abs_smd_after_gt_025']]['covariate'].unique().tolist()}; max |SMD|={abs(max_row['smd_after_matching']):.4f} on {max_row['sp_a']}-{max_row['sp_b']})", flush=True)

    # Exploratory BH15 across the 15 primary pairs
    _, q_all, _, _ = multipletests(fp["p_diff_all_vs_ssp_boot"].values, method="fdr_bh")
    _, q_mat, _, _ = multipletests(fp["p_diff_matched_vs_ssp_boot"].values, method="fdr_bh")
    bh_df = pd.DataFrame({
        "sp_a": fp["sp_a"], "sp_b": fp["sp_b"], "taxonomic_scale": fp["taxonomic_scale"],
        "n_ssp_mature": fp["n_ssp_mature"],
        "rho_nosptm_all": fp["rho_nosptm_all"], "rho_ssp_mature": fp["rho_ssp_mature"],
        "rho_nosptm_matched": fp["rho_nosptm_matched"],
        "p_diff_all_vs_ssp_boot": fp["p_diff_all_vs_ssp_boot"],
        "q_bh15_all_vs_ssp": np.round(q_all, 6),
        "p_diff_matched_vs_ssp_boot": fp["p_diff_matched_vs_ssp_boot"],
        "q_bh15_matched_vs_ssp": np.round(q_mat, 6),
    })
    bh_df.to_csv(RES / "V321_whole_transcriptome_exploratory_bh15.csv", index=False)
    print(bh_df[bh_df["taxonomic_scale"] == "Diff_Order_Ascomycota"].to_string(index=False), flush=True)


def quantify_rbh_absent_structural_matches():
    print("\n=== [3/3] QUANTIFYING CROSS-PHYLUM STRUCTURAL MATCH RETENTION AMONG RBH-ABSENT EXPRESSED SSPs (ACCESSION-FIRST) ===", flush=True)
    # Accession-first propagation rule matching frozen V2.3/V3.0:
    # use the accession directly if it is one of the 2,520 structural graph nodes in
    # V23_mature_ca_manifest.csv; otherwise fall back to its seq30_rep.
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["accession", "short", "seq30_rep", "atlas_pass_plddt70"])
    node_set = set(pd.read_csv(RES / "V23_mature_ca_manifest.csv")["accession"].astype(str))
    assert len(node_set) == 2520, f"Expected 2,520 manifest nodes, got {len(node_set)}"
    rep_map = {
        str(acc): str(acc) if str(acc) in node_set else str(rep)
        for acc, rep in zip(atlas["accession"].astype(str), atlas["seq30_rep"].astype(str))
    }
    folded_accs = set(atlas.loc[atlas["atlas_pass_plddt70"] == True, "accession"].astype(str))

    # Build representative-level R1 (pass_v23_aln50) and R2 (pass_v23_min50) undirected adjacency
    e1 = pd.read_csv(
        RES / "V23_edge_ledger_tm1_with_cigar.csv.gz",
        usecols=["query", "target", "pass_v23_aln50", "pass_v23_min50"],
    )
    e_r1 = e1[e1["pass_v23_aln50"] == True]
    e_r2 = e1[e1["pass_v23_min50"] == True]

    r1_adj: dict[str, set[str]] = {}
    for q, t in zip(e_r1["query"].astype(str), e_r1["target"].astype(str)):
        r1_adj.setdefault(q, set()).add(t)
        r1_adj.setdefault(t, set()).add(q)
    r2_adj: dict[str, set[str]] = {}
    for q, t in zip(e_r2["query"].astype(str), e_r2["target"].astype(str)):
        r2_adj.setdefault(q, set()).add(t)
        r2_adj.setdefault(t, set()).add(q)

    gl = pd.read_csv(RES / "V32_whole_proteome_6sp_gene_ledger.csv.gz", usecols=["short", "accession", "expressed", "gene_tier_mature"])
    pl = pd.read_csv(RES / "V32_whole_transcriptome_rbh_pairs.csv.gz", usecols=["sp_a", "sp_b", "acc_a", "acc_b", "in_full_proteome_rbh", "consensus_tier_mature"])

    ssp_tiers = {"Secreted_SSP_35_350_Mature_Annotated", "Secreted_SSP_35_350_Mature_Unannotated"}
    exp_folded_ssps: dict[str, set[str]] = {}
    for sp in m32_2.PROTEOMES:
        sub = gl[(gl["short"] == sp) & (gl["expressed"] == True) & (gl["gene_tier_mature"].isin(ssp_tiers))]
        exp_folded_ssps[sp] = {a for a in sub["accession"].astype(str) if a in folded_accs and a in rep_map}

    rows = []
    witness_rows = []
    for sp_a, sp_b, scale in m32_2.PAIRS_15:
        if not scale.startswith("Cross_Phylum"):
            continue
        sub_rbh = pl[(pl["sp_a"] == sp_a) & (pl["sp_b"] == sp_b) & (pl["in_full_proteome_rbh"] == True)]
        rbh_a = set(sub_rbh["acc_a"].astype(str))
        rbh_b = set(sub_rbh["acc_b"].astype(str))
        sub_ssp = sub_rbh[sub_rbh["consensus_tier_mature"].str.startswith("Secreted_SSP_35_350_Mature")]
        rbh_ssp_a = set(sub_ssp["acc_a"].astype(str))
        rbh_ssp_b = set(sub_ssp["acc_b"].astype(str))

        fa, fb = exp_folded_ssps[sp_a], exp_folded_ssps[sp_b]
        # Partner node sets ALSO use the exact same accession-first mapping!
        reps_a = {rep_map[a] for a in fa}
        reps_b = {rep_map[b] for b in fb}

        def find_witness(acc: str, partner_reps: set[str], adj: dict[str, set[str]]) -> tuple[bool, str]:
            node = rep_map[acc]
            if node in partner_reps:
                return True, node
            hits = sorted(adj.get(node, set()) & partner_reps)
            return (True, hits[0]) if hits else (False, "")

        no_rbh_a = sorted(fa - rbh_ssp_a)
        no_rbh_b = sorted(fb - rbh_ssp_b)
        n_no_rbh = len(no_rbh_a) + len(no_rbh_b)
        n_r1 = 0
        n_r2 = 0
        n_no_any = 0
        n_r1_any = 0
        n_r2_any = 0

        for direction, q_list, p_reps, rbh_any_set in [
            (f"{sp_a}_to_{sp_b}", no_rbh_a, reps_b, rbh_a),
            (f"{sp_b}_to_{sp_a}", no_rbh_b, reps_a, rbh_b),
        ]:
            for acc in q_list:
                used_node = rep_map[acc]
                mode = "direct_node" if acc in node_set else "seq30_propagated"
                h1, w1 = find_witness(acc, p_reps, r1_adj)
                h2, w2 = find_witness(acc, p_reps, r2_adj)
                in_any = acc in rbh_any_set
                n_r1 += int(h1)
                n_r2 += int(h2)
                if not in_any:
                    n_no_any += 1
                    n_r1_any += int(h1)
                    n_r2_any += int(h2)
                witness_rows.append({
                    "sp_a": sp_a, "sp_b": sp_b, "direction": direction,
                    "query_accession": acc, "used_node": used_node, "mapping_mode": mode,
                    "has_any_rbh_partner": in_any,
                    "r1_partner_match": h1, "r1_witness_partner_node": w1,
                    "r2_partner_match": h2, "r2_witness_partner_node": w2,
                })

        rows.append({
            "sp_a": sp_a, "sp_b": sp_b, "taxonomic_scale": scale,
            "n_exp_folded_ssp_a": len(fa), "n_exp_folded_ssp_b": len(fb),
            "n_ssp_rbh_pairs": len(sub_ssp),
            "n_rbh_absent_folded_ssps_both_sides": n_no_rbh,
            "n_with_partner_R1_alnTM50": n_r1,
            "pct_rbh_absent_with_partner_R1_alnTM50": round(100.0 * n_r1 / max(1, n_no_rbh), 2),
            "n_with_partner_R2_minTM50": n_r2,
            "pct_rbh_absent_with_partner_R2_minTM50": round(100.0 * n_r2 / max(1, n_no_rbh), 2),
            "n_no_any_rbh_folded_ssps": n_no_any,
            "pct_no_any_rbh_with_partner_R1_alnTM50": round(100.0 * n_r1_any / max(1, n_no_any), 2),
            "pct_no_any_rbh_with_partner_R2_minTM50": round(100.0 * n_r2_any / max(1, n_no_any), 2),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES / "V321_cross_phylum_rbh_absent_structural_match_audit.csv", index=False)
    wit_df = pd.DataFrame(witness_rows)
    wit_df.to_csv(RES / "V322_cross_phylum_rbh_absent_structural_witnesses.csv.gz", index=False, compression="gzip")

    # Compute exact unrounded fraction medians before rounding for display
    r1_exact_pct = 100.0 * out_df["n_with_partner_R1_alnTM50"] / out_df["n_rbh_absent_folded_ssps_both_sides"]
    r2_exact_pct = 100.0 * out_df["n_with_partner_R2_minTM50"] / out_df["n_rbh_absent_folded_ssps_both_sides"]
    print(out_df[[
        "sp_a", "sp_b", "n_ssp_rbh_pairs", "n_rbh_absent_folded_ssps_both_sides",
        "n_with_partner_R1_alnTM50", "pct_rbh_absent_with_partner_R1_alnTM50",
        "n_with_partner_R2_minTM50", "pct_rbh_absent_with_partner_R2_minTM50",
    ]].to_string(index=False), flush=True)
    print(
        f"  Accession-first across 8 cross-phylum pairs (n_witness_rows={len(wit_df):,}): "
        f"median R1={r1_exact_pct.median():.2f}% (range {r1_exact_pct.min():.2f}%-{r1_exact_pct.max():.2f}%); "
        f"median R2={r2_exact_pct.median():.2f}% (range {r2_exact_pct.min():.2f}%-{r2_exact_pct.max():.2f}%); "
        f"any-RBH-absent medians R1={out_df['pct_no_any_rbh_with_partner_R1_alnTM50'].median():.2f}%, R2={out_df['pct_no_any_rbh_with_partner_R2_minTM50'].median():.2f}%!",
        flush=True,
    )


if __name__ == "__main__":
    build_full_long_replicates_and_verify()
    build_smd_and_bh15()
    quantify_rbh_absent_structural_matches()
    print("\nV3.2.1 STEP 2 COMPLETE!", flush=True)
