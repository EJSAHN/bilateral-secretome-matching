"""
V3.2 Step 3 (V32-3 + V32-5 + V32-7):
  1. V32-3: Empirical Marginal-Loss Threshold Calibration & Policy Audit (internal n=846 +
     152 excluded no-hit, external n=668 / 568 top-1, repeated targets, annotated-reference
     policy vs production CLI 35 R1 / 30 R2 target re-ranking, marginal vs selective risk,
     exact 3-decimal thresholds 0.605 / 0.520, CP95 alpha>=2% boundary, pure 3Di+AA vs R4
     minTM re-ranking, and matched-coverage AURC).
  2. V32-5: Context-Aware Expression Transfer Common-Gene Paired Delta (B=5,000 paired CIs
     for topQ precision, rho, MAE across all 6 targets), Organ-only / Genus-only / Genus+Organ /
     Organ+Lifestyle ablation, and transparent source-composition ledger.
  3. V32-7: Strict Target-Greedy Disulfide Conservation (32.34% strict vs 27 proximal <=8.5A
     witnesses), 517-AFDB Production Greedy Calibration (per-bond ledger), Sequence-level
     aligned Cys conservation, and clean Both_Dark / Mixed_Dark_Annotated / Both_Annotated split.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import query_suss_atlas as qsa  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
SEED_CTX_BOOT = 20261206


def parse_one_cath(g3d):
    if pd.isna(g3d) or not str(g3d).strip():
        return None, None
    toks = [t.strip() for t in re.split(r"[;,\s]+", str(g3d)) if t.strip()]
    hsfs = sorted({t.replace("G3DSA:", "") for t in toks if re.match(r"^(?:G3DSA:)?\d+\.\d+\.\d+\.\d+$", t)})
    if len(hsfs) != 1:
        return None, None
    return hsfs[0], ".".join(hsfs[0].split(".")[:3])


def analytical_tie_aware_topq(y_true_top: np.ndarray, scores: np.ndarray, k: int) -> float:
    n = len(scores)
    if n == 0 or k <= 0:
        return np.nan
    k = min(k, n)
    order = np.argsort(-scores, kind="mergesort")
    cutoff = scores[order][k - 1]
    above = scores > cutoff
    tied = scores == cutoff
    n_ab = int(above.sum())
    pos_ab = int(y_true_top[above].sum())
    k_rem = k - n_ab
    n_t = int(tied.sum())
    pos_t = int(y_true_top[tied].sum())
    return float((pos_ab + (k_rem * (pos_t / n_t) if n_t > 0 else 0.0)) / k)


def run_v32_3_empirical_calibration_audit():
    print("\n=== [V32-3] Empirical Marginal-Loss Threshold Calibration & Policy Audit ===", flush=True)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    a_dir = atlas[atlas["direct_pass_plddt70"] == True].copy()
    reg = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")
    ext_cards = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", low_memory=False)

    ref_cath = {}
    for acc, g3d in zip(a_dir["accession"].astype(str), a_dir["gene3d"]):
        h, t = parse_one_cath(g3d)
        if h:
            ref_cath[acc] = (h, t)
    q_cath = {}
    for acc, g3d in zip(ext_cards["accession"].astype(str), ext_cards["query_gene3d"]):
        h, t = parse_one_cath(g3d)
        if h:
            q_cath[acc] = (h, t)
    N_eval = len(q_cath)

    r2_top_pure_ref = set(
        reg.loc[
            reg["R2_minTM_Louvain_res1_purity_status"].isin(["hsf_and_top_pure", "top_pure_mixed_hsf"]),
            "accession",
        ].astype(str)
    )

    t1 = pd.read_csv(RES / "V31_external_t1_official_scored.tsv.gz", sep="\t", header=None, names=qsa.SCORER_COLS, low_memory=False)
    t2 = pd.read_csv(RES / "V31_external_t2_official_scored.tsv.gz", sep="\t", header=None, names=qsa.SCORER_COLS, low_memory=False)
    seq_pw = pd.read_csv(RES / "V31_external_raw_seq_pw_fwd.tsv.gz", sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"])
    seq_pr = pd.read_csv(RES / "V31_external_raw_seq_prof3_fwd.tsv.gz", sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"])
    seq_all = pd.concat([seq_pw, seq_pr], ignore_index=True)

    t1_cov = t1[(t1["query"].isin(q_cath)) & (t1["qcov"] >= 0.50) & (t1["tcov"] >= 0.50)].copy()
    t1_ev = t1_cov[t1_cov["target"].isin(ref_cath)].copy()
    t2_ev = t2[(t2["query"].isin(q_cath)) & (t2["target"].isin(ref_cath)) & (t2["qcov"] >= 0.50) & (t2["tcov"] >= 0.50)].copy()
    seq_ev = seq_all[(seq_all["query"].isin(q_cath)) & (seq_all["target"].isin(ref_cath))].copy()
    seq_ev["neg_log10_e"] = -np.log10(np.clip(seq_ev["evalue"].astype(float), 1e-300, 1.0))

    # Quantify EXACT target re-ranking difference between production CLI (all-target top-1) vs annotated-reference top-1!
    prod_r1 = t1_cov.sort_values(["query", "alntm_exact_inclusive"], ascending=[True, False]).drop_duplicates("query", keep="first").set_index("query")
    prod_r2 = t1_cov.sort_values(["query", "mintm_exact"], ascending=[True, False]).drop_duplicates("query", keep="first").set_index("query")

    def top1_ev(df: pd.DataFrame, col: str, filt=None) -> pd.DataFrame:
        sub = df if filt is None else df[filt(df)]
        sub = sub.sort_values(["query", col], ascending=[True, False]).drop_duplicates("query", keep="first").copy()
        sub["q_top"] = sub["query"].map(lambda x: q_cath[x][1])
        sub["t_top"] = sub["target"].map(lambda x: ref_cath[x][1])
        sub["err_top"] = (sub["q_top"] != sub["t_top"]).astype(int)
        return sub

    m_r1 = top1_ev(t1_ev, "alntm_exact_inclusive")
    m_r2 = top1_ev(t1_ev, "mintm_exact")
    m_r2_pure = top1_ev(t1_ev, "mintm_exact", lambda d: d["target"].isin(r2_top_pure_ref))
    m_r4_pure_aln = top1_ev(t2_ev, "alntm_exact_inclusive")
    m_r4_rerank_min = top1_ev(t2_ev, "mintm_exact")
    m_seq = top1_ev(seq_ev, "neg_log10_e")

    # Compare target identity when prod top-1 is NOT in ref_cath (causing annotated-ref policy to pick a different target!)
    r1_rerank_diff = sum(1 for q, t in zip(m_r1["query"], m_r1["target"]) if q in prod_r1.index and str(prod_r1.loc[q, "target"]) != str(t))
    r2_rerank_diff = sum(1 for q, t in zip(m_r2["query"], m_r2["target"]) if q in prod_r2.index and str(prod_r2.loc[q, "target"]) != str(t))
    # Also check specifically among >=0.50 hits (production threshold)
    r1_rerank_ge50 = sum(1 for r in m_r1.itertuples(index=False) if r.alntm_exact_inclusive >= 0.50 and r.query in prod_r1.index and str(prod_r1.loc[r.query, "target"]) != str(r.target))
    r2_rerank_ge50 = sum(1 for r in m_r2.itertuples(index=False) if r.mintm_exact >= 0.50 and r.query in prod_r2.index and str(prod_r2.loc[r.query, "target"]) != str(r.target))

    # Matched-coverage AURC (both full covered and common covered up to k=500 [74.85% coverage] & common query set)
    common_q = set(m_r1["query"]) & set(m_r2["query"]) & set(m_r4_rerank_min["query"]) & set(m_r4_pure_aln["query"])
    aurc_rows = []
    for mname, dfm, scol in [
        ("R1_alnTM", m_r1, "alntm_exact_inclusive"),
        ("R2_minTM", m_r2, "mintm_exact"),
        ("R2_minTM_TopPureRef", m_r2_pure, "mintm_exact"),
        ("R4_3DiAA_pure_alnTM", m_r4_pure_aln, "alntm_exact_inclusive"),
        ("R4_3DiAA_reranked_minTM", m_r4_rerank_min, "mintm_exact"),
        ("Sequence_Union_negLog10E", m_seq, "neg_log10_e"),
    ]:
        s_all = dfm.sort_values(scol, ascending=False).reset_index(drop=True)
        k_all = np.arange(1, len(s_all) + 1)
        sel_all = s_all["err_top"].cumsum().values / k_all
        k_match = min(500, len(s_all))
        aurc_k500 = float(np.mean(sel_all[:500])) * 100.0 if len(s_all) >= 500 else np.nan
        s_cm = dfm[dfm["query"].isin(common_q)].sort_values(scol, ascending=False).reset_index(drop=True)
        aurc_cm = float(np.mean(s_cm["err_top"].cumsum().values / np.arange(1, len(s_cm) + 1))) * 100.0 if len(s_cm) else np.nan
        aurc_rows.append({
            "method": mname, "score_metric": scol,
            "n_ext_universe": N_eval, "n_covered_max": len(s_all),
            "max_coverage_pct": round(100.0 * len(s_all) / N_eval, 2),
            "total_errors_at_max": int(s_all["err_top"].sum()),
            "aurc_full_covered_pct": round(float(np.mean(sel_all)) * 100.0, 4),
            "aurc_matched_top500_cov74p85_pct": round(aurc_k500, 4) if pd.notna(aurc_k500) else np.nan,
            "n_common_q_struct4": len(s_cm),
            "aurc_common_query_set_pct": round(aurc_cm, 4) if pd.notna(aurc_cm) else np.nan,
        })
    aurc_df = pd.DataFrame(aurc_rows)
    aurc_df.to_csv(RES / "V32_risk_coverage_aurc_matched_comparison.csv", index=False)

    # Internal leave-one-genus-out calibration pool diagnostics
    edges = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", low_memory=False)
    gen_map = dict(zip(atlas["accession"].astype(str), atlas["species"].astype(str).str.split().str[0]))
    edges["q_top"] = edges["query"].astype(str).map(lambda x: ref_cath[x][1] if x in ref_cath else None)
    edges["t_top"] = edges["target"].astype(str).map(lambda x: ref_cath[x][1] if x in ref_cath else None)
    edges["q_gen"] = edges["query"].astype(str).map(gen_map)
    edges["t_gen"] = edges["target"].astype(str).map(gen_map)
    cal_e = edges[
        edges["q_top"].notna() & edges["t_top"].notna()
        & (edges["q_gen"] != edges["t_gen"])
        & (edges["qcov"] >= 0.50) & (edges["tcov"] >= 0.50)
    ].copy()
    cal_e["err_top"] = (cal_e["q_top"] != cal_e["t_top"]).astype(int)
    cal_rev = cal_e.rename(columns={"query": "target", "target": "query", "q_top": "t_top", "t_top": "q_top", "q_gen": "t_gen", "t_gen": "q_gen"}).copy()
    cal_both = pd.concat([
        cal_e[["query", "target", "alntm_exact_inclusive", "mintm_exact", "err_top"]],
        cal_rev[["query", "target", "alntm_exact_inclusive", "mintm_exact", "err_top"]],
    ], ignore_index=True)

    cal_r1 = cal_both.sort_values(["query", "alntm_exact_inclusive"], ascending=[True, False]).drop_duplicates("query", keep="first")
    cal_r2 = cal_both.sort_values(["query", "mintm_exact"], ascending=[True, False]).drop_duplicates("query", keep="first")
    n_internal_annotated_direct = len(ref_cath)
    n_internal_excluded_no_hit = n_internal_annotated_direct - len(cal_r1)
    max_target_reuse_r1 = int(cal_r1["target"].value_counts().max())
    max_target_reuse_r2 = int(cal_r2["target"].value_counts().max())

    cal_rows = []
    lam_grid = np.round(np.linspace(0.35, 0.95, 121), 3)
    for mlabel, col_cal, cal_top, ext_df, col_ext in [
        ("R1_alnTM", "alntm_exact_inclusive", cal_r1, m_r1, "alntm_exact_inclusive"),
        ("R2_minTM", "mintm_exact", cal_r2, m_r2, "mintm_exact"),
    ]:
        n_cal = len(cal_top)
        for alpha in [0.005, 0.01, 0.02, 0.05]:
            lam_marg = np.nan
            for lam in lam_grid:
                n_err_m = int(((cal_top[col_cal] >= lam) & (cal_top["err_top"] == 1)).sum())
                if (n_err_m + 1.0) / (n_cal + 1.0) <= alpha:
                    lam_marg = float(lam)
                    break
            lam_cp95 = np.nan
            for lam in lam_grid:
                sub_c = cal_top[cal_top[col_cal] >= lam]
                if len(sub_c) < 20:
                    continue
                k_err = int(sub_c["err_top"].sum())
                cp_ub = float(stats.beta.ppf(0.95, k_err + 1, len(sub_c) - k_err)) if k_err < len(sub_c) else 1.0
                if cp_ub <= alpha:
                    lam_cp95 = float(lam)
                    break

            for rule_name, lam_star in [
                ("Empirical_Marginal_Loss_Calibration", lam_marg),
                ("Exploratory_Pointwise_CP95_Scan", lam_cp95),
            ]:
                if pd.isna(lam_star):
                    cal_rows.append({
                        "method": mlabel, "calibration_rule": rule_name, "target_alpha": alpha,
                        "policy_scope": "annotated_reference_top1_policy",
                        "n_cal_internal": n_cal, "n_cal_no_hit_excluded": n_internal_excluded_no_hit,
                        "calibrated_threshold": np.nan, "cal_covered": 0, "cal_errors": 0,
                        "ext_n_universe": N_eval, "ext_n_with_any_top1": len(ext_df),
                        "ext_covered": 0, "ext_coverage_pct": 0.0, "ext_errors": 0,
                        "ext_realized_marginal_risk_pct": np.nan,
                        "ext_realized_selective_risk_pct": np.nan,
                        "meets_marginal_budget": False, "meets_selective_budget": False,
                        "evaluation_status": "post_audit_empirical_non_exchangeable_taxonomic_shift",
                    })
                    continue
                c_sub = cal_top[cal_top[col_cal] >= lam_star]
                e_sub = ext_df[ext_df[col_ext] >= lam_star]
                e_cov = len(e_sub)
                e_err = int(e_sub["err_top"].sum())
                e_marg = e_err / N_eval
                e_sel = (e_err / e_cov) if e_cov > 0 else np.nan
                cal_rows.append({
                    "method": mlabel, "calibration_rule": rule_name, "target_alpha": alpha,
                    "policy_scope": "annotated_reference_top1_policy",
                    "n_cal_internal": n_cal, "n_cal_no_hit_excluded": n_internal_excluded_no_hit,
                    "calibrated_threshold": round(lam_star, 3), "cal_covered": len(c_sub), "cal_errors": int(c_sub["err_top"].sum()),
                    "ext_n_universe": N_eval, "ext_n_with_any_top1": len(ext_df),
                    "ext_covered": e_cov, "ext_coverage_pct": round(100.0 * e_cov / N_eval, 2),
                    "ext_errors": e_err,
                    "ext_realized_marginal_risk_pct": round(e_marg * 100.0, 4),
                    "ext_realized_selective_risk_pct": round(e_sel * 100.0, 4) if np.isfinite(e_sel) else np.nan,
                    "meets_marginal_budget": bool(e_marg <= alpha),
                    "meets_selective_budget": bool(e_sel <= alpha) if np.isfinite(e_sel) else False,
                    "evaluation_status": "post_audit_empirical_non_exchangeable_taxonomic_shift",
                })

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(RES / "V32_empirical_calibration_and_diagnostics.csv", index=False)

    diag = {
        "n_internal_direct_unique_cath": n_internal_annotated_direct,
        "n_internal_cal_with_cross_genus_hit": len(cal_r1),
        "n_internal_annotated_no_hit_excluded": n_internal_excluded_no_hit,
        "max_internal_target_reuse_R1": max_target_reuse_r1,
        "max_internal_target_reuse_R2": max_target_reuse_r2,
        "n_external_unique_cath_universe": N_eval,
        "n_external_with_annotated_ref_top1_R1": len(m_r1),
        "n_external_with_annotated_ref_top1_R2": len(m_r2),
        "n_ext_target_reranked_vs_prod_all_R1": r1_rerank_diff,
        "n_ext_target_reranked_vs_prod_all_R2": r2_rerank_diff,
        "n_ext_target_reranked_vs_prod_ge050_R1": r1_rerank_ge50,
        "n_ext_target_reranked_vs_prod_ge050_R2": r2_rerank_ge50,
        "non_exchangeability_caveat": "Internal leave-one-genus-out fungi and curated external fungal/oomycete genera violate exchangeability and exhibit repeated targets (max 51 R1, 35 R2) and asymmetric no-hit inclusion; results document empirical calibration on a previously inspected external cohort, not distribution-free guarantees.",
    }
    (RES / "V32_calibration_population_and_policy_audit.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"  Internal annotated direct={n_internal_annotated_direct}, cal={len(cal_r1)}, no-hit excluded={n_internal_excluded_no_hit}; target reuse max R1={max_target_reuse_r1}, R2={max_target_reuse_r2}", flush=True)
    print(f"  External annotated-ref vs prod CLI re-ranking diffs: all R1={r1_rerank_diff}, R2={r2_rerank_diff} (>=0.50: R1={r1_rerank_ge50}, R2={r2_rerank_ge50})", flush=True)
    print(aurc_df[["method", "n_covered_max", "max_coverage_pct", "aurc_full_covered_pct", "aurc_matched_top500_cov74p85_pct", "aurc_common_query_set_pct"]].to_string(index=False), flush=True)
    print(cal_df[["method", "calibration_rule", "target_alpha", "calibrated_threshold", "ext_covered", "ext_errors", "ext_realized_marginal_risk_pct", "ext_realized_selective_risk_pct", "meets_marginal_budget", "meets_selective_budget"]].to_string(index=False), flush=True)


def run_v32_5_context_paired_ablation():
    print("\n=== [V32-5] Context Model Common-Gene Paired Deltas (B=5,000) & Source Composition ===", flush=True)
    meta = pd.read_csv(RES / "V31_contrast_metadata.csv").set_index("contrast_id")
    stg = pd.read_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    ef = stg[(stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True)].copy()
    ef["host_organ"] = ef["contrast_id"].map(meta["host_organ"])
    ef["lifestyle"] = ef["contrast_id"].map(meta["lifestyle"])

    pool_cids = [
        "GSE226813_Core", "GSE226814_Core", "GSE103876_Aux_Biotroph",
        "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core",
        "GSE70094_Ci_Aux_RootMinusP", "GSE70094_Ct_Aux_MinusP", "GSE213960_Fgra_EarlySwitch",
    ]
    ef_p = ef[ef["contrast_id"].isin(pool_cids)].copy()
    gp = pd.read_csv(RES / "V31_out_of_species_gene_predictions.csv.gz", usecols=["contrast_id", "source_gene_id", "seq_union_cluster"]).drop_duplicates()
    su_map = dict(zip(zip(gp["contrast_id"], gp["source_gene_id"].astype(str)), gp["seq_union_cluster"]))
    ef_p["seq_union_cluster"] = [su_map.get((c, str(g)), s) for c, g, s in zip(ef_p["contrast_id"], ef_p["source_gene_id"], ef_p["seq30_rep"])]

    targets = [
        ("GSE34632_Core", "foliar", "Colletotrichum", "Hemibiotroph"),
        ("GSE33683_Core", "foliar", "Colletotrichum", "Hemibiotroph"),
        ("GSE178879_Corb_Core", "foliar", "Colletotrichum", "Hemibiotroph"),
        ("GSE213960_Fgra_EarlySwitch", "foliar", "Fusarium", "Hemibiotroph"),
        ("GSE70094_Ci_Aux_RootMinusP", "root", "Colletotrichum", "Hemibiotroph"),
        ("GSE70094_Ct_Aux_MinusP", "root", "Colletotrichum", "Endophyte"),
    ]

    def c_mean(df_s, col):
        ss = df_s.dropna(subset=[col])
        return ss.groupby(["contrast_id", col])["bsi_early_minus_late"].mean().groupby(col).mean().to_dict() if len(ss) else {}

    src_comp_rows = []
    ablation_rows = []
    paired_m3_m1_rows = []
    rng = np.random.default_rng(SEED_CTX_BOOT)
    B = 5000

    for tcid, t_org, t_gen, t_life in targets:
        tdf = ef_p[ef_p["contrast_id"] == tcid].copy().reset_index(drop=True)
        t_sp = tdf["source_species"].iloc[0]
        src_all = ef_p[ef_p["source_species"] != t_sp].copy()

        src_defs = [
            ("M1_R2_AllSources", src_all),
            ("M2a_R2_GenusOnly", src_all[src_all["genus"] == t_gen]),
            ("M2b_R2_OrganOnly_CrossGenus", src_all[(src_all["host_organ"] == t_org) & (src_all["genus"] != t_gen)]),
            ("M3_R2_OrganMatched_AllGenera", src_all[src_all["host_organ"] == t_org]),
            ("M4_R2_OrganAndLifestyleMatched", src_all[(src_all["host_organ"] == t_org) & (src_all["lifestyle"] == t_life)]),
            ("M5_R2_GenusAndOrganMatched", src_all[(src_all["genus"] == t_gen) & (src_all["host_organ"] == t_org)]),
        ]

        y = tdf["bsi_early_minus_late"].values
        tq = (y >= float(np.quantile(y, 0.75))).astype(int)
        preds = {}

        for mname, s_df in src_defs:
            scids = sorted(s_df["contrast_id"].unique().tolist())
            src_comp_rows.append({
                "target_contrast": tcid, "target_species": t_sp, "target_genus": t_gen,
                "target_organ": t_org, "target_lifestyle": t_life,
                "model": mname, "n_sources": len(scids),
                "source_contrasts": ";".join(scids),
                "source_genera": ";".join(sorted(s_df["genus"].unique().tolist())),
                "source_organs": ";".join(sorted(s_df["host_organ"].unique().tolist())),
                "source_lifestyles": ";".join(sorted(s_df["lifestyle"].unique().tolist())),
            })
            cmap = c_mean(s_df, "R2_comm")
            pr = tdf["R2_comm"].map(cmap).values.astype(float)
            preds[mname] = pr

            mask = np.isfinite(pr)
            n_cov = int(mask.sum())
            rho = float(stats.spearmanr(y[mask], pr[mask])[0]) if (n_cov >= 10 and np.nanstd(pr[mask]) > 0) else np.nan
            mae = float(np.mean(np.abs(y[mask] - pr[mask]))) if n_cov >= 10 else np.nan
            k_top = max(1, int(round(0.25 * n_cov)))
            tp = analytical_tie_aware_topq(tq[mask], pr[mask], k_top) if n_cov >= 10 else np.nan
            null_c = float(tq[mask].mean()) if n_cov >= 10 else np.nan
            ablation_rows.append({
                "target_contrast": tcid, "target_species": t_sp, "target_organ": t_org, "target_lifestyle": t_life,
                "model": mname, "n_sources": len(scids), "n_total": len(tdf), "n_covered": n_cov,
                "coverage_pct": round(100.0 * n_cov / len(tdf), 2),
                "spearman_rho": round(rho, 4) if pd.notna(rho) else np.nan,
                "mae": round(mae, 4) if pd.notna(mae) else np.nan,
                "topQ_prec": round(tp, 4) if pd.notna(tp) else np.nan,
                "null_topQ_cov": round(null_c, 4) if pd.notna(null_c) else np.nan,
                "lift_vs_null_pp": round((tp - null_c) * 100.0, 2) if (pd.notna(tp) and pd.notna(null_c)) else np.nan,
            })

        # Strictly paired M3 vs M1 on EXACT common M1 ∩ M3 gene set with B=5,000 paired bootstrap CIs!
        p1, p3 = preds["M1_R2_AllSources"], preds["M3_R2_OrganMatched_AllGenera"]
        cm = np.isfinite(p1) & np.isfinite(p3)
        yc, tqc, p1c, p3c = y[cm], tq[cm], p1[cm], p3[cm]
        nc = int(cm.sum())
        kc = max(1, int(round(0.25 * nc)))
        r1, r3 = float(stats.spearmanr(yc, p1c)[0]), float(stats.spearmanr(yc, p3c)[0])
        m1, m3 = float(np.mean(np.abs(yc - p1c))), float(np.mean(np.abs(yc - p3c)))
        tp1, tp3 = analytical_tie_aware_topq(tqc, p1c, kc), analytical_tie_aware_topq(tqc, p3c, kc)

        d_rho_b, d_mae_b, d_tp_b = np.empty(B), np.empty(B), np.empty(B)
        for b in range(B):
            idx = rng.integers(0, nc, size=nc)
            yb, tqb, b1, b3 = yc[idx], tqc[idx], p1c[idx], p3c[idx]
            d_mae_b[b] = float(np.mean(np.abs(yb - b3)) - np.mean(np.abs(yb - b1)))
            rb1 = float(stats.spearmanr(yb, b1)[0]) if np.std(b1) > 0 else 0.0
            rb3 = float(stats.spearmanr(yb, b3)[0]) if np.std(b3) > 0 else 0.0
            d_rho_b[b] = rb3 - rb1
            d_tp_b[b] = (analytical_tie_aware_topq(tqb, b3, kc) - analytical_tie_aware_topq(tqb, b1, kc)) * 100.0

        paired_m3_m1_rows.append({
            "target_contrast": tcid, "target_species": t_sp, "target_organ": t_org,
            "n_common_M1_M3": nc,
            "M1_rho": round(r1, 4), "M3_rho": round(r3, 4), "delta_rho_M3_minus_M1": round(r3 - r1, 4),
            "delta_rho_ci95_lo": round(float(np.percentile(d_rho_b, 2.5)), 4),
            "delta_rho_ci95_hi": round(float(np.percentile(d_rho_b, 97.5)), 4),
            "M1_mae": round(m1, 4), "M3_mae": round(m3, 4), "delta_mae_M3_minus_M1": round(m3 - m1, 4),
            "delta_mae_ci95_lo": round(float(np.percentile(d_mae_b, 2.5)), 4),
            "delta_mae_ci95_hi": round(float(np.percentile(d_mae_b, 97.5)), 4),
            "M1_topQ_prec_pct": round(tp1 * 100.0, 2), "M3_topQ_prec_pct": round(tp3 * 100.0, 2),
            "delta_topQ_pp_M3_minus_M1": round((tp3 - tp1) * 100.0, 2),
            "delta_topQ_ci95_lo_pp": round(float(np.percentile(d_tp_b, 2.5)), 2),
            "delta_topQ_ci95_hi_pp": round(float(np.percentile(d_tp_b, 97.5)), 2),
        })

    pd.DataFrame(src_comp_rows).to_csv(RES / "V32_context_source_composition.csv", index=False)
    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv(RES / "V32_context_model_ablation.csv", index=False)
    pm_df = pd.DataFrame(paired_m3_m1_rows)
    pm_df.to_csv(RES / "V32_context_common_gene_paired_M3_vs_M1.csv", index=False)
    print(pm_df[["target_species", "target_organ", "n_common_M1_M3", "delta_topQ_pp_M3_minus_M1", "delta_topQ_ci95_lo_pp", "delta_topQ_ci95_hi_pp", "delta_rho_M3_minus_M1", "delta_mae_M3_minus_M1"]].to_string(index=False), flush=True)


def run_v32_7_disulfide_strict_fix_and_greedy_calibration():
    print("\n=== [V32-7] Strict Greedy Disulfide Conservation, 27 Witnesses & 517-Model Greedy Calibration ===", flush=True)
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    sig_map = dict(zip(man["accession"].astype(str), man["signal_end"].astype(int)))
    pdb_files = sorted((BASE / "data_raw" / "focal_moniliophthora_pdb").glob("*.pdb.gz"))

    def greedy_1to1_bonds(idx_list: list[int], coord_map: dict[int, np.ndarray], cutoff: float) -> set[tuple[int, int]]:
        cands = []
        for i_a in range(len(idx_list)):
            for i_b in range(i_a + 1, len(idx_list)):
                u, v = idx_list[i_a], idx_list[i_b]
                if abs(v - u) < 2:
                    continue
                d = float(np.linalg.norm(coord_map[u] - coord_map[v]))
                if d <= cutoff:
                    cands.append((d, min(u, v), max(u, v)))
        cands.sort()
        used = set()
        bonds = set()
        for d, u, v in cands:
            if u not in used and v not in used:
                bonds.add((u, v))
                used.add(u)
                used.add(v)
        return bonds

    # Calibrate BOTH all-Cys-pair classifier AND exact production greedy 1:1 bond matcher on local AFDB PDBs!
    tp_all = fp_all = fn_all = tn_all = 0
    tp_gr = fp_gr = fn_gr = 0
    n_pdbs_val = 0
    per_bond_cal_rows = []
    for f in pdb_files:
        acc = f.name.split(".")[0]
        if acc not in sig_map:
            continue
        sig_end = sig_map[acc]
        ca_cys, sg_cys = {}, {}
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.startswith("ATOM  ") or ln[17:20].strip().upper() != "CYS":
                    continue
                rseq = int(ln[22:26])
                if rseq <= sig_end:
                    continue
                an = ln[12:16].strip()
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
                if an == "CA":
                    ca_cys[rseq] = xyz
                elif an == "SG":
                    sg_cys[rseq] = xyz
        common_cys = sorted(set(ca_cys.keys()) & set(sg_cys.keys()))
        if len(common_cys) < 2:
            continue
        n_pdbs_val += 1
        for i in range(len(common_cys)):
            for j in range(i + 1, len(common_cys)):
                r1, r2 = common_cys[i], common_cys[j]
                if abs(r2 - r1) < 2:
                    continue
                pred = float(np.linalg.norm(ca_cys[r1] - ca_cys[r2])) <= 7.0
                truth = float(np.linalg.norm(sg_cys[r1] - sg_cys[r2])) <= 3.0
                if pred and truth:
                    tp_all += 1
                elif pred and not truth:
                    fp_all += 1
                elif not pred and truth:
                    fn_all += 1
                else:
                    tn_all += 1

        b_ca = greedy_1to1_bonds(common_cys, ca_cys, 7.0)
        b_sg = greedy_1to1_bonds(common_cys, sg_cys, 3.0)
        tp_gr += len(b_ca & b_sg)
        fp_gr += len(b_ca - b_sg)
        fn_gr += len(b_sg - b_ca)
        for u, v in sorted(b_ca | b_sg):
            per_bond_cal_rows.append({
                "accession": acc, "res1": u, "res2": v,
                "dist_ca": round(float(np.linalg.norm(ca_cys[u] - ca_cys[v])), 3),
                "dist_sg": round(float(np.linalg.norm(sg_cys[u] - sg_cys[v])), 3),
                "in_ca_greedy_7A": (u, v) in b_ca,
                "in_sg_model_greedy_3A": (u, v) in b_sg,
                "outcome": "TP" if ((u, v) in b_ca and (u, v) in b_sg) else ("FP" if (u, v) in b_ca else "FN"),
            })

    pd.DataFrame(per_bond_cal_rows).to_csv(RES / "V32_disulfide_517pdb_greedy_calibration.csv.gz", index=False, compression="gzip")
    gr_prec = tp_gr / max(1, tp_gr + fp_gr)
    gr_rec = tp_gr / max(1, tp_gr + fn_gr)
    gr_f1 = 2 * tp_gr / max(1, 2 * tp_gr + fp_gr + fn_gr)
    print(f"  Local AFDB calibration ({n_pdbs_val} models with >=2 mature Cys, model-derived SG<=3.0A):", flush=True)
    print(f"    All-Cys-pair: TP={tp_all}, FP={fp_all}, FN={fn_all}, TN={tn_all} | Prec={tp_all/(tp_all+fp_all):.4f}, Rec={tp_all/(tp_all+fn_all):.4f}", flush=True)
    print(f"    Production Greedy 1:1: TP={tp_gr}, FP={fp_gr}, FN={fn_gr} | Prec={gr_prec:.4f}, Rec={gr_rec:.4f}, F1={gr_f1:.4f}", flush=True)

    # Load 2,520 mature C-alpha coordinates & mature sequences
    coords = {}
    with gzip.open(RES / "V23_mature_ca_coords_2520.txt.gz", "rt", encoding="utf-8") as fh:
        cur, pts = None, []
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur is not None:
                    coords[cur] = np.array(pts, dtype=np.float64)
                cur, pts = ln[1:].split()[0], []
            else:
                p = ln.split()
                pts.append((float(p[0]), float(p[1]), float(p[2])))
        if cur is not None:
            coords[cur] = np.array(pts, dtype=np.float64)

    seqs = {}
    with gzip.open(RES / "V31_mature_sequences_2520.fasta.gz", "rt", encoding="utf-8") as fh:
        cur, buf = None, []
        for ln in fh:
            ln = ln.strip()
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur, buf = ln[1:].split()[0], []
            elif ln:
                buf.append(ln)
        if cur is not None:
            seqs[cur] = "".join(buf)

    cys_bonds = {}
    for acc, xyz in coords.items():
        sq = seqs.get(acc, "")
        L = min(len(sq), len(xyz))
        c_idx = [i for i in range(L) if sq[i] == "C"]
        cmap = {i: xyz[i] for i in c_idx}
        cys_bonds[acc] = greedy_1to1_bonds(c_idx, cmap, 7.0)

    # Load 4,572 cross-phylum SUSS pairs + clean dark-matter flags for BOTH proteins
    suss = pd.read_csv(RES / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz")
    bio2520_df = pd.read_csv(RES / "V30_biophysics_2520_proteins.csv.gz", usecols=["accession", "has_pfam_or_ipr"])
    bio2520 = dict(zip(bio2520_df["accession"].astype(str), (~bio2520_df["has_pfam_or_ipr"].astype(bool)).tolist()))
    edges = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", usecols=["query", "target", "qstart", "tstart", "cigar", "mintm_exact"])
    cigar_map = {}
    for r in edges.itertuples(index=False):
        key = (str(r.query), str(r.target))
        if key not in cigar_map or float(r.mintm_exact) > cigar_map[key][3]:
            cigar_map[key] = (int(r.qstart), int(r.tstart), str(r.cigar), float(r.mintm_exact))

    def parse_cigar_map(qs: int, ts: int, cigar: str):
        qi, ti = qs - 1, ts - 1
        q2t, t2q = {}, {}
        for cnt_s, op in re.findall(r"(\d+)([MID])", cigar):
            cnt = int(cnt_s)
            if op == "M":
                for _ in range(cnt):
                    q2t[qi] = ti; t2q[ti] = qi
                    qi += 1; ti += 1
            elif op == "I":
                qi += cnt
            elif op == "D":
                ti += cnt
        return q2t, t2q

    pair_rows = []
    witness_rows = []
    for r in suss.itertuples(index=False):
        a, b = str(r.acc_a), str(r.acc_b)
        if (a, b) in cigar_map:
            qs, ts, cig, _ = cigar_map[(a, b)]
            a2b, b2a = parse_cigar_map(qs, ts, cig)
        elif (b, a) in cigar_map:
            qs, ts, cig, _ = cigar_map[(b, a)]
            b2a, a2b = parse_cigar_map(qs, ts, cig)
        else:
            continue

        da_flag, db_flag = bool(bio2520.get(a, False)), bool(bio2520.get(b, False))
        pair_group = "Both_Dark" if (da_flag and db_flag) else ("Both_Annotated" if (not da_flag and not db_flag) else "Mixed_Dark_Annotated")

        ba, bb = cys_bonds.get(a, set()), cys_bonds.get(b, set())
        sq_a, sq_b = seqs.get(a, ""), seqs.get(b, "")
        xyz_a, xyz_b = coords[a], coords[b]

        ex_strict = s1_strict = prox_non_greedy = dist_non_greedy = hf = bl = un = 0
        seq_both_cys_exact = 0
        for src_id, tgt_id, bonds_src, map_s2t, sq_tgt, xyz_tgt, bonds_tgt in [
            (a, b, ba, a2b, sq_b, xyz_b, bb),
            (b, a, bb, b2a, sq_a, xyz_a, ba),
        ]:
            tgt_list = list(bonds_tgt)
            for (i, j) in bonds_src:
                if i not in map_s2t or j not in map_s2t:
                    un += 1
                    continue
                ti, tj = map_s2t[i], map_s2t[j]
                lo_t, hi_t = (ti, tj) if ti < tj else (tj, ti)
                c1 = (0 <= ti < len(sq_tgt) and sq_tgt[ti] == "C")
                c2 = (0 <= tj < len(sq_tgt) and sq_tgt[tj] == "C")
                if c1 and c2:
                    seq_both_cys_exact += 1
                if (lo_t, hi_t) in bonds_tgt:
                    ex_strict += 1
                elif any(abs(lo_t - u) <= 1 and abs(hi_t - v) <= 1 for (u, v) in tgt_list):
                    s1_strict += 1
                elif c1 and c2:
                    d_ca = float(np.linalg.norm(xyz_tgt[ti] - xyz_tgt[tj])) if (ti < len(xyz_tgt) and tj < len(xyz_tgt)) else 999.0
                    if d_ca <= 8.5:
                        prox_non_greedy += 1
                        witness_rows.append({
                            "src_acc": src_id, "tgt_acc": tgt_id, "src_i": i, "src_j": j,
                            "tgt_ti": ti, "tgt_tj": tj, "tgt_ca_dist_A": round(d_ca, 4),
                            "pair_group": pair_group,
                        })
                    else:
                        dist_non_greedy += 1
                elif c1 or c2:
                    hf += 1
                else:
                    bl += 1

        nb_tot = ex_strict + s1_strict + prox_non_greedy + dist_non_greedy + hf + bl + un
        pair_rows.append({
            "acc_a": a, "acc_b": b, "sf_a": r.sf_a, "pair_group": pair_group,
            "sg_count_diff_flag": bool(r.abs_delta_disulfide_count >= 1),
            "ca_proxy_count_diff_flag": bool(len(ba) != len(bb)),
            "n_bonds_total_eval": nb_tot,
            "n_seq_both_cys_exact": seq_both_cys_exact,
            "n_strict_exact_bond": ex_strict,
            "n_strict_shift1_bond": s1_strict,
            "n_proximal_cys_le8p5A_not_greedy": prox_non_greedy,
            "n_distant_cys_gt8p5A": dist_non_greedy,
            "n_half_lost_1cys": hf,
            "n_both_lost_noncys": bl,
            "n_unaligned_indel": un,
        })

    wdf = pd.DataFrame(witness_rows)
    wdf.to_csv(RES / "V32_disulfide_27_witnesses.csv", index=False)
    assert len(wdf) == 27, f"Expected exact 27 proximal non-greedy witnesses, got {len(wdf)}"

    pdf = pd.DataFrame(pair_rows)
    sum_rows = []
    for label, sub in [
        ("All_CrossPhylum_SUSS_4572", pdf),
        ("Both_Dark_Pairs", pdf[pdf["pair_group"] == "Both_Dark"]),
        ("Mixed_Dark_Annotated_Pairs", pdf[pdf["pair_group"] == "Mixed_Dark_Annotated"]),
        ("Both_Annotated_Pairs", pdf[pdf["pair_group"] == "Both_Annotated"]),
    ]:
        sb = sub[sub["n_bonds_total_eval"] > 0]
        n_b = int(sb["n_bonds_total_eval"].sum())
        n_ex = int(sb["n_strict_exact_bond"].sum())
        n_s1 = int(sb["n_strict_shift1_bond"].sum())
        n_px = int(sb["n_proximal_cys_le8p5A_not_greedy"].sum())
        n_di = int(sb["n_distant_cys_gt8p5A"].sum())
        n_hf = int(sb["n_half_lost_1cys"].sum())
        n_bl = int(sb["n_both_lost_noncys"].sum())
        n_un = int(sb["n_unaligned_indel"].sum())
        n_seq_cc = int(sb["n_seq_both_cys_exact"].sum())
        n_al = max(1, n_ex + n_s1 + n_px + n_di + n_hf + n_bl)

        fam = sb.groupby("sf_a")[["n_strict_exact_bond", "n_strict_shift1_bond", "n_proximal_cys_le8p5A_not_greedy", "n_distant_cys_gt8p5A", "n_half_lost_1cys", "n_both_lost_noncys"]].sum()
        fam["n_al"] = fam.sum(axis=1)
        fam = fam[fam["n_al"] > 0].copy()
        fam["strict_cons_pct"] = (fam["n_strict_exact_bond"] + fam["n_strict_shift1_bond"]) / fam["n_al"] * 100.0

        sum_rows.append({
            "stratum": label, "n_pairs_total": len(sub), "n_pairs_with_ge1_bond": len(sb),
            "sg_based_count_diff_pct": round(float(sub["sg_count_diff_flag"].mean() * 100.0), 2),
            "ca_proxy_count_diff_pct": round(float(sub["ca_proxy_count_diff_flag"].mean() * 100.0), 2),
            "n_directed_bonds_eval": n_b, "n_aligned_bonds": n_al,
            "n_strict_exact_bond": n_ex, "n_strict_shift1_bond": n_s1,
            "n_proximal_cys_le8p5A_not_greedy": n_px, "n_distant_cys_gt8p5A": n_di,
            "pct_seq_both_cys_aligned_exact": round(100.0 * n_seq_cc / n_al, 4),
            "pct_strict_exact_bond_of_aligned": round(100.0 * n_ex / n_al, 4),
            "pct_strict_exact_or_shift1_of_aligned": round(100.0 * (n_ex + n_s1) / n_al, 4),
            "pct_relaxed_incl_proximal_le8p5A_of_aligned": round(100.0 * (n_ex + n_s1 + n_px) / n_al, 4),
            "pct_half_lost_of_aligned": round(100.0 * n_hf / n_al, 4),
            "pct_both_lost_noncys_of_aligned": round(100.0 * n_bl / n_al, 4),
            "pct_unaligned_indel_of_all": round(100.0 * n_un / max(1, n_b), 4),
            "n_families_with_aligned_bonds": len(fam),
            "family_median_strict_cons_pct": round(float(fam["strict_cons_pct"].median()), 4) if len(fam) else np.nan,
            "greedy_cal_n_pdbs": n_pdbs_val,
            "greedy_cal_prec": round(gr_prec, 4), "greedy_cal_rec": round(gr_rec, 4), "greedy_cal_f1": round(gr_f1, 4),
        })

    ds_out = pd.DataFrame(sum_rows)
    ds_out.to_csv(RES / "V32_cigar_aligned_disulfide_conservation.csv", index=False)
    print(ds_out[[
        "stratum", "n_pairs_total", "n_aligned_bonds", "pct_seq_both_cys_aligned_exact",
        "pct_strict_exact_or_shift1_of_aligned", "n_proximal_cys_le8p5A_not_greedy",
        "pct_both_lost_noncys_of_aligned", "family_median_strict_cons_pct"
    ]].to_string(index=False), flush=True)
    print(f"  27 proximal non-greedy witnesses max C-alpha distance = {wdf['tgt_ca_dist_A'].max():.4f} A (all <= 8.5 A)", flush=True)


if __name__ == "__main__":
    run_v32_3_empirical_calibration_audit()
    run_v32_5_context_paired_ablation()
    run_v32_7_disulfide_strict_fix_and_greedy_calibration()
    print("\nV3.2 STEP 3 (V32-3, V32-5, V32-7) COMPLETE!", flush=True)
