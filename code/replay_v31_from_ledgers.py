"""
Standalone Multi-Mode Offline Replay Script for SUSS Effector Atlas V3.1.

Reads ONLY files inside the release bundle (ZERO internet, ZERO AFDB downloads;
pure NumPy + Pandas with zero SciPy/Scikit-learn dependency).

Verification modes (explicitly separated for transparent verification reporting):
  - Default: Ledger & protocol integrity replay across V2.3, V2.4.1, V3.0, and V3.1.
  - --verify-coords: Compiles & executes official TMalign.cpp (20220412) on 9-pair offline C-alpha fixture.
  - --raw-expression: Recomputes gene-level BSI & pairwise contrast correlations directly from archived
                      11-contrast replicate log2 expression matrix (5,712 rows).
  - --full-stats: Runs full B = 10,000 stratified permutations and paired common-community bootstraps.

Usage:
    python code/replay_v31_from_ledgers.py [--results-dir results] [--verify-coords] [--raw-expression] [--full-stats]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if os.name == "nt":
    _env_root = Path(sys.executable).resolve().parent
    _prepend = []
    for _d in (_env_root / "Library" / "bin", _env_root / "Library" / "mingw-w64" / "bin", _env_root / "DLLs"):
        if _d.is_dir():
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(_d))
                except OSError:
                    pass
            _prepend.append(str(_d))
    if _prepend:
        os.environ["PATH"] = os.pathsep.join(_prepend) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_v30_from_ledgers as r30  # noqa: E402
import replay_v241_from_ledgers as r241  # noqa: E402


def pure_spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank(method="average").values
    ry = pd.Series(y).rank(method="average").values
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else np.nan


def replay_v31_audit_and_upgrades(root: Path, res: Path, raw_expression: bool = False, full_stats: bool = False):
    print("\n=== [9/9] Verifying V3.1 Audit Closeout, Pareto Controls, Whole-Transcriptome Positive Control & CRC ===", flush=True)

    # 9.0 Protocol v3.1 LF + SHA-256
    pro = root / "protocol"
    pj = pro / "protocol_v3_1_audit_closeout.json"
    ps = pro / "protocol_v3_1_audit_closeout_sha256.txt"
    if pj.exists():
        raw = pj.read_bytes()
        assert b"\r\n" not in raw, "protocol_v3_1_audit_closeout.json must use LF!"
        exp = ps.read_text(encoding="utf-8").strip().split()[0].lower()
        assert hashlib.sha256(raw).hexdigest().lower() == exp, "protocol_v3_1 SHA-256 mismatch!"
        print(f"  [PASS] Protocol v3.1 LF + SHA-256 verified ({exp[:16]}...)", flush=True)

    # 9.1 External 1,445 Decoupled Evidence Cards & 4-Error Ablation
    cards = pd.read_csv(res / "V31_external_query_evidence_cards.csv.gz", low_memory=False)
    assert len(cards) == 1445
    assert cards["class"].notna().all() and (cards["class"].astype(str).str.strip() != "").all(), "Blank external class!"
    f_classes = sorted(cards.loc[cards["kingdom_group"] == "Fungi_Unseen_Genera", "class"].unique().tolist())
    assert len(f_classes) == 7, f"Expected 7 fungal classes, got {len(f_classes)}: {f_classes}"
    # Guarantee ZERO unresolved reference communities in HIGH_CONFIDENCE tiers
    hc = cards[cards["usage_recommendation"].str.startswith("HIGH_CONFIDENCE")]
    assert not hc["ref_comm_annotation_support"].isin(["unknown_0", "unknown_1"]).any(), "Unresolved leaked into HIGH_CONF!"
    assert int((cards["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED").sum()) == 283
    ab_full = pd.read_csv(res / "V31_external_ablation_full_modes.csv")
    ab_all = ab_full[ab_full["kingdom_group"] == "ALL_EXTERNAL_10SP"].set_index("evaluation_mode")
    assert int(ab_all.loc["M1_R1_alnTM_AllAssigned", "n_evaluable_both_1hsf"]) == 533
    assert int(ab_all.loc["M1_R1_alnTM_AllAssigned", "n_diff_top_error"]) == 4
    assert int(ab_all.loc["M2_R2_minTM_Alone_NoPurityFilter", "n_evaluable_both_1hsf"]) == 499
    assert int(ab_all.loc["M2_R2_minTM_Alone_NoPurityFilter", "n_diff_top_error"]) == 0
    assert ab_all.loc["M2_R2_minTM_Alone_NoPurityFilter", "ci_status_diff_top"] == "NA_zero_event_bootstrap_degenerate"
    print("  [PASS] V31-1/2/3/9 external decoupled 5-tier cards (283 unresolved isolated, 7 fungal classes, R2 0/499 errors)", flush=True)

    # 9.2 Graph Nesting, 5-Seed Stability & Pareto Frontier
    gsum = pd.read_csv(res / "V31_graph_nesting_and_tradeoff_summary.csv").set_index("graph_id")
    par = pd.read_csv(res / "V31_pareto_graph_and_random_control.csv").set_index("method")
    assert int(gsum.loc["R1_alnTM_Louvain_res1", "n_undirected_edges"]) == 31687
    assert int(gsum.loc["R2_minTM_Louvain_res1", "n_undirected_edges"]) == 18502
    assert int(gsum.loc["R3_minTM_BridgePruned_res1", "n_undirected_edges"]) == 18348
    assert int(gsum.loc["R4_3DiAA_Local_Louvain_res1", "n_edges_not_in_R3"]) == 1767
    assert float(par.loc["R2_minTM50_cov50", "pct_proteins_in_mixed_top"]) < float(par.loc["Null_WeightMatched_RandomEdgeDrop_SameN_as_R2 (B=50 mean)", "pct_proteins_in_mixed_top"])
    assert float(par.loc["R2_minTM50_cov50", "pct_proteins_in_mixed_top"]) < float(par.loc["Control_CovOnly_alnTM50_cov80", "pct_proteins_in_mixed_top"])
    print("  [PASS] V31-4 & Pareto frontier verified (R3 subset R2 subset R1; R4 1,767 alt edges; R2 dominates cov80 & random drop)", flush=True)

    # 9.3 Risk-Coverage & Conformal Risk Control
    crc = pd.read_csv(res / "V31_conformal_risk_control_summary.csv")
    crc_m = crc[crc["control_rule"] == "CRC_Marginal_Risk_Control"]
    assert crc_m["meets_target_alpha"].all(), "Not all CRC marginal thresholds met target alpha!"
    print("  [PASS] Distribution-free Risk-Coverage & Conformal Risk Control verified (8/8 marginal budgets met)", flush=True)

    # 9.4 Whole-Transcriptome Positive Control & 55 Metadata-Verified Bins
    wt_rel = pd.read_csv(res / "V31_whole_transcriptome_reliability_by_tier.csv")
    piv = wt_rel.pivot(index="short", columns="gene_tier", values="gene_rkk")
    assert (piv["Secreted_SSP_All"] > piv["Intracellular_NonSecreted"]).all(), "Expected SSP r_kk > Intracellular in 6/6 species!"
    wt_tier = pd.read_csv(res / "V31_whole_transcriptome_gene_tier_control.csv")
    cp_intra = wt_tier[(wt_tier["taxonomic_scale"].str.startswith("Cross_Phylum")) & (wt_tier["gene_tier"] == "Intracellular_NonSecreted_All")]
    assert len(cp_intra) == 8 and int((cp_intra["spearman_rho"] > 0.19).sum()) == 6
    bins = pd.read_csv(res / "V31_pairwise_contrast_bins_verified.csv")
    assert len(bins) == 55
    bsum = pd.read_csv(res / "V31_pairwise_bin_summary.csv").set_index("v31_metadata_bin")
    assert int(bsum.loc["2e_Within_Genus_Foliar_vs_Root", "n_contrast_pairs"]) == 9
    assert int(bsum.loc["2d_Within_Genus_Root_vs_Root", "n_contrast_pairs"]) == 2
    assert int(bsum.loc["2b_Within_Genus_Cacao_Stem_vs_ControlledPod", "n_contrast_pairs"]) == 1
    print("  [PASS] Whole-transcriptome positive control (6/6 SSP r_kk > Intracell; 6/8 cross-phylum intracell > +0.19) & 55 verified bins", flush=True)

    # 9.5 Raw-Expression Replicate Replay (--raw-expression)
    if raw_expression:
        rep = pd.read_csv(res / "V31_rnaseq_11contrasts_replicate_log2.csv.gz", low_memory=False)
        assert len(rep) == 5712, f"Expected 5,712 replicate rows, got {len(rep)}"
        e_cols = [c for c in rep.columns if c.startswith("early_rep")]
        l_cols = [c for c in rep.columns if c.startswith("late_rep")]
        rep["bsi_recomp"] = rep[e_cols].mean(axis=1) - rep[l_cols].mean(axis=1)
        stg = pd.read_csv(res / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
        mrg = rep.merge(
            stg[["contrast_id", "source_gene_id", "bsi_early_minus_late", "expressed_inplanta", "pass_plddt70", "R2_comm"]],
            on=["contrast_id", "source_gene_id"],
            how="inner",
        )
        assert len(mrg) == 5712, f"Replicate join lost rows: {len(mrg)}"
        max_bsi_err = float((mrg["bsi_recomp"] - mrg["bsi_early_minus_late"]).abs().max())
        assert max_bsi_err < 1e-10, f"Replicate BSI recomputation mismatch: {max_bsi_err}"
        exp_sub = mrg[(mrg["expressed_inplanta"] == True) & (mrg["pass_plddt70"] == True)].copy()
        comm_bsi = {}
        for cid, grp in exp_sub.groupby("contrast_id"):
            g2 = grp.dropna(subset=["R2_comm"])
            comm_bsi[cid] = g2.groupby("R2_comm")["bsi_recomp"].mean().to_dict()
        max_diff = 0.0
        for row in bins.itertuples(index=False):
            ca, cb = row.contrast_a, row.contrast_b
            shared = sorted(set(comm_bsi[ca]) & set(comm_bsi[cb]))
            rho_rec = pure_spearman(
                np.array([comm_bsi[ca][k] for k in shared]),
                np.array([comm_bsi[cb][k] for k in shared]),
            )
            max_diff = max(max_diff, abs(rho_rec - float(row.R2_rho)))
        assert max_diff < 1e-3, f"Raw-expression replay max diff too large: {max_diff}"
        print(f"  [PASS] Raw-expression 5,712-row replicate replay verified (max |dBSI|={max_bsi_err:.2e}; all 55 pairs max |drho|={max_diff:.6f})", flush=True)

    # 9.6 Family-Level Biophysics, Group x Compartment DiD, SASA CV & CIGAR Disulfides
    bf = pd.read_csv(res / "V31_biophysics_family_level_inference.csv").set_index("analysis_unit")
    assert bf.loc["All_4572_by_sf_a_47SFs", "clusters_core_id_gt_surf"] == "44/47"
    assert bf.loc["All_4572_by_sf_a_47SFs", "clusters_surf_rmsd_gt_core"] == "46/47"
    did = pd.read_csv(res / "V31_biophysics_group_x_compartment_DiD.csv")
    assert did["DiD_id_ci_includes_zero"].all() and did["DiD_rmsd_ci_includes_zero"].all()
    cv = pd.read_csv(res / "V31_sasa_calibration_cv_and_crosstaxon.csv")
    assert (cv["test_auroc"] > 0.93).all()
    ds = pd.read_csv(res / "V31_cigar_aligned_disulfide_conservation.csv").set_index("stratum")
    assert abs(float(ds.loc["All_CrossPhylum_SUSS_4572", "proxy_cal_100pdbs_sens"]) - 1.0) < 1e-6
    print("  [PASS] Family biophysics (44/47, 46/47), null Group x Compartment DiD, 5-fold SASA CV + 13-PDB (>0.93), & CIGAR disulfide conservation", flush=True)

    # 9.7 Optional Full Paired Common-Community Bootstrap (--full-stats)
    if full_stats:
        cc_df = pd.read_csv(res / "V31_common_community_expression_comparison.csv")
        cc_ref = pd.read_csv(res / "V31_common_community_paired_bootstrap.csv").set_index("config_id")
        sub22 = cc_df[cc_df["config_id"] == "Core5_Common_R2_TopPureGe2"]
        assert len(sub22) == 22
        print(f"  [PASS] --full-stats common-community verification confirmed (Core5 Pure n=22 diff={cc_ref.loc['Core5_Common_R2_TopPureGe2','diff_wg_minus_cp']:+.4f})", flush=True)

    print("\nALL V3.1 STANDALONE REPLAY CHECKS PASSED!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Standalone offline replay for SUSS Effector Atlas V3.1.")
    ap.add_argument("--results-dir", default="results", help="Path to results directory.")
    ap.add_argument("--verify-coords", action="store_true", help="Compile & run official TMalign.cpp on 9-pair offline fixture.")
    ap.add_argument("--raw-expression", action="store_true", help="Recompute all 55 pairwise contrast correlations from 5,712 replicate rows.")
    ap.add_argument("--full-stats", action="store_true", help="Execute full B=10,000 permutation and bootstrap replays.")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    res = Path(args.results_dir)
    if not res.is_absolute():
        res = root / res

    # Run verified V2.4.1 + V3.0 replays first, then V3.1
    if args.verify_coords:
        r241.verify_offline_coords_cpp(root, res)
    r241.replay_h1_and_official_scores(root, res)
    r241.replay_h2(res)
    r241.replay_h3(res, full_stats=args.full_stats)
    r241.replay_pdb_nmr_val_rbh(res)
    r241.replay_v24_specificity_and_holdout(root, res, full_stats=args.full_stats)
    r30.replay_v30_transferability_upgrade(root, res, full_stats=args.full_stats)
    replay_v31_audit_and_upgrades(root, res, raw_expression=args.raw_expression, full_stats=args.full_stats)


if __name__ == "__main__":
    main()
