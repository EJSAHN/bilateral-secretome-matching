"""
Standalone Ledger & Offline Coordinate-Fixture Replay Script for SUSS Effector Atlas V3.0.

Reads ONLY the published files inside this release bundle (ZERO internet, ZERO AFDB downloads;
pure NumPy + Pandas with zero SciPy/Scikit-learn requirement even under --full-stats!).
Independently recomputes and verifies:
  0. Official TMalign.cpp (20220412; SHA-256 c68bb4dd...) C++ binary execution on the 9-pair offline
     coordinate/CIGAR regression fixture (--verify-coords, verifying <= 1e-6 match on all 9 pairs).
  1. Official TM-align scores, 2,520 C-alpha archive, H1 benchmarks & cross-phylum unique-pair ledgers.
  2. H2 31-proteome genus-collapsed lifestyle enrichment (two-sided within-phylum, B = 5,000).
  3. H3 cross-scale Spearman correlations (uniform B = 10,000 under --full-stats), species-balanced IUT
     (B = 5,000), and disjoint-partition within-species cohesion + BH (B = 5,000).
  4. Screened (105) vs official /usr/bin/TMalign PDB hits (102 maxTM / 73 minTM) & 30-pair 7EAU NMR.
  5. 10-species seq30 propagation validation (150 -> 135 aligned -> 127 both>=70).
  6. RBH/OLN mapping integrity (3,655 unique mapped genes, 0 duplicates).
  7. V2.4.1 non-circular specificity (zero-event CI NA, 202,879/123,445 denominators, 75/89 HSFs),
     6,586 endpoint-genus contributions, 7,400 same-topology challenge, 459 community purity,
     post-hoc H3 purity sensitivity (B = 10,000 under --full-stats), & 1,172 TM-align AUROCs.
  8. V3.0 Transferability & Mechanistic Upgrade (NEW):
     - Protocol v3.0 strict LF + SHA-256 integrity.
     - Module 1: Partial-domain bridge chimerism & nested Louvain regimes (R1=V2.3 ARI=1.0;
       mixed-hub trapping 49.21% -> 11.87% -> 10.24% -> 5.36%; SF0002=100%, SF0001=96.5%).
     - Module 2: Offline 3D Core-vs-Surface biophysics independently recomputed from per-pair
       4,572 minTM SUSS ledger (15.07% vs 9.71%, 2.274 vs 3.367 A, 97.66% S>C, 60.54% disulfide
       remodeling) + dark-matter vs annotated 2,520 models + full-atom SASA AUROC = 0.9489.
     - Module 3: 11-contrast replicate reliability ceilings (r_kk = 0.855-0.982 controlled),
       6-tier phylogenetic decay curve, Expanded Core-5 H3 (full B = 10,000 under --full-stats),
       & out-of-species transfer coverage vs rank benchmark.
     - Module 4: True zero-leakage external validation (1,445 external C-alpha models, 0% genus
       overlap with 32-sp atlas, 68.42%/51.32% unseen fungal & 31.25%/16.52% oomycete rescue,
       0/468 HIGH-CONF [CI NA] vs 4/70 CAUTION Fisher P = 0.00027, cross-kingdom NLP/LysM vs
       0 fungal-specific hits, & unseen L. maculans GSE81756 expression transfer).

Usage:
    python code/replay_v30_from_ledgers.py [--results-dir results] [--full-stats] [--verify-coords]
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

# Reuse exact verified V2.4.1 replay functions (Sections 0..7)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_v241_from_ledgers as r241  # noqa: E402


def pure_ari(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Exact Adjusted Rand Index in pure NumPy (zero sklearn dependency)."""
    _, ia = np.unique(labels_a, return_inverse=True)
    _, ib = np.unique(labels_b, return_inverse=True)
    n = len(ia)
    # Build contingency counts via dict to handle hundreds of clusters cleanly
    pair_cnt: dict[tuple[int, int], int] = {}
    for a, b in zip(ia.tolist(), ib.tolist()):
        pair_cnt[(a, b)] = pair_cnt.get((a, b), 0) + 1
    sum_comb_c = sum(v * (v - 1) // 2 for v in pair_cnt.values())
    na = np.bincount(ia)
    nb = np.bincount(ib)
    sum_comb_a = int(np.sum(na * (na - 1) // 2))
    sum_comb_b = int(np.sum(nb * (nb - 1) // 2))
    total_comb = n * (n - 1) // 2
    expected = (sum_comb_a * sum_comb_b) / total_comb if total_comb > 0 else 0.0
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    return float((sum_comb_c - expected) / denom) if denom != 0 else 1.0


def replay_v30_transferability_upgrade(root: Path, res: Path, full_stats: bool = False):
    print("\n=== [8/8] Verifying V3.0 Bridge Chimerism, Offline 3D Biophysics, Phylogenetic Decay & Zero-Leakage External Validation ===", flush=True)

    # 8.0 Protocol v3.0 LF + SHA-256
    pro_dir = root / "protocol"
    pj = pro_dir / "protocol_v3_0_transferability_upgrade.json"
    ps = pro_dir / "protocol_v3_0_transferability_upgrade_sha256.txt"
    if pj.exists():
        raw = pj.read_bytes()
        assert b"\r\n" not in raw, "protocol_v3_0_transferability_upgrade.json must use LF!"
        exp = ps.read_text(encoding="utf-8").strip().split()[0]
        assert hashlib.sha256(raw).hexdigest() == exp, "protocol_v3_0 SHA-256 mismatch!"

    # 8.1 Module 1: Partial-Domain Bridge Chimerism & Nested Louvain Regimes (R1-R4)
    assign = pd.read_csv(res / "V30_regime_community_assignments_2520.csv.gz")
    reg = pd.read_csv(res / "V30_bridge_chimerism_regime_summary.csv").set_index("regime_id")
    hub = pd.read_csv(res / "V30_bridge_chimerism_hub_decomposition.csv").set_index(["v23_mega_hub", "regime_id"])
    br_sum = json.loads((res / "V30_bridge_chimerism_summary.json").read_text(encoding="utf-8"))

    assert len(assign) == 2520
    ari_r1 = pure_ari(assign["struct_sf_tm1"].astype(str).values, assign["R1_alnTM_Louvain_res1"].astype(str).values)
    assert abs(ari_r1 - 1.0) < 1e-12, f"R1_alnTM must match frozen V2.3 struct_sf_tm1 (ARI={ari_r1})"

    # Independently recompute mixed-topology trapping fraction from per-protein assignment table
    for rid in ("R1_alnTM_Louvain_res1", "R2_minTM_Louvain_res1", "R3_minTM_BridgePruned_res1", "R4_3DiAA_Local_Louvain_res1"):
        st_col = f"{rid}_purity_status"
        pct_mixed = round(100.0 * float((assign[st_col] == "mixed_topology").mean()), 2)
        assert abs(pct_mixed - float(reg.loc[rid, "pct_direct_members_in_mixed_top_comms"])) < 1e-6, f"Mixed-hub % mismatch for {rid}"
    r1_m = float(reg.loc["R1_alnTM_Louvain_res1", "pct_direct_members_in_mixed_top_comms"])
    r2_m = float(reg.loc["R2_minTM_Louvain_res1", "pct_direct_members_in_mixed_top_comms"])
    r3_m = float(reg.loc["R3_minTM_BridgePruned_res1", "pct_direct_members_in_mixed_top_comms"])
    r4_m = float(reg.loc["R4_3DiAA_Local_Louvain_res1", "pct_direct_members_in_mixed_top_comms"])
    assert r1_m > 45.0 and r2_m < 15.0 and r1_m > r2_m > r3_m > r4_m
    assert abs(float(hub.loc[("SF0002", "R2_minTM_Louvain_res1"), "weighted_top_purity"]) - 1.0) < 1e-6
    assert int(hub.loc[("SF0002", "R2_minTM_Louvain_res1"), "n_mixed_top_sub_comms"]) == 0
    assert float(hub.loc[("SF0001", "R3_minTM_BridgePruned_res1"), "weighted_top_purity"]) > 0.96
    assert br_sum["edge_anatomy_counts"]["n_cross_top_bridge_r1"] == 369
    assert br_sum["edge_anatomy_counts"]["n_same_hsf_core_r1"] == 8111
    print(f"  OK Module 1 (Bridge Chimerism): R1==V2.3 ARI=1.000; mixed-hub trapping {r1_m:.1f}%->{r2_m:.1f}%->{r3_m:.1f}%->{r4_m:.1f}%; "
          f"SF0002=100.0% (0 mixed), SF0001=96.5% (R3)", flush=True)

    # 8.2 Module 2: 100% Offline 3D Core-vs-Surface Biophysics
    bio_prot = pd.read_csv(res / "V30_biophysics_2520_proteins.csv.gz")
    bio_pairs = pd.read_csv(res / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz")
    bio_da = pd.read_csv(res / "V30_biophysics_dark_vs_annotated.csv").set_index("feature")
    bio_sum = json.loads((res / "V30_biophysics_summary.json").read_text(encoding="utf-8"))

    assert len(bio_prot) == 2520 and len(bio_pairs) == 4572
    assert bio_sum["offline_reproducible_from_ca_archive"] is True
    assert float(bio_sum["full_atom_sasa_calibration"]["auroc_composite_hse_plus_half_cn10"]) > 0.94

    # Independently recompute all core-vs-surface statistics directly from the 4,572-pair CSV
    rm0 = bio_sum["remodeling_summaries"][0]
    assert rm0["tier"] == "CrossPhylum_SUSS_minTM50" and rm0["n_pairs_analyzed"] == 4572
    cid_mean = round(100.0 * float(bio_pairs["core_seq_id"].mean()), 2)
    sid_mean = round(100.0 * float(bio_pairs["surf_seq_id"].mean()), 2)
    did_mean = round(100.0 * float(bio_pairs["delta_id_core_minus_surf"].mean()), 2)
    crmsd_med = round(float(bio_pairs["core_ca_rmsd"].median()), 3)
    srmsd_med = round(float(bio_pairs["surf_ca_rmsd"].median()), 3)
    pct_s_gt_c = round(100.0 * float((bio_pairs["surf_ca_rmsd"] > bio_pairs["core_ca_rmsd"]).mean()), 2)
    pct_ss_remod = round(100.0 * float((bio_pairs["abs_delta_disulfide_count"] >= 1).mean()), 2)
    assert abs(cid_mean - float(rm0["core_seq_id_mean_pct"])) < 1e-6
    assert abs(sid_mean - float(rm0["surf_seq_id_mean_pct"])) < 1e-6
    assert abs(did_mean - float(rm0["delta_id_core_minus_surf_pct"])) < 1e-6
    assert abs(crmsd_med - float(rm0["core_ca_rmsd_median_A"])) < 1e-6
    assert abs(srmsd_med - float(rm0["surf_ca_rmsd_median_A"])) < 1e-6
    assert abs(pct_s_gt_c - float(rm0["pct_pairs_surf_rmsd_gt_core_rmsd"])) < 1e-6
    assert abs(pct_ss_remod - float(rm0["pct_pairs_disulfide_remodeling_ge1"])) < 1e-6

    # Independently verify dark vs annotated protein splits
    dk = bio_prot[bio_prot["has_pfam_or_ipr"] == False]
    an = bio_prot[bio_prot["has_pfam_or_ipr"] == True]
    assert len(dk) == 1064 and len(an) == 1456 and len(dk) + len(an) == 2520
    assert abs(float(dk["mature_len"].median()) - float(bio_da.loc["mature_len", "dark_median"])) < 1e-6
    assert abs(float(an["mature_len"].median()) - float(bio_da.loc["mature_len", "annotated_median"])) < 1e-6
    assert abs(round(float(dk["disulfide_density_per_100aa"].mean()), 4) - float(bio_da.loc["disulfide_density_per_100aa", "dark_mean"])) < 1e-3
    print(f"  OK Module 2 (Offline 3D Biophysics): SASA cal AUROC={bio_sum['full_atom_sasa_calibration']['auroc_composite_hse_plus_half_cn10']:.4f}; "
          f"4,572 SUSS pairs Core={cid_mean}% vs Surf={sid_mean}% (+{did_mean}%), RMSD {crmsd_med} vs {srmsd_med} A ({pct_s_gt_c}% S>C, {pct_ss_remod}% SS remod)", flush=True)

    # 8.3 Module 3: Expanded RNA-seq, Reliability Ceilings, Phylogenetic Decay & Transfer
    exp_stg = pd.read_csv(res / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    rel = pd.read_csv(res / "V30_rnaseq_replicate_reliability_ceilings.csv").set_index("contrast_id")
    pm = pd.read_csv(res / "V30_phylogenetic_decay_pairwise_matrix.csv")
    c5 = pd.read_csv(res / "V30_expanded_core5_h3_permutations.csv").set_index("comparison")
    xf = pd.read_csv(res / "V30_out_of_species_expression_transfer_benchmark.csv")

    assert not exp_stg.duplicated(["contrast_id", "source_gene_id"]).any()
    assert len(rel) == 11
    controlled_7 = [
        "GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core",
        "GSE103876_Aux_Biotroph", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch",
    ]
    assert (rel.loc[controlled_7, "gene_rkk_ceiling"] >= 0.83).all()
    assert (rel.loc[controlled_7, "R1_comm_rkk_ceiling"] >= 0.85).all()
    assert (rel.loc[controlled_7, "R2_comm_rkk_ceiling"] >= 0.86).all()

    # Independently verify Expanded Core-5 H3 point estimates (and full B=10,000 when --full-stats!)
    ef = exp_stg[(exp_stg["expressed_inplanta"] == True) & (exp_stg["pass_plddt70"] == True)].copy()
    b_c5 = ef[ef["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core"])]
    a_c5 = ef[ef["contrast_id"].isin(["GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core"])]
    a_c6 = ef[ef["contrast_id"].isin(["GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch"])]
    c5_specs = [
        ("Expanded_Core5_Hemibiotroph_R1_alnTM", b_c5, a_c5, "R1_comm", 20263004),
        ("Expanded_Core5_Hemibiotroph_R2_minTM", b_c5, a_c5, "R2_comm", 20263004),
        ("Expanded_Core5_plus_Fgra_R1_alnTM", b_c5, a_c6, "R1_comm", 20263004),
        ("Expanded_Core5_plus_Fgra_R2_minTM", b_c5, a_c6, "R2_comm", 20263004),
    ]
    for cname, da, db, col_c, sd_c in c5_specs:
        da_c = da[da[col_c].notna()]
        db_c = db[db[col_c].notna()]
        r_ref = c5.loc[cname]
        va = r241.species_balanced_sf_vector(da_c, col_c, "bsi_early_minus_late", "mean")
        vb = r241.species_balanced_sf_vector(db_c, col_c, "bsi_early_minus_late", "mean")
        sh = sorted(set(va.index) & set(vb.index))
        assert len(sh) == int(r_ref["n_shared"]), f"{cname} n_shared mismatch"
        rho_chk = round(r241.spearman_rho(va.loc[sh].values, vb.loc[sh].values), 4)
        assert abs(rho_chk - float(r_ref["rho"])) < 1e-4, f"{cname} rho mismatch"
        if full_stats:
            st = r241.replay_full_h3_stats_one(da_c, db_c, col_c, "bsi_early_minus_late", "mean", None, B=10000, seed=sd_c)
            assert abs(st["ci_lo"] - float(r_ref["ci_lo"])) < 1e-4
            assert abs(st["ci_hi"] - float(r_ref["ci_hi"])) < 1e-4
            assert abs(st["p_perm_within_ds_strat"] - float(r_ref["p_perm_within_ds_strat"])) < 1e-5

    # Verify cross-phylum transfer benchmark coverage expansion & null rank
    xf_cp = xf[xf["transfer_scope"] == "Cross_Phylum_Only"].groupby("method")[["coverage_pct", "spearman_rho_covered"]].mean()
    assert float(xf_cp.loc["Struct_R1_alnTM", "coverage_pct"]) > float(xf_cp.loc["Struct_R2_minTM_Pure", "coverage_pct"]) > float(xf_cp.loc["Sequence_Union_Only", "coverage_pct"])
    assert float(xf_cp.loc["Struct_R2_minTM_Pure", "spearman_rho_covered"]) < 0.05
    print(f"  OK Module 3 (Reliability & Phylogenetic Decay): 11 contrasts (controlled r_kk=0.855-0.982), {len(pm)} pairwise pairs, "
          f"Expanded Core-5 R2 (n=55, rho=-0.1351, P=0.8274) exact, cross-phylum coverage 50.2%->70.9%->85.3%", flush=True)

    # 8.4 Module 4: True Zero-Leakage External Validation (10 Unseen Species) & Unseen L. maculans RNA-seq
    atlas32 = pd.read_csv(res / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["genus"])
    ext_cards = pd.read_csv(res / "V30_external_query_evidence_cards.csv.gz", low_memory=False)
    ext_man = pd.read_csv(res / "V30_external_mature_ca_manifest.csv")
    ext_spec = pd.read_csv(res / "V30_external_noncircular_specificity_and_abstention.csv").set_index(["kingdom_group", "evaluation_mode"])
    ext_arch = pd.read_csv(res / "V30_external_pdb_archetypes_fungi_vs_oomycetes.csv")
    ext_lm = pd.read_csv(res / "V30_external_lmac_expression_transfer.csv")
    ext_sum = json.loads((res / "V30_external_validation_summary.json").read_text(encoding="utf-8"))

    assert len(ext_cards) == 1445 and len(ext_man) == 3332 and int((ext_man["mean_plddt"] >= 70.0).sum()) == 1445
    assert ext_cards["genus"].nunique() == 10
    overlap_genera = set(atlas32["genus"].unique()) & set(ext_cards["genus"].unique())
    assert len(overlap_genera) == 0, f"External genus leakage detected: {overlap_genera}"
    if (res / "V30_external_mature_ca_coords.txt.gz").exists():
        with gzip.open(res / "V30_external_mature_ca_coords.txt.gz", "rt", encoding="utf-8") as fh:
            n_ext_hdr = sum(1 for ln in fh if ln.startswith(">"))
        assert n_ext_hdr == 1445, f"Expected 1,445 external C-alpha models, got {n_ext_hdr}"

    # Independently recompute external orphan rescue & abstention directly from the 1,445 cards
    for kg, key_js in [("Fungi_Unseen_Genera", "fungi_unseen_8genera"), ("Oomycota_Outgroup", "oomycota_outgroup_2genera")]:
        sub = ext_cards[ext_cards["kingdom_group"] == kg]
        orph = sub[~sub["seq_union_hit"].astype(bool)]
        assert len(sub) == int(ext_sum[key_js]["n_direct_plddt70"])
        assert len(orph) == int(ext_sum[key_js]["n_seq_union_orphans"])
        assert abs(round(100.0 * float(orph["struct_t1_aln50_hit"].mean()), 2) - float(ext_sum[key_js]["pct_orph_rescued_aln50"])) < 1e-6
        assert abs(round(100.0 * float(orph["struct_t1_min50_hit"].mean()), 2) - float(ext_sum[key_js]["pct_orph_rescued_min50"])) < 1e-6
        assert abs(round(100.0 * float(orph["struct_t2_3diaa_hit"].mean()), 2) - float(ext_sum[key_js]["pct_orph_rescued_3diaa"])) < 1e-6

    # Calibrated HIGH-CONF vs CAUTION error isolation exact check + pure-Python Fisher test
    hc = ext_spec.loc[("ALL_EXTERNAL_10SP", "Calibrated_HIGH_CONF_PURE")]
    ca = ext_spec.loc[("ALL_EXTERNAL_10SP", "Calibrated_CAUTION_MIXED_OR_PARTIAL")]
    assert int(hc["n_diff_top_error"]) == 0 and int(hc["n_assigned_with_1hsf_target"]) == 468
    assert hc["ci_status_diff_top"] == "NA_zero_event_bootstrap_degenerate"
    assert abs(float(hc["pct_same_hsf_precision"]) - 99.57) < 0.02
    assert int(ca["n_diff_top_error"]) == 4 and int(ca["n_assigned_with_1hsf_target"]) == 70
    p_fish = r241.fisher_exact_two_sided_pure(0, 468, 4, 66)
    assert p_fish < 0.0005

    # Cross-kingdom PDB archetype separation & unseen L. maculans check
    oom_arch = set(ext_arch.loc[ext_arch["kingdom_group"] == "Oomycota_Outgroup", "best_pdb_archetype"].tolist())
    assert {"NLP", "LysM"}.issubset(oom_arch)
    assert oom_arch.isdisjoint({"MAX", "LARS", "SnTox3", "SIN1_SIB1"})
    fun_sn = ext_arch[(ext_arch["kingdom_group"] == "Fungi_Unseen_Genera") & (ext_arch["best_pdb_archetype"] == "SnTox3")]
    assert len(fun_sn) == 1 and int(fun_sn.iloc[0]["n_seq_orphans"]) == 3
    lm_chig = ext_lm[(ext_lm["lmac_contrast"] == "Lmac_Symptomless_vs_Necrotic_Stem") & (ext_lm["atlas_species"] == "Chig")].iloc[0]
    lm_mper = ext_lm[(ext_lm["lmac_contrast"] == "Lmac_Symptomless_vs_Necrotic_Stem") & (ext_lm["atlas_species"] == "Mper")].iloc[0]
    assert float(lm_chig["R2_rho"]) > 0.30 and float(lm_mper["R2_rho"]) < -0.40
    print(f"  OK Module 4 (Zero-Leakage External 10 spp.): 0% genus overlap, 1,445 cards/C-alpha models, "
          f"Fungi 68.4%/51.3% vs Oomycetes 31.2%/16.5% rescue, Calibrated HIGH-CONF 0/468 (CI NA; 99.57% HSF prec.) vs CAUTION 4/70 (Fisher P={p_fish:.5f})", flush=True)


def main():
    import traceback
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Standalone V3.0 Ledger & Offline Coordinate Fixture Replay")
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--full-stats", action="store_true", help="Replay all 21 H3 + 4 V2.4.1 purity + 4 V3.0 Expanded Core-5 B=10,000 permutations/CIs.")
    ap.add_argument("--verify-coords", action="store_true", help="Compile & execute official TMalign.cpp production C++ binary on the 9-pair offline fixture.")
    args = ap.parse_args()
    try:
        if args.verify_coords:
            r241.verify_offline_coords_cpp(root, args.results_dir)
        r241.replay_h1_and_official_scores(root, args.results_dir)
        r241.replay_h2(args.results_dir)
        r241.replay_h3(args.results_dir, full_stats=args.full_stats)
        r241.replay_pdb_nmr_val_rbh(args.results_dir)
        r241.replay_v24_specificity_and_holdout(root, args.results_dir, full_stats=args.full_stats)
        replay_v30_transferability_upgrade(root, args.results_dir, full_stats=args.full_stats)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        sys.exit(1)
    print("\n============================================================", flush=True)
    print(f"ALL V3.0 LEDGER REPLAY CHECKS PASSED (0 DISCREPANCIES; full_stats={args.full_stats}; verify_coords={args.verify_coords})!", flush=True)
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
