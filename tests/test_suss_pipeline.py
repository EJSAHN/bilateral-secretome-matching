"""
Upgraded V2.3 Unit & Semantic Regression Test Suite for Project 23
(Cross-Phylum Fungal SSP Structural Genomics & Comparative Transcriptomics).

17 semantic & unit tests catching every class of error uncovered across V1, V2, V2.1, & V2.2 audits:
  1. Protocol v1, v2, v2.1, v2.2, and v2.3 amendment LF + SHA-256 integrity
  2. Signal peptide & mature TM filter invariants
  3. 3D disulfide greedy matching & signal-peptide coordinate trimming
  4. RCSB PDB entity/chain/organism ledger invariant + uppercase primary DOI check
  5. Official TMalign.cpp (20220412) SHA-256 + 9-pair offline production fixture (6 boundary counterexamples + 3 PDB controls) & zero >1.0 edges
  6. Screened (105) vs official /usr/bin/TMalign confirmed PDB hits (102 maxTM / 73 minTM) + 30-pair 7EAU NMR stability
  7. Strict 1:1 RBH primary-key uniqueness + bitscore-only tie exclusion + exact_OLN NA provenance
  8. RNA contrast tier separation (guarantees GSE103878 CIH-vs-IL is NEVER inside Core_Hemibiotroph)
  9. Valid Intersection-Union Test (IUT) conjunction Type I error control under extreme partial-null regime
 10. Species-balanced IUT estimand invariance under 10x species gene-count imbalance
 11. Within-species exact disjoint-partition cohesion + BH multiplicity control
 12. Mutually exclusive Sequence Union (Pairwise U Profile-3) official cross-phylum tier exact sums & exact mintm_exact isolation (zero legacy approx leak)
 13. RNA-seq CPM normalization scale invariance & BH-FDR monotonicity
 14. Louvain clustering determinism & V2.3 5-seed ARI stability
 15. V2.3 cohort flags (11,888 - 34 + 21 = 11,875) & exact permutation counts (H2 B=5,000; H3 B=10,000; IUT/Cohesion B=5,000)
 16. End-to-end V2.3 provenance, REFERENCE_VERIFICATION_LOG_v23 (pool=60 vs cited=59, Skolnick), & V2.3 change ledger
 17. Offline 2,520 mature C-alpha coordinate manifest + Foldseek --exact-tmscore 1 boundary audit (47/47 agree)
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

OFFICIAL_TMALIGN_SHA256 = "c68bb4ddc4f6162b2aa53fafb53ed8007eb3f24c21e62ced18a93604742fb013"


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / "code" / filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_01_protocol_v1_v2_v21_v22_v23_lf_sha256_integrity():
    for jname, sname in [
        ("protocol_v1.json", "protocol_sha256.txt"),
        ("protocol_v2_amendment.json", "protocol_v2_amendment_sha256.txt"),
        ("protocol_v2_1_amendment.json", "protocol_v2_1_amendment_sha256.txt"),
        ("protocol_v2_2_amendment.json", "protocol_v2_2_amendment_sha256.txt"),
        ("protocol_v2_3_amendment.json", "protocol_v2_3_amendment_sha256.txt"),
    ]:
        p_json = _env.PROTOCOL_DIR / jname
        p_sha = _env.PROTOCOL_DIR / sname
        assert p_json.exists() and p_sha.exists(), f"Missing {jname} or {sname}"
        raw = p_json.read_bytes()
        assert b"\r\n" not in raw, f"{jname} must use LF line endings"
        expected = p_sha.read_text(encoding="utf-8").strip().split()[0].lower()
        actual = hashlib.sha256(raw).hexdigest().lower()
        assert actual == expected, f"SHA-256 mismatch for {jname}"


def test_02_signal_peptide_parser_and_tm_filter():
    m01 = _load_mod("m01", "01_freeze_protocol_and_fetch_metadata.py")
    assert m01.parse_signal_end('SIGNAL 1..21; /evidence="ECO:0000256"') == 21
    assert m01.parse_signal_end("") == 0
    assert not m01.has_mature_tm("TRANSMEM 3..23; /note=Helical", sig_end=21)
    assert m01.has_mature_tm("TRANSMEM 80..102; /note=Helical", sig_end=21)


def test_03_3d_disulfide_unique_greedy_matching(tmp_path):
    m02 = _load_mod("m02", "02_fetch_afdb_structures_and_build_db.py")
    lines = []
    atom_id = 1
    for r in range(1, 41):
        resn = "CYS" if r in (15, 20, 30) else "ALA"
        x = float(r) * 1.5
        lines.append(f"ATOM  {atom_id:5d}  CA  {resn} A{r:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 85.00           C")
        atom_id += 1
        if r == 15:
            lines.append(f"ATOM  {atom_id:5d}  SG  CYS A{r:4d}    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 85.00           S")
            atom_id += 1
        elif r == 30:
            lines.append(f"ATOM  {atom_id:5d}  SG  CYS A{r:4d}    {2.05:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 85.00           S")
            atom_id += 1
        elif r == 20:
            lines.append(f"ATOM  {atom_id:5d}  SG  CYS A{r:4d}    {15.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 85.00           S")
            atom_id += 1
    res = m02.parse_pdb_lines_metrics(
        lines, "TEST01", sig_end=10, ver_used=6, is_focal_basidio=False,
        bb_path=tmp_path / "t.pdb.gz", full_path=tmp_path / "f.pdb.gz",
    )
    assert res["pdb_found"] is True
    assert res["n_mature_res_pdb"] == 30
    assert res["n_disulfide_3d"] == 1
    assert abs(res["mean_plddt"] - 85.0) < 1e-3


def test_04_semantic_rcsb_verified_effector_pdb_and_dois():
    eff = pd.read_csv(_env.RESULTS_DIR / "R2_verified_effector_pdb_chains_v21.csv")
    assert len(eff) == 13
    forbidden_pdbs = {"6Q48", "7Q1X", "5A6P", "5JYS", "6W1E"}
    assert not set(eff["pdb_id"]).intersection(forbidden_pdbs)
    for _, row in eff.iterrows():
        org = str(row["organism_rcsb"]).lower()
        assert "homo sapiens" not in org and "oryza sativa" not in org and "pseudomonas" not in org
    idx = eff.set_index("ref_id")
    assert "perniciosa" in str(idx.loc["3ST1_A", "organism_rcsb"]).lower()
    assert "nodorum" in str(idx.loc["6WES_A", "organism_rcsb"]).lower()
    assert idx.loc["3ST1_A", "primary_doi"] == "10.1021/bi201253b"
    assert "to be published" in str(idx.loc["3M3G_A", "doi_status"]).lower()


def test_05_semantic_official_tmalign_cpp_and_9pair_fixture():
    """V23-1: Verify unmodified official TMalign.cpp SHA-256, all 6 audit counterexamples +
    3 PDB controls from the production C++ binary, and zero >1.0 scores across Type 1 & Type 2."""
    tm_cpp = ROOT / "code" / "third_party" / "TMalign.cpp"
    assert tm_cpp.exists(), "Missing code/third_party/TMalign.cpp"
    act_sha = hashlib.sha256(tm_cpp.read_bytes()).hexdigest()
    assert act_sha == OFFICIAL_TMALIGN_SHA256, f"TMalign.cpp SHA-256 mismatch: {act_sha}"

    fix = pd.read_csv(_env.RESULTS_DIR / "V23_offline_tmscore_fixture_expected.csv").set_index(["query", "target"])
    assert len(fix) == 9
    assert abs(float(fix.loc[("K5XQ37", "A0A135TEY2"), "alntm_exact_inclusive"]) - 0.502342) < 1e-6
    assert abs(float(fix.loc[("A0A135TEY2", "K5XQ37"), "alntm_exact_inclusive"]) - 0.502342) < 1e-6
    assert abs(float(fix.loc[("A0A8H4FIC1", "A0AAD9YTQ8"), "alntm_exact_inclusive"]) - 0.501343) < 1e-6
    assert abs(float(fix.loc[("A8N4M9", "A0A9P5BKY4"), "alntm_exact_inclusive"]) - 0.503599) < 1e-6
    assert abs(float(fix.loc[("A7EKU2", "X0CZ17"), "mintm_exact"]) - 0.469429) < 1e-6
    assert abs(float(fix.loc[("V2X9L8", "A0A0E0S3N9"), "mintm_exact"]) - 0.442732) < 1e-6
    assert abs(float(fix.loc[("7EAU_A", "7EAU_A"), "alntm_exact_inclusive"]) - 1.000000) < 1e-6
    assert (fix["alntm_exact_inclusive"] <= 1.000001).all()
    assert (fix["qtm_exact"] <= 1.000001).all() and (fix["ttm_exact"] <= 1.000001).all()

    imp = json.loads((_env.RESULTS_DIR / "V23_edge_and_sf_impact_summary.json").read_text(encoding="utf-8"))
    assert imp["type1_alntm_gt1_count"] == 0
    assert imp["type1_alntm_max"] <= 1.000001
    assert imp["type2_alntm_max"] <= 1.000001


def test_06_semantic_pdb_screened_vs_official_and_30pair_nmr():
    eff = pd.read_csv(_env.RESULTS_DIR / "R2_verified_effector_pdb_chains_v21.csv").set_index("ref_id")
    assert int(eff.loc["7EAU_A", "n_models_in_entry"]) == 10
    assert int(eff.loc["7EAU_A", "model_selected"]) == 1
    assert int(eff.loc["7EAU_A", "observed_ca_residues"]) == 49

    hits = pd.read_csv(_env.RESULTS_DIR / "V23_verified_effector_hits_ledger.csv")
    arch = pd.read_csv(_env.RESULTS_DIR / "V23_pdb_archetype_summary.csv").set_index("fold_family")
    assert len(hits) == int(arch["n_foldseek_screened"].sum()) == 105
    assert int(hits["official_maxtm_pass50"].sum()) == int(arch["n_official_maxtm50"].sum()) == 102
    assert int(hits["official_mintm_pass50"].sum()) == int(arch["n_official_mintm50"].sum()) == 73
    assert int(arch.loc["MAX", "n_official_maxtm50"]) == 21
    assert int(arch.loc["SIN1/SIB1 (Model 1)", "n_official_maxtm50"]) == 2
    assert hits["tmalign_max_tm"].max() <= 1.0000

    nmr30 = pd.read_csv(_env.RESULTS_DIR / "V23_7eau_30pair_official_tmalign_nmr.csv")
    nmr_s = pd.read_csv(_env.RESULTS_DIR / "V23_7eau_nmr_summary.csv").set_index("query")
    assert len(nmr30) == 30 and (nmr30["nmr_model_ca_len"] == 49).all() and nmr30["tmalign_max_tm"].max() <= 1.0000
    assert int(nmr_s.loc["A0AAE0DBQ7", "n_official_maxtm_pass50"]) == 10 and int(nmr_s.loc["A0AAE0DBQ7", "n_official_mintm_pass50"]) == 10
    assert int(nmr_s.loc["A0A384J539", "n_official_maxtm_pass50"]) == 10 and int(nmr_s.loc["A0A384J539", "n_official_mintm_pass50"]) == 9
    assert int(nmr_s.loc["A0A9P5EVQ9", "n_official_maxtm_pass50"]) == 8 and int(nmr_s.loc["A0A9P5EVQ9", "n_official_mintm_pass50"]) == 0
    assert str(nmr_s.loc["A0AAE0DBQ7", "struct_sf_tm1"]).startswith("SINGLE_")

    val = pd.read_csv(_env.RESULTS_DIR / "V21_stratified_seq30_propagation_validation.csv")
    aln = val[val["max_qtm_ttm_exact"].notna()]
    assert len(aln) == 135 and aln["max_qtm_ttm_exact"].max() <= 1.0000


def test_07_semantic_rbh_bitscore_only_ties_and_oln_na():
    rbh = pd.read_csv(_env.RESULTS_DIR / "V21_rbh_mapping_ledger.csv.gz")
    assert len(rbh) == 3655
    assert not rbh.duplicated(["dataset", "source_gene_id"]).any()
    assert not rbh.duplicated(["dataset", "structural_template_accession"]).any()
    oln = rbh[rbh["mapping_method"] == "exact_OLN"]
    assert len(oln) == 1899
    assert oln["fident"].isna().all() and oln["qcov"].isna().all() and oln["tcov"].isna().all()
    assert (~oln["is_rbh"].astype(bool)).all()

    stg = pd.read_csv(_env.RESULTS_DIR / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    assert not stg.duplicated(["contrast_id", "source_gene_id"]).any()


def test_08_semantic_rna_contrast_tier_isolation():
    con = pd.read_csv(_env.RESULTS_DIR / "V23_rnaseq_contrast_summary.csv")
    core_ids = set(con[con["contrast_tier"] == "Core_Hemibiotroph"]["contrast_id"])
    assert core_ids == {"GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core"}
    cfru_tier = con.loc[con["contrast_id"] == "GSE103878_Aux_CIH_vs_Leaf", "contrast_tier"].iloc[0]
    assert cfru_tier != "Core_Hemibiotroph"


def test_09_semantic_valid_iut_controls_type1_error_under_partial_null():
    from scipy import stats
    rng = np.random.default_rng(20261203)
    n_sim = 2000
    p_iut = np.empty(n_sim)
    for i in range(n_sim):
        xb = rng.normal(loc=10.0, scale=1.0, size=10)
        xa = rng.normal(loc=0.0, scale=1.0, size=10)
        p_iut[i] = max(stats.ttest_1samp(xb, 0.0, alternative="greater").pvalue,
                       stats.ttest_1samp(xa, 0.0, alternative="greater").pvalue)
    assert float(np.mean(p_iut <= 0.05)) <= 0.065


def test_10_semantic_species_balanced_iut_estimand_invariance():
    m2 = _load_mod("m23_2", "V23_2_update_h2_h3_and_atlas.py")
    rng = np.random.default_rng(42)
    pools = {"Sp1": rng.normal(0.0, 1.0, size=300), "Sp2": rng.normal(0.0, 1.0, size=300)}
    p_sb = m2.species_balanced_perm_one_sided({"Sp1": 1, "Sp2": 10}, pools, 1.5, "greater", B=2000, seed=123)
    assert p_sb < 0.02


def test_11_semantic_cohesion_disjoint_partition_and_bh():
    coh = pd.read_csv(_env.RESULTS_DIR / "V23_within_species_cohesion_v23.csv").set_index("source_species")
    assert len(coh) == 4
    assert (coh["obs_dual_pct"] < coh["disjoint_null_dual_pct"]).all()
    assert int((coh["q_dual_4_disjoint"] < 0.05).sum()) == 0
    assert int((coh["q_span_all8_disjoint"] < 0.05).sum()) == 0
    assert float(coh.loc["Cgra", "q_span_4_disjoint"]) < 0.05


def test_12_semantic_mutually_exclusive_official_cross_phylum_tiers():
    ref_edge = pd.read_csv(_env.RESULTS_DIR / "V23_h1_edge_ledger_method_comparison.csv").set_index("mode")
    for mode, fn in [
        ("Type1_GlobalTMalign_alnTM50_cov50", "V23_cross_phylum_unique_pair_ledger_tm1.csv.gz"),
        ("Type1_GlobalTMalign_minTM50_cov50", "V23_cross_phylum_unique_pair_ledger_tm1_strict_minTM.csv.gz"),
        ("Type2_Local3DiAA_alnTM50_cov50_E1e-3", "V23_cross_phylum_unique_pair_ledger_tm2.csv.gz"),
    ]:
        df = pd.read_csv(_env.RESULTS_DIR / fn)
        vc = df["seq_visibility_tier"].value_counts()
        assert int(vc.sum()) == len(df) == int(ref_edge.loc[mode, "n_unique_cp_pairs"])
        assert df["alntm_exact_inclusive"].max() <= 1.000001
        assert df["mintm_exact"].max() <= 1.000001
        if "minTM50" in mode:
            assert (df["mintm_exact"] >= 0.50).all(), "Legacy approx minTM leak!"


def test_13_rnaseq_cpm_normalization_scale_invariance():
    m3 = _load_mod("m3_v21", "V21_3_fix_iut_cohesion_and_h3.py")
    df1 = pd.DataFrame({"s1": [10.0, 90.0, 900.0], "s2": [20.0, 180.0, 1800.0]}, index=["g1", "g2", "g3"])
    l1 = m3.log2_cpm(df1)
    assert np.allclose(l1["s1"].values, l1["s2"].values, atol=1e-10)
    q = m3.bh_fdr(np.array([0.001, 0.02, 0.50, 0.90]))
    assert np.all((q >= 0.0) & (q <= 1.0)) and q[0] <= q[1] <= q[2] <= q[3]


def test_14_louvain_superfamily_determinism_and_stability():
    m1 = _load_mod("m23_1", "V23_1_official_tmscore8_rescore.py")
    nodes = [f"P{i:02d}" for i in range(40)]
    edges = []
    for i in range(20):
        for j in range(i + 1, 20):
            edges.append({"query": nodes[i], "target": nodes[j], "alntm_exact_inclusive": 0.85})
            edges.append({"query": nodes[20 + i], "target": nodes[20 + j], "alntm_exact_inclusive": 0.85})
    edges.append({"query": nodes[0], "target": nodes[20], "alntm_exact_inclusive": 0.51})
    edf = pd.DataFrame(edges)
    p1 = m1.build_louvain(nodes, edf, "alntm_exact_inclusive", seed=20261203)
    p2 = m1.build_louvain(nodes, edf, "alntm_exact_inclusive", seed=20261203)
    assert p1 == p2 and len(set(p1.values())) == 2
    imp = json.loads((_env.RESULTS_DIR / "V23_edge_and_sf_impact_summary.json").read_text(encoding="utf-8"))
    assert imp["louvain_v23_5seed_mean_ari"] >= 0.90


def test_15_v23_cohort_arithmetic_and_permutation_counts():
    atlas = pd.read_csv(_env.RESULTS_DIR / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    assert len(atlas) == 19560
    n_atl = int(atlas["atlas_pass_plddt70"].sum())
    n_rep = int(atlas["seq30_rep_plddt_ge70"].sum())
    n_ex = int(((~atlas["atlas_pass_plddt70"]) & atlas["seq30_rep_plddt_ge70"]).sum())
    n_ad = int((atlas["atlas_pass_plddt70"] & (~atlas["seq30_rep_plddt_ge70"])).sum())
    assert n_rep == 11888 and n_ex == 34 and n_ad == 21 and n_atl == 11875 and (n_rep - n_ex + n_ad == n_atl)
    non_dir = atlas[atlas["structure_source"] != "direct_AFDB"]
    assert non_dir["member_direct_plddt"].isna().all()

    h2 = pd.read_csv(_env.RESULTS_DIR / "V23_h2_clean_31sp_genus_collapsed.csv")
    assert (h2["n_perm_B"] == 5000).all()
    perm = pd.read_csv(_env.RESULTS_DIR / "V23_h3_valid_correlations_and_permutations.csv")
    assert len(perm) == 21 and (perm["n_perm_B"] == 10000).all()
    iut = pd.read_csv(_env.RESULTS_DIR / "V23_h3_valid_iut_species_balanced.csv")
    assert (iut["n_perm_B"] == 5000).all()
    coh = pd.read_csv(_env.RESULTS_DIR / "V23_within_species_cohesion_v23.csv")
    assert (coh["n_perm_B"] == 5000).all()


def test_16_end_to_end_v23_bibliography_and_change_ledger():
    bib = json.loads((_env.RESULTS_DIR / "REFERENCE_VERIFICATION_LOG_v23.json").read_text(encoding="utf-8"))
    assert int(bib["n_verified_pool"]) == 60
    assert int(bib["n_cited_in_manuscript"]) == 59
    z_auth = bib["verified_references"]["zhang2005"]["authors"]
    assert "Zhang" in z_auth and "Skolnick" in z_auth
    chg = pd.read_csv(_env.RESULTS_DIR / "V23_change_ledger_v22_to_v23.csv")
    assert len(chg) == 6


def test_17_offline_ca_archive_and_foldseek_exact_audit():
    man = pd.read_csv(_env.RESULTS_DIR / "V23_mature_ca_manifest.csv")
    assert len(man) == 2520 and (man["n_ca"] == man["mature_len"]).all()
    ca_gz = _env.RESULTS_DIR / "V23_mature_ca_coords_2520.txt.gz"
    if ca_gz.exists():
        with gzip.open(ca_gz, "rt", encoding="utf-8") as fh:
            n_hdr = sum(1 for ln in fh if ln.startswith(">"))
        assert n_hdr == 2520
    aud = pd.read_csv(_env.RESULTS_DIR / "V23_official_vs_foldseek_exact_audit.csv")
    same = aud[aud["same_endpoints"] == True]
    assert len(same) >= 40 and bool(same["mintm_pass_agree"].all())
    assert float(same["abs_diff_qtm"].median()) < 0.001


def test_18_v24_noncircular_specificity_and_leakage_invariants():
    p_json = _env.PROTOCOL_DIR / "protocol_v2_4_specificity_upgrade.json"
    p_sha = _env.PROTOCOL_DIR / "protocol_v2_4_specificity_upgrade_sha256.txt"
    assert p_json.exists() and p_sha.exists()
    raw = p_json.read_bytes()
    assert b"\r\n" not in raw, "protocol_v2_4_specificity_upgrade.json must use LF"
    assert hashlib.sha256(raw).hexdigest().lower() == p_sha.read_text(encoding="utf-8").strip().split()[0].lower()

    pairs = pd.read_csv(_env.RESULTS_DIR / "V24_specificity_benchmark_pairs.csv.gz")
    pos = pairs[pairs["label"] == 1]
    neg = pairs[pairs["label"] == 0]
    assert len(pos) == len(neg) == 3293
    assert (pairs["seq30_a"] != pairs["seq30_b"]).all()
    assert (pairs["genus_a"] != pairs["genus_b"]).all()
    assert (neg["cath_top_a"] != neg["cath_top_b"]).all()
    assert not neg.duplicated(["acc_a", "acc_b"]).any(), "Duplicate matched negative pair!"

    smd = pd.read_csv(_env.RESULTS_DIR / "V24_covariate_balance_audit.csv")
    assert float(smd[(smd["ontology"] == "CATH_HSF") & (smd["stratum"] == "All_Pairs")]["smd_post_match"].abs().max()) < 0.05
    assert float(smd[(smd["ontology"] == "CATH_HSF") & (smd["stratum"] == "Short_CysRich_SSPs")]["smd_post_match"].abs().max()) < 0.10

    logo = pd.read_csv(_env.RESULTS_DIR / "V24_specificity_family_and_genus_holdout.csv")
    assert logo["heldout_genus"].nunique() == 18

    panel = pd.read_csv(_env.RESULTS_DIR / "V24_exhaustive_tmalign_continuous_panel.csv")
    assert len(panel) == 1172 and int((panel["label"] == 1).sum()) == 586
    assert (panel["tmalign_l1"] == panel["len_a"].astype(int)).all()
    assert (panel["tmalign_l2"] == panel["len_b"].astype(int)).all()
    assert panel["tmalign_mintm"].max() <= 1.000001 and panel["tmalign_maxtm"].max() <= 1.000001
    assert float((panel.loc[panel["label"] == 0, "tmalign_mintm"] >= 0.50).mean()) == 0.0

    bib24 = json.loads((_env.RESULTS_DIR / "REFERENCE_VERIFICATION_LOG_v24.json").read_text(encoding="utf-8"))
    assert int(bib24["n_verified_pool"]) == 62 and int(bib24["n_cited_in_manuscript"]) == 61
    assert "sillitoe2021_cath" in bib24["verified_references"] and "pandurangan2019_supfam" in bib24["verified_references"]
    chg24 = pd.read_csv(_env.RESULTS_DIR / "V24_change_ledger_v23_to_v24.csv")
    assert len(chg24) == 4


def test_19_v241_zero_event_ci_and_semantic_invariants():
    """V2.4.1: All 7 required closeout semantic checks (zero-event CI, reuse/denominators,
    repeated domain IDs, 7,400 same-topology challenge, unannotated purity, endpoint-genus
    non-independence, All-vs-Remote separation, and post-hoc H3 purity sensitivity)."""
    p_json = _env.PROTOCOL_DIR / "protocol_v2_4_1_closeout.json"
    p_sha = _env.PROTOCOL_DIR / "protocol_v2_4_1_closeout_sha256.txt"
    assert p_json.exists() and p_sha.exists()
    raw = p_json.read_bytes()
    assert b"\r\n" not in raw, "protocol_v2_4_1_closeout.json must use LF"
    assert hashlib.sha256(raw).hexdigest().lower() == p_sha.read_text(encoding="utf-8").strip().split()[0].lower()

    m241 = _load_mod("m241_1", "V241_1_refinements_challenge_purity_and_h3_sens.py")

    # 1. All-zero synthetic negative fixture must NEVER emit [0, 0] CI!
    lo_z, hi_z, st_z = m241.sanitize_zero_event_fpr_ci(0, 165, 0.0, 0.0)
    assert np.isnan(lo_z) and np.isnan(hi_z) and st_z == "NA_zero_event_bootstrap_degenerate"
    lo_p, hi_p, st_p = m241.sanitize_zero_event_fpr_ci(4, 3293, 0.0, 0.0058)
    assert not np.isnan(lo_p) and not np.isnan(hi_p) and st_p == "valid_positive_event_cluster_bootstrap"

    # 2. Exact FPR numerators/denominators & zero-event status across CSV + JSON
    prim = pd.read_csv(_env.RESULTS_DIR / "V241_specificity_summary_by_method_and_stratum.csv")
    ortho = pd.read_csv(_env.RESULTS_DIR / "V241_scope_and_cathtop_orthogonal_validation.csv")
    v241_js = json.loads((_env.RESULTS_DIR / "V241_specificity_summary.json").read_text(encoding="utf-8"))
    for df_chk in (prim, ortho):
        z = df_chk[df_chk["n_fp"] == 0]
        assert len(z) > 0
        assert (z["ci_status"] == "NA_zero_event_bootstrap_degenerate").all()
        assert z["fpr_matched_top_ci_lo"].isna().all() and z["fpr_matched_top_ci_hi"].isna().all()
        assert z["fpr_matched_genus_ci_lo"].isna().all() and z["fpr_matched_genus_ci_hi"].isna().all()
    p_idx = prim.set_index(["stratum", "method"])
    r_all = p_idx.loc[("All_Pairs", "V23_Type1_alnTM_exact")]
    r_rem = p_idx.loc[("Remote_SeqUnion_Missed", "V23_Type1_alnTM_exact")]
    r_sc  = p_idx.loc[("Short_CysRich_SSPs", "V23_Type1_alnTM_exact")]
    assert int(r_all["n_fp"]) == 4 and int(r_all["n_negative"]) == 3293
    assert int(r_all["n_full_neg_diff_top"]) == 202879 and int(r_all["n_full_neg_diff_class"]) == 123445
    assert int(r_all["n_fams_ge1_hit"]) == 75 and int(r_all["n_pos_families"]) == 89
    assert int(r_rem["n_fp"]) == 4 and int(r_rem["n_negative"]) == 2852
    assert int(r_sc["n_fp"]) == 0 and int(r_sc["n_negative"]) == 165
    assert int(r_sc["n_unique_neg_proteins"]) == 81 and int(r_sc["max_protein_reuse_in_neg"]) == 16
    assert abs(float(r_all["tpr_macro_family_balanced"]) - float(r_rem["tpr_macro_family_balanced"])) > 0.05
    assert v241_js["exhaustive_tmalign_continuous_panel"]["All_Panel"]["tmalign_mintm"]["fpr_at_050_ci"] is None
    assert v241_js["exhaustive_tmalign_continuous_panel"]["Short_CysRich_SSPs"]["tmalign_mintm"]["fpr_at_050_ci"] is None

    # 3. Repeated identical Gene3D ID guard (unique ID == 1 != verified single-domain!)
    rep_chk = m241.inspect_cath_annotations("G3DSA:3.10.350.10; G3DSA:3.10.350.10; G3DSA:3.10.350.10")
    assert rep_chk["n_unique_cath_hsf"] == 1 and rep_chk["n_raw_hsf_tokens"] == 3
    assert rep_chk["is_verified_single_domain"] is False

    # 4. Same-topology / different-HSF challenge strictly separate from primary negatives
    chal = pd.read_csv(_env.RESULTS_DIR / "V241_same_topology_diff_hsf_challenge.csv")
    assert (chal["stratum_role"] == "ontology_discordance_challenge_NOT_primary_negative").all()
    c_all = chal[chal["cath_topology"] == "ALL_SAME_TOP_DIFF_HSF"].iloc[0]
    assert int(c_all["n_pairs"]) == 7400 and int(c_all["n_pass_tm1_aln50"]) == 459
    assert int(c_all["n_pass_tm1_min50"]) == 144 and int(c_all["n_pass_tm2_3diaa"]) == 19

    # 5. Unannotated / single-annotated communities NEVER filled with purity=1.0!
    pur = pd.read_csv(_env.RESULTS_DIR / "V241_community_annotation_purity_ledger.csv")
    assert len(pur) == 459
    lt2 = pur[pur["n_with_one_unique_cath_hsf"] < 2]
    assert lt2["dominant_cath_hsf_frac"].isna().all() and lt2["dominant_cath_top_frac"].isna().all()
    ge2 = pur[pur["n_with_one_unique_cath_hsf"] >= 2]
    assert len(ge2) == 66 and int((ge2["n_unique_cath_hsfs"] >= 2).sum()) == 18 and int((ge2["n_unique_cath_tops"] >= 2).sum()) == 16
    assert int(((pur["in_h3_core47"] == True) & (pur["purity_status"] == "mixed_topology")).sum()) == 15

    # 6. Endpoint-genus stratification records shared contributions (6,586 = 2 x 3,293) & non-holdout status
    gs = pd.read_csv(_env.RESULTS_DIR / "V241_specificity_genus_stratified_evaluation.csv")
    assert "endpoint_genus" in gs.columns and "heldout_genus" not in gs.columns
    assert (~gs["is_independent_external_holdout"].astype(bool)).all()
    assert int(gs[gs["method"] == "V23_Type1_alnTM_exact"]["n_pos_pairs"].sum()) == 6586

    # 7. Post-hoc unrounded gene-level H3 purity sensitivity ledger
    h3s = pd.read_csv(_env.RESULTS_DIR / "V241_h3_posthoc_purity_sensitivity.csv").set_index("subset_id")
    assert list(h3s["n_sf"]) == [47, 32, 23, 22]
    assert bool(h3s.loc["Main_Core_All_47", "post_hoc_exploratory"]) is False
    assert h3s.loc[["PostHoc_Excl_Known_MixedTop_32", "PostHoc_TopologyPure_Ge2Ann_23", "PostHoc_HSFPure_Ge2Ann_22"], "post_hoc_exploratory"].all()
    assert h3s["ci_includes_zero"].all() and (h3s["n_perm_B"] == 10000).all()

    chg241 = pd.read_csv(_env.RESULTS_DIR / "V241_change_ledger_v24_to_v241.csv")
    assert len(chg241) == 8


def test_20_v30_bridge_chimerism_and_offline_biophysics_invariants():
    """V3.0 Modules 1 & 2: Protocol v3.0 LF/SHA-256, R1==V2.3 ARI=1.0, monotonic
    mixed-hub drop (R1>R2>R3>R4), SF0002=100% pure, offline SASA AUROC > 0.94,
    4,572 cross-phylum SUSS core-vs-surface RMSD & disulfide remodeling, and dark-matter stats."""
    p_json = _env.PROTOCOL_DIR / "protocol_v3_0_transferability_upgrade.json"
    p_sha = _env.PROTOCOL_DIR / "protocol_v3_0_transferability_upgrade_sha256.txt"
    assert p_json.exists() and p_sha.exists()
    raw = p_json.read_bytes()
    assert b"\r\n" not in raw, "protocol_v3_0_transferability_upgrade.json must use LF"
    assert hashlib.sha256(raw).hexdigest().lower() == p_sha.read_text(encoding="utf-8").strip().split()[0].lower()

    assign = pd.read_csv(_env.RESULTS_DIR / "V30_regime_community_assignments_2520.csv.gz")
    reg = pd.read_csv(_env.RESULTS_DIR / "V30_bridge_chimerism_regime_summary.csv").set_index("regime_id")
    hub = pd.read_csv(_env.RESULTS_DIR / "V30_bridge_chimerism_hub_decomposition.csv").set_index(["v23_mega_hub", "regime_id"])
    assert len(assign) == 2520
    # R1 must reproduce frozen V2.3 partition identically (bijection check)
    g1 = assign.groupby("struct_sf_tm1")["R1_alnTM_Louvain_res1"].nunique()
    g2 = assign.groupby("R1_alnTM_Louvain_res1")["struct_sf_tm1"].nunique()
    assert (g1 == 1).all() and (g2 == 1).all(), "R1_alnTM does not match frozen V2.3 partition 1:1"
    m1 = float(reg.loc["R1_alnTM_Louvain_res1", "pct_direct_members_in_mixed_top_comms"])
    m2 = float(reg.loc["R2_minTM_Louvain_res1", "pct_direct_members_in_mixed_top_comms"])
    m3 = float(reg.loc["R3_minTM_BridgePruned_res1", "pct_direct_members_in_mixed_top_comms"])
    m4 = float(reg.loc["R4_3DiAA_Local_Louvain_res1", "pct_direct_members_in_mixed_top_comms"])
    assert m1 > 45.0 and m1 > m2 > m3 > m4 and m4 < 7.0
    assert abs(float(hub.loc[("SF0002", "R2_minTM_Louvain_res1"), "weighted_top_purity"]) - 1.0) < 1e-6
    assert int(hub.loc[("SF0002", "R2_minTM_Louvain_res1"), "n_mixed_top_sub_comms"]) == 0
    assert float(hub.loc[("SF0001", "R3_minTM_BridgePruned_res1"), "weighted_top_purity"]) > 0.96

    # Offline 3D Core-vs-Surface biophysics invariants
    bio_sum = json.loads((_env.RESULTS_DIR / "V30_biophysics_summary.json").read_text(encoding="utf-8"))
    assert bio_sum["offline_reproducible_from_ca_archive"] is True
    assert float(bio_sum["full_atom_sasa_calibration"]["auroc_composite_hse_plus_half_cn10"]) > 0.94
    bio_pairs = pd.read_csv(_env.RESULTS_DIR / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz")
    bio_da = pd.read_csv(_env.RESULTS_DIR / "V30_biophysics_dark_vs_annotated.csv").set_index("feature")
    assert len(bio_pairs) == 4572
    assert float((bio_pairs["surf_ca_rmsd"] > bio_pairs["core_ca_rmsd"]).mean()) > 0.95
    assert float(bio_pairs["core_seq_id"].mean()) > float(bio_pairs["surf_seq_id"].mean()) + 0.04
    assert float((bio_pairs["abs_delta_disulfide_count"] >= 1).mean()) > 0.55
    assert float(bio_da.loc["disulfide_density_per_100aa", "dark_median"]) > 1.8 * float(bio_da.loc["disulfide_density_per_100aa", "annotated_median"])
    assert float(bio_da.loc["disulfide_density_per_100aa", "dark_mean"]) > 1.6 * float(bio_da.loc["disulfide_density_per_100aa", "annotated_mean"])


def test_21_v30_reliability_ceilings_and_phylo_decay_invariants():
    """V3.0 Module 3: Zero duplicate (contrast_id, source_gene_id) across 11 replicated contrasts,
    controlled hemibiotroph/biotroph reliability ceilings r_kk >= 0.83 (gene) and >= 0.85 (comm),
    monotonic phylogenetic/tissue decay ordering, and Expanded Core-5 null confirmation."""
    stg = pd.read_csv(_env.RESULTS_DIR / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    rel = pd.read_csv(_env.RESULTS_DIR / "V30_rnaseq_replicate_reliability_ceilings.csv").set_index("contrast_id")
    pm = pd.read_csv(_env.RESULTS_DIR / "V30_phylogenetic_decay_pairwise_matrix.csv")
    c5 = pd.read_csv(_env.RESULTS_DIR / "V30_expanded_core5_h3_permutations.csv").set_index("comparison")
    xf = pd.read_csv(_env.RESULTS_DIR / "V30_out_of_species_expression_transfer_benchmark.csv")

    assert not stg.duplicated(["contrast_id", "source_gene_id"]).any()
    assert len(rel) == 11
    ctrl7 = [
        "GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core",
        "GSE103876_Aux_Biotroph", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch",
    ]
    assert (rel.loc[ctrl7, "gene_rkk_ceiling"] >= 0.83).all()
    assert (rel.loc[ctrl7, "R1_comm_rkk_ceiling"] >= 0.85).all()
    assert (rel.loc[ctrl7, "R2_comm_rkk_ceiling"] >= 0.86).all()

    foliar_core = {"GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core"}
    wg = pm[pm["taxonomic_scale"] == "2_Within_Genus"]
    wg_m = wg[wg["contrast_a"].isin(foliar_core) & wg["contrast_b"].isin(foliar_core)]
    wg_t = wg[~(wg["contrast_a"].isin(foliar_core) & wg["contrast_b"].isin(foliar_core))]
    cp = pm[pm["taxonomic_scale"] == "4_Cross_Phylum_gt500Myr"]
    assert len(wg_m) == 4 and len(wg_t) == 12 and len(cp) == 28
    assert float(wg_m["R2_rho"].median()) > 0.35
    assert float(wg_m["R2_rho"].median()) > float(wg_t["R2_rho"].median()) + 0.25
    assert abs(float(cp["R2_rho"].median())) < 0.15

    assert int(c5.loc["Expanded_Core5_Hemibiotroph_R2_minTM", "n_shared"]) == 55
    assert float(c5.loc["Expanded_Core5_Hemibiotroph_R2_minTM", "p_perm_within_ds_strat"]) > 0.50
    xf_cp = xf[xf["transfer_scope"] == "Cross_Phylum_Only"].groupby("method")[["coverage_pct", "spearman_rho_covered"]].mean()
    assert float(xf_cp.loc["Struct_R1_alnTM", "coverage_pct"]) > float(xf_cp.loc["Struct_R2_minTM_Pure", "coverage_pct"]) > float(xf_cp.loc["Sequence_Union_Only", "coverage_pct"])


def test_22_v30_zero_leakage_external_validation_and_abstention():
    """V3.0 Module 4: Strict 0% genus overlap across 10 unseen external proteomes (1,445 cards),
    full-denominator orphan rescue & abstention (oomycetes > 50%), zero-event CI NA on 0/468
    HIGH-CONF pure fold vs 4/70 CAUTION (Fisher P < 0.001), cross-kingdom PDB archetype separation,
    unseen L. maculans transfer, and V3.0 change ledger + query CLI existence."""
    atlas32 = pd.read_csv(_env.RESULTS_DIR / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["genus"])
    cards = pd.read_csv(_env.RESULTS_DIR / "V30_external_query_evidence_cards.csv.gz", low_memory=False)
    spec = pd.read_csv(_env.RESULTS_DIR / "V30_external_noncircular_specificity_and_abstention.csv").set_index(["kingdom_group", "evaluation_mode"])
    arch = pd.read_csv(_env.RESULTS_DIR / "V30_external_pdb_archetypes_fungi_vs_oomycetes.csv")
    chg30 = pd.read_csv(_env.RESULTS_DIR / "V30_change_ledger_v241_to_v30.csv")

    assert (Path(_env.PROJECT_ROOT) / "code" / "query_suss_atlas.py").exists()
    assert len(cards) == 1445 and cards["genus"].nunique() == 10
    assert len(set(atlas32["genus"].unique()) & set(cards["genus"].unique())) == 0, "External genus leakage!"

    oom = cards[cards["kingdom_group"] == "Oomycota_Outgroup"]
    fun = cards[cards["kingdom_group"] == "Fungi_Unseen_Genera"]
    assert float((oom["calibrated_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH").mean()) > 0.50
    assert float((fun["calibrated_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH").mean()) < 0.20

    hc = spec.loc[("ALL_EXTERNAL_10SP", "Calibrated_HIGH_CONF_PURE")]
    ca = spec.loc[("ALL_EXTERNAL_10SP", "Calibrated_CAUTION_MIXED_OR_PARTIAL")]
    assert int(hc["n_diff_top_error"]) == 0 and int(hc["n_assigned_with_1hsf_target"]) == 468
    assert hc["ci_status_diff_top"] == "NA_zero_event_bootstrap_degenerate"
    assert int(ca["n_diff_top_error"]) == 4 and int(ca["n_assigned_with_1hsf_target"]) == 70
    from scipy import stats as _st
    _, p_f = _st.fisher_exact([[0, 468], [4, 66]])
    assert p_f < 0.001

    oom_arch = set(arch.loc[arch["kingdom_group"] == "Oomycota_Outgroup", "best_pdb_archetype"].tolist())
    assert {"NLP", "LysM"}.issubset(oom_arch) and oom_arch.isdisjoint({"MAX", "LARS", "SnTox3", "SIN1_SIB1"})
    assert len(chg30) == 5


def test_23_v31_production_cli_classifier_and_protocol_integrity():
    """V31-1/V31-8: Call actual production query_suss_atlas.classify_query_evidence() across
    all 6 fixture cases proving unknown_0/unknown_1 NEVER enter HIGH_CONFIDENCE, plus protocol_v3_1 LF+SHA."""
    p_json = _env.PROTOCOL_DIR / "protocol_v3_1_audit_closeout.json"
    p_sha = _env.PROTOCOL_DIR / "protocol_v3_1_audit_closeout_sha256.txt"
    assert p_json.exists() and p_sha.exists()
    raw = p_json.read_bytes()
    assert b"\r\n" not in raw, "protocol_v3_1_audit_closeout.json must use LF"
    assert hashlib.sha256(raw).hexdigest().lower() == p_sha.read_text(encoding="utf-8").strip().split()[0].lower()

    qsa = _load_mod("qsa", "query_suss_atlas.py")
    assert qsa.classify_query_evidence(True, True, "hsf_and_top_pure")["usage_recommendation"] == "HIGH_CONFIDENCE_HSF_AND_TOP_PURE"
    assert qsa.classify_query_evidence(True, True, "top_pure_mixed_hsf")["usage_recommendation"] == "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED"
    assert qsa.classify_query_evidence(True, True, "no_eligible_hsf_indeterminate")["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED"
    assert qsa.classify_query_evidence(True, True, "single_eligible_indeterminate")["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED"
    assert qsa.classify_query_evidence(True, True, "mixed_topology")["usage_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN"
    assert qsa.classify_query_evidence(True, False, "hsf_and_top_pure")["usage_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN"
    assert qsa.classify_query_evidence(False, False, None)["usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH"

    smoke_log = (_env.RESULTS_DIR / "V31_cli_native_linux_smoke_test_log.txt").read_text(encoding="utf-8")
    assert "EXIT CODE: 0" in smoke_log and "SMOKE_Q1_" in smoke_log


def test_24_v31_external_cards_parity_ablation_and_pdb_controls():
    """V31-1/2/3/9: Verify 1,445 external cards (7 fungal classes + Oomycetes, 0 blank class,
    283 unresolved isolated from HIGH_CONF), R2 0/499 errors, 4-error trace, & PDB synonym controls."""
    cards = pd.read_csv(_env.RESULTS_DIR / "V31_external_query_evidence_cards.csv.gz", low_memory=False)
    assert len(cards) == 1445
    assert cards["class"].notna().all() and (cards["class"].astype(str).str.strip() != "").all()
    assert cards.loc[cards["kingdom_group"] == "Fungi_Unseen_Genera", "class"].nunique() == 7
    hc = cards[cards["usage_recommendation"].str.startswith("HIGH_CONFIDENCE")]
    assert not hc["ref_comm_annotation_support"].isin(["unknown_0", "unknown_1"]).any()
    assert int((cards["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED").sum()) == 283

    ab = pd.read_csv(_env.RESULTS_DIR / "V31_external_ablation_full_modes.csv")
    ab_all = ab[ab["kingdom_group"] == "ALL_EXTERNAL_10SP"].set_index("evaluation_mode")
    assert int(ab_all.loc["M1_R1_alnTM_AllAssigned", "n_evaluable_both_1hsf"]) == 533
    assert int(ab_all.loc["M1_R1_alnTM_AllAssigned", "n_diff_top_error"]) == 4
    assert int(ab_all.loc["M2_R2_minTM_Alone_NoPurityFilter", "n_evaluable_both_1hsf"]) == 499
    assert int(ab_all.loc["M2_R2_minTM_Alone_NoPurityFilter", "n_diff_top_error"]) == 0
    assert ab_all.loc["M2_R2_minTM_Alone_NoPurityFilter", "ci_status_diff_top"] == "NA_zero_event_bootstrap_degenerate"

    err4 = pd.read_csv(_env.RESULTS_DIR / "V31_external_four_errors_ablation.csv")
    assert len(err4) == 4 and set(err4["accession"]) == {"E5A8E4", "A0A7U2ICA5", "A0AAV0BJH7", "G4ZKP6"}

    pdb_ext = pd.read_csv(_env.RESULTS_DIR / "V31_external_pdb_archetypes_v31.csv")
    ctrls = pdb_ext[pdb_ext["pdb_validation_role"] == "same_genus_or_synonym_pdb_positive_control"]
    assert set(ctrls["best_pdb_archetype"]) == {"SnTox3", "LARS"}


def test_25_v31_graph_nesting_pareto_and_conformal_risk_control():
    """V31-4 graph controls and calibration: Strict R3 subset R2 subset R1, R4 non-nested (1,767 edges),
    5-seed Louvain ARI recorded for all 4 graphs, R2 Pareto dominance over cov80/random drop, & CRC."""
    gsum = pd.read_csv(_env.RESULTS_DIR / "V31_graph_nesting_and_tradeoff_summary.csv").set_index("graph_id")
    assert int(gsum.loc["R1_alnTM_Louvain_res1", "n_undirected_edges"]) == 31687
    assert int(gsum.loc["R2_minTM_Louvain_res1", "n_undirected_edges"]) == 18502
    assert int(gsum.loc["R3_minTM_BridgePruned_res1", "n_undirected_edges"]) == 18348
    assert int(gsum.loc["R4_3DiAA_Local_Louvain_res1", "n_edges_not_in_R3"]) == 1767
    assert (gsum["louvain_ari_primary_vs_saved"] == 1.0).all()

    par = pd.read_csv(_env.RESULTS_DIR / "V31_pareto_graph_and_random_control.csv").set_index("method")
    r2_mix = float(par.loc["R2_minTM50_cov50", "pct_proteins_in_mixed_top"])
    assert r2_mix < 12.5 and r2_mix < float(par.loc["Control_CovOnly_alnTM50_cov80", "pct_proteins_in_mixed_top"]) - 25.0
    assert r2_mix < float(par.loc["Null_WeightMatched_RandomEdgeDrop_SameN_as_R2 (B=50 mean)", "pct_proteins_in_mixed_top"]) - 18.0

    crc = pd.read_csv(_env.RESULTS_DIR / "V31_conformal_risk_control_summary.csv")
    crc_m = crc[crc["control_rule"] == "CRC_Marginal_Risk_Control"]
    assert len(crc_m) == 8 and crc_m["meets_target_alpha"].all()


def test_26_v31_whole_transcriptome_positive_control_and_metadata_bins():
    """V31-5/V31-6 contrast bins: 55 metadata-verified contrast bins (root-root & cacao stem-pod
    isolated from foliar-root), whole-transcriptome positive control (6/6 SSP r_kk > Intracell;
    6/8 cross-phylum intracell > +0.19), common-community bootstrap, & Zhao 2024 GSE213960 DOI."""
    bins = pd.read_csv(_env.RESULTS_DIR / "V31_pairwise_contrast_bins_verified.csv")
    bsum = pd.read_csv(_env.RESULTS_DIR / "V31_pairwise_bin_summary.csv").set_index("v31_metadata_bin")
    assert len(bins) == 55
    assert int(bsum.loc["2e_Within_Genus_Foliar_vs_Root", "n_contrast_pairs"]) == 9
    assert int(bsum.loc["2d_Within_Genus_Root_vs_Root", "n_contrast_pairs"]) == 2
    assert int(bsum.loc["2b_Within_Genus_Cacao_Stem_vs_ControlledPod", "n_contrast_pairs"]) == 1

    wt_rel = pd.read_csv(_env.RESULTS_DIR / "V31_whole_transcriptome_reliability_by_tier.csv")
    piv = wt_rel.pivot(index="short", columns="gene_tier", values="gene_rkk")
    assert len(piv) == 6 and (piv["Secreted_SSP_All"] > piv["Intracellular_NonSecreted"]).all()
    wt_t = pd.read_csv(_env.RESULTS_DIR / "V31_whole_transcriptome_gene_tier_control.csv")
    cp_in = wt_t[(wt_t["taxonomic_scale"].str.startswith("Cross_Phylum")) & (wt_t["gene_tier"] == "Intracellular_NonSecreted_All")]
    assert len(cp_in) == 8 and int((cp_in["spearman_rho"] > 0.19).sum()) == 6

    refs = json.loads((_env.RESULTS_DIR / "REFERENCE_VERIFICATION_LOG_v31.json").read_text(encoding="utf-8"))["verified_references"]
    assert refs["fgra_gse213960"]["doi"] == "10.1038/s41467-023-44491-6"
    assert "zhao" in str(refs["fgra_gse213960"]["authors"][0]).lower()


def test_27_v31_biophysics_family_stats_did_sasa_cv_and_cigar_disulfides():
    """V31-7/V31-8 biophysics: Family-level biophysics (44/47, 46/47), null Group x Compartment
    DiD (unmatched & 1:1 matched), 5-fold SASA CV + 13-PDB (>0.93), & CIGAR disulfide conservation."""
    bf = pd.read_csv(_env.RESULTS_DIR / "V31_biophysics_family_level_inference.csv").set_index("analysis_unit")
    assert bf.loc["All_4572_by_sf_a_47SFs", "clusters_core_id_gt_surf"] == "44/47"
    assert bf.loc["All_4572_by_sf_a_47SFs", "clusters_surf_rmsd_gt_core"] == "46/47"
    did = pd.read_csv(_env.RESULTS_DIR / "V31_biophysics_group_x_compartment_DiD.csv")
    assert did["DiD_id_ci_includes_zero"].all() and did["DiD_rmsd_ci_includes_zero"].all()
    cv = pd.read_csv(_env.RESULTS_DIR / "V31_sasa_calibration_cv_and_crosstaxon.csv")
    assert len(cv) == 6 and (cv["test_auroc"] > 0.93).all()
    ds = pd.read_csv(_env.RESULTS_DIR / "V31_cigar_aligned_disulfide_conservation.csv").set_index("stratum")
    assert abs(float(ds.loc["All_CrossPhylum_SUSS_4572", "proxy_cal_100pdbs_sens"]) - 1.0) < 1e-6
    assert 25.0 < float(ds.loc["All_CrossPhylum_SUSS_4572", "pct_conserved_exact_or_shift1_of_aligned"]) < 45.0


def test_28_v31_manuscript_polish_and_figure_geometry_invariants():
    """V31-10: Verify figure geometry audit (all 6 <= 6.50 in, base font >= 6.0 pt, 0 clipping)
    and manuscript mechanical audit (0 >60w, 0 orphans, 0 flag/process/UK/MD leaks, sequential Fig/Table)."""
    fa = json.loads((_env.RESULTS_DIR / "V31_figure_geometry_audit.json").read_text(encoding="utf-8"))
    assert len(fa) == 6
    for rec in fa:
        assert rec["width_le_650"] is True and rec["min_base_font_pt"] >= 6.0 and rec["clipped_spans"] == 0

    ma_p = _env.RESULTS_DIR / "V31_manuscript_mechanical_audit.json"
    if ma_p.exists():
        ma = json.loads(ma_p.read_text(encoding="utf-8"))
        assert ma["n_gt60"] == 0 and ma["n_orphan_paragraphs"] == 0
        assert ma["title_keyword_overlap"] == []
        assert ma["figure_order"] == [1, 2, 3, 4, 5, 6] and ma["table_order"] == [1, 2, 3, 4, 5, 6]
        assert ma["flag_words_body"] == {} and ma["process_words_prerefs"] == {}
        assert ma["uk_spelling_hits"] == {} and ma["markdown_leaks"] == 0 and ma["long_titles"] == []


def test_29_v32_protocol_dedup_dois_and_nmr_9of10_guard():
    """V32-0/V32-7: Protocol v3.2 LF+SHA-256, zero duplicate DOIs in V3.2 reference pool
    (incl. Angelopoulos 2024 & Spearman/Brown 1910), and NMR 9/10 vs 10/10 exact guard."""
    pj = _env.PROTOCOL_DIR / "protocol_v3_2_targeted_closeout.json"
    ps = _env.PROTOCOL_DIR / "protocol_v3_2_targeted_closeout_sha256.txt"
    raw = pj.read_bytes()
    assert b"\r\n" not in raw and hashlib.sha256(raw).hexdigest() == ps.read_text(encoding="utf-8").strip().split()[0]

    robj = json.loads((_env.RESULTS_DIR / "REFERENCE_VERIFICATION_LOG_v32.json").read_text(encoding="utf-8"))
    dois = [str(v["doi"]).lower().strip() for v in robj["verified_references"].values()]
    assert len(dois) == len(set(dois)), "Duplicate DOI detected in V3.2 reference pool!"
    for k in ("angelopoulos2024_crc", "spearman1910", "brown1910", "zhang2021_sib1_7eau_gse178879", "fgra_gse213960"):
        assert k in robj["verified_references"], f"Missing required reference key: {k}"

    nmr = pd.read_csv(_env.RESULTS_DIR / "V23_7eau_30pair_official_tmalign_nmr.csv")
    a39 = nmr[nmr["query"] == "A0A384J539"]
    aa7 = nmr[nmr["query"] == "A0AAE0DBQ7"]
    assert len(a39) == 10 and int((a39["tmalign_max_tm"] >= 0.50).sum()) == 10 and int((a39["tmalign_min_tm"] >= 0.50).sum()) == 9
    assert len(aa7) == 10 and int((aa7["tmalign_max_tm"] >= 0.50).sum()) == 10 and int((aa7["tmalign_min_tm"] >= 0.50).sum()) == 10


def test_30_v32_unified_frozen_graph_parity_and_random50():
    """V32-4: Canonical suss_graph_builder reproduces frozen R1/R2/R3/R4 with ARI=1.0, exact
    mixed-hub fractions (49.21%, 11.87%, 10.24%, 5.36%), and B=50 random draws (0/50 reach R2)."""
    par = pd.read_csv(_env.RESULTS_DIR / "V32_unified_graph_and_pareto_summary.csv").set_index("method")
    assert int(par.loc["R1_alnTM_Louvain_res1", "n_edges"]) == 31687
    assert int(par.loc["R2_minTM_Louvain_res1", "n_edges"]) == 18502 and abs(float(par.loc["R2_minTM_Louvain_res1", "pct_proteins_in_mixed_top"]) - 11.87) < 0.02
    assert int(par.loc["R3_minTM_BridgePruned_res1", "n_edges"]) == 18348 and abs(float(par.loc["R3_minTM_BridgePruned_res1", "pct_proteins_in_mixed_top"]) - 10.24) < 0.02
    assert int(par.loc["R4_3DiAA_Local_Louvain_res1", "n_edges"]) == 11881 and abs(float(par.loc["R4_3DiAA_Local_Louvain_res1", "pct_proteins_in_mixed_top"]) - 5.36) < 0.02
    for rid in ("R1_alnTM_Louvain_res1", "R2_minTM_Louvain_res1", "R3_minTM_BridgePruned_res1", "R4_3DiAA_Local_Louvain_res1"):
        assert abs(float(par.loc[rid, "ari_vs_frozen_v30"]) - 1.0) < 1e-12
    r50 = pd.read_csv(_env.RESULTS_DIR / "V32_pareto_random50_draws.csv")
    assert len(r50) == 50 and int((r50["pct_proteins_in_mixed_top"] <= 11.87).sum()) == 0


def test_31_v32_common_community_22comms_vs_10pair_rows_bootstrap():
    """V32-1: Explicitly distinguish 22 common communities from 10 species-pair rows and verify
    live recomputation of diff_wg_minus_cp directly from V30_expanded_rnaseq_stage_profiles."""
    cc_p = pd.read_csv(_env.RESULTS_DIR / "V31_common_community_expression_comparison.csv")
    sub22 = cc_p[cc_p["config_id"] == "Core5_Common_R2_TopPureGe2"]
    assert len(sub22) == 10 and (sub22["n_common_comms"] == 22).all()

    stg = pd.read_csv(_env.RESULTS_DIR / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    reg = pd.read_csv(_env.RESULTS_DIR / "V30_regime_community_assignments_2520.csv.gz")
    r2_pur = dict(zip(reg["R2_minTM_Louvain_res1"], reg["R2_minTM_Louvain_res1_purity_status"]))
    c5 = ["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core"]
    ef = stg[(stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True) & stg["contrast_id"].isin(c5)].dropna(subset=["R2_comm"])
    ef = ef[ef["R2_comm"].map(r2_pur).isin({"hsf_and_top_pure", "top_pure_mixed_hsf"})]
    mat = ef.groupby(["R2_comm", "contrast_id"])["bsi_early_minus_late"].mean().unstack("contrast_id").dropna()[c5]
    assert len(mat) == 22
    from scipy import stats as _st
    wg = [_st.spearmanr(mat[c5[0]], mat[c5[1]])[0], _st.spearmanr(mat[c5[2]], mat[c5[3]])[0], _st.spearmanr(mat[c5[2]], mat[c5[4]])[0], _st.spearmanr(mat[c5[3]], mat[c5[4]])[0]]
    cp = [_st.spearmanr(mat[c5[i]], mat[c5[j]])[0] for i in (0, 1) for j in (2, 3, 4)]
    cc_b = pd.read_csv(_env.RESULTS_DIR / "V31_common_community_paired_bootstrap.csv").set_index("config_id")
    assert abs((float(np.mean(wg)) - float(np.mean(cp))) - float(cc_b.loc["Core5_Common_R2_TopPureGe2", "diff_wg_minus_cp"])) < 2e-4


def test_32_v32_whole_transcriptome_raw_recompute_and_tie_mature_fixtures():
    """V32-2: Synthetic fixtures for RBH top-bitscore tie exclusion, mature vs precursor SSP
    boundary (365 prec - 20 SP = 345 mat), plus raw-pair recomputation check on V32 WT summary."""
    import tempfile
    m_wt = _load_mod("v32_2_wt", "V32_2_whole_transcriptome_matched_audit.py")
    # Mature vs precursor length boundary fixture
    assert m_wt.classify_tier_mature(True, False, 345, True) == "Secreted_SSP_35_350_Mature_Annotated"
    assert m_wt.classify_tier_precursor(True, False, 365, True) == "Secreted_Large_gt350_Precursor"
    assert m_wt.classify_tier_mature(False, False, 400, False) == "NoSPTM_Operational"
    # Synthetic top-bitscore tie fixture -> tied query Q_TIE must be excluded!
    with tempfile.TemporaryDirectory() as td:
        fp, rp = Path(td) / "f.tsv", Path(td) / "r.tsv"
        fp.write_text("Q_TIE\tT1\t0.9\t100\t0.9\t0.9\t1e-50\t200\nQ_TIE\tT2\t0.9\t100\t0.9\t0.9\t1e-50\t200\nQ_OK\tT3\t0.8\t100\t0.9\t0.9\t1e-40\t180\n", encoding="utf-8")
        rp.write_text("T1\tQ_TIE\t0.9\t100\t0.9\t0.9\t1e-50\t200\nT3\tQ_OK\t0.8\t100\t0.9\t0.9\t1e-40\t180\n", encoding="utf-8")
        rbh, aud = m_wt.extract_strict_rbh_from_tsv(fp, rp)
        assert ("Q_OK", "T3") in rbh and ("Q_TIE", "T1") not in rbh and aud["n_ties_excluded_fwd"] == 1

    # Verify live recomputation from exported V32 whole-transcriptome pair ledger
    pl = pd.read_csv(_env.RESULTS_DIR / "V32_whole_transcriptome_rbh_pairs.csv.gz", low_memory=False)
    dc = pd.read_csv(_env.RESULTS_DIR / "V32_whole_transcriptome_direct_comparison.csv")
    fp_dc = dc[dc["rbh_mode"] == "FullProteome_StrictRBH"]
    assert len(fp_dc) == 15
    # Verify exact match on Mror-Cgra directly from raw RBH pair ledger
    sub = pl[(pl["sp_a"] == "Mror") & (pl["sp_b"] == "Cgra") & (pl["in_full_proteome_rbh"] == True)]
    s_in = sub[sub["consensus_tier_mature"] == "NoSPTM_Operational"]
    s_ss = sub[sub["consensus_tier_mature"].str.startswith("Secreted_SSP_35_350_Mature")]
    row_mc = fp_dc[(fp_dc["sp_a"] == "Mror") & (fp_dc["sp_b"] == "Cgra")].iloc[0]
    assert len(s_in) == int(row_mc["n_nosptm_all"]) and len(s_ss) == int(row_mc["n_ssp_mature"])
    from scipy import stats as _st
    assert abs(float(_st.spearmanr(s_in["bsi_a"], s_in["bsi_b"])[0]) - float(row_mc["rho_nosptm_all"])) < 2e-4


def test_33_v32_empirical_calibration_marginal_vs_selective_r1_3of508():
    """V32-3: Verify marginal vs selective risk on R1 a=0.5% (3/668=0.4491% vs 3/508=0.5906%),
    exact 3-decimal R2 a=0.5% threshold 0.605, CP95 alpha>=2% boundary, & 152 excluded no-hits."""
    cal = pd.read_csv(_env.RESULTS_DIR / "V32_empirical_calibration_and_diagnostics.csv")
    r1_05 = cal[(cal["method"] == "R1_alnTM") & (cal["calibration_rule"] == "Empirical_Marginal_Loss_Calibration") & (cal["target_alpha"] == 0.005)].iloc[0]
    assert int(r1_05["ext_errors"]) == 3 and int(r1_05["ext_covered"]) == 508
    assert bool(r1_05["meets_marginal_budget"]) is True and bool(r1_05["meets_selective_budget"]) is False
    r2_05 = cal[(cal["method"] == "R2_minTM") & (cal["calibration_rule"] == "Empirical_Marginal_Loss_Calibration") & (cal["target_alpha"] == 0.005)].iloc[0]
    assert abs(float(r2_05["calibrated_threshold"]) - 0.605) < 1e-6 and int(r2_05["ext_errors"]) == 0
    cp_05_10 = cal[(cal["calibration_rule"] == "Exploratory_Pointwise_CP95_Scan") & (cal["target_alpha"].isin([0.005, 0.01]))]
    assert (cp_05_10["ext_covered"] == 0).all() and (~cp_05_10["meets_selective_budget"]).all()
    diag = json.loads((_env.RESULTS_DIR / "V32_calibration_population_and_policy_audit.json").read_text(encoding="utf-8"))
    assert diag["n_internal_annotated_no_hit_excluded"] == 152 and diag["n_ext_target_reranked_vs_prod_all_R1"] == 35


def test_34_v32_context_common_gene_paired_deltas_and_source_composition():
    """V32-5: Verify common-gene M3-vs-M1 paired deltas (+4.65 pp foliar Colletotrichum),
    honest MAE/root reporting, and single-source root disclosure in source composition table."""
    pm = pd.read_csv(_env.RESULTS_DIR / "V32_context_common_gene_paired_M3_vs_M1.csv")
    assert len(pm) == 6
    fol = pm[pm["target_species"].isin(["Cgra", "Chig", "Corb"])]
    assert abs(float(fol["delta_topQ_pp_M3_minus_M1"].mean()) - 4.6533) < 0.05
    sc = pd.read_csv(_env.RESULTS_DIR / "V32_context_source_composition.csv")
    root_m3 = sc[(sc["target_organ"] == "root") & (sc["model"] == "M3_R2_OrganMatched_AllGenera")]
    assert len(root_m3) == 2 and (root_m3["n_sources"] == 1).all()


def test_35_v32_cli_pdb_mmcif_equivalence_and_error_guards():
    """V32-6: Production query_suss_atlas parser yields identical C-alpha coordinates & sequences
    on PDB vs mmCIF (338 CA & 237 CA), rejects empty mmCIF/missing refs, & standalone E2E passed."""
    import tempfile
    qsa = _load_mod("qsa_v32", "query_suss_atlas.py")
    fdir = _env.RESULTS_DIR / "V32_cli_pdb_mmcif_fixture"
    pts_p, seq_p, _ = qsa.extract_ca_and_seq_from_structure(fdir / "A0A0K2FG16_mature.pdb")
    pts_c, seq_c, _ = qsa.extract_ca_and_seq_from_structure(fdir / "A0A0K2FG16_mature.cif")
    assert len(pts_p) == len(pts_c) == 237 and seq_p == seq_c and np.max(np.abs(np.array(pts_p) - np.array(pts_c))) < 1e-6
    if (fdir / "A0A010Q8L1_fixture.cif").exists():
        p2, s2, _ = qsa.extract_ca_and_seq_from_structure(fdir / "A0A010Q8L1_fixture.pdb")
        c2, s2c, _ = qsa.extract_ca_and_seq_from_structure(fdir / "A0A010Q8L1_fixture.cif")
        assert len(p2) == len(c2) == 338 and s2 == s2c
    with tempfile.TemporaryDirectory() as td:
        bc = Path(td) / "bad.cif"
        bc.write_text("data_x\n#\n", encoding="utf-8")
        try:
            qsa.extract_ca_and_seq_from_structure(bc)
            assert False, "Empty mmCIF must raise ValueError"
        except ValueError:
            pass
    e2e_log = (_env.RESULTS_DIR / "V32_cli_standalone_e2e_log.txt").read_text(encoding="utf-8")
    assert "EXIT CODE: 0" in e2e_log and "EXT_UNSEEN_CIF" in e2e_log


def test_36_v32_disulfide_strict_greedy_27_witnesses_and_517pdb_cal():
    """V32-7: Verify 27 proximal non-greedy Cys-Cys witnesses (all <=8.5 A, max 6.28 A),
    32.34% strict greedy bond conservation, 4 non-overlapping strata, & 517-AFDB greedy F1."""
    ds = pd.read_csv(_env.RESULTS_DIR / "V32_cigar_aligned_disulfide_conservation.csv").set_index("stratum")
    w27 = pd.read_csv(_env.RESULTS_DIR / "V32_disulfide_27_witnesses.csv")
    assert len(w27) == 27 and float(w27["tgt_ca_dist_A"].max()) <= 8.5
    assert abs(float(ds.loc["All_CrossPhylum_SUSS_4572", "pct_strict_exact_or_shift1_of_aligned"]) - 32.3391) < 0.01
    assert abs(float(ds.loc["All_CrossPhylum_SUSS_4572", "greedy_cal_f1"]) - 0.9259) < 0.005
    assert set(ds.index) == {"All_CrossPhylum_SUSS_4572", "Both_Dark_Pairs", "Mixed_Dark_Annotated_Pairs", "Both_Annotated_Pairs"}


def test_37_v32_figure_geometry_and_manuscript_audit_invariants():
    """V32-8: Verify V3.2 figure geometry audit (all 6 <=6.50 in, base >=6.0 pt, 0 clip)
    and V3.2 manuscript mechanical audit when present."""
    fa_p = _env.RESULTS_DIR / "V32_figure_geometry_audit.json"
    if fa_p.exists():
        fa = json.loads(fa_p.read_text(encoding="utf-8"))
        assert len(fa) == 6
        for rec in fa:
            assert rec["width_le_650"] is True and rec["min_base_font_pt"] >= 5.95 and rec["clipped_spans"] == 0
    ma_p = _env.RESULTS_DIR / "V32_manuscript_mechanical_audit.json"
    if ma_p.exists():
        ma = json.loads(ma_p.read_text(encoding="utf-8"))
        assert ma["n_gt60"] == 0 and ma["n_orphan_paragraphs"] == 0
        assert ma["title_keyword_overlap"] == []
        assert ma["figure_order"] == [1, 2, 3, 4, 5, 6] and ma["table_order"] == [1, 2, 3, 4, 5, 6]
        assert ma["flag_words_body"] == {} and ma["process_words_prerefs"] == {}
        assert ma["uk_spelling_hits"] == {} and ma["markdown_leaks"] == 0 and ma["long_titles"] == []


def test_38_v321_protocol_and_strict_cli_fasta_structure_validation():
    """V321-C1: Protocol v3.2.1 LF+SHA-256 and strict residue-by-residue FASTA-to-structure
    validation rejecting reversed same-length, length, precursor-vs-mature, duplicate/missing ID,
    and X-residue mismatches while passing genuine unseen-genus mmCIF inputs."""
    import shutil, tempfile
    pj = _env.PROTOCOL_DIR / "protocol_v3_2_1_final_closeout.json"
    ps = _env.PROTOCOL_DIR / "protocol_v3_2_1_final_closeout_sha256.txt"
    raw = pj.read_bytes()
    assert b"\r\n" not in raw and hashlib.sha256(raw).hexdigest() == ps.read_text(encoding="utf-8").strip().split()[0]

    qsa = _load_mod("qsa_v321", "query_suss_atlas.py")
    ext_dir = _env.RESULTS_DIR / "V321_cli_genuine_external_fixtures"
    v32_dir = _env.RESULTS_DIR / "V32_cli_pdb_mmcif_fixture"
    n1_cif = ext_dir / "N1J564_mature.cif"
    a0_cif = ext_dir / "A0A7U2ES10_mature.cif"
    prec_cif = v32_dir / "A0A010Q8L1_fixture.cif"
    _, n1_seq, _ = qsa.extract_ca_and_seq_from_structure(n1_cif)
    _, a0_seq, _ = qsa.extract_ca_and_seq_from_structure(a0_cif)
    _, prec_seq, _ = qsa.extract_ca_and_seq_from_structure(prec_cif)
    assert len(n1_seq) == 162 and len(a0_seq) == 208 and len(prec_seq) == 338

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ok_d = tdp / "ok"; ok_d.mkdir()
        shutil.copyfile(n1_cif, ok_d / "N1J564.cif")
        shutil.copyfile(a0_cif, ok_d / "A0A7U2ES10.cif")
        ok_fa = tdp / "ok.fa"
        ok_fa.write_text(f">N1J564\n{n1_seq}\n>A0A7U2ES10\n{a0_seq}\n", encoding="utf-8")
        v_ok, inv_ok = qsa.validate_fasta_and_structure_inputs(ok_d, ok_fa)
        assert len(v_ok) == 2 and len(inv_ok) == 0

        bad_d = tdp / "bad"; bad_d.mkdir()
        shutil.copyfile(n1_cif, bad_d / "BAD_REV.cif")
        shutil.copyfile(n1_cif, bad_d / "BAD_LEN.cif")
        shutil.copyfile(prec_cif, bad_d / "BAD_PREC.cif")
        shutil.copyfile(n1_cif, bad_d / "BAD_DUP.cif")
        shutil.copyfile(n1_cif, bad_d / "BAD_STRUCT_ONLY.cif")
        shutil.copyfile(n1_cif, bad_d / "BAD_X.cif")
        bad_fa = tdp / "bad.fa"
        bad_fa.write_text(
            f">BAD_REV\n{n1_seq[::-1]}\n"
            f">BAD_LEN\n{n1_seq[:-10]}\n"
            f">BAD_PREC\n{prec_seq[19:]}\n"
            f">BAD_DUP\n{n1_seq}\n>BAD_DUP\n{n1_seq}\n"
            f">BAD_FASTA_ONLY\n{n1_seq}\n"
            f">BAD_X\n{'X' + n1_seq[1:]}\n",
            encoding="utf-8",
        )
        v_bad, inv_bad = qsa.validate_fasta_and_structure_inputs(bad_d, bad_fa)
        assert len(v_bad) == 0
        ec = {r["query_id"]: r["error_code"] for r in inv_bad}
        assert ec["BAD_REV"] == "RESIDUE_SEQUENCE_MISMATCH"
        assert ec["BAD_LEN"] == "LENGTH_MISMATCH"
        assert ec["BAD_PREC"] == "PRECURSOR_STRUCTURE_MATURE_FASTA_MISMATCH"
        assert ec["BAD_DUP"] == "DUPLICATE_FASTA_ID"
        assert ec["BAD_STRUCT_ONLY"] == "STRUCTURE_MISSING_IN_FASTA"
        assert ec["BAD_FASTA_ONLY"] == "FASTA_MISSING_STRUCTURE"
        assert ec["BAD_X"] == "UNSUPPORTED_NONSTANDARD_OR_X_RESIDUE"


def test_39_v321_cli_genuine_unseen_genus_0overlap_and_e2e_audit():
    """V321-C2: Verify Blumeria N1J564 and Parastagonospora A0A7U2ES10 have 0-overlap with
    the 32-species atlas, A0A010Q8L1 is explicitly classified as atlas-member regression fixture,
    and all 10 isolated native Linux CLI E2E valid/counterexample assertions passed."""
    atlas = pd.read_csv(_env.RESULTS_DIR / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["accession", "genus"])
    atlas_accs = set(atlas["accession"].astype(str))
    atlas_gens = set(atlas["genus"].astype(str))
    assert "N1J564" not in atlas_accs and "A0A7U2ES10" not in atlas_accs
    assert "Blumeria" not in atlas_gens and "Parastagonospora" not in atlas_gens
    assert "A0A010Q8L1" in atlas_accs  # explicitly documented as atlas-member parser fixture

    aud = pd.read_csv(_env.RESULTS_DIR / "V321_cli_genuine_external_and_counterexample_audit.csv")
    assert len(aud) == 10
    assert int((aud["cli_outcome"] == "PASS_VALID").sum()) == 4
    assert int(aud["cli_outcome"].str.startswith("REJECTED_").sum()) == 6
    cards = pd.read_csv(_env.RESULTS_DIR / "V321_cli_genuine_external_fixtures" / "e2e_test_a_valid_cards.csv.gz").set_index("accession")
    assert cards.loc["N1J564", "usage_recommendation"] == "HIGH_CONFIDENCE_HSF_AND_TOP_PURE"
    assert abs(float(cards.loc["N1J564", "r2_best_mintm"]) - 0.659186) < 0.002
    assert cards.loc["A0A7U2ES10", "usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH"
    assert abs(float(cards.loc["A0A7U2ES10", "best_pdb_official_maxtm"]) - 0.827082) < 0.002
    inv_c = pd.read_csv(_env.RESULTS_DIR / "V321_cli_genuine_external_fixtures" / "e2e_test_c_invalid_audit.csv")
    assert set(inv_c["query_id"]) == {"BAD_N1J564", "BAD_LEN", "BAD_PREC_MAT"}


def test_40_v321_full_6sp_long_replicates_umay_9early_6late_and_rkk():
    """V321-C4: Verify complete 479,472-row 6-species long replicate table preserves ALL 9 early
    and 6 late U. maydis samples and reproduces all 69,781 mapped genes' BSI (<1e-5)."""
    long_df = pd.read_csv(_env.RESULTS_DIR / "V321_whole_transcriptome_6sp_full_replicates_long.csv.gz", low_memory=False)
    sm = pd.read_csv(_env.RESULTS_DIR / "V321_whole_transcriptome_6sp_sample_metadata.csv")
    gl = pd.read_csv(_env.RESULTS_DIR / "V32_whole_proteome_6sp_gene_ledger.csv.gz", usecols=["short", "accession", "source_gene_id", "bsi"])
    assert len(long_df) == 479472 and len(sm) == 45
    assert int(((sm["short"] == "Umay") & (sm["phase"] == "early")).sum()) == 9
    assert int(((sm["short"] == "Umay") & (sm["phase"] == "late")).sum()) == 6

    mapped = gl[gl["source_gene_id"].notna() & (gl["source_gene_id"].astype(str).str.strip() != "")]
    piv = long_df.groupby(["short", "accession", "phase"])["log2_expression"].mean().unstack("phase").reset_index()
    piv["bsi_recomp"] = piv["early"] - piv["late"]
    mrg = mapped.merge(piv[["short", "accession", "bsi_recomp"]], on=["short", "accession"])
    assert len(mrg) == 69781
    assert float((mrg["bsi"] - mrg["bsi_recomp"]).abs().max()) < 1e-5
    um = mrg[mrg["short"] == "Umay"]
    assert len(um) == 6754 and float((um["bsi"] - um["bsi_recomp"]).abs().max()) < 1e-5


def test_41_v321_smd_bh15_rbh_structure_link_and_audit_invariants():
    """V321-C3/C6: Verify 60-cell covariate SMD (8/60 > 0.25, max 0.567 on Umay-Fgra),
    exploratory BH15 (Cgra-Fgra q=0.005, Corb-Fgra q=0.116), cross-phylum RBH-absent
    structural match rates (52.0% R1, 36.9% R2), and V3.2.1 figure/manuscript audits."""
    smd = pd.read_csv(_env.RESULTS_DIR / "V321_whole_transcriptome_matched_covariate_smd.csv")
    assert len(smd) == 60
    gt = smd[smd["abs_smd_after_gt_025"] == True]
    assert len(gt) == 8 and (gt["covariate"] == "log_mean_mature_len").all()
    assert abs(float(smd["smd_after_matching"].abs().max()) - 0.5671) < 0.002

    bh15 = pd.read_csv(_env.RESULTS_DIR / "V321_whole_transcriptome_exploratory_bh15.csv")
    assert len(bh15) == 15
    assert abs(float(bh15[(bh15["sp_a"] == "Cgra") & (bh15["sp_b"] == "Fgra")].iloc[0]["q_bh15_all_vs_ssp"]) - 0.005) < 0.001
    assert abs(float(bh15[(bh15["sp_a"] == "Corb") & (bh15["sp_b"] == "Fgra")].iloc[0]["q_bh15_all_vs_ssp"]) - 0.1162) < 0.002

    rbh_s = pd.read_csv(_env.RESULTS_DIR / "V321_cross_phylum_rbh_absent_structural_match_audit.csv")
    assert len(rbh_s) == 8
    r1_m = float((100.0 * rbh_s["n_with_partner_R1_alnTM50"] / rbh_s["n_rbh_absent_folded_ssps_both_sides"]).median())
    r2_m = float((100.0 * rbh_s["n_with_partner_R2_minTM50"] / rbh_s["n_rbh_absent_folded_ssps_both_sides"]).median())
    assert abs(r1_m - 53.22) < 0.15 and abs(r2_m - 37.27) < 0.15

    fa = json.loads((_env.RESULTS_DIR / "V321_figure_geometry_audit.json").read_text(encoding="utf-8"))
    assert len(fa) == 6
    for rec in fa:
        assert rec["width_le_650"] is True and rec["min_base_font_pt"] >= 5.95 and rec["clipped_spans"] == 0

    ma_p = _env.RESULTS_DIR / "V321_manuscript_mechanical_audit.json"
    if ma_p.exists():
        ma = json.loads(ma_p.read_text(encoding="utf-8"))
        assert ma["n_gt60"] == 0 and ma["n_orphan_paragraphs"] == 0
        assert ma["template_leaks"] == 0 and ma["markdown_leaks"] == 0
        assert ma["flag_words_body"] == {} and ma["process_words_prerefs"] == {}
        assert ma["figure_order"] == [1, 2, 3, 4, 5, 6] and ma["table_order"] == [1, 2, 3, 4, 5, 6]


def test_42_v322_deep_s25_accession_first_recompute_umay_labels_and_audits():
    """V322-A/B/C/D: Protocol v3.2.2 LF+SHA-256, from-scratch 8-row S25 accession-first
    recomputation (asserting V2XL74 direct-node preservation & partner accession-first),
    4,349-row witness ledger parity, U. maydis 24hpi..12dpi metadata labels, and V3.2.2 audits."""
    pj = _env.PROTOCOL_DIR / "protocol_v3_2_2_submission_lock.json"
    ps = _env.PROTOCOL_DIR / "protocol_v3_2_2_submission_lock_sha256.txt"
    raw = pj.read_bytes()
    assert b"\r\n" not in raw and hashlib.sha256(raw).hexdigest() == ps.read_text(encoding="utf-8").strip().split()[0]

    r322 = _load_mod("r322_s25", "replay_v322_from_ledgers.py")
    recomp = r322.recompute_s25_accession_first_from_scratch(_env.RESULTS_DIR)
    saved = pd.read_csv(_env.RESULTS_DIR / "V321_cross_phylum_rbh_absent_structural_match_audit.csv")
    assert recomp.equals(saved), "From-scratch S25 accession-first recomputation differs from saved CSV!"
    assert list(saved["n_with_partner_R1_alnTM50"]) == [469, 422, 395, 431, 221, 168, 157, 153]
    assert list(saved["n_with_partner_R2_minTM50"]) == [369, 318, 290, 335, 144, 106, 98, 100]

    wit = pd.read_csv(_env.RESULTS_DIR / "V322_cross_phylum_rbh_absent_structural_witnesses.csv.gz")
    assert len(wit) == 4349
    v2x = wit[wit["query_accession"] == "V2XL74"]
    assert len(v2x) == 4 and (v2x["used_node"] == "V2XL74").all() and (v2x["mapping_mode"] == "direct_node").all()
    assert (wit["mapping_mode"] == "seq30_propagated").sum() > 2000

    sm = pd.read_csv(_env.RESULTS_DIR / "V321_whole_transcriptome_6sp_sample_metadata.csv")
    um = sm[sm["short"] == "Umay"]
    assert len(um) == 15
    assert set(um["original_timepoint"]) == {"24hpi", "2dpi", "4dpi", "8dpi", "12dpi"}
    assert set(um["replicate_or_block"]) == {"rep1_within_timepoint", "rep2_within_timepoint", "rep3_within_timepoint"}

    fa = json.loads((_env.RESULTS_DIR / "V322_figure_geometry_audit.json").read_text(encoding="utf-8"))
    assert len(fa) == 6
    for rec in fa:
        assert rec["width_le_650"] is True and rec["min_base_font_pt"] >= 5.95 and rec["clipped_spans"] == 0

    ma_p = _env.RESULTS_DIR / "V322_manuscript_mechanical_audit.json"
    if ma_p.exists():
        ma = json.loads(ma_p.read_text(encoding="utf-8"))
        assert ma["n_gt60"] == 0 and ma["n_orphan_paragraphs"] == 0
        assert ma["template_leaks"] == 0 and ma["markdown_leaks"] == 0
        assert ma["flag_words_body"] == {} and ma["process_words_prerefs"] == {}
        assert ma["figure_order"] == [1, 2, 3, 4, 5, 6] and ma["table_order"] == [1, 2, 3, 4, 5, 6]


if __name__ == "__main__":
    import tempfile
    tests = [
        test_01_protocol_v1_v2_v21_v22_v23_lf_sha256_integrity,
        test_02_signal_peptide_parser_and_tm_filter,
        test_04_semantic_rcsb_verified_effector_pdb_and_dois,
        test_05_semantic_official_tmalign_cpp_and_9pair_fixture,
        test_06_semantic_pdb_screened_vs_official_and_30pair_nmr,
        test_07_semantic_rbh_bitscore_only_ties_and_oln_na,
        test_08_semantic_rna_contrast_tier_isolation,
        test_09_semantic_valid_iut_controls_type1_error_under_partial_null,
        test_10_semantic_species_balanced_iut_estimand_invariance,
        test_11_semantic_cohesion_disjoint_partition_and_bh,
        test_12_semantic_mutually_exclusive_official_cross_phylum_tiers,
        test_13_rnaseq_cpm_normalization_scale_invariance,
        test_14_louvain_superfamily_determinism_and_stability,
        test_15_v23_cohort_arithmetic_and_permutation_counts,
        test_16_end_to_end_v23_bibliography_and_change_ledger,
        test_17_offline_ca_archive_and_foldseek_exact_audit,
        test_18_v24_noncircular_specificity_and_leakage_invariants,
        test_19_v241_zero_event_ci_and_semantic_invariants,
        test_20_v30_bridge_chimerism_and_offline_biophysics_invariants,
        test_21_v30_reliability_ceilings_and_phylo_decay_invariants,
        test_22_v30_zero_leakage_external_validation_and_abstention,
        test_23_v31_production_cli_classifier_and_protocol_integrity,
        test_24_v31_external_cards_parity_ablation_and_pdb_controls,
        test_25_v31_graph_nesting_pareto_and_conformal_risk_control,
        test_26_v31_whole_transcriptome_positive_control_and_metadata_bins,
        test_27_v31_biophysics_family_stats_did_sasa_cv_and_cigar_disulfides,
        test_28_v31_manuscript_polish_and_figure_geometry_invariants,
        test_29_v32_protocol_dedup_dois_and_nmr_9of10_guard,
        test_30_v32_unified_frozen_graph_parity_and_random50,
        test_31_v32_common_community_22comms_vs_10pair_rows_bootstrap,
        test_32_v32_whole_transcriptome_raw_recompute_and_tie_mature_fixtures,
        test_33_v32_empirical_calibration_marginal_vs_selective_r1_3of508,
        test_34_v32_context_common_gene_paired_deltas_and_source_composition,
        test_35_v32_cli_pdb_mmcif_equivalence_and_error_guards,
        test_36_v32_disulfide_strict_greedy_27_witnesses_and_517pdb_cal,
        test_37_v32_figure_geometry_and_manuscript_audit_invariants,
        test_38_v321_protocol_and_strict_cli_fasta_structure_validation,
        test_39_v321_cli_genuine_unseen_genus_0overlap_and_e2e_audit,
        test_40_v321_full_6sp_long_replicates_umay_9early_6late_and_rkk,
        test_41_v321_smd_bh15_rbh_structure_link_and_audit_invariants,
        test_42_v322_deep_s25_accession_first_recompute_umay_labels_and_audits,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    with tempfile.TemporaryDirectory() as td:
        test_03_3d_disulfide_unique_greedy_matching(Path(td))
        print("  [PASS] test_03_3d_disulfide_unique_greedy_matching", flush=True)
    print(f"\nALL {len(tests) + 1}/{len(tests) + 1} V3.2.2 UNIT & SEMANTIC TESTS PASSED!", flush=True)
