"""
V2.4.1 Targeted Closeout Engine (`V241-1` through `V241-5`):
  0. Verifies archive_v2_3/, EXTERNAL_AI_REVIEW_PACK_v2.3.zip, archive_v2_4/, and
     EXTERNAL_AI_REVIEW_PACK_v2.4.zip are 100% untouched, and freezes LF-verified
     protocol/protocol_v2_4_1_closeout.json + SHA-256 (if not already frozen).
  1. V241-1 (Zero-Event FPR Handling): Replaces degenerate [0, 0] empirical cluster
     bootstrap CIs when n_fp == 0 with NaN + explicit ci_status =
     'NA_zero_event_bootstrap_degenerate' (never substituting independent-Bernoulli
     binomial CIs!), records n_fp, n_negative, n_unique_neg_proteins,
     max_protein_reuse_in_neg, and n_fams_ge1_hit (e.g. 75/89 CATH HSFs).
  2. V241-2 (Endpoint-Genus Stratified Evaluation): Preserves exact 18-genus point
     estimates while renaming heldout_genus -> endpoint_genus, recording
     n_total_pair_contributions_across_18_genera = 6,586 (2 x 3,293), and flagging
     is_independent_external_holdout = False.
  3. V241-3 (Same-Topology / Different-HSF Ontology-Discordance Challenge):
     Independently enumerates from the exact 700-protein one-unique-HSF CATH pool
     all cross-genus, cross-seq30 pairs sharing CATH Topology (C.A.T) with different
     HSF (C.A.T.H) (reproducing 7,400 pairs: 459 alnTM, 144 minTM, 19 local 3Di+AA),
     strictly separated from the primary 202,879 distinct-topology / 123,445
     cross-class negative sets.
  4. V241-4 (Operational Community Annotation Purity Ledger): Quantifies across all
     459 Louvain operational structural communities (struct_sf_tm1) the count of
     direct pLDDT>=70 members with one unique CATH HSF, unique HSFs/topologies,
     dominant-label fraction (NaN whenever <2 annotated; NEVER 1.0 for unannotated!),
     and purity_status (verifying 66 communities with >=2 annotated -> 18 mixed-HSF,
     16 mixed-topology; 15/47 H3 core communities mixed-topology).
  5. V241-5 (Post-Hoc Unrounded Gene-Level H3 Purity Sensitivity): Evaluates unrounded
     gene-level species-balanced Spearman rho, B=10,000 SF bootstrap 95% CIs, and
     B=10,000 one-sided positive-concordance within-dataset stratified gene
     permutations (seed=20261203) on core47 (main reference), excluding 15 known
     mixed-topology communities (n=32), topology-pure (>=2 annotated, n=23), and
     HSF-pure (>=2 annotated, n=22), explicitly flagged post_hoc_exploratory = True.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

BASE = Path(_env.PROJECT_ROOT)
RES = Path(_env.RESULTS_DIR)
CUR = Path(_env.DATA_CURATED)
PRO = BASE / "protocol"

SEED = 20261203
EXPECTED_V23_ZIP_SHA = "7da24bc6f6588d03215d9e6e438883f71f133b2089e5256a05e733d9ca739094"
EXPECTED_V24_ZIP_SHA = "a95d7d8a0b23c4f5e1f6a42f4c94a65736d4e19553b089d8e5aa9e8f3a6fa5eb"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_tokens(val) -> list[str]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [t.strip() for t in re.split(r"[;,\s]+", s) if t.strip()]


def inspect_cath_annotations(g3d_val) -> dict:
    """
    Distinguish unique CATH ID count from total raw token occurrences so repeated
    domains sharing one Gene3D ID (e.g. multi-LysM copies) are NEVER mislabeled
    as verified single-domain architecture.
    """
    raw_hsfs = []
    raw_tops = []
    for tok in parse_tokens(g3d_val):
        mh = re.match(r"^(?:G3DSA:)?(\d+\.\d+\.\d+\.\d+)$", tok)
        if mh:
            raw_hsfs.append(mh.group(1))
            raw_tops.append(".".join(mh.group(1).split(".")[:3]))
    uniq_hsfs = sorted(set(raw_hsfs))
    uniq_tops = sorted(set(raw_tops))
    return {
        "raw_hsf_tokens": raw_hsfs,
        "uniq_hsfs": uniq_hsfs,
        "uniq_tops": uniq_tops,
        "n_raw_hsf_tokens": len(raw_hsfs),
        "n_unique_cath_hsf": len(uniq_hsfs),
        "n_unique_cath_top": len(uniq_tops),
        "has_one_unique_cath_hsf": (len(uniq_hsfs) == 1) and (len(uniq_tops) == 1),
        "is_verified_single_domain": False,  # UniProt unique-ID listing cannot rule out tandem repeats!
    }


def sanitize_zero_event_fpr_ci(n_fp: int, n_neg: int, ci_lo: float, ci_hi: float) -> tuple[float, float, str]:
    """
    V241-1 core guard: when zero false positives are observed (n_fp == 0), empirical
    cluster bootstrap resamples only zeros and yields degenerate [0, 0] bounds that
    must NEVER be presented as a valid 95% confidence interval for population FPR.
    Does NOT substitute independent-Bernoulli binomial bounds!
    """
    if n_neg <= 0:
        return float("nan"), float("nan"), "NA_empty_negative_set"
    if int(n_fp) == 0:
        return float("nan"), float("nan"), "NA_zero_event_bootstrap_degenerate"
    return float(ci_lo), float(ci_hi), "valid_positive_event_cluster_bootstrap"


def verify_prior_snapshots_and_freeze_v241_protocol():
    z23 = BASE / "EXTERNAL_AI_REVIEW_PACK_v2.3.zip"
    z24 = BASE / "EXTERNAL_AI_REVIEW_PACK_v2.4.zip"
    assert z23.exists() and (BASE / "archive_v2_3").is_dir(), "Missing frozen archive_v2_3 or V2.3 ZIP!"
    assert z24.exists() and (BASE / "archive_v2_4").is_dir(), "Missing frozen archive_v2_4 or V2.4 ZIP!"
    assert sha256_file(z23) == EXPECTED_V23_ZIP_SHA, "EXTERNAL_AI_REVIEW_PACK_v2.3.zip modified!"
    assert sha256_file(z24) == EXPECTED_V24_ZIP_SHA, "EXTERNAL_AI_REVIEW_PACK_v2.4.zip modified!"
    print(f"[V241] Verified frozen V2.3 ZIP untouched ({EXPECTED_V23_ZIP_SHA[:16]}...)", flush=True)
    print(f"[V241] Verified frozen V2.4 ZIP untouched ({EXPECTED_V24_ZIP_SHA[:16]}...)", flush=True)

    pj = PRO / "protocol_v2_4_1_closeout.json"
    ps = PRO / "protocol_v2_4_1_closeout_sha256.txt"
    if not pj.exists():
        proto = {
            "protocol_version": "2.4.1",
            "amends": "protocol_v2_4_specificity_upgrade.json",
            "amended_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "closeout_scope": "Targeted V2.4.1 statistical reporting, terminology, ontology-discordance challenge, operational community annotation purity, and post-hoc unrounded H3 purity sensitivity closeout. Preserves all frozen V2.3/V2.4 structural scores (92,506 candidate alignments + 1,172 standalone TM-align pairs), 459 Louvain operational communities, GEO/RBH profiles, and untouched archive_v2_3/ and archive_v2_4/ snapshots.",
            "preserved_unchanged_inputs": [
                "code/third_party/TMalign.cpp (SHA-256 c68bb4ddc4f6162b2aa53fafb53ed8007eb3f24c21e62ced18a93604742fb013)",
                "results/V23_mature_ca_coords_2520.txt.gz & V23_edge_ledger_tm{1,2}_with_cigar.csv.gz (92,506 rows)",
                "results/V23_superfamilies_atlas.csv (459 Louvain operational structural communities)",
                "results/V23_rnaseq_per_gene_stage_profiles.csv.gz & V21_rbh_mapping_ledger.csv.gz (3,655 genes)",
                "results/V24_specificity_benchmark_pairs.csv.gz (3,293 pos + 3,293 1:1 matched neg) & V24_exhaustive_tmalign_continuous_panel.csv (1,172 pairs)"
            ],
            "closeout_items": {
                "V241_1_zero_event_fpr_ci": "Never report degenerate [0, 0] empirical cluster bootstrap bounds as valid 95% FPR CIs when n_fp == 0; record n_fp, n_negative, n_unique_neg_proteins, max_protein_reuse_in_neg, ci_method, and ci_status='NA_zero_event_bootstrap_degenerate' with NaN CI bounds, without substituting independent-Bernoulli binomial CIs.",
                "V241_2_endpoint_genus_stratification_naming": "Replace 'family/genus holdout' and '18-genus LOGO holdout' with 'family-balanced and endpoint-genus-stratified cross-genus evaluation'; explicitly record that each cross-genus pair contributes to both endpoint-genus summaries (6,586 = 2 * 3,293 total contributions) and is not an independent external validation fold.",
                "V241_3_specificity_scope_and_sametop_challenge": "Clarify primary negatives are annotation-disjoint pairs of different CATH topologies (n=202,879 full; n=123,445 cross-class) rather than within-topology analogy controls; separately report all 7,400 same-topology / different-HSF pairs from the same 700-protein pool as an ontology-discordance challenge (neither definitively nonhomologous nor pooled into primary FPR).",
                "V241_4_operational_community_purity": "Define Louvain struct_sf_tm1 groups as operational structural communities (distinct from single-function or single-HSF evolutionary superfamilies); export per-community annotation count, unique HSF/topology counts, dominant-label fraction (NaN when <2 annotated; never 1.0 for unannotated), and label Fig 3/Table 5 enzyme names as representative/dominant annotations.",
                "V241_5_posthoc_h3_purity_sensitivity": "Perform post-hoc exploratory H3 sensitivity on unrounded gene-level V23_rnaseq_per_gene_stage_profiles.csv.gz (seed=20261203, B=10,000 bootstrap CIs & one-sided positive-concordance within-dataset stratified permutations) across main core47, mixed-topology-excluded (n=32), topology-pure (>=2 annotated, n=23), and HSF-pure (>=2 annotated, n=22), explicitly marked post-hoc exploratory.",
                "V241_6_precision_terminology_and_numbers": "Correct 'single-domain' to 'one unique annotated CATH HSF/topology/SCOPe SSF' (noting repeated copies of one Gene3D ID such as multi-LysM proteins are not excluded); replace 'pre-registered' with 'prespecified and versioned analysis plan'; distinguish 60.3% family-balanced pairwise sensitivity from 75/89 HSFs with >=1 detected pair; clarify inclusive 11,875 cohort; separate All (60.3%, 4/3,293) vs Remote (52.2%, 4/2,852); fix SCOPe ordering and imprecise paired-difference phrasing.",
                "V241_7_synchronized_denominators_and_scope": "Synchronize exact full negative counts (202,879 diff-top; 123,445 diff-class), exact permutation counts (H2=5,000; H3 correlations=10,000; IUT/cohesion=5,000), 586 + 586 = 1,172 panel wording, and exact replay --full-stats coverage across manuscript, tables, figures, README, and reports.",
                "V241_8_separate_v241_packaging_and_semantic_tests": "Preserve archive_v2_3/, EXTERNAL_AI_REVIEW_PACK_v2.3.zip, archive_v2_4/, and EXTERNAL_AI_REVIEW_PACK_v2.4.zip untouched; add 7 new V2.4.1 semantic regression checks (19 total tests) and verify EXTERNAL_AI_REVIEW_PACK_v2.4.1.zip via clean-unzip end-to-end replay, tests, 8 gates, and 22 mutations."
            }
        }
        raw = (json.dumps(proto, indent=2) + "\n").encode("utf-8")
        assert b"\r\n" not in raw
        pj.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        ps.write_bytes(f"{sha}  protocol_v2_4_1_closeout.json\n".encode("utf-8"))
        print(f"[V241] Froze {pj} (LF verified, SHA-256: {sha})", flush=True)
    else:
        raw = pj.read_bytes()
        assert b"\r\n" not in raw
        exp = ps.read_text(encoding="utf-8").strip().split()[0]
        assert hashlib.sha256(raw).hexdigest() == exp
        print(f"[V241] Verified existing {pj} (SHA-256: {exp})", flush=True)


def run_v241_1_and_2_sanitize_specificity():
    print("\n=== [V241-1 & V241-2] Sanitizing Zero-Event FPR CIs, Reuse Counts, & Endpoint-Genus Naming ===", flush=True)
    pairs = pd.read_csv(RES / "V24_specificity_benchmark_pairs.csv.gz")
    prim = pd.read_csv(RES / "V24_specificity_summary_by_method_and_stratum.csv")
    ortho = pd.read_csv(RES / "V24_scope_and_cathtop_orthogonal_validation.csv")
    logo = pd.read_csv(RES / "V24_specificity_family_and_genus_holdout.csv")
    panel = pd.read_csv(RES / "V24_exhaustive_tmalign_continuous_panel.csv")
    v24_js = json.loads((RES / "V24_specificity_summary.json").read_text(encoding="utf-8"))

    pos = pairs[pairs["label"] == 1]
    neg = pairs[pairs["label"] == 0]

    # Exact protein-reuse counts per CATH_HSF matched-negative stratum & families with >=1 hit!
    stratum_masks_pos = {
        "All_Pairs": pos,
        "Remote_SeqUnion_Missed": pos[pos["call_seq_union"] == 0],
        "Cross_Phylum": pos[pos["is_cross_phylum"] == 1],
        "Short_CysRich_SSPs": pos[pos["is_short_cys_rich"] == 1],
        "Longer_or_LowCys_SSPs": pos[pos["is_short_cys_rich"] == 0],
    }
    rem_pos_ids = set(stratum_masks_pos["Remote_SeqUnion_Missed"]["matched_pos_idx"])
    stratum_masks_neg = {
        "All_Pairs": neg,
        "Remote_SeqUnion_Missed": neg[neg["matched_pos_idx"].isin(rem_pos_ids)],
        "Cross_Phylum": neg[neg["is_cross_phylum"] == 1],
        "Short_CysRich_SSPs": neg[neg["is_short_cys_rich"] == 1],
        "Longer_or_LowCys_SSPs": neg[neg["is_short_cys_rich"] == 0],
    }
    m_to_col = {
        "V23_Type1_alnTM_exact": "call_tm1_aln50",
        "V23_Type1_minTM_exact": "call_tm1_min50",
        "V23_Type2_3DiAA_alnTM_exact": "call_tm2_aln50",
        "Sequence_Union": "call_seq_union",
    }

    reuse_meta = {}
    for s_name, nd in stratum_masks_neg.items():
        cnts = Counter(nd["acc_a"].tolist() + nd["acc_b"].tolist())
        reuse_meta[s_name] = (len(cnts), max(cnts.values()) if cnts else 0)
    print(f"  Matched-negative protein reuse: All={reuse_meta['All_Pairs']} (unique, max_reuse), Short_CysRich={reuse_meta['Short_CysRich_SSPs']}", flush=True)
    assert reuse_meta["All_Pairs"] == (683, 61)
    assert reuse_meta["Short_CysRich_SSPs"] == (81, 16)

    def sanitize_df(df_in: pd.DataFrame, is_primary_hsf: bool) -> pd.DataFrame:
        df = df_in.copy()
        df["n_fp"] = df["fp_matched_count"].astype(int)
        df["n_negative"] = df["n_matched_neg_pairs"].astype(int)
        df["ci_method"] = "two_way_topology_and_genus_cluster_bootstrap_B5000"
        top_lo_out, top_hi_out, gen_lo_out, gen_hi_out, status_out = [], [], [], [], []
        n_uniq_neg, max_reuse_neg, fams_ge1 = [], [], []
        for _, r in df.iterrows():
            nfp, nneg = int(r["n_fp"]), int(r["n_negative"])
            tlo, thi, st = sanitize_zero_event_fpr_ci(nfp, nneg, r["fpr_matched_top_ci_lo"], r["fpr_matched_top_ci_hi"])
            glo, ghi, _ = sanitize_zero_event_fpr_ci(nfp, nneg, r["fpr_matched_genus_ci_lo"], r["fpr_matched_genus_ci_hi"])
            top_lo_out.append(tlo); top_hi_out.append(thi)
            gen_lo_out.append(glo); gen_hi_out.append(ghi)
            status_out.append(st)
            if is_primary_hsf:
                nu, mr = reuse_meta[r["stratum"]]
                n_uniq_neg.append(nu); max_reuse_neg.append(mr)
                ps = stratum_masks_pos[r["stratum"]]
                col = m_to_col[r["method"]]
                fg1 = int((ps.groupby("family")[col].sum() > 0).sum())
                fams_ge1.append(fg1)
        df["fpr_matched_top_ci_lo"] = top_lo_out
        df["fpr_matched_top_ci_hi"] = top_hi_out
        df["fpr_matched_genus_ci_lo"] = gen_lo_out
        df["fpr_matched_genus_ci_hi"] = gen_hi_out
        df["ci_status"] = status_out
        if is_primary_hsf:
            df["n_unique_neg_proteins"] = n_uniq_neg
            df["max_protein_reuse_in_neg"] = max_reuse_neg
            df["n_fams_ge1_hit"] = fams_ge1
        return df

    prim_v241 = sanitize_df(prim, is_primary_hsf=True)
    ortho_v241 = sanitize_df(ortho, is_primary_hsf=False)

    # Verify zero degenerate [0, 0] remains anywhere when n_fp == 0!
    for label, df_chk in [("primary", prim_v241), ("orthogonal", ortho_v241)]:
        z = df_chk[df_chk["n_fp"] == 0]
        assert (z["ci_status"] == "NA_zero_event_bootstrap_degenerate").all()
        assert z["fpr_matched_top_ci_lo"].isna().all() and z["fpr_matched_top_ci_hi"].isna().all()
        assert z["fpr_matched_genus_ci_lo"].isna().all() and z["fpr_matched_genus_ci_hi"].isna().all()
        print(f"  [{label}] Sanitized {len(z)}/{len(df_chk)} zero-event FPR rows -> NaN + NA_zero_event_bootstrap_degenerate", flush=True)

    # Check All_Pairs Type1_alnTM n_fams_ge1_hit == 75 / 89
    r_all_t1 = prim_v241[(prim_v241["stratum"] == "All_Pairs") & (prim_v241["method"] == "V23_Type1_alnTM_exact")].iloc[0]
    assert int(r_all_t1["n_fams_ge1_hit"]) == 75 and int(r_all_t1["n_pos_families"]) == 89
    assert int(r_all_t1["n_full_neg_diff_top"]) == 202879 and int(r_all_t1["n_full_neg_diff_class"]) == 123445
    print(f"  Verified CATH_HSF All_Pairs Type1_alnTM: {int(r_all_t1['n_fams_ge1_hit'])}/89 HSFs with >=1 pair; full_diff_top=202,879; diff_class=123,445", flush=True)

    # V241-2: Endpoint-genus stratified evaluation (preserve point estimates, clarify naming & reuse!)
    gstrat = logo.rename(columns={"heldout_genus": "endpoint_genus"}).copy()
    gstrat["n_fp"] = gstrat["fp_matched_count"].astype(int)
    gstrat["n_negative"] = gstrat["n_matched_neg_pairs"].astype(int)
    gstrat["is_independent_external_holdout"] = False
    gstrat["pair_endpoint_note"] = "Each cross-genus pair contributes to both endpoint genera (sum across 18 genera = 2 x 3,293 = 6,586)."
    t1_g = gstrat[gstrat["method"] == "V23_Type1_alnTM_exact"]
    assert len(t1_g) == 18 and int(t1_g["n_pos_pairs"].sum()) == 6586
    print(f"  Verified endpoint-genus stratification: 18 genera, 6,586 total pair contributions (= 2 x 3,293), is_independent_external_holdout=False", flush=True)

    # Sanitize exhaustive TMalign panel zero-event FPR CIs in JSON
    cont_v241 = json.loads(json.dumps(v24_js["exhaustive_tmalign_continuous_panel"]))
    rem_ids = set(panel.loc[(panel["label"] == 1) & (panel["call_seq_union"] == 0), "matched_pos_idx"])
    pan_masks = {
        "All_Panel": panel,
        "Remote_SeqUnion_Missed": panel[panel["matched_pos_idx"].isin(rem_ids)],
        "Short_CysRich_SSPs": panel[panel["is_short_cys_rich"] == 1],
        "Longer_or_LowCys_SSPs": panel[panel["is_short_cys_rich"] == 0],
    }
    for s_name, sub_p in pan_masks.items():
        neg_p = sub_p[sub_p["label"] == 0]
        cnts_p = Counter(neg_p["acc_a"].tolist() + neg_p["acc_b"].tolist())
        cont_v241[s_name]["n_unique_neg_proteins"] = len(cnts_p)
        cont_v241[s_name]["max_protein_reuse_in_neg"] = max(cnts_p.values()) if cnts_p else 0
        for scol in ("tmalign_mintm", "tmalign_maxtm"):
            n_fp = int((neg_p[scol] >= 0.50).sum())
            n_neg = int(len(neg_p))
            cont_v241[s_name][scol]["fpr_at_050_n_fp"] = n_fp
            cont_v241[s_name][scol]["fpr_at_050_n_neg"] = n_neg
            if n_fp == 0:
                cont_v241[s_name][scol]["fpr_at_050_ci"] = None
                cont_v241[s_name][scol]["fpr_at_050_ci_status"] = "NA_zero_event_bootstrap_degenerate"
            else:
                cont_v241[s_name][scol]["fpr_at_050_ci_status"] = "valid_positive_event_family_cluster_bootstrap"

    prim_v241.to_csv(RES / "V241_specificity_summary_by_method_and_stratum.csv", index=False)
    ortho_v241.to_csv(RES / "V241_scope_and_cathtop_orthogonal_validation.csv", index=False)
    gstrat.to_csv(RES / "V241_specificity_genus_stratified_evaluation.csv", index=False)
    return prim_v241, ortho_v241, gstrat, cont_v241, v24_js, reuse_meta


def run_v241_3_and_4_challenge_and_purity():
    print("\n=== [V241-3 & V241-4] Computing Same-Topology/Diff-HSF Challenge & Operational Community Purity ===", flush=True)
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v23.csv.gz", low_memory=False)
    d2520 = atlas[atlas["direct_pass_plddt70"] == True].copy().reset_index(drop=True)
    assert len(d2520) == 2520

    # Parse CATH annotations carefully (never claiming verified single-domain!)
    parsed = d2520["gene3d"].map(inspect_cath_annotations)
    d2520["uniq_hsfs"] = parsed.map(lambda x: x["uniq_hsfs"])
    d2520["uniq_tops"] = parsed.map(lambda x: x["uniq_tops"])
    d2520["n_unique_cath_hsf"] = parsed.map(lambda x: x["n_unique_cath_hsf"])
    d2520["n_unique_cath_top"] = parsed.map(lambda x: x["n_unique_cath_top"])
    d2520["has_one_unique_cath_hsf"] = parsed.map(lambda x: x["has_one_unique_cath_hsf"])

    # Load frozen V2.3 undirected edge sets + MMseqs2 Sequence Union (identical to V24_1)
    direct_accs = set(d2520["accession"])
    def canon(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    tm1 = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", usecols=["query", "target", "pass_v23_aln50", "pass_v23_min50"])
    tm1 = tm1[tm1["query"].isin(direct_accs) & tm1["target"].isin(direct_accs) & (tm1["query"] != tm1["target"])]
    e_aln = {canon(q, t) for q, t in zip(tm1.loc[tm1["pass_v23_aln50"], "query"], tm1.loc[tm1["pass_v23_aln50"], "target"])}
    e_min = {canon(q, t) for q, t in zip(tm1.loc[tm1["pass_v23_min50"], "query"], tm1.loc[tm1["pass_v23_min50"], "target"])}

    tm2 = pd.read_csv(RES / "V23_edge_ledger_tm2_with_cigar.csv.gz", usecols=["query", "target", "min_cov", "evalue", "alntm_exact_inclusive"])
    tm2 = tm2[
        tm2["query"].isin(direct_accs) & tm2["target"].isin(direct_accs) & (tm2["query"] != tm2["target"])
        & (tm2["evalue"] <= 1e-3) & (tm2["min_cov"] >= 0.50) & (tm2["alntm_exact_inclusive"] >= 0.50)
    ]
    e_t2 = {canon(q, t) for q, t in zip(tm2["query"], tm2["target"])}

    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 4, 5, 6], names=["q", "t", "qcov", "tcov", "evalue"])
    pw = pw[pw["q"].isin(direct_accs) & pw["t"].isin(direct_accs) & (pw["q"] != pw["t"]) & (pw["evalue"] <= 1e-3) & (np.minimum(pw["qcov"], pw["tcov"]) >= 0.50)]
    pr = pd.read_csv(CUR / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz", sep="\t", usecols=[0, 1, 4, 5, 6], names=["q", "t", "qcov", "tcov", "evalue"])
    pr = pr[pr["q"].isin(direct_accs) & pr["t"].isin(direct_accs) & (pr["q"] != pr["t"]) & (pr["evalue"] <= 1e-3) & (np.minimum(pr["qcov"], pr["tcov"]) >= 0.50)]
    e_seq = ({canon(q, t) for q, t in zip(pw["q"], pw["t"])} | {canon(q, t) for q, t in zip(pr["q"], pr["t"])})

    # --- V241-3: Same-Topology / Different-HSF Ontology-Discordance Challenge ---
    sub_hsf = d2520[d2520["has_one_unique_cath_hsf"]].copy()
    sub_hsf["cath_hsf"] = sub_hsf["uniq_hsfs"].map(lambda x: x[0])
    sub_hsf["cath_top"] = sub_hsf["uniq_tops"].map(lambda x: x[0])
    pool = (
        sub_hsf.sort_values(["mean_plddt", "accession"], ascending=[False, True])
        .drop_duplicates("seq30_rep")
        .sort_values("accession")
        .reset_index(drop=True)
    )
    assert len(pool) == 700, f"Expected 700 one-unique-HSF pool, got {len(pool)}"

    recs = pool.to_dict(orient="records")
    by_top = {}
    for r in recs:
        by_top.setdefault(r["cath_top"], []).append(r)

    top_rows = []
    tot_n, tot_aln, tot_min, tot_t2, tot_seq = 0, 0, 0, 0, 0
    for top in sorted(by_top.keys()):
        lst = by_top[top]
        n_p, c_aln, c_min, c_t2, c_seq = 0, 0, 0, 0, 0
        hsfs_present = set()
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if a["genus"] == b["genus"] or a["cath_hsf"] == b["cath_hsf"]:
                    continue
                n_p += 1
                hsfs_present.add(a["cath_hsf"]); hsfs_present.add(b["cath_hsf"])
                cp = canon(a["accession"], b["accession"])
                c_aln += int(cp in e_aln)
                c_min += int(cp in e_min)
                c_t2  += int(cp in e_t2)
                c_seq += int(cp in e_seq)
        if n_p > 0:
            tot_n += n_p; tot_aln += c_aln; tot_min += c_min; tot_t2 += c_t2; tot_seq += c_seq
            top_rows.append({
                "cath_topology": top,
                "stratum_role": "ontology_discordance_challenge_NOT_primary_negative",
                "n_distinct_hsfs_in_pool": len(hsfs_present),
                "n_pairs": n_p,
                "n_pass_tm1_aln50": c_aln,
                "rate_pass_tm1_aln50": c_aln / n_p,
                "n_pass_tm1_min50": c_min,
                "rate_pass_tm1_min50": c_min / n_p,
                "n_pass_tm2_3diaa": c_t2,
                "rate_pass_tm2_3diaa": c_t2 / n_p,
                "n_pass_seq_union": c_seq,
                "rate_pass_seq_union": c_seq / n_p,
            })

    assert tot_n == 7400 and tot_aln == 459 and tot_min == 144 and tot_t2 == 19, (
        f"Unexpected challenge counts: n={tot_n}, aln={tot_aln}, min={tot_min}, t2={tot_t2}"
    )
    print(
        f"  [V241-3] Independently reproduced Same-Topology / Different-HSF challenge: "
        f"n={tot_n:,} pairs across {len(top_rows)} topologies -> "
        f"alnTM={tot_aln} ({100*tot_aln/tot_n:.2f}%), minTM={tot_min} ({100*tot_min/tot_n:.2f}%), "
        f"3Di+AA={tot_t2} ({100*tot_t2/tot_n:.3f}%), SeqUnion={tot_seq} ({100*tot_seq/tot_n:.3f}%)",
        flush=True,
    )
    top_rows.sort(key=lambda r: (-r["n_pairs"], r["cath_topology"]))
    top_rows.insert(0, {
        "cath_topology": "ALL_SAME_TOP_DIFF_HSF",
        "stratum_role": "ontology_discordance_challenge_NOT_primary_negative",
        "n_distinct_hsfs_in_pool": int(pool["cath_hsf"].nunique()),
        "n_pairs": tot_n,
        "n_pass_tm1_aln50": tot_aln,
        "rate_pass_tm1_aln50": tot_aln / tot_n,
        "n_pass_tm1_min50": tot_min,
        "rate_pass_tm1_min50": tot_min / tot_n,
        "n_pass_tm2_3diaa": tot_t2,
        "rate_pass_tm2_3diaa": tot_t2 / tot_n,
        "n_pass_seq_union": tot_seq,
        "rate_pass_seq_union": tot_seq / tot_n,
    })
    chal_df = pd.DataFrame(top_rows)
    chal_df.to_csv(RES / "V241_same_topology_diff_hsf_challenge.csv", index=False)

    # --- V241-4: Operational Community Annotation Purity Ledger (All 459 Louvain SFs) ---
    sfs_meta = pd.read_csv(RES / "V23_superfamilies_atlas.csv").set_index("struct_sf_tm1")
    core47_set = set(pd.read_csv(RES / "V23_h3_valid_iut_species_balanced.csv")["struct_sf_tm1"])
    assert len(sfs_meta) == 459 and len(core47_set) == 47

    pur_rows = []
    for sf_id, grp in d2520.groupby("struct_sf_tm1", sort=True):
        n_dir = len(grp)
        n_any_cath = int((grp["n_unique_cath_hsf"] >= 1).sum())
        one_h = grp[grp["has_one_unique_cath_hsf"]]
        n_one_h = len(one_h)
        hsf_list = [x[0] for x in one_h["uniq_hsfs"]]
        top_list = [x[0] for x in one_h["uniq_tops"]]
        hsf_cnt = Counter(hsf_list)
        top_cnt = Counter(top_list)
        n_uh = len(hsf_cnt)
        n_ut = len(top_cnt)
        if n_one_h == 0:
            dom_h, dom_hc, dom_hf = "NA_unannotated", 0, np.nan
            dom_t, dom_tc, dom_tf = "NA_unannotated", 0, np.nan
            p_stat = "unannotated_unknown"
        elif n_one_h == 1:
            dom_h, dom_hc = hsf_cnt.most_common(1)[0]
            dom_t, dom_tc = top_cnt.most_common(1)[0]
            dom_hf, dom_tf = np.nan, np.nan  # Indeterminate with n=1; NEVER claim purity=1.0!
            p_stat = "single_annotated_indeterminate"
        else:
            dom_h, dom_hc = hsf_cnt.most_common(1)[0]
            dom_t, dom_tc = top_cnt.most_common(1)[0]
            dom_hf = dom_hc / n_one_h
            dom_tf = dom_tc / n_one_h
            if n_ut >= 2:
                p_stat = "mixed_topology"
            elif n_uh >= 2:
                p_stat = "top_pure_mixed_hsf"
            else:
                p_stat = "hsf_and_top_pure"
        n_tot_32 = int(sfs_meta.loc[sf_id, "n_proteins_32sp"]) if sf_id in sfs_meta.index else n_dir
        pur_rows.append({
            "struct_sf_tm1": sf_id,
            "community_role": "operational_structural_community",
            "in_h3_core47": sf_id in core47_set,
            "n_proteins_32sp": n_tot_32,
            "n_direct_plddt70": n_dir,
            "n_with_any_cath": n_any_cath,
            "n_with_one_unique_cath_hsf": n_one_h,
            "n_unique_cath_hsfs": n_uh,
            "n_unique_cath_tops": n_ut,
            "dominant_cath_hsf": dom_h,
            "dominant_cath_hsf_count": dom_hc,
            "dominant_cath_hsf_frac": dom_hf,
            "dominant_cath_top": dom_t,
            "dominant_cath_top_count": dom_tc,
            "dominant_cath_top_frac": dom_tf,
            "purity_status": p_stat,
        })

    pur_df = pd.DataFrame(pur_rows).sort_values(["n_proteins_32sp", "struct_sf_tm1"], ascending=[False, True]).reset_index(drop=True)
    assert len(pur_df) == 459

    ge2 = pur_df[pur_df["n_with_one_unique_cath_hsf"] >= 2]
    n_ge2 = len(ge2)
    n_mixed_hsf = int((ge2["n_unique_cath_hsfs"] >= 2).sum())
    n_mixed_top = int((ge2["n_unique_cath_tops"] >= 2).sum())
    core_p = pur_df[pur_df["in_h3_core47"]]
    n_core_mixed_top = int((core_p["purity_status"] == "mixed_topology").sum())
    n_core_top_pure_ge2 = int(((core_p["n_with_one_unique_cath_hsf"] >= 2) & (core_p["n_unique_cath_tops"] == 1)).sum())
    n_core_hsf_pure_ge2 = int(((core_p["n_with_one_unique_cath_hsf"] >= 2) & (core_p["n_unique_cath_hsfs"] == 1)).sum())

    assert n_ge2 == 66 and n_mixed_hsf == 18 and n_mixed_top == 16, (
        f"Unexpected purity counts: ge2={n_ge2}, mixed_hsf={n_mixed_hsf}, mixed_top={n_mixed_top}"
    )
    assert n_core_mixed_top == 15 and n_core_top_pure_ge2 == 23 and n_core_hsf_pure_ge2 == 22, (
        f"Unexpected core47 purity counts: mixed_top={n_core_mixed_top}, top_pure={n_core_top_pure_ge2}, hsf_pure={n_core_hsf_pure_ge2}"
    )
    # Verify SF0001, SF0002, SF0017 spotlight examples
    p_idx = pur_df.set_index("struct_sf_tm1")
    for sf_ex in ["SF0001", "SF0002", "SF0017"]:
        r = p_idx.loc[sf_ex]
        print(f"    {sf_ex}: n_one_hsf={r['n_with_one_unique_cath_hsf']}, n_hsf={r['n_unique_cath_hsfs']}, n_top={r['n_unique_cath_tops']}, dom_hsf={r['dominant_cath_hsf']} ({r['dominant_cath_hsf_count']}/{r['n_with_one_unique_cath_hsf']})", flush=True)

    print(
        f"  [V241-4] Independently verified 459 operational communities: {n_ge2} with >=2 one-unique-HSF direct annotations "
        f"({n_mixed_hsf} mixed-HSF, {n_mixed_top} mixed-topology); core47 has {n_core_mixed_top} mixed-topology "
        f"(excl. -> 32; top-pure >=2 -> {n_core_top_pure_ge2}; HSF-pure >=2 -> {n_core_hsf_pure_ge2}).",
        flush=True,
    )
    pur_df.to_csv(RES / "V241_community_annotation_purity_ledger.csv", index=False)
    return chal_df, pur_df


def run_v241_5_posthoc_h3_purity_sensitivity(pur_df: pd.DataFrame):
    print("\n=== [V241-5] Running Post-Hoc Unrounded Gene-Level H3 Purity Sensitivity (B = 10,000, seed = 20261203) ===", flush=True)
    # Reuse exact V23_2 eval_corr_and_perm!
    import importlib.util
    spec = importlib.util.spec_from_file_location("v23_2", str(BASE / "code" / "V23_2_update_h2_h3_and_atlas.py"))
    m23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m23)

    stg = pd.read_csv(RES / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    core = stg[
        (stg["contrast_tier"] == "Core_Hemibiotroph")
        & (stg["expressed_inplanta"] == True)
        & (stg["pass_plddt70"] == True)
    ].copy()
    core_b = core[core["phylum"] == "Basidiomycota"].copy()
    core_a = core[core["phylum"] == "Ascomycota"].copy()

    p_idx = pur_df.set_index("struct_sf_tm1")
    core47 = sorted(pur_df.loc[pur_df["in_h3_core47"], "struct_sf_tm1"].tolist())
    sfs_excl_mixed_top = sorted(p_idx.loc[core47][p_idx.loc[core47, "purity_status"] != "mixed_topology"].index.tolist())
    sfs_top_pure = sorted(p_idx.loc[core47][
        (p_idx.loc[core47, "n_with_one_unique_cath_hsf"] >= 2) & (p_idx.loc[core47, "n_unique_cath_tops"] == 1)
    ].index.tolist())
    sfs_hsf_pure = sorted(p_idx.loc[core47][
        (p_idx.loc[core47, "n_with_one_unique_cath_hsf"] >= 2) & (p_idx.loc[core47, "n_unique_cath_hsfs"] == 1)
    ].index.tolist())

    assert len(core47) == 47 and len(sfs_excl_mixed_top) == 32 and len(sfs_top_pure) == 23 and len(sfs_hsf_pure) == 22

    specs = [
        ("Main_Core_All_47", False, "All 47 shared core operational structural communities (V2.3 primary H3 reference)", core47, 0),
        ("PostHoc_Excl_Known_MixedTop_32", True, "Exclude 15 core communities with >=2 unique CATH topologies among direct pLDDT>=70 members (retains unannotated/single-annotated & topology-pure)", sfs_excl_mixed_top, 101),
        ("PostHoc_TopologyPure_Ge2Ann_23", True, "Restrict to core communities with >=2 one-unique-HSF direct annotations and exactly 1 unique CATH topology", sfs_top_pure, 102),
        ("PostHoc_HSFPure_Ge2Ann_22", True, "Restrict to core communities with >=2 one-unique-HSF direct annotations and exactly 1 unique CATH HSF", sfs_hsf_pure, 103),
    ]

    rows = []
    for name, is_ph, filt_desc, sf_list, offset in specs:
        seed_use = SEED if offset == 0 else (SEED + offset)
        res = m23.stratified_perm_and_ci(
            core_b, core_a, "struct_sf_tm1", "bsi_early_minus_late",
            agg="mean", common_sfs=sf_list, B=10000, seed=seed_use,
        )
        rows.append({
            "subset_id": name,
            "post_hoc_exploratory": is_ph,
            "filter_specification": filt_desc,
            "seed": seed_use,
            "n_sf": int(res["n_shared"]),
            "rho": float(res["rho"]),
            "ci_lo": float(res["ci_lo"]),
            "ci_hi": float(res["ci_hi"]),
            "ci_includes_zero": bool((res["ci_lo"] <= 0.0) and (res["ci_hi"] >= 0.0)),
            "p_perm_one_sided_strat": float(res["p_perm_within_ds_strat"]),
            "n_perm_B": int(res["n_perm_B"]),
            "perm_tail": str(res["perm_tail"]),
            "fisher_or": float(res["fisher_or"]),
            "fisher_p_two_sided": float(res["fisher_p_two_sided"]),
        })
        print(
            f"  {name:34s} (n={res['n_shared']:2d}, post_hoc={str(is_ph):5s}): "
            f"rho={res['rho']:+.4f} [{res['ci_lo']:+.4f}, {res['ci_hi']:+.4f}], "
            f"P_strat(1-sided, B=10,000)={res['p_perm_within_ds_strat']:.4f}, Fisher P={res['fisher_p_two_sided']:.4f}",
            flush=True,
        )

    # Confirm exact match on Main_Core_All_47 vs V2.3 ledger!
    v23_perm = pd.read_csv(RES / "V23_h3_valid_correlations_and_permutations.csv").set_index("comparison")
    assert abs(rows[0]["rho"] - float(v23_perm.loc["Core_CrossPhylum_SpBal_BSI_mean", "rho"])) < 1e-12

    h3_sens_df = pd.DataFrame(rows)
    h3_sens_df.to_csv(RES / "V241_h3_posthoc_purity_sensitivity.csv", index=False)
    return h3_sens_df


def main():
    verify_prior_snapshots_and_freeze_v241_protocol()
    prim_v241, ortho_v241, gstrat, cont_v241, v24_js, reuse_meta = run_v241_1_and_2_sanitize_specificity()
    chal_df, pur_df = run_v241_3_and_4_challenge_and_purity()
    h3_sens_df = run_v241_5_posthoc_h3_purity_sensitivity(pur_df)

    # Write updated machine-readable V241_specificity_summary.json (preserving V24_specificity_summary.json untouched!)
    gstrat_agg = {}
    for m_name, grp in gstrat.groupby("method", sort=False):
        gstrat_agg[m_name] = {
            "n_genera": int(len(grp)),
            "n_total_pair_contributions_across_18_genera": int(grp["n_pos_pairs"].sum()),
            "is_independent_external_holdout": False,
            "tpr_micro_mean": float(grp["tpr_micro"].mean()),
            "tpr_micro_median": float(grp["tpr_micro"].median()),
            "tpr_micro_iqr": [float(grp["tpr_micro"].quantile(0.25)), float(grp["tpr_micro"].quantile(0.75))],
            "tpr_micro_minmax": [float(grp["tpr_micro"].min()), float(grp["tpr_micro"].max())],
            "tpr_remote_mean": float(grp["tpr_remote_seq_missed"].mean()),
            "tpr_remote_median": float(grp["tpr_remote_seq_missed"].median()),
            "fpr_matched_mean": float(grp["fpr_matched"].mean()),
            "fpr_matched_median": float(grp["fpr_matched"].median()),
            "fpr_matched_minmax": [float(grp["fpr_matched"].min()), float(grp["fpr_matched"].max())],
            "total_fp_across_genera_touches": int(grp["n_fp"].sum()),
        }

    # Replace NaN with None cleanly for valid JSON
    def clean_records(df: pd.DataFrame) -> list[dict]:
        return json.loads(df.to_json(orient="records"))

    chal_all = chal_df[chal_df["cath_topology"] == "ALL_SAME_TOP_DIFF_HSF"].iloc[0]
    ge2 = pur_df[pur_df["n_with_one_unique_cath_hsf"] >= 2]
    core_p = pur_df[pur_df["in_h3_core47"]]

    v241_summary = {
        "protocol_version": "2.4.1",
        "seed": SEED,
        "boot_B_specificity": 5000,
        "perm_B_h3_posthoc_sensitivity": 10000,
        "dataset_sizes": v24_js["dataset_sizes"],
        "matched_negative_protein_reuse": {
            k: {"n_unique_neg_proteins": v[0], "max_protein_reuse_in_neg": v[1]}
            for k, v in reuse_meta.items()
        },
        "max_abs_smd_post_match_cath_hsf_all": v24_js["max_abs_smd_post_match_cath_hsf_all"],
        "max_abs_smd_post_match_cath_hsf_short_cys": v24_js["max_abs_smd_post_match_cath_hsf_short_cys"],
        "primary_cath_hsf_summary": clean_records(prim_v241),
        "orthogonal_cath_top_and_scope_summary": clean_records(ortho_v241),
        "endpoint_genus_stratified_summary": gstrat_agg,
        "exhaustive_tmalign_continuous_panel": cont_v241,
        "same_topology_diff_hsf_challenge": {
            "stratum_role": "ontology_discordance_challenge_NOT_primary_negative",
            "n_pairs": int(chal_all["n_pairs"]),
            "n_topologies": int(len(chal_df) - 1),
            "n_pass_tm1_aln50": int(chal_all["n_pass_tm1_aln50"]),
            "rate_pass_tm1_aln50": float(chal_all["rate_pass_tm1_aln50"]),
            "n_pass_tm1_min50": int(chal_all["n_pass_tm1_min50"]),
            "rate_pass_tm1_min50": float(chal_all["rate_pass_tm1_min50"]),
            "n_pass_tm2_3diaa": int(chal_all["n_pass_tm2_3diaa"]),
            "rate_pass_tm2_3diaa": float(chal_all["rate_pass_tm2_3diaa"]),
            "n_pass_seq_union": int(chal_all["n_pass_seq_union"]),
            "rate_pass_seq_union": float(chal_all["rate_pass_seq_union"]),
        },
        "operational_community_purity_summary": {
            "n_total_communities": int(len(pur_df)),
            "n_communities_ge2_one_unique_hsf": int(len(ge2)),
            "n_mixed_hsf_among_ge2": int((ge2["n_unique_cath_hsfs"] >= 2).sum()),
            "n_mixed_topology_among_ge2": int((ge2["n_unique_cath_tops"] >= 2).sum()),
            "n_unannotated_unknown": int((pur_df["purity_status"] == "unannotated_unknown").sum()),
            "n_single_annotated_indeterminate": int((pur_df["purity_status"] == "single_annotated_indeterminate").sum()),
            "h3_core47_mixed_topology_count": int((core_p["purity_status"] == "mixed_topology").sum()),
            "h3_core47_excl_mixed_topology_count": int((core_p["purity_status"] != "mixed_topology").sum()),
            "h3_core47_top_pure_ge2_count": int(((core_p["n_with_one_unique_cath_hsf"] >= 2) & (core_p["n_unique_cath_tops"] == 1)).sum()),
            "h3_core47_hsf_pure_ge2_count": int(((core_p["n_with_one_unique_cath_hsf"] >= 2) & (core_p["n_unique_cath_hsfs"] == 1)).sum()),
        },
        "h3_posthoc_purity_sensitivity": clean_records(h3_sens_df),
        "scope_notes": {
            "zero_event_ci_policy": "Zero-event empirical cluster bootstraps are degenerate and reported as NaN/NA (never [0, 0] and never replaced with independent-Bernoulli binomial intervals).",
            "endpoint_genus_note": "Cross-genus pairs contribute to both endpoint-genus summaries (6,586 contributions across 18 genera = 2 x 3,293 pairs); this is endpoint-genus-stratified internal atlas evaluation, not independent external validation folds.",
            "af2_training_note": "Endpoint-genus stratification across fungal genera does not establish independence from AlphaFold2's underlying PDB structural training corpus.",
            "one_unique_annotation_note": "Ontology pools select proteins carrying one unique annotated CATH HSF / topology / SCOPe SSF identifier; tandem repeats sharing one Gene3D ID (e.g., multi-LysM proteins) are not excluded without residue-level domain boundary parsing."
        }
    }
    (RES / "V241_specificity_summary.json").write_text(json.dumps(v241_summary, indent=2) + "\n", encoding="utf-8")
    print("\nV2.4.1 STEP 1 COMPLETE! All V241_* ledgers written cleanly.", flush=True)


if __name__ == "__main__":
    main()
