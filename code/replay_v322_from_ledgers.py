"""
Standalone Multi-Mode Offline Replay & True Recomputation Script for SUSS Effector Atlas V3.2.2.

Runs cleanly inside a fresh minimal Python virtual environment installing ONLY
`requirements_replay.txt` (networkx, numpy, pandas, scikit-learn, scipy).

Extends `replay_v321_from_ledgers.py` with V3.2.2 Step [11/11]:
  - Verifies frozen protocol `protocol_v3_2_2_submission_lock.json` (LF + SHA-256).
  - Recomputes ALL 8 cross-phylum rows of Supplementary Table S25 FROM SCRATCH directly from
    frozen atlas, 2,520-node manifest, edge, gene, and strict RBH ledgers using accession-first
    propagation on both query and partner sets under `pass_v23_aln50` / `pass_v23_min50`,
    asserting cell-by-cell identity with `V321_cross_phylum_rbh_absent_structural_match_audit.csv`
    and 4,349-row `V322_cross_phylum_rbh_absent_structural_witnesses.csv.gz`.
  - Explicitly verifies regression invariants: direct node `V2XL74` is NEVER remapped to `V2WJ81`,
    non-manifest accessions retain `seq30_rep`, and partner node sets are accession-first.
  - Verifies restored U. maydis timepoint metadata (`24hpi/2dpi/4dpi/8dpi/12dpi`,
    `rep{1..3}_within_timepoint`) across both sample metadata CSV and 479,472-row long table.

Usage:
  python -B code/replay_v322_from_ledgers.py --verify-coords --raw-expression [--full-stats]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401
import replay_v241_from_ledgers as r241  # noqa: E402
import replay_v30_from_ledgers as r30  # noqa: E402
import replay_v32_from_ledgers as r32  # noqa: E402
import replay_v321_from_ledgers as r321  # noqa: E402

import pandas as pd

CROSS_PHYLUM_PAIRS = [
    ("Mror", "Cgra", "Cross_Phylum_CoreHemibiotroph"),
    ("Mror", "Chig", "Cross_Phylum_CoreHemibiotroph"),
    ("Mror", "Corb", "Cross_Phylum_CoreHemibiotroph"),
    ("Mror", "Fgra", "Cross_Phylum_ExpandedOrder"),
    ("Umay", "Cgra", "Cross_Phylum_AuxBiotroph"),
    ("Umay", "Chig", "Cross_Phylum_AuxBiotroph"),
    ("Umay", "Corb", "Cross_Phylum_AuxBiotroph"),
    ("Umay", "Fgra", "Cross_Phylum_AuxBiotroph"),
]


def recompute_s25_accession_first_from_scratch(res: Path) -> pd.DataFrame:
    """Independently recompute all 8 rows of S25 directly from frozen ledgers (NO constant shortcuts!)."""
    atlas = pd.read_csv(res / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["accession", "short", "seq30_rep", "atlas_pass_plddt70"])
    node_set = set(pd.read_csv(res / "V23_mature_ca_manifest.csv")["accession"].astype(str))
    assert len(node_set) == 2520

    rep_map = {
        str(acc): str(acc) if str(acc) in node_set else str(rep)
        for acc, rep in zip(atlas["accession"].astype(str), atlas["seq30_rep"].astype(str))
    }
    # Explicit accession-first regression checks (direct coordinate node retention)
    assert "V2XL74" in node_set and rep_map["V2XL74"] == "V2XL74", "Direct node V2XL74 must NOT be remapped to V2WJ81!"
    non_nodes = [a for a in atlas["accession"].astype(str) if a not in node_set]
    assert len(non_nodes) > 0
    seq30_orig = dict(zip(atlas["accession"].astype(str), atlas["seq30_rep"].astype(str)))
    assert all(rep_map[a] == seq30_orig[a] for a in non_nodes[:50]), "Non-node accession must retain seq30_rep!"

    folded_accs = set(atlas.loc[atlas["atlas_pass_plddt70"] == True, "accession"].astype(str))
    e1 = pd.read_csv(res / "V23_edge_ledger_tm1_with_cigar.csv.gz", usecols=["query", "target", "pass_v23_aln50", "pass_v23_min50"])
    r1_adj: dict[str, set[str]] = {}
    for q, t in zip(e1.loc[e1["pass_v23_aln50"] == True, "query"].astype(str), e1.loc[e1["pass_v23_aln50"] == True, "target"].astype(str)):
        r1_adj.setdefault(q, set()).add(t); r1_adj.setdefault(t, set()).add(q)
    r2_adj: dict[str, set[str]] = {}
    for q, t in zip(e1.loc[e1["pass_v23_min50"] == True, "query"].astype(str), e1.loc[e1["pass_v23_min50"] == True, "target"].astype(str)):
        r2_adj.setdefault(q, set()).add(t); r2_adj.setdefault(t, set()).add(q)

    gl = pd.read_csv(res / "V32_whole_proteome_6sp_gene_ledger.csv.gz", usecols=["short", "accession", "expressed", "gene_tier_mature"])
    pl = pd.read_csv(res / "V32_whole_transcriptome_rbh_pairs.csv.gz", usecols=["sp_a", "sp_b", "acc_a", "acc_b", "in_full_proteome_rbh", "consensus_tier_mature"])
    ssp_tiers = {"Secreted_SSP_35_350_Mature_Annotated", "Secreted_SSP_35_350_Mature_Unannotated"}

    exp_folded = {}
    for sp in ["Mror", "Umay", "Cgra", "Chig", "Corb", "Fgra"]:
        sub = gl[(gl["short"] == sp) & (gl["expressed"] == True) & (gl["gene_tier_mature"].isin(ssp_tiers))]
        exp_folded[sp] = {a for a in sub["accession"].astype(str) if a in folded_accs and a in rep_map}

    rows = []
    for sp_a, sp_b, scale in CROSS_PHYLUM_PAIRS:
        sub_rbh = pl[(pl["sp_a"] == sp_a) & (pl["sp_b"] == sp_b) & (pl["in_full_proteome_rbh"] == True)]
        rbh_a, rbh_b = set(sub_rbh["acc_a"].astype(str)), set(sub_rbh["acc_b"].astype(str))
        sub_ssp = sub_rbh[sub_rbh["consensus_tier_mature"].str.startswith("Secreted_SSP_35_350_Mature")]
        rbh_ssp_a, rbh_ssp_b = set(sub_ssp["acc_a"].astype(str)), set(sub_ssp["acc_b"].astype(str))

        fa, fb = exp_folded[sp_a], exp_folded[sp_b]
        reps_a = {rep_map[a] for a in fa}
        reps_b = {rep_map[b] for b in fb}
        if sp_a == "Mror":
            assert "V2XL74" in reps_a, "Partner node set for Mror must be accession-first (contain V2XL74)!"

        def _hit(acc: str, p_reps: set[str], adj: dict[str, set[str]]) -> bool:
            nd = rep_map[acc]
            return (nd in p_reps) or bool(adj.get(nd, set()) & p_reps)

        no_a, no_b = sorted(fa - rbh_ssp_a), sorted(fb - rbh_ssp_b)
        n_no = len(no_a) + len(no_b)
        n_r1 = sum(_hit(a, reps_b, r1_adj) for a in no_a) + sum(_hit(b, reps_a, r1_adj) for b in no_b)
        n_r2 = sum(_hit(a, reps_b, r2_adj) for a in no_a) + sum(_hit(b, reps_a, r2_adj) for b in no_b)

        any_a, any_b = sorted(fa - rbh_a), sorted(fb - rbh_b)
        n_any = len(any_a) + len(any_b)
        n_r1_any = sum(_hit(a, reps_b, r1_adj) for a in any_a) + sum(_hit(b, reps_a, r1_adj) for b in any_b)
        n_r2_any = sum(_hit(a, reps_b, r2_adj) for a in any_a) + sum(_hit(b, reps_a, r2_adj) for b in any_b)

        rows.append({
            "sp_a": sp_a, "sp_b": sp_b, "taxonomic_scale": scale,
            "n_exp_folded_ssp_a": len(fa), "n_exp_folded_ssp_b": len(fb),
            "n_ssp_rbh_pairs": len(sub_ssp),
            "n_rbh_absent_folded_ssps_both_sides": n_no,
            "n_with_partner_R1_alnTM50": n_r1,
            "pct_rbh_absent_with_partner_R1_alnTM50": round(100.0 * n_r1 / max(1, n_no), 2),
            "n_with_partner_R2_minTM50": n_r2,
            "pct_rbh_absent_with_partner_R2_minTM50": round(100.0 * n_r2 / max(1, n_no), 2),
            "n_no_any_rbh_folded_ssps": n_any,
            "pct_no_any_rbh_with_partner_R1_alnTM50": round(100.0 * n_r1_any / max(1, n_any), 2),
            "pct_no_any_rbh_with_partner_R2_minTM50": round(100.0 * n_r2_any / max(1, n_any), 2),
        })
    return pd.DataFrame(rows)


def verify_v322_submission_lock(root: Path, res: Path):
    print("\n=== [11/11] V3.2.2 SUBMISSION LOCK: DEEP S25 ACCESSION-FIRST RECOMPUTATION & U. MAYDIS METADATA ===", flush=True)

    # 1. Protocol v3.2.2 LF + SHA-256
    pj = root / "protocol" / "protocol_v3_2_2_submission_lock.json"
    ps = root / "protocol" / "protocol_v3_2_2_submission_lock_sha256.txt"
    raw = pj.read_bytes()
    assert b"\r\n" not in raw, "protocol_v3_2_2_submission_lock.json must use LF"
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == ps.read_text(encoding="utf-8").strip().split()[0]
    print(f"  [PASS] [LEDGER CONSISTENCY] Protocol v3.2.2 LF + SHA-256 verified ({sha[:16]}...)", flush=True)

    # 2. Deep from-scratch S25 recomputation & cell-by-cell comparison + witness ledger parity
    recomp = recompute_s25_accession_first_from_scratch(res)
    saved = pd.read_csv(res / "V321_cross_phylum_rbh_absent_structural_match_audit.csv")
    assert recomp.equals(saved), f"S25 recomputation mismatch!\nRECOMP:\n{recomp}\nSAVED:\n{saved}"
    wit = pd.read_csv(res / "V322_cross_phylum_rbh_absent_structural_witnesses.csv.gz")
    assert len(wit) == int(saved["n_rbh_absent_folded_ssps_both_sides"].sum()) == 4349
    v2x = wit[wit["query_accession"] == "V2XL74"]
    assert len(v2x) == 4 and (v2x["used_node"] == "V2XL74").all() and (v2x["mapping_mode"] == "direct_node").all()
    assert int(wit["r1_partner_match"].sum()) == int(saved["n_with_partner_R1_alnTM50"].sum())
    assert int(wit["r2_partner_match"].sum()) == int(saved["n_with_partner_R2_minTM50"].sum())
    r1_m = float((100.0 * saved["n_with_partner_R1_alnTM50"] / saved["n_rbh_absent_folded_ssps_both_sides"]).median())
    r2_m = float((100.0 * saved["n_with_partner_R2_minTM50"] / saved["n_rbh_absent_folded_ssps_both_sides"]).median())
    print(
        f"  [PASS] [RAW-INPUT RECOMPUTATION] All 8 S25 rows recomputed cell-by-cell from frozen ledgers "
        f"(accession-first median R1={r1_m:.2f}%, R2={r2_m:.2f}%; 4,349 witnesses; V2XL74 direct-node verified)",
        flush=True,
    )

    # 3. U. maydis timepoint label restoration verified across sample metadata & long replicate table
    sm = pd.read_csv(res / "V321_whole_transcriptome_6sp_sample_metadata.csv")
    um = sm[sm["short"] == "Umay"]
    assert len(um) == 15
    assert set(um["original_timepoint"]) == {"24hpi", "2dpi", "4dpi", "8dpi", "12dpi"}
    assert set(um["replicate_or_block"]) == {"rep1_within_timepoint", "rep2_within_timepoint", "rep3_within_timepoint"}
    long_um = pd.read_csv(res / "V321_whole_transcriptome_6sp_full_replicates_long.csv.gz", usecols=["short", "sample_id", "original_timepoint", "replicate_or_block"])
    long_um = long_um[long_um["short"] == "Umay"].drop_duplicates()
    assert len(long_um) == 15 and set(long_um["original_timepoint"]) == {"24hpi", "2dpi", "4dpi", "8dpi", "12dpi"}
    print("  [PASS] [LEDGER CONSISTENCY] U. maydis timepoint labels verified (24hpi/2dpi/4dpi/8dpi/12dpi, rep1..3_within_timepoint; 15 samples)", flush=True)

    print("\nALL V3.2.2 SUBMISSION-LOCK REPLAY & RECOMPUTATION CHECKS PASSED (0 DISCREPANCIES)!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Standalone offline replay & recomputation for SUSS Effector Atlas V3.2.2.")
    ap.add_argument("--results-dir", default="results", help="Path to results directory.")
    ap.add_argument("--verify-coords", action="store_true", help="Compile & run official TMalign.cpp on 9-pair offline fixture.")
    ap.add_argument("--raw-expression", action="store_true", help="Recompute 5,712-row SSP, 479,472-row full 6-species replicates, & whole-transcriptome comparisons.")
    ap.add_argument("--full-stats", action="store_true", help="Run full statistical recomputations (H2/H3/IUT/Cohesion, 6x B=10k bootstraps, 16 calibration rows, 5-fold SASA CV).")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    res = Path(args.results_dir)
    if not res.is_absolute():
        res = root / res

    if args.verify_coords:
        r241.verify_offline_coords_cpp(root, res)
    r241.replay_h1_and_official_scores(root, res)
    r241.replay_h2(res)
    r241.replay_h3(res, full_stats=args.full_stats)
    r241.replay_pdb_nmr_val_rbh(res)
    r241.replay_v24_specificity_and_holdout(root, res, full_stats=args.full_stats)
    r30.replay_v30_transferability_upgrade(root, res, full_stats=args.full_stats)
    r32.verify_v32_regressions_and_ledgers(root, res, raw_expression=args.raw_expression, full_stats=args.full_stats)
    r321.verify_v321_closeout(root, res, raw_expression=args.raw_expression)
    verify_v322_submission_lock(root, res)


if __name__ == "__main__":
    main()
