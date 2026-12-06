"""
Standalone Multi-Mode Offline Replay & True Recomputation Script for SUSS Effector Atlas V3.2.1.

Runs cleanly inside a fresh minimal Python virtual environment installing ONLY
`requirements_replay.txt` (numpy, pandas, scipy, scikit-learn, networkx).

Explicitly distinguishes verification classes in output logs:
  1. [COORDINATE / FUNCTION REGRESSION]: Official TMalign.cpp 9-pair C++ fixture,
     PDB == mmCIF exact coordinate/sequence equivalence (338 CA & 237 CA), strict
     residue-by-residue FASTA-to-structure validation on genuine unseen-genus mmCIFs
     (Blumeria N1J564, Parastagonospora A0A7U2ES10) + deliberate counterexamples
     (reversed same-length sequence, length mismatch, precursor-vs-mature suffix,
     duplicate/missing IDs, non-standard X residue), unified frozen graph builder
     parity (ARI=1.0), and 27 disulfide proximal non-greedy witnesses.
  2. [RAW-INPUT RECOMPUTATION]:
     - 5,712-row 11-contrast SSP replicate expression -> BSI & 55 pairwise correlations
     - 479,472-row 6-species full long-format replicate table (45 samples, preserving all
       9 early + 6 late U. maydis samples) -> ALL 69,781 mapped genes' BSI & ALL 12/12
       primary tier Spearman-Brown r_kk reliability ceilings
     - 78,731-row whole-proteome gene ledger & strict RBH pair ledger -> 15x2 gene-level
       comparisons, 60-cell covariate SMD, exploratory BH15, and cross-phylum RBH-absent
       structural match rates (52.0% R1, 36.9% R2).
  3. [STATISTICAL RECOMPUTATION (--full-stats)]: Full H2 (B=5,000), H3 (21x B=10,000),
     IUT, Cohesion, ALL 6 common-community paired bootstraps (B=10,000 from raw stage
     profiles), ALL 16 empirical calibration rows from alignment ledgers, 5-fold SASA CV
     from 16,837 residue rows, and 6 common-gene M3 vs M1 context paired comparisons.
  4. [LEDGER CONSISTENCY]: Frozen protocols v1..v3.2.1 (11 JSONs, LF + SHA-256),
     all archived summary ledgers, NMR 9/10 vs 10/10, and zero duplicate DOIs.

Usage:
  python -B code/replay_v321_from_ledgers.py --verify-coords --raw-expression --full-stats
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401
import query_suss_atlas as qsa  # noqa: E402
import replay_v241_from_ledgers as r241  # noqa: E402
import replay_v30_from_ledgers as r30  # noqa: E402
import replay_v32_from_ledgers as r32  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats


def _spearman_brown(r1: float, k_eff: float) -> float:
    if not np.isfinite(r1):
        return float("nan")
    denom = 1.0 + (k_eff - 1.0) * r1
    if denom <= 0:
        return float("nan")
    return float((k_eff * r1) / denom)


def _compute_disjoint_gene_rkk(mat: pd.DataFrame, early_cols: list[str], late_cols: list[str], genes: list[str]) -> float:
    """Minimal-dependency exact disjoint-replicate-pair gene reliability ceiling r_kk."""
    ec = [c for c in early_cols if c in mat.columns]
    lc = [c for c in late_cols if c in mat.columns]
    sub = mat.loc[genes, ec + lc]
    if len(ec) > 4 or len(lc) > 4:
        rep_e = {r: [c for c in ec if c.endswith(f"_{r}")] for r in ["1", "2", "3"]}
        rep_l = {r: [c for c in lc if c.endswith(f"_{r}")] for r in ["1", "2", "3"]}
        if all(rep_e.values()) and all(rep_l.values()):
            e_vecs = [sub[rep_e[r]].mean(axis=1) for r in ["1", "2", "3"]]
            l_vecs = [sub[rep_l[r]].mean(axis=1) for r in ["1", "2", "3"]]
        else:
            e_vecs = [sub[ec[i::3]].mean(axis=1) for i in range(3)]
            l_vecs = [sub[lc[i::3]].mean(axis=1) for i in range(3)]
    else:
        e_vecs = [sub[c] for c in ec]
        l_vecs = [sub[c] for c in lc]

    ke, kl = len(e_vecs), len(l_vecs)
    k_eff = 2.0 * ke * kl / (ke + kl)
    g_bsi = {(i, j): (e_vecs[i] - l_vecs[j]).values for i in range(ke) for j in range(kl)}
    pairs = list(g_bsi.keys())
    r1_vals = []
    for a_idx in range(len(pairs)):
        i1, j1 = pairs[a_idx]
        for b_idx in range(a_idx + 1, len(pairs)):
            i2, j2 = pairs[b_idx]
            if i1 == i2 or j1 == j2:
                continue
            rg, _ = stats.spearmanr(g_bsi[(i1, j1)], g_bsi[(i2, j2)])
            if np.isfinite(rg):
                r1_vals.append(float(rg))
    return round(_spearman_brown(float(np.mean(r1_vals)), k_eff), 4)


def verify_v321_cli_input_validation_regression(res: Path):
    """Run live validate_fasta_and_structure_inputs() on genuine external mmCIFs + counterexamples."""
    ext_dir = res / "V321_cli_genuine_external_fixtures"
    v32_dir = res / "V32_cli_pdb_mmcif_fixture"
    n1_cif = ext_dir / "N1J564_mature.cif"
    a0_cif = ext_dir / "A0A7U2ES10_mature.cif"
    prec_cif = v32_dir / "A0A010Q8L1_fixture.cif"
    assert n1_cif.exists() and a0_cif.exists() and prec_cif.exists()

    _, n1_seq, _ = qsa.extract_ca_and_seq_from_structure(n1_cif)
    _, a0_seq, _ = qsa.extract_ca_and_seq_from_structure(a0_cif)
    _, prec_seq, _ = qsa.extract_ca_and_seq_from_structure(prec_cif)
    assert len(n1_seq) == 162 and len(a0_seq) == 208 and len(prec_seq) == 338

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # Valid batch: genuine unseen-genus mature mmCIFs
        s_ok = tdp / "ok_structs"
        s_ok.mkdir()
        shutil.copyfile(n1_cif, s_ok / "N1J564.cif")
        shutil.copyfile(a0_cif, s_ok / "A0A7U2ES10.cif")
        fa_ok = tdp / "ok.fa"
        fa_ok.write_text(f">N1J564\n{n1_seq}\n>A0A7U2ES10\n{a0_seq}\n", encoding="utf-8")
        valid, invalid = qsa.validate_fasta_and_structure_inputs(s_ok, fa_ok)
        assert len(valid) == 2 and len(invalid) == 0

        # Invalid counterexamples: reversed same-length, length mismatch, precursor-vs-mature, dup ID, missing ID, X residue
        s_bad = tdp / "bad_structs"
        s_bad.mkdir()
        shutil.copyfile(n1_cif, s_bad / "BAD_REV.cif")
        shutil.copyfile(n1_cif, s_bad / "BAD_LEN.cif")
        shutil.copyfile(prec_cif, s_bad / "BAD_PREC_MAT.cif")
        shutil.copyfile(n1_cif, s_bad / "BAD_DUP.cif")
        shutil.copyfile(n1_cif, s_bad / "BAD_ONLY_STRUCT.cif")
        shutil.copyfile(n1_cif, s_bad / "BAD_X.cif")
        fa_bad = tdp / "bad.fa"
        fa_bad.write_text(
            f">BAD_REV\n{n1_seq[::-1]}\n"
            f">BAD_LEN\n{n1_seq[:-5]}\n"
            f">BAD_PREC_MAT\n{prec_seq[19:]}\n"
            f">BAD_DUP\n{n1_seq}\n"
            f">BAD_DUP\n{n1_seq}\n"
            f">BAD_ONLY_FASTA\n{n1_seq}\n"
            f">BAD_X\n{'X' + n1_seq[1:]}\n",
            encoding="utf-8",
        )
        v2, inv2 = qsa.validate_fasta_and_structure_inputs(s_bad, fa_bad)
        assert len(v2) == 0
        codes = {r["query_id"]: r["error_code"] for r in inv2}
        assert codes["BAD_REV"] == "RESIDUE_SEQUENCE_MISMATCH"
        assert codes["BAD_LEN"] == "LENGTH_MISMATCH"
        assert codes["BAD_PREC_MAT"] == "PRECURSOR_STRUCTURE_MATURE_FASTA_MISMATCH"
        assert codes["BAD_DUP"] == "DUPLICATE_FASTA_ID"
        assert codes["BAD_ONLY_STRUCT"] == "STRUCTURE_MISSING_IN_FASTA"
        assert codes["BAD_ONLY_FASTA"] == "FASTA_MISSING_STRUCTURE"
        assert codes["BAD_X"] == "UNSUPPORTED_NONSTANDARD_OR_X_RESIDUE"

    print(
        "  [PASS] [COORDINATE / FUNCTION REGRESSION] Hardened CLI FASTA-to-structure validation verified "
        "(2/2 genuine external mmCIFs pass; 7/7 invalid counterexamples rejected with exact error codes)",
        flush=True,
    )


def verify_v321_full_replicates_offline(res: Path):
    """Recompute ALL 69,781 mapped genes' BSI & ALL 12/12 primary tier r_kk from full long replicate table."""
    long_df = pd.read_csv(res / "V321_whole_transcriptome_6sp_full_replicates_long.csv.gz", low_memory=False)
    sm_df = pd.read_csv(res / "V321_whole_transcriptome_6sp_sample_metadata.csv")
    gl = pd.read_csv(res / "V32_whole_proteome_6sp_gene_ledger.csv.gz", low_memory=False)
    saved_rel = pd.read_csv(res / "V32_whole_transcriptome_reliability_by_tier.csv")

    assert len(long_df) == 479472, f"Expected 479,472 long replicate rows, got {len(long_df)}"
    assert len(sm_df) == 45
    um_e = sm_df[(sm_df["short"] == "Umay") & (sm_df["phase"] == "early")]
    um_l = sm_df[(sm_df["short"] == "Umay") & (sm_df["phase"] == "late")]
    assert len(um_e) == 9 and len(um_l) == 6, f"Expected U. maydis 9 early + 6 late, got {len(um_e)} + {len(um_l)}"

    mapped = gl[gl["source_gene_id"].notna() & (gl["source_gene_id"].astype(str).str.strip() != "")].copy()
    assert len(mapped) == 69781

    piv_phase = long_df.groupby(["short", "accession", "phase"])["log2_expression"].mean().unstack("phase").reset_index()
    piv_phase["bsi_recomp"] = piv_phase["early"] - piv_phase["late"]
    chk = mapped[["short", "accession", "bsi"]].merge(piv_phase[["short", "accession", "bsi_recomp"]], on=["short", "accession"])
    assert len(chk) == 69781
    max_dbsi = float((chk["bsi"] - chk["bsi_recomp"]).abs().max())
    um_chk = chk[chk["short"] == "Umay"]
    assert len(um_chk) == 6754
    um_max_dbsi = float((um_chk["bsi"] - um_chk["bsi_recomp"]).abs().max())
    assert max_dbsi < 1e-5 and um_max_dbsi < 1e-5

    max_drkk = 0.0
    n_checked = 0
    for short in ["Mror", "Umay", "Cgra", "Chig", "Corb", "Fgra"]:
        sub_l = long_df[long_df["short"] == short]
        mat = sub_l.pivot(index="source_gene_id", columns="sample_id", values="log2_expression")
        ec = sm_df[(sm_df["short"] == short) & (sm_df["phase"] == "early")]["sample_id"].tolist()
        lc = sm_df[(sm_df["short"] == short) & (sm_df["phase"] == "late")]["sample_id"].tolist()
        g_sp = mapped[(mapped["short"] == short) & (mapped["expressed"] == True)]
        for tlbl, tmask in [
            ("NoSPTM_Operational", g_sp["gene_tier_mature"] == "NoSPTM_Operational"),
            ("Secreted_SSP_35_350_Mature_All", g_sp["gene_tier_mature"].isin([
                "Secreted_SSP_35_350_Mature_Annotated", "Secreted_SSP_35_350_Mature_Unannotated",
            ])),
        ]:
            genes = sorted(g_sp.loc[tmask, "source_gene_id"].astype(str).tolist())
            rkk_recomp = _compute_disjoint_gene_rkk(mat, ec, lc, genes)
            srow = saved_rel[(saved_rel["short"] == short) & (saved_rel["gene_tier"] == tlbl)].iloc[0]
            dr = abs(rkk_recomp - float(srow["gene_rkk"]))
            max_drkk = max(max_drkk, dr)
            assert dr < 1e-4, f"r_kk mismatch on {short} {tlbl}: {rkk_recomp} vs {srow['gene_rkk']}"
            n_checked += 1
    assert n_checked == 12
    print(
        f"  [PASS] [RAW-INPUT RECOMPUTATION] 479,472-row 6-species full long replicates (45 samples; U. maydis 9 early + 6 late) -> "
        f"all 69,781 genes BSI (max |dBSI|={max_dbsi:.2e}) & all 12/12 primary r_kk (max |dr_kk|={max_drkk:.2e})",
        flush=True,
    )


def verify_v321_closeout(root: Path, res: Path, raw_expression: bool):
    print("\n=== [10/10] V3.2.1 FINAL TARGETED CLOSEOUT: PROTOCOL, HARDENED CLI, FULL REPLICATES & DIAGNOSTICS ===", flush=True)

    # 1. Protocol v3.2.1 LF + SHA-256
    pj = root / "protocol" / "protocol_v3_2_1_final_closeout.json"
    ps = root / "protocol" / "protocol_v3_2_1_final_closeout_sha256.txt"
    raw = pj.read_bytes()
    assert b"\r\n" not in raw, "protocol_v3_2_1_final_closeout.json must use LF"
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == ps.read_text(encoding="utf-8").strip().split()[0]
    print(f"  [PASS] [LEDGER CONSISTENCY] Protocol v3.2.1 LF + SHA-256 verified ({sha[:16]}...)", flush=True)

    # 2. Hardened CLI validation live regression
    verify_v321_cli_input_validation_regression(res)

    # 3. Genuine external CLI E2E audit CSV & log
    cli_aud = pd.read_csv(res / "V321_cli_genuine_external_and_counterexample_audit.csv")
    assert len(cli_aud) == 10
    assert int((cli_aud["cli_outcome"] == "PASS_VALID").sum()) == 4
    assert int(cli_aud["cli_outcome"].str.startswith("REJECTED_").sum()) == 6
    e2e_log = (res / "V321_cli_standalone_e2e_log.txt").read_text(encoding="utf-8")
    assert "N1J564" in e2e_log and "A0A7U2ES10" in e2e_log and "BAD_N1J564" in e2e_log and "EXIT CODE: 0" in e2e_log
    print("  [PASS] [LEDGER CONSISTENCY] V3.2.1 isolated native Linux CLI E2E audit verified (10/10 valid & counterexample assertions)", flush=True)

    # 4. Full 479,472-row 6-species long replicate recomputation (when --raw-expression)
    if raw_expression:
        verify_v321_full_replicates_offline(res)

    # 5. SMD (8/60 > 0.25, max 0.567), BH15 (Cgra-Fgra 0.005, Corb-Fgra 0.116), & RBH-absent structural match rates
    smd = pd.read_csv(res / "V321_whole_transcriptome_matched_covariate_smd.csv")
    assert len(smd) == 60
    gt = smd[smd["abs_smd_after_gt_025"] == True]
    assert len(gt) == 8 and (gt["covariate"] == "log_mean_mature_len").all()
    assert abs(float(smd["smd_after_matching"].abs().max()) - 0.5671) < 0.002

    bh15 = pd.read_csv(res / "V321_whole_transcriptome_exploratory_bh15.csv")
    assert len(bh15) == 15
    cg_fg = bh15[(bh15["sp_a"] == "Cgra") & (bh15["sp_b"] == "Fgra")].iloc[0]
    co_fg = bh15[(bh15["sp_a"] == "Corb") & (bh15["sp_b"] == "Fgra")].iloc[0]
    assert abs(float(cg_fg["q_bh15_all_vs_ssp"]) - 0.005) < 0.001
    assert abs(float(co_fg["q_bh15_all_vs_ssp"]) - 0.1162) < 0.002

    rbh_s = pd.read_csv(res / "V321_cross_phylum_rbh_absent_structural_match_audit.csv")
    assert len(rbh_s) == 8
    r1_m = float((100.0 * rbh_s["n_with_partner_R1_alnTM50"] / rbh_s["n_rbh_absent_folded_ssps_both_sides"]).median())
    r2_m = float((100.0 * rbh_s["n_with_partner_R2_minTM50"] / rbh_s["n_rbh_absent_folded_ssps_both_sides"]).median())
    assert abs(r1_m - 53.22) < 0.15 and abs(r2_m - 37.27) < 0.15
    print(
        "  [PASS] [LEDGER CONSISTENCY] V3.2.1 diagnostics verified "
        f"(SMD 8/60 |SMD|>0.25 max=0.567; BH15 Cgra-Fgra q=0.005 / Corb-Fgra q=0.116; "
        f"RBH-absent cross-phylum structural match accession-first median {r1_m:.1f}% R1 / {r2_m:.1f}% R2)",
        flush=True,
    )

    print("\nALL V3.2.1 STANDALONE REPLAY & RECOMPUTATION CHECKS PASSED (0 DISCREPANCIES)!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Standalone offline replay & recomputation for SUSS Effector Atlas V3.2.1.")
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
    verify_v321_closeout(root, res, raw_expression=args.raw_expression)


if __name__ == "__main__":
    main()
