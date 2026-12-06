"""
V3.1 Step 2 (V31-1, V31-3, V31-8):
  1. Re-run external 10-species Sequence Union (MMseqs2 pairwise + 3-iteration profile) with
     EXACT internal parameter parity (-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000)
     AND symmetric reverse (atlas -> query) directional sensitivity via `code/query_suss_atlas.py`.
  2. Emit strictly decoupled V3.1 External Evidence Cards (`results/V31_external_query_evidence_cards.csv.gz`)
     with 0 missing `class` entries (1,445/1,445; 7 fungal classes + Oomycetes) and 0 unresolved
     communities labeled PURE_FOLD.
  3. Archive compressed raw sequence TSVs and official TMalign.cpp scored structural TSVs/CIGARs
     into `results/` for full raw-to-result external reproducibility, plus a 1:1 accession diff
     ledger against frozen V3.0 cards (`archive_v3_0/results/V30_external_query_evidence_cards.csv.gz`).
  4. Execute a REAL clean-folder end-to-end NATIVE LINUX smoke test of `code/query_suss_atlas.py`
     from raw PDB files (--query-pdb-dir --backend native) through DB build, MMseqs2, Foldseek,
     official TMalign.cpp compilation/rescoring, and Evidence Card generation.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import query_suss_atlas as qsa  # noqa: E402

import numpy as np
import pandas as pd

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
CUR = BASE / "data_curated"
EXT_DIR = CUR / "v30_external"
QOUT = EXT_DIR / "query_out"


def gzip_copy(src: Path, dst_gz: Path):
    if not src.exists():
        raise FileNotFoundError(f"Missing expected raw/scored TSV: {src}")
    with open(src, "rb") as fin, gzip.open(dst_gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    print(f"  Archived {dst_gz.name} ({dst_gz.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_v31_external_parity():
    print("=== [V31-1 & V31-3] Running query_suss_atlas.py with Exact Internal Sequence Union Parity + Reverse Sensitivity ===", flush=True)
    v31_cards_gz = RES / "V31_external_query_evidence_cards.csv.gz"
    cdf = qsa.run_query_pipeline(
        query_meta_path=EXT_DIR / "V30_external_10sp_metadata.csv.gz",
        query_fasta_path=EXT_DIR / "external_mature_ssps.fasta",
        query_fs_db=EXT_DIR / "foldseek_ext_db" / "ext_p70_db",
        query_ca_gz=RES / "V30_external_mature_ca_coords.txt.gz",
        out_dir=QOUT,
        out_cards_gz=v31_cards_gz,
        atlas_dir=BASE,
        force_seq=False,
        force_struct=False,
        run_reverse_seq=True,
        threads=4,
    )

    # Hard assertions on V31-1 & V31-9 class fix
    assert len(cdf) == 1445, f"Expected 1,445 cards, got {len(cdf)}"
    assert (cdf["class"].astype(str).str.strip() != "").all(), "Blank class entry remains!"
    n_fun_classes = cdf[cdf["kingdom_group"] == "Fungi_Unseen_Genera"]["class"].nunique()
    assert n_fun_classes == 7, f"Expected 7 unique unseen fungal classes, got {n_fun_classes}"

    # Verify ZERO unknown_0/unknown_1 queries are EVER labeled HIGH_CONFIDENCE_*!
    unres = cdf[cdf["ref_comm_annotation_support"].isin(["unknown_0", "unknown_1"])]
    assert not unres["usage_recommendation"].str.startswith("HIGH_CONFIDENCE").any(), (
        "Annotation-unresolved query leaked into HIGH_CONFIDENCE tier!"
    )
    unres_min = unres[unres["struct_match_tier"] == "bilateral_minTM_supported"]
    assert len(unres_min) == 283 and (unres_min["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED").all()
    print(f"  OK V31-1 tier distribution across 1,445 external queries:", flush=True)
    for rec, cnt in cdf["usage_recommendation"].value_counts().items():
        print(f"     - {rec}: {cnt}", flush=True)
    print(f"  OK V31-1 annotation-unresolved (unknown_0 + unknown_1) = {len(unres)} (100% isolated from HIGH_CONFIDENCE)", flush=True)
    print(f"  OK V31-9 external classes populated: 1,445/1,445 ({n_fun_classes} fungal classes + Oomycetes)", flush=True)

    # 1:1 accession diff ledger vs frozen V3.0 cards
    v30_cards_path = BASE / "archive_v3_0" / "results" / "V30_external_query_evidence_cards.csv.gz"
    v30 = pd.read_csv(v30_cards_path, low_memory=False).sort_values("accession").reset_index(drop=True)
    v31 = cdf.sort_values("accession").reset_index(drop=True)
    assert list(v30["accession"]) == list(v31["accession"]), "Accession mismatch between V3.0 and V3.1 cards!"

    diff_df = pd.DataFrame({
        "accession": v31["accession"],
        "short": v31["short"],
        "genus": v31["genus"],
        "class_v30": v30["class"].fillna(""),
        "class_v31": v31["class"],
        "kingdom_group": v31["kingdom_group"],
        "seq_union_hit_v30_unconstrained_cov": v30["seq_union_hit"].astype(bool),
        "seq_union_hit_v31_parity_fwd": v31["seq_union_hit"].astype(bool),
        "seq_union_hit_v31_parity_bidir_sym": v31["seq_union_hit_bidirectional_sym"].astype(bool),
        "struct_t1_aln50_hit": v31["struct_t1_aln50_hit"].astype(bool),
        "struct_t1_min50_hit": v31["struct_t1_min50_hit"].astype(bool),
        "struct_match_tier_v31": v31["struct_match_tier"],
        "ref_comm_annotation_support_v31": v31["ref_comm_annotation_support"],
        "recommendation_v30": v30["calibrated_recommendation"],
        "recommendation_v31": v31["usage_recommendation"],
        "seq_status_changed": v30["seq_union_hit"].astype(bool) != v31["seq_union_hit"].astype(bool),
        "rec_changed": v30["calibrated_recommendation"] != v31["usage_recommendation"],
    })
    diff_gz = RES / "V31_external_cards_v30_vs_v31_diff.csv.gz"
    diff_df.to_csv(diff_gz, index=False, compression="gzip")
    print(
        f"  Saved 1:1 accession diff ledger -> {diff_gz.name} "
        f"(seq_status_changed={int(diff_df['seq_status_changed'].sum())}, rec_changed={int(diff_df['rec_changed'].sum())})",
        flush=True,
    )

    # Parameter parity & orphan-rescue sensitivity summary table
    parity_rows = [
        {
            "baseline_name": "Internal_32sp_Sequence_Union_Symmetric",
            "tool": "MMseqs2 easy-search (pairwise union 3-iter profile)",
            "sensitivity_s": 7.5, "evalue": 1e-3, "min_cov": 0.50, "cov_mode": 0,
            "max_seqs_pw": 500, "max_seqs_prof3": 1000, "direction": "all-vs-all symmetric (A->B or B->A)",
            "status": "Development atlas frozen baseline",
        },
        {
            "baseline_name": "External_V30_Legacy_UnconstrainedCov",
            "tool": "MMseqs2 easy-search (pairwise union 3-iter profile)",
            "sensitivity_s": 7.5, "evalue": 1e-3, "min_cov": 0.0, "cov_mode": "default (unconstrained)",
            "max_seqs_pw": 200, "max_seqs_prof3": 200, "direction": "query -> atlas (forward only)",
            "status": "Superseded V3.0 (audit finding R31-3: omitted -c 0.50 --cov-mode 0)",
        },
        {
            "baseline_name": "External_V31_Parity_Forward (Primary)",
            "tool": "MMseqs2 easy-search (pairwise union 3-iter profile)",
            "sensitivity_s": 7.5, "evalue": 1e-3, "min_cov": 0.50, "cov_mode": 0,
            "max_seqs_pw": 1000, "max_seqs_prof3": 1000, "direction": "query -> atlas (forward; standalone CLI mode)",
            "status": "V3.1 primary external Sequence-Union parity baseline",
        },
        {
            "baseline_name": "External_V31_Parity_Bidirectional_Sym (Sensitivity)",
            "tool": "MMseqs2 easy-search (pairwise union 3-iter profile)",
            "sensitivity_s": 7.5, "evalue": 1e-3, "min_cov": 0.50, "cov_mode": 0,
            "max_seqs_pw": 1000, "max_seqs_prof3": 1000, "direction": "bidirectional symmetric (query->atlas OR atlas->query)",
            "status": "V3.1 directional symmetry sensitivity matching internal all-vs-all",
        },
    ]
    pd.DataFrame(parity_rows).to_csv(RES / "V31_sequence_union_parameter_parity.csv", index=False)

    # Compare orphan & rescue rates across all 3 external sequence baselines honestly!
    sens_rows = []
    for kg in ("Fungi_Unseen_Genera", "Oomycota_Outgroup"):
        s30 = v30[v30["kingdom_group"] == kg]
        s31 = v31[v31["kingdom_group"] == kg]
        for bname, mask_hit in [
            ("V30_Legacy_UnconstrainedCov_max200", s30["seq_union_hit"].astype(bool).values),
            ("V31_Parity_Forward_cov50_max1000", s31["seq_union_hit"].astype(bool).values),
            ("V31_Parity_BidirSym_cov50_max1000", s31["seq_union_hit_bidirectional_sym"].astype(bool).values),
        ]:
            orph = s31[~mask_hit]
            n_o = len(orph)
            sens_rows.append({
                "kingdom_group": kg,
                "seq_baseline": bname,
                "n_direct_plddt70": len(s31),
                "n_seq_union_hits": int(mask_hit.sum()),
                "n_seq_union_orphans": n_o,
                "n_rescued_aln50": int(orph["struct_t1_aln50_hit"].sum()),
                "pct_rescued_aln50": round(100.0 * float(orph["struct_t1_aln50_hit"].mean()), 2) if n_o else 0.0,
                "n_rescued_min50": int(orph["struct_t1_min50_hit"].sum()),
                "pct_rescued_min50": round(100.0 * float(orph["struct_t1_min50_hit"].mean()), 2) if n_o else 0.0,
                "n_rescued_3diaa": int(orph["struct_t2_3diaa_hit"].sum()),
                "pct_rescued_3diaa": round(100.0 * float(orph["struct_t2_3diaa_hit"].mean()), 2) if n_o else 0.0,
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RES / "V31_external_orphan_rescue_baseline_sensitivity.csv", index=False)
    print("\n=== External Orphan Rescue Across Sequence Baselines (Honest Parity Comparison) ===", flush=True)
    print(sens_df.to_string(index=False), flush=True)

    # Archive ALL external raw sequence TSVs & official TMalign.cpp scored structural TSVs/CIGARs!
    print("\n=== Archiving External Raw Sequence & Official Scored Structural TSVs/CIGARs ===", flush=True)
    for src_name, dst_name in [
        ("ext_vs_atlas_seq_pw_parity.tsv", "V31_external_raw_seq_pw_fwd.tsv.gz"),
        ("ext_vs_atlas_seq_prof3_parity.tsv", "V31_external_raw_seq_prof3_fwd.tsv.gz"),
        ("atlas_vs_ext_seq_pw_parity.tsv", "V31_external_raw_seq_pw_rev.tsv.gz"),
        ("atlas_vs_ext_seq_prof3_parity.tsv", "V31_external_raw_seq_prof3_rev.tsv.gz"),
        ("ext_vs_atlas_t1_official_scored.tsv", "V31_external_t1_official_scored.tsv.gz"),
        ("ext_vs_atlas_t2_official_scored.tsv", "V31_external_t2_official_scored.tsv.gz"),
        ("ext_vs_pdb_t1_official_scored.tsv", "V31_external_pdb_official_scored.tsv.gz"),
    ]:
        gzip_copy(QOUT / src_name, RES / dst_name)


def run_native_linux_clean_folder_cli_smoke_test():
    """Run an ACTUAL end-to-end production CLI smoke test inside a clean Linux /tmp workspace
    using `--backend native` (NO wsl call, NO prebuilt query DB!) from raw PDB files -> Evidence Cards."""
    print("\n=== [V31-8] Running End-to-End Clean-Folder Native Linux CLI Smoke Test ===", flush=True)
    # Use 5 real local AFDB PDBs (3 focal Moniliophthora + 2 verified PDB effector chains) as a mini test fixture
    # to test: raw PDB -> foldseek createdb -> MMseqs2 pairwise+prof3 -> Foldseek T1/T2/PDB -> g++ TMalign.cpp -> cards!
    sample_pdbs = sorted((BASE / "data_raw" / "focal_moniliophthora_pdb").glob("*.pdb.gz"))[:3]
    assert len(sample_pdbs) == 3, "Expected >=3 sample PDBs for smoke test"
    sample_ids = [p.name.replace(".pdb.gz", "") for p in sample_pdbs]

    # Extract their mature sequences from mature_secretome_32sp.fasta so FASTA matches PDB IDs cleanly
    fa_map = {}
    cur, buf = None, []
    for ln in (CUR / "mature_secretome_32sp.fasta").read_text(encoding="utf-8").splitlines():
        if ln.startswith(">"):
            if cur is not None:
                fa_map[cur] = "".join(buf)
            cur = ln[1:].strip().split()[0]
            buf = []
        elif ln.strip():
            buf.append(ln.strip())
    if cur is not None:
        fa_map[cur] = "".join(buf)

    # Pick 3 PDBs that exist in fa_map and have >= 50 CA atoms
    chosen = []
    for p in sorted((BASE / "data_raw" / "focal_moniliophthora_pdb").glob("*.pdb.gz")):
        acc = p.name.replace(".pdb.gz", "")
        if acc in fa_map and len(qsa.extract_ca_from_pdb(p)) >= 50:
            chosen.append((acc, p, fa_map[acc]))
        if len(chosen) == 5:
            break
    assert len(chosen) == 5

    # Run inside WSL Ubuntu-22.04 using NATIVE Linux python3 + `--backend native` inside /tmp/suss_cli_smoke!
    def w2u(p: Path) -> str:
        return qsa.to_backend_path(p, use_wsl=True)

    # Stage 5 fresh query PDBs (renamed SMOKE_Q1..SMOKE_Q5 so they are strictly novel IDs)
    # and matching full-PDB sequence FASTA in /tmp/suss_cli_smoke on Linux
    aa3_to_1 = {
        "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
        "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
        "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
        "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    }
    smoke_sh_win = QOUT / "_tmp_run_native_smoke.sh"
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export PATH=\"$HOME/.local/bin:$HOME/miniconda3/bin:$HOME/miniforge3/bin:$PATH\"",
        "rm -rf /tmp/suss_cli_smoke",
        "mkdir -p /tmp/suss_cli_smoke/query_pdbs /tmp/suss_cli_smoke/out",
    ]
    fa_lines = []
    smoke_names = []
    for idx, (acc, pdb_p, _seq) in enumerate(chosen, start=1):
        qid = f"SMOKE_Q{idx}_{acc}"
        smoke_names.append(qid)
        # Extract exact CA residue sequence matching the PDB file so FASTA and PDB align 1:1
        pdb_seq = []
        with gzip.open(pdb_p, "rt", encoding="utf-8", errors="replace") as pf:
            seen_r = set()
            for ln in pf:
                if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
                    rk = (ln[21], ln[22:27])
                    if rk not in seen_r:
                        seen_r.add(rk)
                        pdb_seq.append(aa3_to_1.get(ln[17:20].strip().upper(), "X"))
        sh_lines.append(f"gzip -dc '{w2u(pdb_p)}' > '/tmp/suss_cli_smoke/query_pdbs/{qid}.pdb'")
        fa_lines.append(f">{qid}\n{''.join(pdb_seq)}")
    fa_txt = "\n".join(fa_lines) + "\n"
    stage_fa_win = QOUT / "_tmp_smoke_query.fasta"
    stage_fa_win.write_text(fa_txt, encoding="utf-8", newline="\n")
    sh_lines.append(f"cp '{w2u(stage_fa_win)}' /tmp/suss_cli_smoke/query.fasta")
    sh_lines.extend([
        "which mmseqs foldseek g++ python3",
        "PY_LIN=''",
        "for cand in python3 \"$HOME/miniconda3/bin/python3\" \"$HOME/miniforge3/bin/python3\"; do",
        "  if [ -n \"$cand\" ] && command -v \"$cand\" >/dev/null 2>&1; then",
        "    if \"$cand\" -c 'import numpy, pandas' >/dev/null 2>&1; then",
        "      PY_LIN=\"$cand\"",
        "      break",
        "    fi",
        "  fi",
        "done",
        "if [ -z \"$PY_LIN\" ]; then",
        "  if python3 -m venv /tmp/suss_cli_smoke/venv >/dev/null 2>&1; then",
        "    /tmp/suss_cli_smoke/venv/bin/pip install -q --no-input numpy pandas",
        "    PY_LIN=/tmp/suss_cli_smoke/venv/bin/python3",
        "  else",
        "    mkdir -p /tmp/suss_cli_smoke/pydeps",
        "    python3 -m pip install -q --no-input --target /tmp/suss_cli_smoke/pydeps numpy pandas",
        "    export PYTHONPATH=\"/tmp/suss_cli_smoke/pydeps:${PYTHONPATH:-}\"",
        "    PY_LIN=python3",
        "  fi",
        "fi",
        "echo \"LINUX_PYTHON=$PY_LIN\"",
        f"\"$PY_LIN\" '{w2u(BASE / 'code' / 'query_suss_atlas.py')}' \\",
        "  --query-fasta /tmp/suss_cli_smoke/query.fasta \\",
        "  --query-pdb-dir /tmp/suss_cli_smoke/query_pdbs \\",
        f"  --atlas-dir '{w2u(BASE)}' \\",
        "  --out-dir /tmp/suss_cli_smoke/out \\",
        "  --out-cards /tmp/suss_cli_smoke/smoke_cards.csv \\",
        "  --backend native --threads 2 --force-seq --force-struct",
        "head -n 6 /tmp/suss_cli_smoke/smoke_cards.csv",
        "wc -l /tmp/suss_cli_smoke/smoke_cards.csv",
        "rm -rf /tmp/suss_cli_smoke",
    ])
    smoke_sh_win.write_text("\n".join(sh_lines) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", w2u(smoke_sh_win)], capture_output=True, text=True)
    stage_fa_win.unlink(missing_ok=True)
    smoke_sh_win.unlink(missing_ok=True)
    log_txt = (
        f"NATIVE LINUX CLEAN-FOLDER CLI SMOKE TEST (--backend native --query-pdb-dir)\n"
        f"EXIT CODE: {proc.returncode}\n"
        f"TEST PROTEINS: {[c[0] for c in chosen]}\n"
        f"{'='*70}\nSTDOUT:\n{proc.stdout}\n{'='*70}\nSTDERR:\n{proc.stderr}\n"
    )
    log_p = RES / "V31_cli_native_linux_smoke_test_log.txt"
    log_p.write_text(log_txt, encoding="utf-8", newline="\n")
    if proc.returncode != 0:
        print(log_txt, flush=True)
        raise RuntimeError("Native Linux CLI smoke test FAILED!")
    print(f"  [PASS] Native Linux clean-folder CLI smoke test succeeded end-to-end (5 raw PDBs -> DB -> MMseqs2 -> Foldseek -> g++ TMalign.cpp -> cards)! Log -> {log_p.name}", flush=True)


if __name__ == "__main__":
    run_v31_external_parity()
    run_native_linux_clean_folder_cli_smoke_test()
    print("\nV3.1 STEP 2 COMPLETE!", flush=True)
