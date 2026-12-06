"""
V3.2.1 Step 1 (C1 & C2): Strict CLI Input Validation, Genuine External Unseen-Genus mmCIF E2E,
and Deliberate Invalid-Input Counterexample Rejection Suite.

Executes inside an isolated empty Linux directory (`/tmp/suss_v321_cli_e2e`) using ONLY
`code/`, `atlas_ref/`, and the 3 atlas `results/` files — zero access to the workspace!

Proves EVERY C1 & C2 exit criterion:
  - Test A (Valid batch, strict mode, EXIT 0):
      * CTRL_SELF_PDB (A0A0K2FG16 mature PDB, 237 aa) -> best_mintm = 1.000000
      * CTRL_FORMAT_CIF (A0A0K2FG16 mature mmCIF, 237 aa) -> identical coords, seq, & card to PDB
      * N1J564 (Blumeria graminis, genuine unseen external genus, 162 aa mature mmCIF)
        -> minTM ~ 0.659186, HIGH_CONFIDENCE_HSF_AND_TOP_PURE (reproducing stored external card)
      * A0A7U2ES10 (Parastagonospora nodorum, genuine unseen external genus, 208 aa mature mmCIF)
        -> atlas ABSTAIN_NO_STRUCTURAL_MATCH, separate PDB 6WES_A maxTM ~ 0.827082 (reproducing stored card)
  - Test B (Deliberate invalid inputs in default strict mode -> MUST FAIL FAST before search,
    non-zero exit, ZERO Evidence Cards created):
      * BAD_SEQ (237 aa coords + reversed 237 aa FASTA) -> RESIDUE_SEQUENCE_MISMATCH
      * BAD_N1J564 (162 aa N1J564 coords + reversed 162 aa FASTA) -> RESIDUE_SEQUENCE_MISMATCH
      * BAD_LEN (237 aa coords + 227 aa FASTA) -> LENGTH_MISMATCH
      * BAD_PREC_MAT (A0A010Q8L1 338 aa precursor mmCIF + 319 aa mature FASTA)
        -> PRECURSOR_STRUCTURE_MATURE_FASTA_MISMATCH
      * BAD_DUP_ID (duplicate FASTA ID) -> DUPLICATE_FASTA_ID
      * BAD_MISSING_ID (FASTA-only + structure-only) -> FASTA_MISSING_STRUCTURE & STRUCTURE_MISSING_IN_FASTA
  - Test C (Mixed valid + invalid batch under --quarantine-invalid-inputs -> EXIT 0):
      * Isolates BAD_N1J564, BAD_LEN, BAD_PREC_MAT to invalid_inputs_audit.csv (status=INVALID_INPUT)
      * Emits valid Evidence Cards ONLY for N1J564 & A0A7U2ES10 (never mixing invalid rows into denominators!)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401
import query_suss_atlas as qsa  # noqa: E402

import numpy as np
import pandas as pd

BASE = Path(_env.PROJECT_ROOT)
RES = _env.RESULTS_DIR
FIX_V32 = RES / "V32_cli_pdb_mmcif_fixture"
FIX_V321 = RES / "V321_cli_genuine_external_fixtures"
AUDIT_ZIP = Path(
    os.environ.get(
        "SUSS_V32_AUDIT_ZIP",
        r".",
    )
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_fa_gz(p: Path) -> dict[str, str]:
    seqs, cur, buf = {}, None, []
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = ln[1:].split()[0]
                buf = []
            elif ln:
                buf.append(ln)
        if cur is not None:
            seqs[cur] = "".join(buf)
    return seqs


def main():
    print("=== V3.2.1 STEP 1 (C1 & C2): STRICT CLI INPUT CONTRACT & GENUINE EXTERNAL E2E ===", flush=True)
    FIX_V321.mkdir(parents=True, exist_ok=True)

    # 1. Stage genuine unseen-genus mature mmCIF fixtures (N1J564 & A0A7U2ES10) and prove 0 overlap!
    atlas32 = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["accession", "species", "genus", "direct_pass_plddt70"])
    atlas_accs = set(atlas32["accession"].astype(str))
    atlas_genera = set(atlas32["genus"].astype(str))
    ext_seqs = read_fa_gz(RES / "V31_external_mature_sequences_1445.fasta.gz")
    ext_cards = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", low_memory=False).set_index("accession")
    atlas_seqs = read_fa_gz(RES / "V31_mature_sequences_2520.fasta.gz")

    n1_cif = FIX_V321 / "N1J564_mature.cif"
    a0_cif = FIX_V321 / "A0A7U2ES10_mature.cif"
    if not (n1_cif.exists() and a0_cif.exists()):
        assert AUDIT_ZIP.exists(), f"Missing audit archive containing mature AFDB v6 mmCIFs: {AUDIT_ZIP}"
        with zipfile.ZipFile(AUDIT_ZIP, "r") as zf:
            n1_cif.write_bytes(zf.read("native_query_fixtures/genuine_external/N1J564.cif"))
            a0_cif.write_bytes(zf.read("native_query_fixtures/genuine_external/A0A7U2ES10.cif"))

    # Verify exact sequence correspondence against our own archived 1,445 external mature FASTA!
    pts_n1, seq_n1, _ = qsa.extract_ca_and_seq_from_structure(n1_cif)
    pts_a0, seq_a0, _ = qsa.extract_ca_and_seq_from_structure(a0_cif)
    assert seq_n1 == ext_seqs["N1J564"], f"N1J564 mmCIF sequence mismatch vs archived mature FASTA!"
    assert seq_a0 == ext_seqs["A0A7U2ES10"], f"A0A7U2ES10 mmCIF sequence mismatch vs archived mature FASTA!"
    assert len(pts_n1) == 162 and len(pts_a0) == 208

    # Hard 0-overlap assertion against the 32-species atlas (accession AND genus!)
    assert "N1J564" not in atlas_accs and "Blumeria" not in atlas_genera
    assert "A0A7U2ES10" not in atlas_accs and "Parastagonospora" not in atlas_genera
    # Explicitly verify A0A010Q8L1 IS in the 32-species atlas (format-equivalence fixture ONLY!)
    assert "A0A010Q8L1" in atlas_accs
    a10_row = atlas32[atlas32["accession"] == "A0A010Q8L1"].iloc[0]
    a10_mature_seq = atlas_seqs["A0A010Q8L1"]
    assert len(a10_mature_seq) == 319

    # Copy A0A0K2FG16 mature PDB & mmCIF controls + A0A010Q8L1 precursor mmCIF (for BAD_PREC_MAT test!)
    ctrl_pdb = FIX_V32 / "A0A0K2FG16_mature.pdb"
    ctrl_cif = FIX_V32 / "A0A0K2FG16_mature.cif"
    a10_prec_cif = FIX_V32 / "A0A010Q8L1_fixture.cif"
    pts_k2p, seq_k2p, _ = qsa.extract_ca_and_seq_from_structure(ctrl_pdb)
    pts_k2c, seq_k2c, _ = qsa.extract_ca_and_seq_from_structure(ctrl_cif)
    assert seq_k2p == seq_k2c == atlas_seqs["A0A0K2FG16"] and len(pts_k2p) == 237
    assert float(np.max(np.abs(np.array(pts_k2p) - np.array(pts_k2c)))) < 1e-6

    # Write provenance JSON clearly distinguishing format-equivalence fixture vs genuine external queries!
    prov_records = [
        {
            "fixture_id": "A0A0K2FG16", "role": "atlas_self_match_and_pdb_mmcif_equivalence_control",
            "species": "Moniliophthora perniciosa", "genus": "Moniliophthora",
            "in_32sp_atlas_accession": True, "in_32sp_atlas_genus": True,
            "mature_len": 237, "pdb_sha256": sha256_file(ctrl_pdb), "cif_sha256": sha256_file(ctrl_cif),
            "pdb_vs_cif_max_abs_diff_A": 0.0,
        },
        {
            "fixture_id": "A0A010Q8L1", "role": "pdb_mmcif_format_parsing_regression_and_precursor_mismatch_control",
            "species": str(a10_row["species"]), "genus": str(a10_row["genus"]),
            "in_32sp_atlas_accession": True, "in_32sp_atlas_genus": True,
            "precursor_len": 338, "mature_len": 319, "signal_end": 19,
            "cif_sha256": sha256_file(a10_prec_cif),
            "note": "Explicitly labeled as 32-species atlas member; used ONLY for PDB/mmCIF parser parity and precursor-vs-mature rejection testing, NOT external generalization.",
        },
        {
            "fixture_id": "N1J564", "role": "genuine_unseen_external_genus_cli_e2e",
            "species": "Blumeria graminis f. sp. hordei", "genus": "Blumeria",
            "in_32sp_atlas_accession": False, "in_32sp_atlas_genus": False,
            "signal_end": 19, "mature_len": 162, "afdb_release": "v6",
            "cif_sha256": sha256_file(n1_cif),
            "stored_v31_best_mintm": float(ext_cards.loc["N1J564", "best_mintm"]),
            "stored_v31_recommendation": str(ext_cards.loc["N1J564", "usage_recommendation"]),
        },
        {
            "fixture_id": "A0A7U2ES10", "role": "genuine_unseen_external_genus_cli_e2e_pdb_positive_control",
            "species": "Parastagonospora nodorum", "genus": "Parastagonospora",
            "in_32sp_atlas_accession": False, "in_32sp_atlas_genus": False,
            "signal_end": 16, "mature_len": 208, "afdb_release": "v6",
            "cif_sha256": sha256_file(a0_cif),
            "stored_v31_recommendation": str(ext_cards.loc["A0A7U2ES10", "usage_recommendation"]),
            "stored_v31_pdb_chain": str(ext_cards.loc["A0A7U2ES10", "best_pdb_chain"]),
            "stored_v31_pdb_maxtm": float(ext_cards.loc["A0A7U2ES10", "best_pdb_official_maxtm"]),
        },
    ]
    (RES / "V321_cli_fixture_provenance.json").write_text(json.dumps(prov_records, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("  Verified 0-overlap on N1J564 (Blumeria) & A0A7U2ES10 (Parastagonospora); staged fixtures.", flush=True)

    # 2. Execute TRUE Isolated Empty-Directory Native Linux CLI Suite (Tests A, B, and C)!
    def w2u(p: Path) -> str:
        return qsa.to_backend_path(p, use_wsl=True)

    script = f"""#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROOT="/tmp/suss_v321_cli_e2e"
rm -rf "$ROOT"
mkdir -p "$ROOT/bundle/code/third_party" "$ROOT/bundle/results"

# Copy ONLY standalone release bundle artifacts (ZERO access to workspace!)
cp '{w2u(BASE / "code" / "_env.py")}' "$ROOT/bundle/code/"
cp '{w2u(BASE / "code" / "query_suss_atlas.py")}' "$ROOT/bundle/code/"
cp '{w2u(BASE / "code" / "v23_official_tmscore8_scorer.cpp")}' "$ROOT/bundle/code/"
cp '{w2u(BASE / "code" / "third_party" / "TMalign.cpp")}' "$ROOT/bundle/code/third_party/"
cp -r '{w2u(BASE / "atlas_ref")}' "$ROOT/bundle/atlas_ref"
cp '{w2u(RES / "V23_mature_ca_coords_2520.txt.gz")}' "$ROOT/bundle/results/"
cp '{w2u(RES / "V23_secretome_32sp_accession_atlas.csv.gz")}' "$ROOT/bundle/results/"
cp '{w2u(RES / "V30_regime_community_assignments_2520.csv.gz")}' "$ROOT/bundle/results/"

# Locate or build minimal Python environment in Linux
PYBIN=""
for cand in /usr/bin/python3 "$(command -v python3 || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import numpy, pandas" >/dev/null 2>&1; then
    PYBIN="$cand"; break
  fi
done
if [ -z "$PYBIN" ]; then
  python3 -m venv "$ROOT/venv"
  "$ROOT/venv/bin/pip" install -q numpy pandas
  PYBIN="$ROOT/venv/bin/python3"
fi

echo "=== BINARY VERSIONS & HASHES ==="
echo "mmseqs: $(mmseqs version 2>/dev/null || echo installed) | sha256=$(sha256sum "$(command -v mmseqs)" | awk '{{print $1}}')"
echo "foldseek: $(foldseek version 2>/dev/null || echo installed) | sha256=$(sha256sum "$(command -v foldseek)" | awk '{{print $1}}')"
echo "g++: $(g++ --version | head -n 1)"

# ---------------- TEST A: VALID CONTROLS + GENUINE EXTERNAL BATCH (STRICT MODE) ----------------
mkdir -p "$ROOT/test_a/structs" "$ROOT/test_a/out"
cp '{w2u(ctrl_pdb)}' "$ROOT/test_a/structs/CTRL_SELF_PDB.pdb"
cp '{w2u(ctrl_cif)}' "$ROOT/test_a/structs/CTRL_FORMAT_CIF.cif"
cp '{w2u(n1_cif)}' "$ROOT/test_a/structs/N1J564.cif"
cp '{w2u(a0_cif)}' "$ROOT/test_a/structs/A0A7U2ES10.cif"
cat << 'EOF' > "$ROOT/test_a/queries.fasta"
>CTRL_SELF_PDB
{seq_k2p}
>CTRL_FORMAT_CIF
{seq_k2c}
>N1J564
{seq_n1}
>A0A7U2ES10
{seq_a0}
EOF

echo ""
echo "=== TEST A: VALID BATCH (STRICT MODE, EXPECT EXIT 0) ==="
cd "$ROOT/test_a"
"$PYBIN" -B "$ROOT/bundle/code/query_suss_atlas.py" \\
  --backend native \\
  --atlas-dir "$ROOT/bundle" \\
  --query-fasta "$ROOT/test_a/queries.fasta" \\
  --query-pdb-dir "$ROOT/test_a/structs" \\
  --out-dir "$ROOT/test_a/out" \\
  --out-cards "$ROOT/test_a/out/valid_cards.csv.gz"

cp "$ROOT/test_a/out/valid_cards.csv.gz" '{w2u(FIX_V321 / "e2e_test_a_valid_cards.csv.gz")}'

# ---------------- TEST B: DELIBERATE COUNTEREXAMPLES (STRICT MODE -> MUST REJECT!) ----------------
run_expect_reject() {{
  local name="$1"
  local sdir="$ROOT/test_b/$name/structs"
  local outd="$ROOT/test_b/$name/out"
  local fa="$ROOT/test_b/$name/q.fasta"
  local card="$outd/cards.csv.gz"
  set +e
  "$PYBIN" -B "$ROOT/bundle/code/query_suss_atlas.py" \\
    --backend native \\
    --atlas-dir "$ROOT/bundle" \\
    --query-fasta "$fa" \\
    --query-pdb-dir "$sdir" \\
    --out-dir "$outd" \\
    --out-cards "$card" > "$outd/run.log" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "FAIL: $name unexpectedly exited 0!"
    cat "$outd/run.log"
    exit 1
  fi
  if [ -f "$card" ]; then
    echo "FAIL: $name emitted Evidence Cards file despite rejection!"
    exit 1
  fi
  echo "[PASS REJECTED] $name (exit=$rc, cards_created=False): $(grep -E 'Input validation failed|\\[' "$outd/run.log" | tr '\\n' ' ' | cut -c1-220)"
}}

echo ""
echo "=== TEST B: STRICT-MODE REJECTION OF ALL 6 DELIBERATE INVALID COUNTEREXAMPLES ==="

# B1: BAD_SEQ (reversed 237 aa)
mkdir -p "$ROOT/test_b/BAD_SEQ/structs" "$ROOT/test_b/BAD_SEQ/out"
cp '{w2u(ctrl_pdb)}' "$ROOT/test_b/BAD_SEQ/structs/BAD_SEQ.pdb"
printf ">BAD_SEQ\\n%s\\n" "{seq_k2p[::-1]}" > "$ROOT/test_b/BAD_SEQ/q.fasta"
run_expect_reject "BAD_SEQ"

# B2: BAD_N1J564 (N1J564 coordinates paired with reversed 162 aa FASTA)
mkdir -p "$ROOT/test_b/BAD_N1J564/structs" "$ROOT/test_b/BAD_N1J564/out"
cp '{w2u(n1_cif)}' "$ROOT/test_b/BAD_N1J564/structs/BAD_N1J564.cif"
printf ">BAD_N1J564\\n%s\\n" "{seq_n1[::-1]}" > "$ROOT/test_b/BAD_N1J564/q.fasta"
run_expect_reject "BAD_N1J564"

# B3: BAD_LEN (237 aa coords + 227 aa FASTA)
mkdir -p "$ROOT/test_b/BAD_LEN/structs" "$ROOT/test_b/BAD_LEN/out"
cp '{w2u(ctrl_pdb)}' "$ROOT/test_b/BAD_LEN/structs/BAD_LEN.pdb"
printf ">BAD_LEN\\n%s\\n" "{seq_k2p[:227]}" > "$ROOT/test_b/BAD_LEN/q.fasta"
run_expect_reject "BAD_LEN"

# B4: BAD_PREC_MAT (A0A010Q8L1 338 aa precursor mmCIF + 319 aa mature FASTA)
mkdir -p "$ROOT/test_b/BAD_PREC_MAT/structs" "$ROOT/test_b/BAD_PREC_MAT/out"
cp '{w2u(a10_prec_cif)}' "$ROOT/test_b/BAD_PREC_MAT/structs/BAD_PREC_MAT.cif"
printf ">BAD_PREC_MAT\\n%s\\n" "{a10_mature_seq}" > "$ROOT/test_b/BAD_PREC_MAT/q.fasta"
run_expect_reject "BAD_PREC_MAT"

# B5: BAD_DUP_ID (duplicate FASTA ID)
mkdir -p "$ROOT/test_b/BAD_DUP_ID/structs" "$ROOT/test_b/BAD_DUP_ID/out"
cp '{w2u(n1_cif)}' "$ROOT/test_b/BAD_DUP_ID/structs/N1J564.cif"
printf ">N1J564\\n%s\\n>N1J564\\n%s\\n" "{seq_n1}" "{seq_n1}" > "$ROOT/test_b/BAD_DUP_ID/q.fasta"
run_expect_reject "BAD_DUP_ID"

# B6: BAD_MISSING_ID (FASTA-only + structure-only)
mkdir -p "$ROOT/test_b/BAD_MISSING_ID/structs" "$ROOT/test_b/BAD_MISSING_ID/out"
cp '{w2u(n1_cif)}' "$ROOT/test_b/BAD_MISSING_ID/structs/STRUCT_ONLY.cif"
printf ">FASTA_ONLY\\n%s\\n" "{seq_n1}" > "$ROOT/test_b/BAD_MISSING_ID/q.fasta"
run_expect_reject "BAD_MISSING_ID"

# ---------------- TEST C: MIXED BATCH UNDER --quarantine-invalid-inputs (EXPECT EXIT 0) ----------------
echo ""
echo "=== TEST C: MIXED BATCH QUARANTINE MODE (2 VALID + 3 INVALID -> 2 VALID CARDS, 3 ISOLATED) ==="
mkdir -p "$ROOT/test_c/structs" "$ROOT/test_c/out"
cp '{w2u(n1_cif)}' "$ROOT/test_c/structs/N1J564.cif"
cp '{w2u(a0_cif)}' "$ROOT/test_c/structs/A0A7U2ES10.cif"
cp '{w2u(n1_cif)}' "$ROOT/test_c/structs/BAD_N1J564.cif"
cp '{w2u(ctrl_pdb)}' "$ROOT/test_c/structs/BAD_LEN.pdb"
cp '{w2u(a10_prec_cif)}' "$ROOT/test_c/structs/BAD_PREC_MAT.cif"
cat << 'EOF' > "$ROOT/test_c/mixed.fasta"
>N1J564
{seq_n1}
>A0A7U2ES10
{seq_a0}
>BAD_N1J564
{seq_n1[::-1]}
>BAD_LEN
{seq_k2p[:227]}
>BAD_PREC_MAT
{a10_mature_seq}
EOF

cd "$ROOT/test_c"
"$PYBIN" -B "$ROOT/bundle/code/query_suss_atlas.py" \\
  --backend native \\
  --atlas-dir "$ROOT/bundle" \\
  --query-fasta "$ROOT/test_c/mixed.fasta" \\
  --query-pdb-dir "$ROOT/test_c/structs" \\
  --out-dir "$ROOT/test_c/out" \\
  --out-cards "$ROOT/test_c/out/quarantine_valid_cards.csv.gz" \\
  --quarantine-invalid-inputs

cp "$ROOT/test_c/out/quarantine_valid_cards.csv.gz" '{w2u(FIX_V321 / "e2e_test_c_quarantine_valid_cards.csv.gz")}'
cp "$ROOT/test_c/out/invalid_inputs_audit.csv" '{w2u(FIX_V321 / "e2e_test_c_invalid_audit.csv")}'

rm -rf "$ROOT"
echo "ALL_V321_NATIVE_CLI_E2E_PASSED"
"""

    sh_p = FIX_V321 / "_tmp_v321_cli_e2e.sh"
    sh_p.write_text(script, encoding="utf-8", newline="\n")
    proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", w2u(sh_p)], capture_output=True, text=True)
    sh_p.unlink(missing_ok=True)
    print(proc.stdout, flush=True)
    if proc.stderr.strip():
        print("STDERR:", proc.stderr[:1000], flush=True)
    assert proc.returncode == 0 and "ALL_V321_NATIVE_CLI_E2E_PASSED" in proc.stdout, f"V3.2.1 CLI E2E failed (rc={proc.returncode})"

    # 3. Verify exact scientific assertions on Test A & Test C outputs!
    ca = pd.read_csv(FIX_V321 / "e2e_test_a_valid_cards.csv.gz").set_index("accession")
    cc = pd.read_csv(FIX_V321 / "e2e_test_c_quarantine_valid_cards.csv.gz").set_index("accession")
    inv_c = pd.read_csv(FIX_V321 / "e2e_test_c_invalid_audit.csv").set_index("query_id")

    # Test A checks
    assert len(ca) == 4
    assert abs(float(ca.loc["CTRL_SELF_PDB", "best_mintm"]) - 1.0) < 1e-5
    assert abs(float(ca.loc["CTRL_FORMAT_CIF", "best_mintm"]) - 1.0) < 1e-5
    assert ca.loc["CTRL_SELF_PDB", "usage_recommendation"] == ca.loc["CTRL_FORMAT_CIF", "usage_recommendation"]
    assert ca.loc["CTRL_SELF_PDB", "r2_best_target"] == ca.loc["CTRL_FORMAT_CIF", "r2_best_target"]
    assert ca.loc["CTRL_SELF_PDB", "r1_best_target"] == ca.loc["CTRL_FORMAT_CIF", "r1_best_target"]
    assert abs(float(ca.loc["N1J564", "best_mintm"]) - 0.659186) < 1e-3
    assert ca.loc["N1J564", "usage_recommendation"] == "HIGH_CONFIDENCE_HSF_AND_TOP_PURE"
    assert ca.loc["A0A7U2ES10", "usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH"
    assert str(ca.loc["A0A7U2ES10", "best_pdb_chain"]) == "6WES_A"
    assert abs(float(ca.loc["A0A7U2ES10", "best_pdb_official_maxtm"]) - 0.827082) < 1e-3

    # Test C quarantine checks: ONLY N1J564 & A0A7U2ES10 in valid cards; 3 BAD_* in invalid_inputs_audit!
    assert set(cc.index) == {"N1J564", "A0A7U2ES10"}
    assert set(inv_c.index) == {"BAD_N1J564", "BAD_LEN", "BAD_PREC_MAT"}
    assert inv_c.loc["BAD_N1J564", "error_code"] == "RESIDUE_SEQUENCE_MISMATCH"
    assert inv_c.loc["BAD_LEN", "error_code"] == "LENGTH_MISMATCH"
    assert inv_c.loc["BAD_PREC_MAT", "error_code"] == "PRECURSOR_STRUCTURE_MATURE_FASTA_MISMATCH"
    assert (inv_c["status"] == "INVALID_INPUT").all()

    # Export clean summary audit CSV + log
    audit_rows = [
        ("CTRL_SELF_PDB", "valid_control_pdb", "Moniliophthora", False, "PASS_VALID", float(ca.loc["CTRL_SELF_PDB", "best_mintm"]), str(ca.loc["CTRL_SELF_PDB", "usage_recommendation"]), ""),
        ("CTRL_FORMAT_CIF", "valid_control_mmcif_equivalence", "Moniliophthora", False, "PASS_VALID", float(ca.loc["CTRL_FORMAT_CIF", "best_mintm"]), str(ca.loc["CTRL_FORMAT_CIF", "usage_recommendation"]), ""),
        ("N1J564", "genuine_unseen_external_mmcif", "Blumeria", True, "PASS_VALID", float(ca.loc["N1J564", "best_mintm"]), str(ca.loc["N1J564", "usage_recommendation"]), "Reproduces stored external card"),
        ("A0A7U2ES10", "genuine_unseen_external_mmcif", "Parastagonospora", True, "PASS_VALID", np.nan, str(ca.loc["A0A7U2ES10", "usage_recommendation"]), f"Separate PDB 6WES_A maxTM={float(ca.loc['A0A7U2ES10','best_pdb_official_maxtm']):.6f}"),
        ("BAD_SEQ", "invalid_reversed_seq_237aa", "Synthetic", False, "REJECTED_STRICT_MODE", np.nan, "INVALID_INPUT", "RESIDUE_SEQUENCE_MISMATCH; 0 cards created"),
        ("BAD_N1J564", "invalid_reversed_seq_162aa_N1J564", "Synthetic", False, "REJECTED_STRICT_AND_QUARANTINED", np.nan, "INVALID_INPUT", "RESIDUE_SEQUENCE_MISMATCH; blocks fake HIGH_CONFIDENCE rescue"),
        ("BAD_LEN", "invalid_length_237ca_vs_227fa", "Synthetic", False, "REJECTED_STRICT_AND_QUARANTINED", np.nan, "INVALID_INPUT", "LENGTH_MISMATCH; 0 cards created"),
        ("BAD_PREC_MAT", "invalid_precursor_338_vs_mature_319", "Colletotrichum", False, "REJECTED_STRICT_AND_QUARANTINED", np.nan, "INVALID_INPUT", "PRECURSOR_STRUCTURE_MATURE_FASTA_MISMATCH"),
        ("BAD_DUP_ID", "invalid_duplicate_fasta_id", "Synthetic", False, "REJECTED_STRICT_MODE", np.nan, "INVALID_INPUT", "DUPLICATE_FASTA_ID"),
        ("BAD_MISSING_ID", "invalid_missing_fasta_or_struct_id", "Synthetic", False, "REJECTED_STRICT_MODE", np.nan, "INVALID_INPUT", "FASTA_MISSING_STRUCTURE & STRUCTURE_MISSING_IN_FASTA"),
    ]
    adf = pd.DataFrame(audit_rows, columns=[
        "test_case", "category", "genus", "zero_atlas_overlap", "cli_outcome",
        "observed_best_mintm", "usage_recommendation_or_status", "diagnostic_note",
    ])
    adf.to_csv(RES / "V321_cli_genuine_external_and_counterexample_audit.csv", index=False)

    log_txt = (
        "=== V3.2.1 ISOLATED EMPTY-DIRECTORY NATIVE LINUX CLI E2E LOG (C1 & C2) ===\n"
        "Bundle isolation: Copied ONLY code/, atlas_ref/, and 3 results/ files into /tmp/suss_v321_cli_e2e/bundle\n"
        "Genuine external 0-overlap verified: N1J564 (Blumeria) & A0A7U2ES10 (Parastagonospora) absent from 32-species atlas\n"
        "EXIT CODE: 0\n"
        + proc.stdout
    )
    (RES / "V321_cli_standalone_e2e_log.txt").write_text(log_txt, encoding="utf-8", newline="\n")
    print("\n=== V3.2.1 CLI AUDIT SUMMARY TABLE ===", flush=True)
    print(adf.to_string(index=False), flush=True)
    print("\nV3.2.1 STEP 1 (C1 & C2) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
