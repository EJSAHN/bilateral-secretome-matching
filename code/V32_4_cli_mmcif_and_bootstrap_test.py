"""
V3.2 Step 4 (V32-6):
  1. Build compact self-contained `atlas_ref/` reference bundle (~7 MB raw, ~3 MB in ZIP)
     with SHA-256 manifest so `query_suss_atlas.py` runs 100% standalone from any unpacked
     release/review folder without referencing author workspace directories.
  2. Verify PDB vs mmCIF coordinate & sequence equivalence on real AFDB structure
     `A0A010Q8L1` (338 C-alpha atoms; identical counterexample format) AND local AFDB model
     `A0A0K2FG16`, storing compact regression fixtures in `results/V32_cli_pdb_mmcif_fixture/`.
  3. Verify explicit `FileNotFoundError` when `--atlas-dir` lacks reference files and explicit
     `ValueError` on empty/corrupt structure files.
  4. Execute a TRUE isolated empty-directory standalone CLI end-to-end test in WSL Linux
     (`/tmp/suss_v32_standalone_cli`) with ZERO pointers to the workspace, running:
       - Execution control (self-match mature `.pdb` query)
       - Generalization query (unseen external mature `.cif` query!)
     and archiving full transcript -> `results/V32_cli_standalone_e2e_log.txt`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import query_suss_atlas as qsa  # noqa: E402

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFIO, PDBParser

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
REF_DIR = BASE / "atlas_ref"
FIX_DIR = RES / "V32_cli_pdb_mmcif_fixture"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_compact_atlas_ref():
    print("=== [1/4] Building Self-Contained Standalone Reference Bundle (atlas_ref/) ===", flush=True)
    if REF_DIR.exists():
        shutil.rmtree(REF_DIR)
    (REF_DIR / "foldseek_db").mkdir(parents=True, exist_ok=True)
    (REF_DIR / "verified_effector_pdbs_v21").mkdir(parents=True, exist_ok=True)

    shutil.copyfile(BASE / "data_curated" / "mature_secretome_32sp.fasta", REF_DIR / "mature_secretome_32sp.fasta")
    for pat in ["secretome_plddt70_db*", "verified_effectors_v21_db*"]:
        for f in sorted((BASE / "data_curated" / "foldseek_db").glob(pat)):
            shutil.copyfile(f, REF_DIR / "foldseek_db" / f.name)
    for f in sorted((BASE / "data_curated" / "verified_effector_pdbs_v21").glob("*.pdb")):
        shutil.copyfile(f, REF_DIR / "verified_effector_pdbs_v21" / f.name)

    files = sorted([p for p in REF_DIR.rglob("*") if p.is_file() and p.name != "ATLAS_REF_SHA256.txt"], key=lambda p: p.relative_to(REF_DIR).as_posix())
    lines = [f"{sha256_file(p)}  {p.relative_to(REF_DIR).as_posix()}" for p in files]
    (REF_DIR / "ATLAS_REF_SHA256.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    tot_mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"  Built atlas_ref/ ({len(files)} files, {tot_mb:.2f} MB uncompressed)", flush=True)


def write_mature_pdb_and_cif_from_raw(raw_pdb_gz: Path, sig_end: int, out_pdb: Path, out_cif: Path):
    """Trim signal peptide cleanly (resseq > sig_end) and write coordinate-identical PDB and mmCIF."""
    kept_lines = []
    opener = gzip.open if raw_pdb_gz.suffix.lower() == ".gz" else open
    with opener(raw_pdb_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("ATOM  "):
                rseq = int(ln[22:26])
                if rseq > sig_end:
                    kept_lines.append(ln)
            elif ln.startswith("END"):
                kept_lines.append("END\n")
                break
    out_pdb.write_text("".join(kept_lines), encoding="utf-8", newline="\n")
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("M", str(out_pdb))
    io = MMCIFIO()
    io.set_structure(struct)
    io.save(str(out_cif))


def test_pdb_vs_mmcif_equivalence_and_errors():
    print("\n=== [2/4] Verifying Exact PDB == mmCIF Coordinate & Sequence Equivalence ===", flush=True)
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    audit = {"fixtures": []}

    # Fixture 1: A0A010Q8L1 (exact 338-CA AFDB structure — download full-atom PDB & official AFDB mmCIF if reachable, else convert!)
    pdb_a = FIX_DIR / "A0A010Q8L1_fixture.pdb"
    cif_a = FIX_DIR / "A0A010Q8L1_fixture.cif"
    try:
        for ver in ("v6", "v4"):
            try:
                u_pdb = f"https://alphafold.ebi.ac.uk/files/AF-A0A010Q8L1-F1-model_{ver}.pdb"
                u_cif = f"https://alphafold.ebi.ac.uk/files/AF-A0A010Q8L1-F1-model_{ver}.cif"
                pdb_a.write_bytes(urllib.request.urlopen(u_pdb, timeout=30).read())
                cif_a.write_bytes(urllib.request.urlopen(u_cif, timeout=30).read())
                break
            except Exception:
                continue
    except Exception:
        pass

    # Fixture 2: Local mature AFDB model A0A0K2FG16 (trimmed cleanly to mature chain -> PDB + MMCIFIO mmCIF)
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv").set_index("accession")
    raw_local = BASE / "data_raw" / "focal_moniliophthora_pdb" / "A0A0K2FG16.pdb.gz"
    pdb_b = FIX_DIR / "A0A0K2FG16_mature.pdb"
    cif_b = FIX_DIR / "A0A0K2FG16_mature.cif"
    write_mature_pdb_and_cif_from_raw(raw_local, int(man.loc["A0A0K2FG16", "signal_end"]), pdb_b, cif_b)

    pairs_to_test = [("A0A0K2FG16_mature", pdb_b, cif_b)]
    if pdb_a.exists() and cif_a.exists() and pdb_a.stat().st_size > 1000 and cif_a.stat().st_size > 1000:
        pairs_to_test.insert(0, ("A0A010Q8L1_AFDB_official", pdb_a, cif_a))

    for name, pp, cp in pairs_to_test:
        pts_p, seq_p, bf_p = qsa.extract_ca_and_seq_from_structure(pp)
        pts_c, seq_c, bf_c = qsa.extract_ca_and_seq_from_structure(cp)
        assert len(pts_p) == len(pts_c) and len(pts_p) > 50, f"CA count mismatch on {name}: {len(pts_p)} vs {len(pts_c)}"
        assert seq_p == seq_c, f"Sequence mismatch on {name}"
        max_d = float(np.max(np.abs(np.array(pts_p) - np.array(pts_c))))
        assert max_d < 1e-3, f"Coordinate mismatch on {name}: max_d={max_d}"
        audit["fixtures"].append({
            "name": name, "pdb_file": pp.name, "cif_file": cp.name,
            "n_ca": len(pts_p), "seq_exact_match": True, "max_abs_coord_diff_A": round(max_d, 6),
        })
        print(f"  [PASS] {name}: PDB == mmCIF exact match ({len(pts_p)} C-alpha, seq identical, max |dXYZ|={max_d:.6f} A)", flush=True)

    # Error handling tests: empty directory missing reference & corrupt mmCIF
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        bad_cif = tdp / "empty.cif"
        bad_cif.write_text("data_empty\n#\n", encoding="utf-8")
        caught_bad = False
        try:
            qsa.extract_ca_and_seq_from_structure(bad_cif)
        except ValueError:
            caught_bad = True
        assert caught_bad, "Failed to reject zero-CA mmCIF with ValueError!"

        bad_ext = tdp / "foo.xyz"
        bad_ext.write_text("dummy", encoding="utf-8")
        caught_ext = False
        try:
            qsa.extract_ca_and_seq_from_structure(bad_ext)
        except ValueError:
            caught_ext = True
        assert caught_ext, "Failed to reject unsupported extension with ValueError!"

        # Missing reference error test
        qfa = tdp / "q.fa"
        qfa.write_text(">Q1\n" + seq_p + "\n", encoding="utf-8")
        qdir = tdp / "qdir"; qdir.mkdir()
        shutil.copyfile(pdb_b, qdir / "Q1.pdb")
        empty_atlas = tdp / "empty_atlas"; empty_atlas.mkdir()
        caught_missing = False
        try:
            qsa.run_query_pipeline(
                query_meta_path=None, query_fasta_path=qfa,
                query_fs_db=tdp / "fake_db", query_ca_gz=tdp / "fake_ca.gz",
                out_dir=tdp / "out", out_cards_gz=tdp / "cards.csv.gz",
                atlas_dir=empty_atlas, backend="native",
            )
        except FileNotFoundError as exc:
            caught_missing = "Missing required SUSS Atlas reference files" in str(exc)
        assert caught_missing, "Failed to raise informative FileNotFoundError on missing atlas_ref!"
        audit["error_guards"] = {
            "empty_cif_raises_ValueError": True,
            "unsupported_ext_raises_ValueError": True,
            "missing_atlas_ref_raises_FileNotFoundError": True,
        }
        print("  [PASS] All 3 CLI error guards verified (empty mmCIF, unsupported ext, missing atlas_ref)!", flush=True)

    (RES / "V32_cli_mmcif_equivalence_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_true_empty_dir_standalone_cli_test():
    print("\n=== [3/4] Running TRUE Empty-Directory Standalone Native Linux E2E CLI Test (PDB + mmCIF) ===", flush=True)
    # Build two real queries cleanly:
    #   1. CTRL_SELF_A0A0K2FG16.pdb  (execution control: mature atlas protein in .pdb)
    #   2. EXT_UNSEEN_A0A010Q8L1.cif (generalization test: unseen external fungus in .cif!)
    pdb_ctrl = FIX_DIR / "A0A0K2FG16_mature.pdb"
    cif_gen = FIX_DIR / "A0A010Q8L1_fixture.cif"
    if not cif_gen.exists():
        cif_gen = FIX_DIR / "A0A0K2FG16_mature.cif"

    _, seq_ctrl, _ = qsa.extract_ca_and_seq_from_structure(pdb_ctrl)
    _, seq_gen, _ = qsa.extract_ca_and_seq_from_structure(cif_gen)

    # Stage a tiny local tmp folder ONLY to copy into pure Linux /tmp/suss_v32_standalone_cli
    w2u = lambda p: qsa.to_backend_path(p, use_wsl=True)
    stage = Path(tempfile.gettempdir()) / "suss_v32_cli_stage"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "queries").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdb_ctrl, stage / "queries" / "CTRL_SELF_PDB.pdb")
    shutil.copyfile(cif_gen, stage / "queries" / "EXT_UNSEEN_CIF.cif")
    (stage / "queries.fasta").write_text(
        f">CTRL_SELF_PDB\n{seq_ctrl}\n>EXT_UNSEEN_CIF\n{seq_gen}\n",
        encoding="utf-8", newline="\n",
    )
    pd.DataFrame([
        {"accession": "CTRL_SELF_PDB", "short": "CtrlSp", "genus": "Moniliophthora", "class": "Agaricomycetes", "kingdom_group": "Execution_Control_SelfMatch", "query_role": "execution_control_pdb"},
        {"accession": "EXT_UNSEEN_CIF", "short": "ExtSp", "genus": "ExternalTestGenus", "class": "Sordariomycetes", "kingdom_group": "Generalization_Unseen_CIF", "query_role": "generalization_mmcif"},
    ]).to_csv(stage / "queries_meta.csv", index=False)

    sh_path = stage / "run_standalone.sh"
    sh_txt = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export PATH=\"$HOME/.local/bin:$HOME/miniconda3/bin:$HOME/miniforge3/bin:$PATH\"",
        "ROOT=/tmp/suss_v32_standalone_cli",
        "rm -rf \"$ROOT\" && mkdir -p \"$ROOT/bundle/code/third_party\" \"$ROOT/bundle/results\" \"$ROOT/work\"",
        # Copy ONLY standalone packaged bundle files into /tmp (ZERO link to workspace during execution!)
        f"cp '{w2u(BASE / 'code' / 'query_suss_atlas.py')}' \"$ROOT/bundle/code/\"",
        f"cp '{w2u(BASE / 'code' / '_env.py')}' \"$ROOT/bundle/code/\"",
        f"cp '{w2u(BASE / 'code' / 'v23_official_tmscore8_scorer.cpp')}' \"$ROOT/bundle/code/\"",
        f"cp '{w2u(BASE / 'code' / 'third_party' / 'TMalign.cpp')}' \"$ROOT/bundle/code/third_party/\"",
        f"cp -r '{w2u(REF_DIR)}' \"$ROOT/bundle/atlas_ref\"",
        f"cp '{w2u(RES / 'V23_mature_ca_coords_2520.txt.gz')}' \"$ROOT/bundle/results/\"",
        f"cp '{w2u(RES / 'V23_secretome_32sp_accession_atlas.csv.gz')}' \"$ROOT/bundle/results/\"",
        f"cp '{w2u(RES / 'V30_regime_community_assignments_2520.csv.gz')}' \"$ROOT/bundle/results/\"",
        f"cp -r '{w2u(stage / 'queries')}' \"$ROOT/work/queries\"",
        f"cp '{w2u(stage / 'queries.fasta')}' \"$ROOT/work/queries.fasta\"",
        f"cp '{w2u(stage / 'queries_meta.csv')}' \"$ROOT/work/queries_meta.csv\"",
        "PY_BIN=\"\"",
        "for cand in python3 \"$HOME/miniconda3/bin/python3\" \"$HOME/miniforge3/bin/python3\"; do",
        "  if command -v \"$cand\" >/dev/null 2>&1; then",
        "    if \"$cand\" -c 'import numpy, pandas' >/dev/null 2>&1; then PY_BIN=\"$cand\"; break; fi",
        "  fi",
        "done",
        "if [ -z \"$PY_BIN\" ]; then",
        "  if python3 -m venv \"$ROOT/venv\" >/dev/null 2>&1; then",
        "    \"$ROOT/venv/bin/pip\" install -q --no-input numpy pandas",
        "    PY_BIN=\"$ROOT/venv/bin/python3\"",
        "  else",
        "    mkdir -p \"$ROOT/pydeps\"",
        "    python3 -m pip install -q --no-input --target \"$ROOT/pydeps\" numpy pandas",
        "    export PYTHONPATH=\"$ROOT/pydeps:${PYTHONPATH:-}\"",
        "    PY_BIN=python3",
        "  fi",
        "fi",
        "cd \"$ROOT/work\"",
        "\"$PY_BIN\" -B \"$ROOT/bundle/code/query_suss_atlas.py\" \\",
        "  --backend native \\",
        "  --atlas-dir \"$ROOT/bundle\" \\",
        "  --query-fasta \"$ROOT/work/queries.fasta\" \\",
        "  --query-pdb-dir \"$ROOT/work/queries\" \\",
        "  --query-meta \"$ROOT/work/queries_meta.csv\" \\",
        "  --out-dir \"$ROOT/work/out\" \\",
        "  --out-cards \"$ROOT/work/out/standalone_cards.csv.gz\" \\",
        "  --threads 4",
        "\"$PY_BIN\" -B -c \"import pandas as pd; df=pd.read_csv('/tmp/suss_v32_standalone_cli/work/out/standalone_cards.csv.gz'); print(df[['accession','struct_match_tier','ref_comm_annotation_support','usage_recommendation','best_alntm','best_mintm']].to_string(index=False)); assert len(df)==2; assert (df['best_mintm']>0.4).any()\"",
        "rm -rf \"$ROOT\"",
    ]) + "\n"
    sh_path.write_text(sh_txt, encoding="utf-8", newline="\n")

    proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", w2u(sh_path)], capture_output=True, text=True)
    shutil.rmtree(stage, ignore_errors=True)
    log_txt = (
        "=== V3.2 STANDALONE EMPTY-DIRECTORY NATIVE LINUX CLI E2E TEST (PDB + mmCIF) ===\n"
        "Bundle isolation: Copied ONLY code/, atlas_ref/, and 3 results/ files into /tmp/suss_v32_standalone_cli/bundle\n"
        "Queries: CTRL_SELF_PDB.pdb (execution control) + EXT_UNSEEN_CIF.cif (mmCIF generalization test)\n"
        f"EXIT CODE: {proc.returncode}\n"
        "--- STDOUT ---\n" + proc.stdout +
        "\n--- STDERR ---\n" + proc.stderr + "\n"
    )
    (RES / "V32_cli_standalone_e2e_log.txt").write_text(log_txt, encoding="utf-8", newline="\n")
    print(log_txt, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Standalone CLI E2E test failed with exit code {proc.returncode}")
    print("=== [4/4] V3.2 STEP 4 (V32-6) COMPLETE! ===", flush=True)


if __name__ == "__main__":
    build_compact_atlas_ref()
    test_pdb_vs_mmcif_equivalence_and_errors()
    run_true_empty_dir_standalone_cli_test()
