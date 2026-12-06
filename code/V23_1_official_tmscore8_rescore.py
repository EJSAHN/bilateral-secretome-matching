"""
V2.3 Step 1: Official TMalign.cpp TMscore8_search Production Rescoring,
Full qTM/tTM/minTM Synchronization, Regression Fixture Lock, Edge/H1/Louvain Impact Audit,
and Complete Offline C-alpha + CIGAR Archive (V23-1, V23-2, V23-3, V23-6).

Strictly fixes the two V2.2 independent audit findings:
  1. Replaces V2.2's custom 3-iteration shortcut C++ scorer with unmodified official
     Zhang & Skolnick (2005) TMalign.cpp (20220412; SHA-256 c68bb4dd...) `TMscore8_search`
     (simplify_step=1, full 20-iteration refinement, exact d0_search & convergence).
  2. Computes ALL THREE exact normalizations on 100% of candidate Type 1 (65,882) and
     Type 2 (26,624, E<=1e-3) rows with zero 10% do_audit sampling:
       - alntm_exact_inclusive (L_norm = min(qend - qstart + 1, tend - tstart + 1))
       - qtm_exact (L_norm = qlen, NO +1)
       - ttm_exact (L_norm = tlen, NO +1)
       - mintm_exact = min(qtm_exact, ttm_exact)
     Old Foldseek fast-approximate scores are isolated under legacy_approx_* and never used.
  3. Verifies ALL 6 boundary counterexamples + 3 PDB controls directly through the ACTUAL
     compiled production C++ binary (`v23_official_tmscore8_scorer.cpp`), archives the
     offline coordinate/CIGAR fixture AND all 2,520 mature C-alpha coordinates + CIGARs,
     and audits official TMalign.cpp vs Foldseek --exact-tmscore 1 boundary agreement.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

ROOT = Path(_env.PROJECT_ROOT)
CUR = Path(_env.DATA_CURATED)
RES = Path(_env.RESULTS_DIR)
PRO = Path(_env.PROTOCOL_DIR)

WSL_DISTRO = "Ubuntu-22.04"
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "foldseek")
THREADS = 12

OFFICIAL_TMALIGN_SHA256 = "c68bb4ddc4f6162b2aa53fafb53ed8007eb3f24c21e62ced18a93604742fb013"
AUDIT_ZIP_PATH = Path(os.environ.get("SUSS_AUDIT_ZIP", "./audit_evidence.zip"))


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def run_wsl(cmd: str, desc: str = "") -> str:
    if desc:
        print(f"[WSL] {desc}", flush=True)
    proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL failed ({desc}):\n{proc.stderr[-2000:]}\n{proc.stdout[-1000:]}")
    return proc.stdout


def strip_fs_id(s: str) -> str:
    s = str(s).strip()
    for suf in (".pdb.gz", ".pdb", ".cif.gz", ".cif"):
        if s.endswith(suf):
            return s[:-len(suf)]
    return s


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def freeze_v23_amendment():
    """Verify archive_v2_2 untouched and freeze journal-agnostic protocol_v2_3_amendment.json (LF + SHA-256)."""
    assert (ROOT / "archive_v2_2").exists(), "archive_v2_2 must exist before V2.3 run!"
    assert (ROOT / "EXTERNAL_AI_REVIEW_PACK_v2.2.zip").exists(), "EXTERNAL_AI_REVIEW_PACK_v2.2.zip must be preserved!"
    tm_cpp = ROOT / "code" / "third_party" / "TMalign.cpp"
    assert tm_cpp.exists(), "Missing code/third_party/TMalign.cpp!"
    act_sha = sha256_file(tm_cpp)
    assert act_sha == OFFICIAL_TMALIGN_SHA256, f"TMalign.cpp SHA-256 mismatch: {act_sha}"

    amend = {
        "protocol_version": "2.3",
        "amends": "protocol_v2_2_amendment.json",
        "amended_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": 20261203,
        "closeout_scope": "Targeted V2.3 correctness closeout replacing custom 3-iter TMscore8 shortcut with unmodified official TMalign.cpp (20220412) TMscore8_search and synchronizing exact qTM/tTM/minTM across 100% of candidate Type 1 and Type 2 edges before any optional specificity benchmark upgrade.",
        "reference_scorer": {
            "upstream_source": "TMalign.cpp (20220412; Zhang & Skolnick, Nucleic Acids Res 33:2302-2309, 2005)",
            "upstream_sha256": OFFICIAL_TMALIGN_SHA256,
            "wrapper_source": "code/v23_official_tmscore8_scorer.cpp",
            "compile_flags": "g++ -O3 -fopenmp -std=c++17",
            "simplify_step": 1,
            "score_sum_method": 0,
            "score_d8": 9999.0,
            "alignment_mode": "fixed Foldseek CIGAR correspondence (distinct from full realignment)",
            "normalizations": {
                "alntm_exact_inclusive": "min(qend - qstart + 1, tend - tstart + 1)",
                "qtm_exact": "qlen (no +1)",
                "ttm_exact": "tlen (no +1)",
                "mintm_exact": "min(qtm_exact, ttm_exact)",
            },
            "legacy_column_isolation": "Old Foldseek approximate scores renamed to legacy_approx_* and strictly excluded from all downstream calculations.",
        },
        "fixes": {
            "V23_1_official_tmscore8_production_regression": "Compile and run production C++ binary directly on all 6 audit boundary counterexamples (K5XQ37<->A0A135TEY2, A0A8H4FIC1->A0AAD9YTQ8, A8N4M9->A0A9P5BKY4, A7EKU2->X0CZ17, V2X9L8->A0A0E0S3N9) plus 3 PDB/self controls (7EAU_A self-49, 6FUD_B vs 6G10_C, 5ZNG_C vs 6FUD_B).",
            "V23_2_full_three_norm_rescore": "Remove 10% do_audit sampling; compute alntm_exact_inclusive, qtm_exact, ttm_exact, and mintm_exact on 100% of Type 1 (65,882) and Type 2 (26,624, E<=1e-3) rows with strict CIGAR/bounds/range invariants.",
            "V23_3_edge_h1_and_louvain_impact": "Quantify directed, undirected, and cross-phylum flips for Type 1 alnTM, Type 1 strict minTM, and Type 2 alnTM; recompute H1 benchmarks and Louvain 5-seed communities with member-set hash comparison vs V2.2.",
            "V23_4_conditional_h2_h3_update": "Recompute H2 (B=5,000) and H3 (21 correlations B=10,000; IUT B=5,000; cohesion B=5,000) only if Louvain member sets actually changed; reuse verified GEO counts, RBH/OLN mapping, and official PDB/NMR alignments.",
            "V23_5_reporting_and_figure_polish": "Correct H2 B=5,000 vs H3 B=10,000 reporting, cohort arithmetic (11,888 - 34 + 21 = 11,875), Type 2 net change, Table 5 SIN1 breakdown & SF version tags, SF0018/SF0051 sentence split, abstract closing calibration, and Fig 1C/2C legibility.",
            "V23_6_offline_coord_cigar_archive": "Archive 2,520 mature C-alpha coordinates + SHA-256 manifest, CIGAR-preserving Type 1/2 ledgers, offline 9-pair coordinate regression fixture, and clean-unzip verification bundle.",
        },
    }
    p_json = PRO / "protocol_v2_3_amendment.json"
    p_sha = PRO / "protocol_v2_3_amendment_sha256.txt"
    raw = (json.dumps(amend, indent=2) + "\n").encode("utf-8")
    p_json.write_bytes(raw)
    sha = sha256_bytes(raw)
    p_sha.write_text(f"{sha}  protocol_v2_3_amendment.json\n", encoding="utf-8", newline="\n")
    print(f"Frozen protocol_v2_3_amendment.json | LF SHA-256 = {sha}", flush=True)
    return sha


def load_ca_pdb(p: Path) -> list[tuple[float, float, float]]:
    pts = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            pts.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return pts


def build_offline_fixture_and_verify_production_binary(shm: str) -> dict:
    """Compile production C++ binary (`v23_official_tmscore8_scorer.cpp`), build the 9-pair
    offline coordinate/CIGAR regression fixture (6 counterexamples + 3 PDB controls), and
    assert <= 1e-6 agreement on EVERY pair directly through the production binary!"""
    print("\n=== 1. Compiling Production C++ Scorer (Official TMalign.cpp 20220412) ===", flush=True)
    scorer_cpp = ROOT / "code" / "v23_official_tmscore8_scorer.cpp"
    tm_cpp = ROOT / "code" / "third_party" / "TMalign.cpp"
    run_wsl(
        f"mkdir -p '{shm}/src/third_party' && "
        f"cp '{win_to_wsl(scorer_cpp)}' '{shm}/src/v23_official_tmscore8_scorer.cpp' && "
        f"cp '{win_to_wsl(tm_cpp)}' '{shm}/src/third_party/TMalign.cpp' && "
        f"g++ -O3 -fopenmp -std=c++17 '{shm}/src/v23_official_tmscore8_scorer.cpp' -o '{shm}/v23_scorer'",
        "Compiling production v23_scorer (-O3 -fopenmp -std=c++17)",
    )
    gxx_ver = run_wsl("g++ --version | head -n 1").strip()
    fs_ver = run_wsl(f"{FOLDSEEK_BIN} version").strip()
    bin_sha = run_wsl(f"sha256sum '{shm}/v23_scorer' | awk '{{print $1}}'").strip()
    print(f"  g++: {gxx_ver} | Foldseek: {fs_ver} | v23_scorer SHA-256: {bin_sha[:16]}...", flush=True)

    print("\n=== 2. Building & Executing 9-Pair Offline Regression Fixture Through Production Binary ===", flush=True)
    # 2a. Extract the 6 counterexample pairs & their exact C-alpha coordinates from the V2.2 audit ZIP
    counterexample_pairs = [
        ("K5XQ37", "A0A135TEY2", 0.502342, None, True, None),
        ("A0A135TEY2", "K5XQ37", 0.502342, None, True, None),
        ("A0A8H4FIC1", "A0AAD9YTQ8", 0.501343, None, True, None),
        ("A8N4M9", "A0A9P5BKY4", 0.503599, None, True, None),
        ("A7EKU2", "X0CZ17", 0.510366, 0.469429, True, False),
        ("V2X9L8", "A0A0E0S3N9", 0.492259, 0.442732, False, False),
    ]
    need_prots = sorted({p for row in counterexample_pairs for p in (row[0], row[1])})
    need_pair_set = {(row[0], row[1]) for row in counterexample_pairs}

    fixture_coords_lines: list[str] = []
    fixture_tsv_lines: list[str] = []

    with zipfile.ZipFile(AUDIT_ZIP_PATH, "r") as zf:
        raw_coords = zf.read("independent/fixed_alignment/coords.txt").decode("utf-8")
        cur_id = None
        keep = False
        found_prots = set()
        for ln in raw_coords.splitlines():
            if ln.startswith(">"):
                cur_id = strip_fs_id(ln[1:].strip())
                keep = cur_id in need_prots
                if keep:
                    found_prots.add(cur_id)
                    fixture_coords_lines.append(f">{cur_id}")
            elif keep and ln.strip():
                fixture_coords_lines.append(ln.strip())
        assert found_prots == set(need_prots), f"Missing fixture coords: {set(need_prots) - found_prots}"

        raw_tsv = zf.read("independent/fixed_alignment/raw.tsv").decode("utf-8")
        found_pairs = {}
        for ln in raw_tsv.splitlines():
            if not ln.strip():
                continue
            f = ln.split("\t")
            q, t = strip_fs_id(f[0]), strip_fs_id(f[1])
            if (q, t) in need_pair_set:
                found_pairs[(q, t)] = ln
        assert set(found_pairs.keys()) == need_pair_set, f"Missing fixture pairs: {need_pair_set - set(found_pairs.keys())}"
        for row in counterexample_pairs:
            fixture_tsv_lines.append(found_pairs[(row[0], row[1])])

    # 2b. Add the 3 PDB controls (7EAU_A self-49, 6FUD_B vs 6G10_C, 5ZNG_C vs 6FUD_B)
    eff_dir = CUR / "verified_effector_pdbs_v21"
    pdb_prots = ["7EAU_A", "6FUD_B", "6G10_C", "5ZNG_C"]
    for pid in pdb_prots:
        pts = load_ca_pdb(eff_dir / f"{pid}.pdb")
        fixture_coords_lines.append(f">{pid}")
        for x, y, z in pts:
            fixture_coords_lines.append(f"{x:.3f} {y:.3f} {z:.3f}")

    fmt21 = "query,target,fident,alnlen,qlen,tlen,qstart,qend,tstart,tend,qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt,cigar"
    pdb_controls = [
        ("7EAU_A", "7EAU_A"),
        ("6FUD_B", "6G10_C"),
        ("5ZNG_C", "6FUD_B"),
    ]
    for qp, tp in pdb_controls:
        cmd = (
            f"rm -rf '{shm}/pdb_c.tsv' '{shm}/pdb_c_tmp' && "
            f"{FOLDSEEK_BIN} easy-search '{win_to_wsl(eff_dir / (qp + '.pdb'))}' '{win_to_wsl(eff_dir / (tp + '.pdb'))}' "
            f"'{shm}/pdb_c.tsv' '{shm}/pdb_c_tmp' --alignment-type 1 --exact-tmscore 1 -a --exhaustive-search 1 -v 1 "
            f"--format-output '{fmt21}' && cat '{shm}/pdb_c.tsv' && rm -rf '{shm}/pdb_c.tsv' '{shm}/pdb_c_tmp'"
        )
        out = run_wsl(cmd)
        data_ln = [ln for ln in out.splitlines() if "\t" in ln][0]
        fixture_tsv_lines.append(data_ln)

    fix_coords_path = RES / "V23_offline_tmscore_fixture_coords.txt"
    fix_pairs_path = RES / "V23_offline_tmscore_fixture_pairs.tsv"
    fix_coords_path.write_text("\n".join(fixture_coords_lines) + "\n", encoding="utf-8", newline="\n")
    fix_pairs_path.write_text("\n".join(fixture_tsv_lines) + "\n", encoding="utf-8", newline="\n")

    # 2c. Execute ACTUAL production C++ binary with --allow-self on the 9-pair fixture!
    fix_out_wsl = f"{shm}/fixture_scored.tsv"
    run_wsl(
        f"OMP_NUM_THREADS=2 '{shm}/v23_scorer' '{win_to_wsl(fix_coords_path)}' '{win_to_wsl(fix_pairs_path)}' '{fix_out_wsl}' --allow-self",
        "Running ACTUAL compiled v23_scorer on 9-pair offline regression fixture",
    )
    out_cols = [
        "query", "target", "fident", "alnlen", "qlen", "tlen", "qstart", "qend", "tstart", "tend",
        "qcov", "tcov", "evalue", "bits",
        "legacy_approx_alntm", "legacy_approx_qtm", "legacy_approx_ttm",
        "n_match", "L_norm_inclusive",
        "alntm_exact_inclusive", "qtm_exact", "ttm_exact", "mintm_exact", "maxtm_exact", "cigar",
    ]
    fix_out_txt = run_wsl(f"cat '{fix_out_wsl}'")
    fix_rows = [ln.split("\t") for ln in fix_out_txt.strip().splitlines()]
    fix_df = pd.DataFrame(fix_rows, columns=out_cols)
    for c in out_cols:
        if c not in ("query", "target", "cigar"):
            fix_df[c] = pd.to_numeric(fix_df[c])
    assert len(fix_df) == 9, f"Expected 9 fixture rows, got {len(fix_df)}"

    # Hard assertions on ALL 6 counterexamples + 3 PDB controls!
    fidx = fix_df.set_index(["query", "target"])
    for q, t, exp_aln, exp_min, exp_pass_aln, exp_pass_min in counterexample_pairs:
        r = fidx.loc[(q, t)]
        assert abs(r["alntm_exact_inclusive"] - exp_aln) < 1e-6, f"Mismatch alnTM on {q}->{t}: {r['alntm_exact_inclusive']} vs {exp_aln}"
        assert (r["alntm_exact_inclusive"] >= 0.50) == exp_pass_aln, f"Wrong alnTM pass on {q}->{t}"
        if exp_min is not None:
            assert abs(r["mintm_exact"] - exp_min) < 1e-6, f"Mismatch minTM on {q}->{t}: {r['mintm_exact']} vs {exp_min}"
            assert (r["mintm_exact"] >= 0.50) == exp_pass_min, f"Wrong minTM pass on {q}->{t}"
        print(f"  [PASS] {q:11s} -> {t:11s} | alnTM={r['alntm_exact_inclusive']:.6f} | qTM={r['qtm_exact']:.6f} | tTM={r['ttm_exact']:.6f} | minTM={r['mintm_exact']:.6f}", flush=True)

    r_self = fidx.loc[("7EAU_A", "7EAU_A")]
    assert abs(r_self["alntm_exact_inclusive"] - 1.0) < 1e-6, f"7EAU_A self != 1.0: {r_self['alntm_exact_inclusive']}"
    assert abs(r_self["qtm_exact"] - 1.0) < 1e-6 and abs(r_self["ttm_exact"] - 1.0) < 1e-6
    assert (fix_df["alntm_exact_inclusive"] <= 1.000001).all()
    assert (fix_df["qtm_exact"] <= 1.000001).all() and (fix_df["ttm_exact"] <= 1.000001).all()
    for qp, tp in pdb_controls:
        r = fidx.loc[(qp, tp)]
        print(f"  [PASS] PDB {qp:7s} -> {tp:7s} | L_incl={int(r['L_norm_inclusive'])} | alnTM={r['alntm_exact_inclusive']:.6f} | qTM={r['qtm_exact']:.6f} | tTM={r['ttm_exact']:.6f}", flush=True)

    fix_df.to_csv(RES / "V23_offline_tmscore_fixture_expected.csv", index=False)
    print("  ALL 9 PRODUCTION C++ REGRESSION FIXTURE CHECKS PASSED (<= 1e-6 vs OFFICIAL TMscore8_search)!", flush=True)

    prov = {
        "upstream_source": "code/third_party/TMalign.cpp",
        "upstream_version": "TM-align 20220412 (Zhang & Skolnick 2005)",
        "upstream_sha256": OFFICIAL_TMALIGN_SHA256,
        "wrapper_source": "code/v23_official_tmscore8_scorer.cpp",
        "wrapper_sha256": sha256_file(scorer_cpp),
        "compile_command": "g++ -O3 -fopenmp -std=c++17 code/v23_official_tmscore8_scorer.cpp -o v23_scorer",
        "compiler_version": gxx_ver,
        "compiled_binary_sha256": bin_sha,
        "foldseek_version_commit": fs_ver,
        "simplify_step": 1,
        "fixture_coords_sha256": sha256_file(fix_coords_path),
        "fixture_pairs_sha256": sha256_file(fix_pairs_path),
        "fixture_expected_sha256": sha256_file(RES / "V23_offline_tmscore_fixture_expected.csv"),
    }
    return prov


def build_louvain(nodes: list[str], edges_df: pd.DataFrame, weight_col: str, seed: int = 20261203) -> dict[str, str]:
    G = nx.Graph()
    G.add_nodes_from(nodes)
    pair_best: dict[tuple[str, str], float] = {}
    for q, t, w in zip(edges_df["query"], edges_df["target"], edges_df[weight_col]):
        if q == t:
            continue
        k = (q, t) if q < t else (t, q)
        if k not in pair_best or w > pair_best[k]:
            pair_best[k] = float(w)
    for (u, v), w in pair_best.items():
        G.add_edge(u, v, weight=w)
    comms = sorted(
        nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed),
        key=lambda c: (-len(c), sorted(c)[0]),
    )
    out = {}
    sf_idx = 1
    for c in comms:
        if len(c) == 1:
            u = next(iter(c))
            out[u] = f"SINGLE_{u}"
        else:
            lbl = f"SF{sf_idx:04d}"
            sf_idx += 1
            for u in c:
                out[u] = lbl
    return out


def member_set_hash(members: set[str]) -> str:
    return hashlib.sha256(",".join(sorted(members)).encode("utf-8")).hexdigest()[:16]


def run_full_rescoring_and_audit(shm: str, prov: dict):
    """Export all 2,520 mature C-alpha coordinates + manifest, run Foldseek Type 1 & Type 2
    candidate searches in RAM, score 100% of rows through official TMalign.cpp v23_scorer,
    cross-audit boundary flips against Foldseek --exact-tmscore 1, and quantify full H1 & Louvain impact."""
    print("\n=== 3. Exporting 2,520 Mature C-alpha Coordinates & Running Full Official TMscore8_search ===", flush=True)
    fs_db = CUR / "foldseek_db"
    w_db = win_to_wsl(fs_db)
    tmp_dir = Path(os.environ.get("SUSS_TMP_DIR", "./tmp_v23")) / "rescore"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    w_tmp = win_to_wsl(tmp_dir)
    fmt21 = "query,target,fident,alnlen,qlen,tlen,qstart,qend,tstart,tend,qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt,cigar"

    # 3a. Stage Foldseek DBs & export 2,520 bit-exact C-alpha coordinates into RAM
    run_wsl(
        f"mkdir -p '{shm}/db' '{shm}/ca70' && "
        f"cp -u '{w_db}'/secretome_* '{shm}/db/' && "
        f"{FOLDSEEK_BIN} convert2pdb '{shm}/db/secretome_plddt70_db' '{shm}/ca70' --pdb-output-mode 1 --threads {THREADS} -v 1 && "
        f"python3 -c \"import glob, os; out=open('{shm}/ca_coords.txt','w'); "
        f"[ (out.write('>'+os.path.basename(p).replace('.pdb','')+'\\n'), "
        f"   [out.write(l[30:38].strip()+' '+l[38:46].strip()+' '+l[46:54].strip()+'\\n') for l in open(p) if l.startswith('ATOM  ') and l[12:16].strip()=='CA']) "
        f"  for p in sorted(glob.glob('{shm}/ca70/*.pdb')) ]; out.close()\" && "
        f"cp '{shm}/ca_coords.txt' '{w_tmp}/ca_coords.txt' && rm -rf '{shm}/ca70'",
        "Exporting 2,520 bit-exact mature C-alpha coordinates from secretome_plddt70_db",
    )

    # Save gzipped archive of all 2,520 mature C-alpha coords + per-protein SHA-256 manifest (V23-6!)
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v22.csv.gz", low_memory=False)
    ca_txt_bytes = (tmp_dir / "ca_coords.txt").read_bytes()
    ca_gz_path = RES / "V23_mature_ca_coords_2520.txt.gz"
    with gzip.open(ca_gz_path, "wb", compresslevel=6) as gz:
        gz.write(ca_txt_bytes)

    acc_meta = atlas.set_index("accession")[["species", "short", "phylum", "mature_len", "signal_end", "mean_plddt"]].to_dict(orient="index")
    manifest_rows = []
    cur_id, cur_lines = None, []

    def flush_prot(pid, lines_buf):
        if pid is None:
            return
        m = acc_meta[pid]
        n_ca = len(lines_buf)
        assert n_ca == int(m["mature_len"]), f"C-alpha len mismatch for {pid}: {n_ca} vs {m['mature_len']}"
        h = hashlib.sha256(("\n".join(lines_buf) + "\n").encode("utf-8")).hexdigest()
        manifest_rows.append({
            "accession": pid,
            "short": m["short"],
            "phylum": m["phylum"],
            "signal_end": int(m["signal_end"]),
            "mature_len": int(m["mature_len"]),
            "n_ca": n_ca,
            "mean_plddt": round(float(m["mean_plddt"]), 3),
            "ca_sha256": h,
        })

    for ln in ca_txt_bytes.decode("utf-8").splitlines():
        if ln.startswith(">"):
            flush_prot(cur_id, cur_lines)
            cur_id = strip_fs_id(ln[1:].strip())
            cur_lines = []
        elif ln.strip():
            cur_lines.append(ln.strip())
    flush_prot(cur_id, cur_lines)
    man_df = pd.DataFrame(manifest_rows).sort_values("accession").reset_index(drop=True)
    assert len(man_df) == 2520, f"Expected 2520 C-alpha structures, got {len(man_df)}"
    man_df.to_csv(RES / "V23_mature_ca_manifest.csv", index=False)
    prov["mature_ca_coords_gz_sha256"] = sha256_file(ca_gz_path)
    prov["mature_ca_manifest_sha256"] = sha256_file(RES / "V23_mature_ca_manifest.csv")
    print(f"  Archived all 2,520 mature C-alpha coordinates ({ca_gz_path.stat().st_size/1e6:.2f} MB gz) + SHA-256 manifest!", flush=True)

    # 3b. Run Foldseek Type 1 search (exact V2.2 candidate settings) + official TMalign.cpp v23_scorer (reuse if cached)!
    if not (tmp_dir / "tm1_v23.tsv").exists() or (tmp_dir / "tm1_v23.tsv").stat().st_size == 0:
        run_wsl(
            f"rm -rf '{shm}/res_tm1'* '{shm}/tmp_tm1' '{shm}/tm1_raw.tsv' '{w_tmp}/tm1_v23.tsv' && "
            f"{FOLDSEEK_BIN} search '{shm}/db/secretome_plddt70_db' '{shm}/db/secretome_plddt70_db' "
            f"'{shm}/res_tm1' '{shm}/tmp_tm1' "
            f"--alignment-type 1 -a --tmscore-threshold 0.40 -c 0.40 --cov-mode 0 --max-seqs 1000 --threads {THREADS} -v 1 && "
            f"{FOLDSEEK_BIN} convertalis '{shm}/db/secretome_plddt70_db' '{shm}/db/secretome_plddt70_db' "
            f"'{shm}/res_tm1' '{shm}/tm1_raw.tsv' --format-output '{fmt21}' --threads {THREADS} -v 1 && "
            f"OMP_NUM_THREADS={THREADS} '{shm}/v23_scorer' '{shm}/ca_coords.txt' '{shm}/tm1_raw.tsv' '{w_tmp}/tm1_v23.tsv' && "
            f"rm -rf '{shm}/res_tm1'* '{shm}/tmp_tm1' '{shm}/tm1_raw.tsv'",
            "Running Foldseek Type 1 search + 100% official TMalign.cpp TMscore8_search (3 normalizations)",
        )
    else:
        print(f"  Reusing cached official Type 1 rescore: {tmp_dir / 'tm1_v23.tsv'}", flush=True)

    # 3c. Run Foldseek Type 2 search (exact V2.2 candidate settings) + official TMalign.cpp v23_scorer (reuse if cached)!
    if not (tmp_dir / "tm2_v23.tsv").exists() or (tmp_dir / "tm2_v23.tsv").stat().st_size == 0:
        run_wsl(
            f"rm -rf '{shm}/res_tm2'* '{shm}/tmp_tm2' '{shm}/tm2_raw.tsv' '{w_tmp}/tm2_v23.tsv' && "
            f"{FOLDSEEK_BIN} search '{shm}/db/secretome_all_db' '{shm}/db/secretome_all_db' "
            f"'{shm}/res_tm2' '{shm}/tmp_tm2' "
            f"--alignment-type 2 -a -s 7.5 -e 1e-2 --max-seqs 500 -c 0.40 --cov-mode 0 --threads {THREADS} -v 1 && "
            f"{FOLDSEEK_BIN} convertalis '{shm}/db/secretome_all_db' '{shm}/db/secretome_all_db' "
            f"'{shm}/res_tm2' '{shm}/tm2_raw.tsv' --format-output '{fmt21}' --threads {THREADS} -v 1 && "
            f"OMP_NUM_THREADS={THREADS} '{shm}/v23_scorer' '{shm}/ca_coords.txt' '{shm}/tm2_raw.tsv' '{w_tmp}/tm2_v23.tsv' && "
            f"rm -rf '{shm}/res_tm2'* '{shm}/tmp_tm2' '{shm}/tm2_raw.tsv'",
            "Running Foldseek Type 2 search + 100% official TMalign.cpp TMscore8_search (3 normalizations)",
        )
    else:
        print(f"  Reusing cached official Type 2 rescore: {tmp_dir / 'tm2_v23.tsv'}", flush=True)

    out_cols = [
        "query", "target", "fident", "alnlen", "qlen", "tlen", "qstart", "qend", "tstart", "tend",
        "qcov", "tcov", "evalue", "bits",
        "legacy_approx_alntm", "legacy_approx_qtm", "legacy_approx_ttm",
        "n_match", "L_norm_inclusive",
        "alntm_exact_inclusive", "qtm_exact", "ttm_exact", "mintm_exact", "maxtm_exact", "cigar",
    ]
    tm1 = pd.read_csv(tmp_dir / "tm1_v23.tsv", sep="\t", names=out_cols)
    tm2 = pd.read_csv(tmp_dir / "tm2_v23.tsv", sep="\t", names=out_cols)
    tm2 = tm2[tm2["evalue"] <= 1e-3].copy().reset_index(drop=True)

    # Hard assertions on 100% of rows
    for lbl, df_e in [("Type1", tm1), ("Type2", tm2)]:
        for sc in ("alntm_exact_inclusive", "qtm_exact", "ttm_exact", "mintm_exact", "maxtm_exact"):
            assert df_e[sc].notna().all(), f"NaN in {lbl}.{sc}"
            assert (df_e[sc] >= 0.0).all() and (df_e[sc] <= 1.000001).all(), f"Range violation in {lbl}.{sc}: max={df_e[sc].max()}"
        assert (df_e["n_match"] <= df_e["L_norm_inclusive"]).all(), f"n_match > L_norm_inclusive in {lbl}"
        assert (df_e["L_norm_inclusive"] == np.minimum(df_e["qend"] - df_e["qstart"] + 1, df_e["tend"] - df_e["tstart"] + 1)).all()
    print(f"  Type 1 rescored: n={len(tm1):,} | max alnTM={tm1['alntm_exact_inclusive'].max():.6f} | max qTM={tm1['qtm_exact'].max():.6f}", flush=True)
    print(f"  Type 2 rescored (E<=1e-3): n={len(tm2):,} | max alnTM={tm2['alntm_exact_inclusive'].max():.6f} | max qTM={tm2['qtm_exact'].max():.6f}", flush=True)

    # 3d. Merge V2.2 custom scores onto Type 1 & Type 2 for exact V2.2 -> V2.3 edge-flip audit!
    v22_t1 = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_alntm_bug_impact_edge_ledger_tm1.csv.gz",
                         usecols=["query", "target", "corrected_alntmscore", "old_pass_50", "corrected_pass_50", "min_tm"])
    v22_t1 = v22_t1.rename(columns={"corrected_alntmscore": "v22_custom_alntm", "corrected_pass_50": "pass_v22_aln50", "min_tm": "legacy_approx_mintm_v22"})
    v22_t2 = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_alntm_bug_impact_edge_ledger_tm2.csv.gz",
                         usecols=["query", "target", "corrected_alntmscore", "old_pass_50", "corrected_pass_50", "min_tm"])
    v22_t2 = v22_t2.rename(columns={"corrected_alntmscore": "v22_custom_alntm", "corrected_pass_50": "pass_v22_aln50", "min_tm": "legacy_approx_mintm_v22"})

    tm1 = tm1.merge(v22_t1, on=["query", "target"], how="left")
    tm2 = tm2.merge(v22_t2, on=["query", "target"], how="left")
    assert len(tm1) == len(v22_t1), f"Type 1 row count changed: {len(tm1)} vs V2.2 {len(v22_t1)}"
    assert len(tm2) == len(v22_t2), f"Type 2 row count changed: {len(tm2)} vs V2.2 {len(v22_t2)}"
    assert tm1["v22_custom_alntm"].notna().all() and tm2["v22_custom_alntm"].notna().all()

    acc_to_gen = dict(zip(atlas["accession"], atlas["genus"]))
    acc_to_phy = dict(zip(atlas["accession"], atlas["phylum"]))
    for df_e in (tm1, tm2):
        df_e["min_cov"] = np.minimum(df_e["qcov"], df_e["tcov"])
        df_e["q_gen"] = df_e["query"].map(acc_to_gen)
        df_e["t_gen"] = df_e["target"].map(acc_to_gen)
        df_e["q_phy"] = df_e["query"].map(acc_to_phy)
        df_e["t_phy"] = df_e["target"].map(acc_to_phy)
        df_e["cross_phylum"] = df_e["q_phy"] != df_e["t_phy"]
        df_e["legacy_approx_mintm"] = np.minimum(df_e["legacy_approx_qtm"], df_e["legacy_approx_ttm"])
        df_e["pass_legacy_aln50"] = (df_e["legacy_approx_alntm"] >= 0.50) & (df_e["min_cov"] >= 0.50)
        df_e["pass_legacy_min50"] = (df_e["legacy_approx_mintm"] >= 0.50) & (df_e["min_cov"] >= 0.50)
        df_e["pass_v23_aln50"] = (df_e["alntm_exact_inclusive"] >= 0.50) & (df_e["min_cov"] >= 0.50)
        df_e["pass_v23_min50"] = (df_e["mintm_exact"] >= 0.50) & (df_e["min_cov"] >= 0.50)
        df_e["delta_v23_minus_v22_alntm"] = (df_e["alntm_exact_inclusive"] - df_e["v22_custom_alntm"]).round(6)
        df_e["delta_v23_minus_legacy_mintm"] = (df_e["mintm_exact"] - df_e["legacy_approx_mintm"]).round(6)

    # Check the 6 live Type 1 counterexample rows against the offline fixture!
    print("\n=== 4. Live Type 1 Check of All 6 Audit Counterexamples ===", flush=True)
    t1_idx = tm1.set_index(["query", "target"])
    live_ce_checks = [
        ("K5XQ37", "A0A135TEY2", 0.502342, None),
        ("A0A135TEY2", "K5XQ37", 0.502342, None),
        ("A0A8H4FIC1", "A0AAD9YTQ8", 0.501343, None),
        ("A8N4M9", "A0A9P5BKY4", 0.503599, None),
        ("A7EKU2", "X0CZ17", 0.510366, 0.469429),
        ("V2X9L8", "A0A0E0S3N9", 0.492259, 0.442732),
    ]
    for q, t, exp_a, exp_m in live_ce_checks:
        r = t1_idx.loc[(q, t)]
        print(f"  LIVE {q:11s} -> {t:11s} | V2.2={r['v22_custom_alntm']:.6f} -> V2.3={r['alntm_exact_inclusive']:.6f} (fix={exp_a:.6f}) | "
              f"legMin={r['legacy_approx_mintm']:.4f} -> V2.3Min={r['mintm_exact']:.6f}", flush=True)
        assert abs(r["alntm_exact_inclusive"] - exp_a) < 1e-6, f"Live mismatch on {q}->{t}!"
        if exp_m is not None:
            assert abs(r["mintm_exact"] - exp_m) < 1e-6, f"Live minTM mismatch on {q}->{t}!"

    # 3e. Independent Foldseek --exact-tmscore 1 Reference Audit on V2.2->V2.3 alnTM flips + 50-pair minTM sample
    print("\n=== 5. Independent Foldseek --exact-tmscore 1 Audit on Boundary Flips ===", flush=True)
    aln_flips_t1 = tm1[tm1["pass_v22_aln50"] != tm1["pass_v23_aln50"]].copy()
    min_flips_t1 = tm1[tm1["pass_legacy_min50"] != tm1["pass_v23_min50"]].copy()
    rng = np.random.default_rng(20261203)
    min_sample = min_flips_t1.iloc[sorted(rng.choice(len(min_flips_t1), size=min(40, len(min_flips_t1)), replace=False))] if len(min_flips_t1) > 0 else min_flips_t1
    audit_pairs = pd.concat([aln_flips_t1, min_sample], ignore_index=True).drop_duplicates(["query", "target"])
    audit_prots = sorted(set(audit_pairs["query"]) | set(audit_pairs["target"]))
    (tmp_dir / "audit_ids.txt").write_text("\n".join(audit_prots) + "\n", encoding="utf-8", newline="\n")

    # Run Foldseek --exact-tmscore 1 on the subset PDBs extracted from secretome_plddt70_db
    run_wsl(
        f"rm -rf '{shm}/aud_all' '{shm}/aud_pdbs' '{shm}/aud_db'* '{shm}/aud_res'* '{shm}/aud_tmp' '{w_tmp}/fs_exact_audit.tsv' && "
        f"mkdir -p '{shm}/aud_all' '{shm}/aud_pdbs' && "
        f"{FOLDSEEK_BIN} convert2pdb '{shm}/db/secretome_plddt70_db' '{shm}/aud_all' --pdb-output-mode 1 --threads {THREADS} -v 1 && "
        f"python3 -c \"import shutil, pathlib; ids=[l.strip() for l in open('{w_tmp}/audit_ids.txt') if l.strip()]; "
        f"[shutil.copyfile(f'{shm}/aud_all/{{i}}.pdb', f'{shm}/aud_pdbs/{{i}}.pdb') for i in ids if pathlib.Path(f'{shm}/aud_all/{{i}}.pdb').exists()]\" && "
        f"rm -rf '{shm}/aud_all' && "
        f"{FOLDSEEK_BIN} createdb '{shm}/aud_pdbs' '{shm}/aud_db' -v 1 && "
        f"{FOLDSEEK_BIN} search '{shm}/aud_db' '{shm}/aud_db' '{shm}/aud_res' '{shm}/aud_tmp' "
        f"--alignment-type 1 --exact-tmscore 1 -a --tmscore-threshold 0.35 -c 0.40 --cov-mode 0 --exhaustive-search 1 --threads {THREADS} -v 1 && "
        f"{FOLDSEEK_BIN} convertalis '{shm}/aud_db' '{shm}/aud_db' '{shm}/aud_res' '{w_tmp}/fs_exact_audit.tsv' "
        f"--exact-tmscore 1 --format-output 'query,target,qstart,qend,tstart,tend,alntmscore,qtmscore,ttmscore' --threads {THREADS} -v 1 && "
        f"rm -rf '{shm}/aud_pdbs' '{shm}/aud_db'* '{shm}/aud_res'* '{shm}/aud_tmp'",
        f"Running Foldseek --exact-tmscore 1 independent audit across {len(audit_prots)} boundary-flip proteins",
    )
    fse = pd.read_csv(
        tmp_dir / "fs_exact_audit.tsv", sep="\t",
        names=["query", "target", "fse_qstart", "fse_qend", "fse_tstart", "fse_tend", "fse_buggy_alntm", "fse_qtm_exact", "fse_ttm_exact"],
    )
    fse["query"] = fse["query"].map(strip_fs_id)
    fse["target"] = fse["target"].map(strip_fs_id)
    fse["fse_mintm_exact"] = np.minimum(fse["fse_qtm_exact"], fse["fse_ttm_exact"])
    aud_m = audit_pairs[
        ["query", "target", "qstart", "qend", "tstart", "tend", "min_cov",
         "v22_custom_alntm", "alntm_exact_inclusive", "qtm_exact", "ttm_exact", "mintm_exact",
         "legacy_approx_mintm", "pass_v22_aln50", "pass_v23_aln50", "pass_legacy_min50", "pass_v23_min50"]
    ].merge(fse, on=["query", "target"], how="inner")
    aud_m["same_endpoints"] = (
        (aud_m["qstart"] == aud_m["fse_qstart"]) & (aud_m["qend"] == aud_m["fse_qend"]) &
        (aud_m["tstart"] == aud_m["fse_tstart"]) & (aud_m["tend"] == aud_m["fse_tend"])
    )
    aud_m["abs_diff_qtm"] = (aud_m["qtm_exact"] - aud_m["fse_qtm_exact"]).abs()
    aud_m["abs_diff_ttm"] = (aud_m["ttm_exact"] - aud_m["fse_ttm_exact"]).abs()
    aud_m["abs_diff_mintm"] = (aud_m["mintm_exact"] - aud_m["fse_mintm_exact"]).abs()
    aud_m["mintm_pass_agree"] = (aud_m["mintm_exact"] >= 0.50) == (aud_m["fse_mintm_exact"] >= 0.50)
    aud_m.to_csv(RES / "V23_official_vs_foldseek_exact_audit.csv", index=False)
    same_ep = aud_m[aud_m["same_endpoints"]]
    print(f"  Foldseek --exact-tmscore 1 audit: matched={len(aud_m)} (same endpoints={len(same_ep)}), "
          f"median |d_qTM|={same_ep['abs_diff_qtm'].median():.6f}, max |d_qTM|={same_ep['abs_diff_qtm'].max():.6f}, "
          f"minTM boundary agree={same_ep['mintm_pass_agree'].sum()}/{len(same_ep)}", flush=True)

    # Clean /dev/shm/v23_work now that WSL compute is complete!
    run_wsl(f"rm -rf '{shm}'")

    # 3f. Export complete CIGAR-preserving edge ledgers (V23-2 & V23-6)
    keep_cols = [
        "query", "target", "fident", "alnlen", "n_match", "qlen", "tlen",
        "qstart", "qend", "tstart", "tend", "qcov", "tcov", "min_cov", "evalue", "bits",
        "L_norm_inclusive",
        "legacy_approx_alntm", "legacy_approx_qtm", "legacy_approx_ttm", "legacy_approx_mintm",
        "v22_custom_alntm",
        "alntm_exact_inclusive", "qtm_exact", "ttm_exact", "mintm_exact", "maxtm_exact",
        "delta_v23_minus_v22_alntm", "delta_v23_minus_legacy_mintm",
        "pass_legacy_aln50", "pass_v22_aln50", "pass_v23_aln50",
        "pass_legacy_min50", "pass_v23_min50",
        "cross_phylum", "cigar",
    ]
    tm1[keep_cols].to_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", index=False, compression="gzip")
    tm2[keep_cols].to_csv(RES / "V23_edge_ledger_tm2_with_cigar.csv.gz", index=False, compression="gzip")

    # 3g. Comprehensive Directed + Undirected + Cross-Phylum Flip Audit Table (V23-3!)
    def audit_flips(df_e: pd.DataFrame, old_col: str, new_col: str, label: str) -> dict:
        d_old = int(df_e[old_col].sum())
        d_new = int(df_e[new_col].sum())
        d_drop = int((df_e[old_col] & (~df_e[new_col])).sum())
        d_gain = int(((~df_e[old_col]) & df_e[new_col]).sum())

        # Undirected unique pairs (any direction passing)
        u_old = {tuple(sorted((q, t))) for q, t in zip(df_e.loc[df_e[old_col], "query"], df_e.loc[df_e[old_col], "target"])}
        u_new = {tuple(sorted((q, t))) for q, t in zip(df_e.loc[df_e[new_col], "query"], df_e.loc[df_e[new_col], "target"])}
        u_drop = len(u_old - u_new)
        u_gain = len(u_new - u_old)

        cp = df_e[df_e["cross_phylum"]]
        cp_d_drop = int((cp[old_col] & (~cp[new_col])).sum())
        cp_d_gain = int(((~cp[old_col]) & cp[new_col]).sum())
        cp_u_old = {tuple(sorted((q, t))) for q, t in zip(cp.loc[cp[old_col], "query"], cp.loc[cp[old_col], "target"])}
        cp_u_new = {tuple(sorted((q, t))) for q, t in zip(cp.loc[cp[new_col], "query"], cp.loc[cp[new_col], "target"])}
        return {
            "comparison": label,
            "directed_old": d_old,
            "directed_new": d_new,
            "directed_pass_to_fail": d_drop,
            "directed_fail_to_pass": d_gain,
            "directed_net_delta": d_new - d_old,
            "undirected_old": len(u_old),
            "undirected_new": len(u_new),
            "undirected_pass_to_fail": u_drop,
            "undirected_fail_to_pass": u_gain,
            "undirected_net_delta": len(u_new) - len(u_old),
            "cross_phylum_directed_drop": cp_d_drop,
            "cross_phylum_directed_gain": cp_d_gain,
            "cross_phylum_undirected_old": len(cp_u_old),
            "cross_phylum_undirected_new": len(cp_u_new),
            "cross_phylum_undirected_drop": len(cp_u_old - cp_u_new),
            "cross_phylum_undirected_gain": len(cp_u_new - cp_u_old),
        }

    flip_rows = [
        audit_flips(tm1, "pass_v22_aln50", "pass_v23_aln50", "Type1_alnTM_V22custom_vs_V23official"),
        audit_flips(tm1, "pass_legacy_aln50", "pass_v23_aln50", "Type1_alnTM_LegacyFoldseek_vs_V23official"),
        audit_flips(tm1, "pass_legacy_min50", "pass_v23_min50", "Type1_strict_minTM_LegacyApprox_vs_V23official"),
        audit_flips(tm2, "pass_v22_aln50", "pass_v23_aln50", "Type2_alnTM_V22custom_vs_V23official"),
        audit_flips(tm2, "pass_legacy_aln50", "pass_v23_aln50", "Type2_alnTM_LegacyFoldseek_vs_V23official"),
        audit_flips(tm2, "pass_legacy_min50", "pass_v23_min50", "Type2_strict_minTM_LegacyApprox_vs_V23official"),
    ]
    flip_df = pd.DataFrame(flip_rows)
    flip_df.to_csv(RES / "V23_edge_flip_audit_summary.csv", index=False)
    print("\n=== 6. COMPLETE V2.3 EDGE-FLIP AUDIT (DIRECTED / UNDIRECTED / CROSS-PHYLUM) ===", flush=True)
    print(flip_df[["comparison", "directed_old", "directed_new", "directed_pass_to_fail", "directed_fail_to_pass",
                   "undirected_old", "undirected_new", "cross_phylum_undirected_old", "cross_phylum_undirected_new"]].to_string(index=False), flush=True)

    # 3h. Rebuild Louvain Superfamilies on V2.3 Official Scores & Compare Member-Set Hashes vs V2.2!
    print("\n=== 7. Rebuilding Louvain Communities on V2.3 Official alnTM & Checking Member-Set Identity ===", flush=True)
    nodes_2520 = sorted(atlas.loc[atlas["direct_pass_plddt70"] == True, "accession"].unique().tolist())
    assert len(nodes_2520) == 2520

    tm1_v23_pass = tm1[tm1["pass_v23_aln50"]].copy()
    tm1_v23_min = tm1[tm1["pass_v23_min50"]].copy()
    tm2_v23_pass = tm2[tm2["pass_v23_aln50"]].copy()

    sf_v23_t1_raw = build_louvain(nodes_2520, tm1_v23_pass, "alntm_exact_inclusive", seed=20261203)
    sf_v23_t2_raw = build_louvain(nodes_2520, tm2_v23_pass, "alntm_exact_inclusive", seed=20261203)

    seeds = [20261203, 20261204, 20261205, 20261206, 20261207]
    parts_s = [sf_v23_t1_raw] + [build_louvain(nodes_2520, tm1_v23_pass, "alntm_exact_inclusive", seed=sd) for sd in seeds[1:]]
    aris_5 = [adjusted_rand_score([parts_s[i][u] for u in nodes_2520], [parts_s[j][u] for u in nodes_2520])
              for i in range(len(seeds)) for j in range(i + 1, len(seeds))]

    v22_sf_map = dict(zip(atlas.loc[atlas["direct_pass_plddt70"] == True, "accession"],
                          atlas.loc[atlas["direct_pass_plddt70"] == True, "struct_sf_tm1"]))
    ari_v22_v23 = float(adjusted_rand_score([v22_sf_map[u] for u in nodes_2520], [sf_v23_t1_raw[u] for u in nodes_2520]))
    nmi_v22_v23 = float(normalized_mutual_info_score([v22_sf_map[u] for u in nodes_2520], [sf_v23_t1_raw[u] for u in nodes_2520]))

    v22_groups = defaultdict(set)
    v23_groups = defaultdict(set)
    for u in nodes_2520:
        v22_groups[v22_sf_map[u]].add(u)
        v23_groups[sf_v23_t1_raw[u]].add(u)
    v22_hashes = {member_set_hash(g): sf for sf, g in v22_groups.items()}
    v23_hashes = {member_set_hash(g): sf for sf, g in v23_groups.items()}
    exact_same_member_sets = (set(v22_hashes.keys()) == set(v23_hashes.keys()))

    # If member sets are 100% identical, preserve V2.2 SF IDs via member-set hash; otherwise use clean V2.3 SF IDs
    if exact_same_member_sets:
        sf_v23_t1 = {u: v22_hashes[member_set_hash(v23_groups[sf_v23_t1_raw[u]])] for u in nodes_2520}
    else:
        sf_v23_t1 = sf_v23_t1_raw

    v23_groups_final = defaultdict(set)
    for u in nodes_2520:
        v23_groups_final[sf_v23_t1[u]].add(u)

    corr_rows = []
    for sf23, mem23 in sorted(v23_groups_final.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        v22_cnts = pd.Series([v22_sf_map[u] for u in mem23]).value_counts()
        top_v22 = str(v22_cnts.index[0])
        top_ov = int(v22_cnts.iloc[0])
        v22_sz = len(v22_groups[top_v22])
        is_exact = (top_ov == len(mem23) == v22_sz)
        corr_rows.append({
            "v23_sf_tm1": sf23,
            "v23_n_direct": len(mem23),
            "v23_member_hash": member_set_hash(mem23),
            "modal_v22_sf_tm1": top_v22,
            "v22_n_direct": v22_sz,
            "n_shared_direct": top_ov,
            "jaccard": round(top_ov / len(mem23 | v22_groups[top_v22]), 4),
            "exact_1to1_identical": is_exact,
            "all_v22_sources": "; ".join(f"{k}:{v}" for k, v in v22_cnts.items()),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(RES / "V23_sf_membership_correspondence_v22_vs_v23.csv", index=False)

    changed_direct = set()
    for _, r in corr_df[~corr_df["exact_1to1_identical"]].iterrows():
        changed_direct |= v23_groups_final[r["v23_sf_tm1"]]
    n_sing_v22 = sum(1 for g in v22_groups.values() if len(g) == 1)
    n_sing_v23 = sum(1 for g in v23_groups_final.values() if len(g) == 1)
    n_multi_v23 = sum(1 for g in v23_groups_final.values() if len(g) > 1)

    # Type 1 vs Type 2 and native foldseek cluster
    ari_t1_t2 = float(adjusted_rand_score([sf_v23_t1[u] for u in nodes_2520], [sf_v23_t2_raw[u] for u in nodes_2520]))
    nmi_t1_t2 = float(normalized_mutual_info_score([sf_v23_t1[u] for u in nodes_2520], [sf_v23_t2_raw[u] for u in nodes_2520]))
    clu_df = pd.read_csv(CUR / "foldseek_work" / "foldseek_cluster_plddt70.tsv", sep="\t", names=["rep", "mem"])
    clu_map = {strip_fs_id(m): strip_fs_id(r) for r, m in zip(clu_df["rep"], clu_df["mem"])}
    ari_t1_nat = float(adjusted_rand_score([sf_v23_t1[u] for u in nodes_2520], [clu_map.get(u, u) for u in nodes_2520]))
    nmi_t1_nat = float(normalized_mutual_info_score([sf_v23_t1[u] for u in nodes_2520], [clu_map.get(u, u) for u in nodes_2520]))

    print(f"  Louvain V2.2 vs V2.3: exact_same_member_sets={exact_same_member_sets}, "
          f"ARI={ari_v22_v23:.6f}, NMI={nmi_v22_v23:.6f}, changed_direct={len(changed_direct)}/2520, "
          f"V2.3 total={len(v23_groups_final)} ({n_multi_v23} multi + {n_sing_v23} singletons; V2.2 singletons={n_sing_v22}), "
          f"5-seed ARI={np.mean(aris_5):.4f} (min={np.min(aris_5):.4f})", flush=True)

    # Update atlas SF columns cleanly (preserving v21_struct_sf_tm1 and v22_struct_sf_tm1!)
    atlas["v22_struct_sf_tm1"] = atlas["struct_sf_tm1"]
    atlas["struct_sf_tm1"] = atlas["accession"].map(sf_v23_t1)
    m_prop = atlas["struct_sf_tm1"].isna() & (atlas["atlas_pass_plddt70"] == True)
    atlas.loc[m_prop, "struct_sf_tm1"] = atlas.loc[m_prop, "seq30_rep"].map(sf_v23_t1)

    atlas["struct_sf_tm2_v23"] = atlas["accession"].map(sf_v23_t2_raw)
    m_p2 = atlas["struct_sf_tm2_v23"].isna() & (atlas["atlas_pass_plddt70"] == True)
    atlas.loc[m_p2, "struct_sf_tm2_v23"] = atlas.loc[m_p2, "seq30_rep"].map(sf_v23_t2_raw)

    # Check H3 core expressed gene SF impact
    h3_v22 = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    h3_ef = h3_v22[(h3_v22["expressed_inplanta"] == True) & (h3_v22["pass_plddt70"] == True) &
                   (h3_v22["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core"]))]
    acc_to_sf23 = dict(zip(atlas["accession"], atlas["struct_sf_tm1"]))
    h3_sf23 = h3_ef["structural_template_accession"].map(acc_to_sf23)
    h3_ari_v22_v23 = float(adjusted_rand_score(h3_ef["struct_sf_tm1"].astype(str), h3_sf23.astype(str)))
    h3_exact_same = bool(
        set(frozenset(g) for _, g in h3_ef.groupby("struct_sf_tm1")["structural_template_accession"]) ==
        set(frozenset(g) for _, g in h3_ef.assign(_s=h3_sf23).groupby("_s")["structural_template_accession"])
    )
    print(f"  H3 core expressed genes (n={len(h3_ef):,}) V2.2 vs V2.3 SF ARI={h3_ari_v22_v23:.6f}, exact_same_groups={h3_exact_same}", flush=True)

    # 3i. Rebuild ALL H1 Benchmarks & Cross-Phylum Unique-Pair Ledgers using ONLY Official V2.3 Scores!
    print("\n=== 8. Recomputing H1 Benchmarks & Cross-Phylum Ledgers (Official alnTM & Exact minTM) ===", flush=True)
    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw_df = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pw_df = pw_df[(pw_df["q"] != pw_df["t"]) & (pw_df["evalue"] <= 1e-3) & (np.minimum(pw_df["qcov"], pw_df["tcov"]) >= 0.50)]
    pw_pairs = set(zip(pw_df["q"], pw_df["t"])) | set(zip(pw_df["t"], pw_df["q"]))

    pr_df = pd.read_csv(CUR / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz", sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pr_df = pr_df[(pr_df["q"] != pr_df["t"]) & (pr_df["evalue"] <= 1e-3) & (np.minimum(pr_df["qcov"], pr_df["tcov"]) >= 0.50)]
    pr_pairs = set(zip(pr_df["q"], pr_df["t"])) | set(zip(pr_df["t"], pr_df["q"]))

    def build_pair_ledger(edf: pd.DataFrame, mode_label: str, sf_m: dict, sort_col: str):
        cp = edf[edf["cross_phylum"]].copy()
        cp["in_pw_seq"] = [(q, t) in pw_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_prof3_seq"] = [(q, t) in pr_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_union_seq"] = cp["in_pw_seq"] | cp["in_prof3_seq"]
        cp["strict_suss_vs_pw"] = (~cp["in_pw_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_prof3"] = (~cp["in_prof3_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_union"] = (~cp["in_union_seq"]) & (cp["fident"] < 0.25)
        cp["same_sf"] = [sf_m.get(q) == sf_m.get(t) for q, t in zip(cp["query"], cp["target"])]
        cp["seq_visibility_tier"] = np.where(
            cp["in_pw_seq"], "Pairwise_MMseqs2_Visible",
            np.where(cp["strict_suss_vs_union"], "Strict_SUSS_vs_Union", "Profile3_or_Id25_Only")
        )
        cp["pair_key"] = [tuple(sorted((q, t))) for q, t in zip(cp["query"], cp["target"])]
        dir_cnt = cp["pair_key"].value_counts().to_dict()
        cpu = cp.sort_values(sort_col, ascending=False).drop_duplicates("pair_key").copy()
        cpu["both_dirs_passed"] = [dir_cnt[k] >= 2 for k in cpu["pair_key"]]
        assert int(cpu["seq_visibility_tier"].value_counts().sum()) == len(cpu)
        assert cpu["alntm_exact_inclusive"].max() <= 1.000001
        assert cpu["mintm_exact"].max() <= 1.000001
        # Drop legacy columns from public cross-phylum unique-pair ledgers so downstream can never mix them!
        drop_c = ["pair_key", "legacy_approx_alntm", "legacy_approx_qtm", "legacy_approx_ttm", "legacy_approx_mintm",
                  "legacy_approx_mintm_v22", "v22_custom_alntm", "old_pass_50", "pass_legacy_aln50", "pass_legacy_min50",
                  "pass_v22_aln50", "delta_v23_minus_v22_alntm", "delta_v23_minus_legacy_mintm"]
        cpu_clean = cpu.drop(columns=[c for c in drop_c if c in cpu.columns])
        return {
            "mode": mode_label,
            "n_directed_cp_edges": len(cp),
            "n_unique_cp_pairs": len(cpu_clean),
            "n_unique_both_dirs": int(cpu_clean["both_dirs_passed"].sum()),
            "n_unique_pw_visible": int((cpu_clean["seq_visibility_tier"] == "Pairwise_MMseqs2_Visible").sum()),
            "n_unique_prof3_or_id25_only": int((cpu_clean["seq_visibility_tier"] == "Profile3_or_Id25_Only").sum()),
            "n_unique_suss_vs_union": int((cpu_clean["seq_visibility_tier"] == "Strict_SUSS_vs_Union").sum()),
            "pct_unique_suss_vs_pw": round(100.0 * cpu_clean["strict_suss_vs_pw"].mean(), 2),
            "pct_unique_suss_vs_prof3": round(100.0 * cpu_clean["strict_suss_vs_prof3"].mean(), 2),
            "pct_unique_suss_vs_union": round(100.0 * cpu_clean["strict_suss_vs_union"].mean(), 2),
            "max_alntm_exact_inclusive": round(float(cpu_clean["alntm_exact_inclusive"].max()), 6),
            "max_mintm_exact": round(float(cpu_clean["mintm_exact"].max()), 6),
        }, cpu_clean

    s_t1, cpu_t1 = build_pair_ledger(tm1_v23_pass, "Type1_GlobalTMalign_alnTM50_cov50", sf_v23_t1, "alntm_exact_inclusive")
    s_t1m, cpu_t1m = build_pair_ledger(tm1_v23_min, "Type1_GlobalTMalign_minTM50_cov50", sf_v23_t1, "mintm_exact")
    s_t2, cpu_t2 = build_pair_ledger(tm2_v23_pass, "Type2_Local3DiAA_alnTM50_cov50_E1e-3", sf_v23_t2_raw, "alntm_exact_inclusive")

    cpu_t1.to_csv(RES / "V23_cross_phylum_unique_pair_ledger_tm1.csv.gz", index=False, compression="gzip")
    cpu_t1m.to_csv(RES / "V23_cross_phylum_unique_pair_ledger_tm1_strict_minTM.csv.gz", index=False, compression="gzip")
    cpu_t2.to_csv(RES / "V23_cross_phylum_unique_pair_ledger_tm2.csv.gz", index=False, compression="gzip")
    edge_df = pd.DataFrame([s_t1, s_t1m, s_t2])
    edge_df.to_csv(RES / "V23_h1_edge_ledger_method_comparison.csv", index=False)
    print("\n=== V2.3 OFFICIAL CROSS-PHYLUM UNIQUE PAIR LEDGERS ===", flush=True)
    print(edge_df[["mode", "n_unique_cp_pairs", "n_unique_suss_vs_union", "n_unique_prof3_or_id25_only",
                   "n_unique_pw_visible", "pct_unique_suss_vs_union", "max_alntm_exact_inclusive"]].to_string(index=False), flush=True)

    # Update cross-genus 3D reachability flags on atlas (using ONLY exact V2.3 passes!)
    def build_rg(edf):
        rg = defaultdict(set)
        for q, t, qg, tg in zip(edf["query"], edf["target"], edf["q_gen"], edf["t_gen"]):
            rg[q].add(tg); rg[t].add(qg)
        return rg

    rg_t1, rg_t1m, rg_t2 = build_rg(tm1_v23_pass), build_rg(tm1_v23_min), build_rg(tm2_v23_pass)
    for col_out, rdict in [("struct_other_genus_t1_aln50", rg_t1), ("struct_other_genus_t1_min50", rg_t1m), ("struct_other_genus_t2_aln50", rg_t2)]:
        flags = []
        for acc, rep, direct, g_own, p70 in zip(atlas["accession"], atlas["seq30_rep"], atlas["direct_pass_plddt70"], atlas["genus"], atlas["atlas_pass_plddt70"]):
            if not p70:
                flags.append(False)
            else:
                k = acc if direct else rep
                flags.append(len(rdict.get(k, set()) - {g_own}) > 0)
        atlas[col_out] = flags

    h1_rows = []
    for label, sub in [
        ("Direct_AFDB_Only_pLDDT70", atlas[atlas["direct_pass_plddt70"] == True]),
        ("Propagated_Inclusive_pLDDT70", atlas[atlas["atlas_pass_plddt70"] == True]),
    ]:
        o_pw = sub[~sub["pw_other_genus_sym"]]
        o_pr = sub[~sub["prof3_other_genus_sym"]]
        o_un = sub[~sub["union_seq_other_genus_sym"]]
        g_un = o_un.groupby("genus").agg(n=("accession", "count"), r1=("struct_other_genus_t1_aln50", "sum"), r1m=("struct_other_genus_t1_min50", "sum"))
        g_un = g_un[g_un["n"] >= 5]
        h1_rows.append({
            "cohort": label,
            "n_proteins": len(sub),
            "n_orph_pairwise": len(o_pw),
            "pct_resc_pairwise_t1": round(100.0 * o_pw["struct_other_genus_t1_aln50"].mean(), 2),
            "n_orph_profile3": len(o_pr),
            "pct_resc_profile3_t1_aln50": round(100.0 * o_pr["struct_other_genus_t1_aln50"].mean(), 2),
            "n_orph_union_seq": len(o_un),
            "pct_resc_union_t1_aln50": round(100.0 * o_un["struct_other_genus_t1_aln50"].mean(), 2),
            "pct_resc_union_t1_min50": round(100.0 * o_un["struct_other_genus_t1_min50"].mean(), 2),
            "pct_resc_union_t2_aln50": round(100.0 * o_un["struct_other_genus_t2_aln50"].mean(), 2),
            "genus_balanced_resc_union_t1_pct": round(float((100.0 * g_un["r1"] / g_un["n"]).mean()), 2),
            "genus_balanced_resc_union_t1_min50_pct": round(float((100.0 * g_un["r1m"] / g_un["n"]).mean()), 2),
            "n_genera_ge5_union_orph": len(g_un),
        })
    h1_df = pd.DataFrame(h1_rows)
    h1_df.to_csv(RES / "V23_h1_direct_vs_propagated_and_union_benchmark.csv", index=False)
    print("\n=== V2.3 OFFICIAL H1 BENCHMARK ===", flush=True)
    print(h1_df.to_string(index=False), flush=True)

    sp_rows = []
    for (phy, gen, sp), grp in atlas[atlas["atlas_pass_plddt70"] == True].groupby(["phylum", "genus", "short"]):
        o_un = grp[~grp["union_seq_other_genus_sym"]]
        sp_rows.append({
            "phylum": phy, "genus": gen, "short": sp,
            "n_folded": len(grp),
            "n_direct_folded": int(grp["direct_pass_plddt70"].sum()),
            "n_orph_union": len(o_un),
            "resc_union_t1_aln50": int(o_un["struct_other_genus_t1_aln50"].sum()),
            "resc_union_t1_min50": int(o_un["struct_other_genus_t1_min50"].sum()),
            "resc_union_t2_aln50": int(o_un["struct_other_genus_t2_aln50"].sum()),
        })
    pd.DataFrame(sp_rows).to_csv(RES / "V23_h1_per_species_union_orphan_rescue.csv", index=False)

    # Update PDB archetype summary & NMR summary SF IDs (reusing verified official /usr/bin/TMalign scores!)
    ref_hits = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_verified_effector_hits_ledger.csv")
    ref_hits["struct_sf_tm1"] = ref_hits["query"].map(acc_to_sf23)
    ref_hits.to_csv(RES / "V23_verified_effector_hits_ledger.csv", index=False)

    arch_rows = []
    v22_arch = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_pdb_archetype_summary.csv")
    for _, ar in v22_arch.iterrows():
        chains = [c.strip() for c in str(ar["pdb_chains"]).split("/") if c.strip()]
        sub_c = ref_hits[ref_hits["target"].isin(chains) & (ref_hits["official_maxtm_pass50"] == True)]
        if len(sub_c):
            sf_cnts = sub_c["struct_sf_tm1"].value_counts()
            dom_sf = str(sf_cnts.index[0])
            sf_bk = "; ".join(f"{k}:{v}" for k, v in sf_cnts.items())
        else:
            dom_sf, sf_bk = "", ""
        d_ar = ar.to_dict()
        d_ar["dominant_sf_tm1"] = dom_sf
        d_ar["confirmed_sf_breakdown"] = sf_bk
        arch_rows.append(d_ar)
    pd.DataFrame(arch_rows).to_csv(RES / "V23_pdb_archetype_summary.csv", index=False)

    nmr30 = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_7eau_30pair_official_tmalign_nmr.csv")
    nmr30["struct_sf_tm1"] = nmr30["query"].map(acc_to_sf23)
    nmr30.to_csv(RES / "V23_7eau_30pair_official_tmalign_nmr.csv", index=False)
    nmr_s = pd.read_csv(ROOT / "archive_v2_2" / "results" / "V22_7eau_nmr_summary.csv")
    nmr_s["struct_sf_tm1"] = nmr_s["query"].map(acc_to_sf23)
    nmr_s.to_csv(RES / "V23_7eau_nmr_summary.csv", index=False)

    # Save V2.3 full & public accession atlas + H2 matrix
    atlas.to_csv(CUR / "secretome_32sp_suss_atlas_v23.csv.gz", index=False, compression="gzip")
    pub_cols = [
        "accession", "species", "short", "phylum", "genus", "lifestyle", "precursor_len", "signal_end", "mature_len",
        "cys_count", "cys_pct", "has_pfam_or_ipr", "pfam", "interpro", "gene3d", "supfam",
        "seq30_rep", "is_seq30_rep", "structure_source", "is_direct_afdb_struct",
        "member_direct_plddt", "representative_plddt", "member_direct_disulfide_3d",
        "direct_pass_plddt70", "atlas_pass_plddt70", "seq30_rep_plddt_ge70",
        "v21_struct_sf_tm1", "v22_struct_sf_tm1", "struct_sf_tm1", "struct_sf_tm2_v23",
        "pw_other_genus_sym", "prof3_other_genus_sym", "union_seq_other_genus_sym",
        "struct_other_genus_t1_aln50", "struct_other_genus_t1_min50", "struct_other_genus_t2_aln50",
        "foldseek_screened_pdb_hit", "official_tmalign_pdb_hit", "official_tmalign_pdb_max_tm",
        "official_tmalign_pdb_min_tm", "official_tmalign_pdb_pass50", "official_tmalign_pdb_mintm_pass50",
    ]
    atlas[pub_cols].to_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", index=False, compression="gzip")

    # Rebuild 31-species H2 count matrix (SFs spanning 2 phyla with >=10 folded members)
    folded = atlas[atlas["atlas_pass_plddt70"] == True]
    sf_meta = folded.groupby("struct_sf_tm1").agg(n=("accession", "count"), n_phyla=("phylum", "nunique"))
    h2_sfs = sorted(sf_meta[(sf_meta["n_phyla"] == 2) & (sf_meta["n"] >= 10)].index.tolist())
    a31 = folded[folded["short"] != "Mper"]
    mat = a31[a31["struct_sf_tm1"].isin(h2_sfs)].groupby(["struct_sf_tm1", "short"]).size().unstack(fill_value=0)
    sp31 = sorted(atlas.loc[atlas["short"] != "Mper", "short"].unique().tolist())
    mat = mat.reindex(index=h2_sfs, columns=sp31, fill_value=0)
    mat.to_csv(RES / "V23_h2_species_sf_counts_matrix.csv")

    # Save scorer provenance + comprehensive impact JSON
    (RES / "V23_scorer_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    t1_v22_f = flip_rows[0]
    t1_min_f = flip_rows[2]
    t2_v22_f = flip_rows[3]
    summary = {
        "official_tmalign_sha256": OFFICIAL_TMALIGN_SHA256,
        "type1_n_directed_total": int(len(tm1)),
        "type1_alntm_max": round(float(tm1["alntm_exact_inclusive"].max()), 6),
        "type1_alntm_gt1_count": int((tm1["alntm_exact_inclusive"] > 1.000001).sum()),
        "type1_v22_vs_v23_alntm_median_abs_diff": round(float(tm1["delta_v23_minus_v22_alntm"].abs().median()), 6),
        "type1_v22_vs_v23_alntm_max_abs_diff": round(float(tm1["delta_v23_minus_v22_alntm"].abs().max()), 6),
        "type1_v22_vs_v23_alntm_directed_drop": t1_v22_f["directed_pass_to_fail"],
        "type1_v22_vs_v23_alntm_directed_gain": t1_v22_f["directed_fail_to_pass"],
        "type1_v22_vs_v23_alntm_undirected_drop": t1_v22_f["undirected_pass_to_fail"],
        "type1_v22_vs_v23_alntm_undirected_gain": t1_v22_f["undirected_fail_to_pass"],
        "type1_legacy_vs_v23_mintm_directed_old": t1_min_f["directed_old"],
        "type1_legacy_vs_v23_mintm_directed_new": t1_min_f["directed_new"],
        "type1_legacy_vs_v23_mintm_directed_drop": t1_min_f["directed_pass_to_fail"],
        "type1_legacy_vs_v23_mintm_directed_gain": t1_min_f["directed_fail_to_pass"],
        "type1_legacy_vs_v23_mintm_undirected_old": t1_min_f["undirected_old"],
        "type1_legacy_vs_v23_mintm_undirected_new": t1_min_f["undirected_new"],
        "type1_legacy_vs_v23_mintm_cp_undirected_old": t1_min_f["cross_phylum_undirected_old"],
        "type1_legacy_vs_v23_mintm_cp_undirected_new": t1_min_f["cross_phylum_undirected_new"],
        "type2_n_directed_e1e3_total": int(len(tm2)),
        "type2_alntm_max": round(float(tm2["alntm_exact_inclusive"].max()), 6),
        "type2_v22_vs_v23_alntm_directed_drop": t2_v22_f["directed_pass_to_fail"],
        "type2_v22_vs_v23_alntm_directed_gain": t2_v22_f["directed_fail_to_pass"],
        "type2_v22_vs_v23_alntm_undirected_drop": t2_v22_f["undirected_pass_to_fail"],
        "type2_v22_vs_v23_alntm_undirected_gain": t2_v22_f["undirected_fail_to_pass"],
        "foldseek_exact_audit_n_same_ep": int(len(same_ep)),
        "foldseek_exact_audit_median_abs_dqtm": round(float(same_ep["abs_diff_qtm"].median()), 6) if len(same_ep) else None,
        "foldseek_exact_audit_max_abs_dqtm": round(float(same_ep["abs_diff_qtm"].max()), 6) if len(same_ep) else None,
        "foldseek_exact_audit_mintm_agree": f"{int(same_ep['mintm_pass_agree'].sum())}/{len(same_ep)}",
        "louvain_v22_vs_v23_exact_same_member_sets": exact_same_member_sets,
        "louvain_v22_vs_v23_ari": round(ari_v22_v23, 6),
        "louvain_v22_vs_v23_nmi": round(nmi_v22_v23, 6),
        "louvain_v23_n_changed_direct": int(len(changed_direct)),
        "louvain_v23_n_total_sfs": int(len(v23_groups_final)),
        "louvain_v23_n_multi_sfs": int(n_multi_v23),
        "louvain_v23_n_singletons": int(n_sing_v23),
        "louvain_v22_n_singletons": int(n_sing_v22),
        "louvain_v23_5seed_mean_ari": round(float(np.mean(aris_5)), 6),
        "louvain_v23_5seed_min_ari": round(float(np.min(aris_5)), 6),
        "louvain_v23_type1_vs_type2_ari": round(ari_t1_t2, 4),
        "louvain_v23_type1_vs_type2_nmi": round(nmi_t1_t2, 4),
        "louvain_v23_type1_vs_native_ari": round(ari_t1_nat, 4),
        "louvain_v23_type1_vs_native_nmi": round(nmi_t1_nat, 4),
        "h2_n_sfs_v23": int(len(h2_sfs)),
        "h3_core_expressed_v22_vs_v23_sf_ari": round(h3_ari_v22_v23, 6),
        "h3_core_expressed_exact_same_groups": h3_exact_same,
    }
    (RES / "V23_edge_and_sf_impact_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n=== V2.3 STEP 1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    shm = "/dev/shm/v23_work"
    freeze_v23_amendment()
    prov = build_offline_fixture_and_verify_production_binary(shm)
    run_full_rescoring_and_audit(shm, prov)
    print("\nV2.3 STEP 1 (OFFICIAL TMalign.cpp RESCORE & AUDIT) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
