"""
query_suss_atlas.py — Cross-Platform Standalone CLI to Query Any Fungal/Oomycete Secretome
Against the Frozen 32-Species SUSS Structural Atlas with Official TMalign.cpp Scoring
and Decoupled Structural-Match vs. Annotation-Support Recommendations.

Key Design Principles (V3.1):
  1. Cross-platform execution backend: runs natively on Linux/macOS (no WSL dependency, no
     hardcoded personal paths) and supports Windows via WSL (`--backend auto|native|wsl`).
  2. Standalone usability: accepts either a raw directory of query PDB/CIF files
     (`--query-pdb-dir`) OR prebuilt Foldseek DB + C-alpha coordinates (`--query-foldseek-db`
     + `--query-ca`), plus query mature FASTA (`--query-fasta`) and metadata (`--query-meta`).
  3. Sequence-Union parameter parity with the 32-species development atlas:
     MMseqs2 pairwise and 3-iteration profile searches (`-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0
     --max-seqs 1000`), with optional symmetric reverse (`atlas -> query`) sensitivity
     (`--run-reverse-seq`) to match internal bidirectional union definitions.
  4. Unmodified upstream `TMalign.cpp` (20220412; `TMscore8_search`, full 20-iteration
     refinement) exact rescoring of 100% of candidate Type 1, Type 2, and 13-chain PDB hits.
  5. Strictly decoupled output fields (never labeling annotation-unresolved hits as pure):
     - `struct_match_tier`: `bilateral_minTM_supported`, `partial_span_only`, or `no_hit`.
     - `ref_comm_annotation_support`: `hsf_and_topology_pure`, `topology_pure_hsf_mixed`,
       `mixed_topology`, `unknown_1`, `unknown_0`, or `unassigned`.
     - `usage_recommendation`:
         * `HIGH_CONFIDENCE_HSF_AND_TOP_PURE`
         * `HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED`
         * `STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED`
         * `CAUTION_MIXED_HUB_OR_PARTIAL_SPAN`
         * `ABSTAIN_NO_STRUCTURAL_MATCH`
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401

import numpy as np
import pandas as pd

DEFAULT_ATLAS_DIR = Path(_env.PROJECT_ROOT)

FS_FMT = (
    "query,target,fident,alnlen,qlen,tlen,qstart,qend,tstart,tend,"
    "qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt,cigar"
)
SEQ_COLS = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
SCORER_COLS = [
    "query", "target", "fident", "alnlen", "qlen", "tlen", "qstart", "qend", "tstart", "tend",
    "qcov", "tcov", "evalue", "bits", "legacy_alntm", "legacy_qtm", "legacy_ttm",
    "n_match", "L_norm_inclusive", "alntm_exact_inclusive", "qtm_exact", "ttm_exact",
    "mintm_exact", "maxtm_exact", "cigar",
]
PDB_FAM_MAP = {
    "3GNU_P": "NLP", "3ST1_A": "NLP", "3M3G_A": "Cerato-platanin",
    "4B8V_A": "LysM", "5ZNG_C": "MAX", "6FUD_B": "MAX", "6G10_C": "MAX",
    "6R8M_C": "MAX", "6WES_A": "SnTox3", "7B1I_C": "MAX",
    "6ZUS_A": "LARS", "7B76_A": "LARS", "7EAU_A": "SIN1_SIB1",
}


# =============================================================================
# 1. Pure Production Recommendation Classifier (Directly Testable!)
# =============================================================================
def normalize_ref_annotation_support(raw_purity_status: str | None) -> str:
    """Map internal R2 community purity status to explicit annotation-support categories."""
    s = "" if raw_purity_status is None else str(raw_purity_status).strip()
    mapping = {
        "hsf_and_top_pure": "hsf_and_topology_pure",
        "hsf_and_topology_pure": "hsf_and_topology_pure",
        "top_pure_mixed_hsf": "topology_pure_hsf_mixed",
        "topology_pure_hsf_mixed": "topology_pure_hsf_mixed",
        "mixed_topology": "mixed_topology",
        "single_eligible_indeterminate": "unknown_1",
        "unknown_1": "unknown_1",
        "no_eligible_hsf_indeterminate": "unknown_0",
        "unknown_0": "unknown_0",
        "unassigned": "unassigned",
        "": "unassigned",
    }
    if s not in mapping:
        raise ValueError(f"Unrecognized reference community purity status: {raw_purity_status!r}")
    return mapping[s]


def classify_query_evidence(
    has_t1_aln: bool,
    has_t1_min: bool,
    r2_purity_status: str | None,
) -> dict[str, str]:
    """Decouple structural-match strength, reference annotation support, and usage recommendation.

    Crucial invariant (V31-1): communities with < 2 eligible CATH annotations (`unknown_0` or
    `unknown_1`) are NEVER classified as proven pure folds; they receive
    `STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED`. Communities that are topology-pure but contain
    multiple CATH HSFs receive `HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED`, distinguishing fold-level
    transfer from homologous-superfamily confirmation.
    """
    ann_support = normalize_ref_annotation_support(r2_purity_status) if has_t1_min else "unassigned"

    if has_t1_min:
        struct_tier = "bilateral_minTM_supported"
        if ann_support == "hsf_and_topology_pure":
            rec = "HIGH_CONFIDENCE_HSF_AND_TOP_PURE"
            scope = "Supports bilateral fold and CATH HSF transfer (target community has >=2 concordant HSF annotations)."
        elif ann_support == "topology_pure_hsf_mixed":
            rec = "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED"
            scope = "Supports bilateral topology transfer only; reference community spans multiple CATH HSFs within one topology."
        elif ann_support in ("unknown_0", "unknown_1"):
            rec = "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED"
            scope = "Bilateral full-length structural match, but reference community has <2 eligible CATH annotations (annotation purity unresolved)."
        else:
            # mixed_topology (or unexpected unassigned target)
            rec = "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN"
            scope = "Bilateral minTM match lands in a mixed-topology reference community; inspect alignment and domain boundaries before annotation transfer."
    elif has_t1_aln:
        struct_tier = "partial_span_only"
        ann_support = normalize_ref_annotation_support(r2_purity_status) if r2_purity_status else "unassigned"
        rec = "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN"
        scope = "Aligned-span (alnTM >= 0.50) match without bilateral full-length support (minTM < 0.50); may reflect partial-domain similarity."
    else:
        struct_tier = "no_hit"
        ann_support = "unassigned"
        rec = "ABSTAIN_NO_STRUCTURAL_MATCH"
        scope = "No structural match above frozen threshold (alnTM < 0.50 or cov < 50%); abstain from structural transfer."

    return {
        "struct_match_tier": struct_tier,
        "ref_comm_annotation_support": ann_support,
        "usage_recommendation": rec,
        "inference_scope": scope,
    }


# =============================================================================
# 2. Cross-Platform Command Runner (Native POSIX vs Windows/WSL)
# =============================================================================
def is_windows_path_str(p_str: str) -> bool:
    return len(p_str) >= 2 and p_str[1] == ":" and p_str[0].isalpha()


def to_backend_path(p: Path | str, use_wsl: bool) -> str:
    """Convert path safely for the active backend without mangling POSIX paths."""
    if not use_wsl:
        return str(Path(p).resolve())
    s = str(p)
    if s.startswith("/"):
        return s
    res = str(Path(p).resolve())
    if is_windows_path_str(res):
        return f"/mnt/{res[0].lower()}{res[2:].replace(chr(92), '/')}"
    return res.replace("\\", "/")


class CommandRunner:
    def __init__(self, backend: str = "auto", wsl_distro: str = "Ubuntu-22.04"):
        if backend == "auto":
            self.use_wsl = (os.name == "nt") and (shutil.which("mmseqs") is None or shutil.which("foldseek") is None)
        elif backend == "wsl":
            self.use_wsl = True
        elif backend == "native":
            self.use_wsl = False
        else:
            raise ValueError(f"Unsupported backend: {backend}")
        self.wsl_distro = os.environ.get("SUSS_WSL_DISTRO", wsl_distro)

        # Resolve executables dynamically (no hardcoded personal user paths!)
        if self.use_wsl:
            self.mmseqs = os.environ.get("MMSEQS_BIN", '$(command -v mmseqs || echo "$HOME/.local/bin/mmseqs")')
            self.foldseek = os.environ.get("FOLDSEEK_BIN", '$(command -v foldseek || echo "$HOME/.local/bin/foldseek")')
            self.cxx = os.environ.get("CXX_BIN", "g++")
        else:
            self.mmseqs = self._resolve_native_bin("MMSEQS_BIN", "mmseqs")
            self.foldseek = self._resolve_native_bin("FOLDSEEK_BIN", "foldseek")
            self.cxx = self._resolve_native_bin("CXX_BIN", "g++")

    @staticmethod
    def _resolve_native_bin(env_var: str, default_name: str) -> str:
        val = os.environ.get(env_var)
        if val:
            return val
        found = shutil.which(default_name)
        if found:
            return found
        home_cand = Path.home() / ".local" / "bin" / default_name
        if home_cand.exists():
            return str(home_cand)
        return default_name

    def path(self, p: Path | str) -> str:
        return to_backend_path(p, self.use_wsl)

    def run(self, cmd: str, desc: str) -> str:
        tag = "WSL" if self.use_wsl else "NATIVE"
        print(f"  [{tag}] {desc}...", flush=True)
        if self.use_wsl:
            full_cmd = ["wsl", "-d", self.wsl_distro, "--", "bash", "-lc", f'export PATH="$HOME/.local/bin:$PATH"; {cmd}']
        else:
            full_cmd = ["bash", "-lc", f'export PATH="$HOME/.local/bin:$PATH"; {cmd}']
        proc = subprocess.run(full_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{tag} command failed ({desc}):\nCMD: {cmd}\nSTDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
            )
        return proc.stdout


AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}


def _tokenize_cif_line(line: str) -> list[str]:
    """Fast mmCIF whitespace/quote tokenizer for _atom_site data rows."""
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def extract_ca_and_seq_from_structure(
    p: Path,
    chain_id: str | None = None,
    model_num: str = "1",
) -> tuple[list[tuple[float, float, float]], str, list[float]]:
    """
    Parse C-alpha coordinates, 1-letter amino acid sequence, and B-factor/pLDDT from
    either PDB (.pdb/.pdb.gz) or mmCIF (.cif/.cif.gz) files.

    Deterministic selection policy (V3.2):
      - Selects model `model_num` (default model 1, stopping at ENDMDL for PDB).
      - Selects `chain_id` if given, otherwise the first polymer chain encountered.
      - Retains `ATOM` records with atom name `CA` and altloc in {blank, '.', '?', 'A', '1'}.
      - Deduplicates by residue sequence identifier + insertion code.
      - Raises ValueError if the format is unsupported or zero C-alpha atoms are parsed.
    """
    name_low = p.name.lower()
    is_gz = name_low.endswith(".gz")
    stem_low = name_low[:-3] if is_gz else name_low
    is_cif = stem_low.endswith((".cif", ".mmcif"))
    is_pdb = stem_low.endswith((".pdb", ".ent"))
    if not (is_cif or is_pdb):
        raise ValueError(f"Unsupported structure format (expected .pdb/.pdb.gz/.cif/.cif.gz): {p.name}")

    opener = gzip.open if is_gz else open
    pts: list[tuple[float, float, float]] = []
    seq_chars: list[str] = []
    bfactors: list[float] = []
    seen_res: set[tuple[str, str]] = set()
    chosen_chain = chain_id

    if is_pdb:
        saw_atom = False
        with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ln.startswith("ENDMDL") and saw_atom:
                    break
                if not ln.startswith("ATOM  "):
                    continue
                if ln[12:16].strip() != "CA":
                    continue
                alt = ln[16:17]
                if alt not in (" ", "A", "1"):
                    continue
                ch = ln[21:22].strip() or "A"
                if chosen_chain is None:
                    chosen_chain = ch
                elif ch != chosen_chain:
                    continue
                rkey = (ln[22:26].strip(), ln[26:27].strip())
                if rkey in seen_res:
                    continue
                seen_res.add(rkey)
                saw_atom = True
                pts.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
                seq_chars.append(AA3_TO_1.get(ln[17:20].strip().upper(), "X"))
                bf_str = ln[60:66].strip()
                bfactors.append(float(bf_str) if bf_str else float("nan"))
    else:
        col_names: list[str] = []
        in_atom_loop = False
        idx_map: dict[str, int] = {}
        with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        i = 0
        n_lines = len(lines)
        while i < n_lines:
            s = lines[i].strip()
            if s == "loop_":
                j = i + 1
                hdrs = []
                while j < n_lines and lines[j].strip().startswith("_"):
                    hdrs.append(lines[j].strip().split()[0])
                    j += 1
                if hdrs and hdrs[0].startswith("_atom_site."):
                    col_names = [h.split(".", 1)[1] for h in hdrs]
                    idx_map = {c: k for k, c in enumerate(col_names)}
                    in_atom_loop = True
                    i = j
                    continue
            if in_atom_loop:
                if not s or s.startswith("#") or s.startswith("_") or s == "loop_" or s.startswith("data_"):
                    break
                toks = _tokenize_cif_line(s)
                if len(toks) < len(col_names):
                    i += 1
                    continue
                grp = toks[idx_map["group_PDB"]] if "group_PDB" in idx_map else "ATOM"
                if grp != "ATOM":
                    i += 1
                    continue
                atom_id = toks[idx_map["label_atom_id"]] if "label_atom_id" in idx_map else (
                    toks[idx_map["auth_atom_id"]] if "auth_atom_id" in idx_map else ""
                )
                if atom_id != "CA":
                    i += 1
                    continue
                if "pdbx_PDB_model_num" in idx_map:
                    mnum = toks[idx_map["pdbx_PDB_model_num"]]
                    if mnum not in (".", "?") and mnum != str(model_num):
                        i += 1
                        continue
                if "label_alt_id" in idx_map:
                    alt = toks[idx_map["label_alt_id"]]
                    if alt not in (".", "?", "A", "1"):
                        i += 1
                        continue
                ch_col = "auth_asym_id" if "auth_asym_id" in idx_map else ("label_asym_id" if "label_asym_id" in idx_map else None)
                ch = toks[idx_map[ch_col]] if ch_col else "A"
                if ch in (".", "?"):
                    ch = "A"
                if chosen_chain is None:
                    chosen_chain = ch
                elif ch != chosen_chain:
                    i += 1
                    continue
                seq_col = "auth_seq_id" if "auth_seq_id" in idx_map else "label_seq_id"
                ins_col = "pdbx_PDB_ins_code" if "pdbx_PDB_ins_code" in idx_map else None
                icode = toks[idx_map[ins_col]] if ins_col else ""
                if icode in (".", "?"):
                    icode = ""
                rkey = (toks[idx_map[seq_col]], icode)
                if rkey in seen_res:
                    i += 1
                    continue
                seen_res.add(rkey)
                pts.append((
                    float(toks[idx_map["Cartn_x"]]),
                    float(toks[idx_map["Cartn_y"]]),
                    float(toks[idx_map["Cartn_z"]]),
                ))
                comp_col = "label_comp_id" if "label_comp_id" in idx_map else "auth_comp_id"
                seq_chars.append(AA3_TO_1.get(toks[idx_map[comp_col]].upper(), "X"))
                if "B_iso_or_equiv" in idx_map and toks[idx_map["B_iso_or_equiv"]] not in (".", "?"):
                    bfactors.append(float(toks[idx_map["B_iso_or_equiv"]]))
                else:
                    bfactors.append(float("nan"))
            i += 1

    if not pts:
        raise ValueError(f"Zero C-alpha ATOM coordinates parsed from {p.name} (format={'mmCIF' if is_cif else 'PDB'}).")
    return pts, "".join(seq_chars), bfactors


def extract_ca_from_pdb(p: Path) -> list[tuple[float, float, float]]:
    """Backwards-compatible wrapper supporting both PDB and mmCIF files."""
    pts, _, _ = extract_ca_and_seq_from_structure(p)
    return pts


def canonicalize_structure_id(p: Path) -> str:
    """Unified structure filename stem canonicalization across PDB and mmCIF extensions."""
    name = p.name
    low = name.lower()
    for suf in (".pdb.gz", ".cif.gz", ".mmcif.gz", ".pdb", ".cif", ".mmcif"):
        if low.endswith(suf):
            return name[: -len(suf)].strip()
    return p.stem.strip()


def read_fasta_strict(fa_path: Path) -> tuple[dict[str, str], list[str]]:
    """Parse FASTA preserving exact IDs and returning duplicate FASTA IDs."""
    seqs: dict[str, str] = {}
    dups: list[str] = []
    opener = gzip.open if fa_path.suffix.lower() == ".gz" else open
    cur, buf = None, []
    with opener(fa_path, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith(">"):
                if cur is not None:
                    if cur in seqs:
                        dups.append(cur)
                    else:
                        seqs[cur] = "".join(buf).upper()
                cur = ln[1:].split()[0].strip()
                buf = []
            elif ln:
                buf.append(ln)
        if cur is not None:
            if cur in seqs:
                dups.append(cur)
            else:
                seqs[cur] = "".join(buf).upper()
    return seqs, sorted(set(dups))


def validate_fasta_and_structure_inputs(
    pdb_dir: Path,
    query_fasta_path: Path,
) -> tuple[list[tuple[str, Path, list[tuple[float, float, float]], str]], list[dict]]:
    """
    Strictly validate FASTA and structure (.pdb/.cif) correspondence BEFORE any search:
      1. Unified ID canonicalization; detects duplicate FASTA IDs, duplicate structure IDs,
         FASTA-only IDs (missing structure), and structure-only IDs (missing FASTA).
      2. Explicit precursor-vs-mature length/suffix mismatch detection.
      3. Strict residue-by-residue sequence equality (no silent X/UNK wildcard match).
    Returns (valid_records, invalid_records).
    """
    pdb_files = sorted(
        list(pdb_dir.glob("*.pdb")) + list(pdb_dir.glob("*.pdb.gz"))
        + list(pdb_dir.glob("*.cif")) + list(pdb_dir.glob("*.cif.gz"))
        + list(pdb_dir.glob("*.mmcif")) + list(pdb_dir.glob("*.mmcif.gz"))
    )
    if not pdb_files:
        raise FileNotFoundError(f"No .pdb/.cif files found in {pdb_dir}")
    if not query_fasta_path.exists():
        raise FileNotFoundError(f"Query FASTA not found: {query_fasta_path}")

    fa_seqs, fa_dups = read_fasta_strict(query_fasta_path)
    fa_dup_set = set(fa_dups)

    struct_by_id: dict[str, list[Path]] = {}
    for pf in pdb_files:
        sid = canonicalize_structure_id(pf)
        struct_by_id.setdefault(sid, []).append(pf)

    valid_records: list[tuple[str, Path, list[tuple[float, float, float]], str]] = []
    invalid_records: list[dict] = []

    all_ids = sorted(set(fa_seqs.keys()) | set(struct_by_id.keys()) | fa_dup_set)
    for qid in all_ids:
        if qid in fa_dup_set:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "DUPLICATE_FASTA_ID",
                "detail": f"Query ID '{qid}' appears multiple times in {query_fasta_path.name}.",
            })
            continue
        sfiles = struct_by_id.get(qid, [])
        if len(sfiles) > 1:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "DUPLICATE_STRUCTURE_ID",
                "detail": f"Multiple structure files resolve to ID '{qid}': {[p.name for p in sfiles]}.",
            })
            continue
        if qid not in fa_seqs:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "STRUCTURE_MISSING_IN_FASTA",
                "detail": f"Structure file '{sfiles[0].name}' has no matching entry '{qid}' in {query_fasta_path.name}.",
            })
            continue
        if len(sfiles) == 0:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "FASTA_MISSING_STRUCTURE",
                "detail": f"FASTA entry '{qid}' has no matching .pdb/.cif structure file in {pdb_dir.name}.",
            })
            continue

        pf = sfiles[0]
        fseq = fa_seqs[qid]
        if not fseq:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "EMPTY_FASTA_SEQUENCE",
                "detail": f"FASTA sequence for '{qid}' is empty.",
            })
            continue
        try:
            pts, sseq, _ = extract_ca_and_seq_from_structure(pf)
        except Exception as exc:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "STRUCTURE_PARSE_ERROR",
                "detail": f"{pf.name}: {exc}",
            })
            continue

        sseq = sseq.upper()
        if "X" in sseq or "X" in fseq:
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "UNSUPPORTED_NONSTANDARD_OR_X_RESIDUE",
                "detail": (
                    f"{pf.name}: non-standard/unknown 'X' residue detected (struct_X={sseq.count('X')}, "
                    f"fasta_X={fseq.count('X')}); unknown residues are not silently treated as matches."
                ),
            })
            continue

        if len(sseq) != len(fseq):
            if len(sseq) > len(fseq) and sseq.endswith(fseq):
                offset = len(sseq) - len(fseq)
                invalid_records.append({
                    "query_id": qid, "status": "INVALID_INPUT", "error_code": "PRECURSOR_STRUCTURE_MATURE_FASTA_MISMATCH",
                    "detail": (
                        f"{pf.name}: structure has {len(sseq)} C-alpha residues while FASTA has {len(fseq)} "
                        f"matching the exact mature suffix (N-terminal offset {offset}); trim signal-peptide coordinates before querying."
                    ),
                })
            elif len(fseq) > len(sseq) and fseq.endswith(sseq):
                offset = len(fseq) - len(sseq)
                invalid_records.append({
                    "query_id": qid, "status": "INVALID_INPUT", "error_code": "PRECURSOR_FASTA_MATURE_STRUCTURE_MISMATCH",
                    "detail": (
                        f"{pf.name}: FASTA has {len(fseq)} residues while structure has {len(sseq)} "
                        f"matching the exact mature suffix (N-terminal offset {offset}); trim signal peptide from FASTA before querying."
                    ),
                })
            else:
                invalid_records.append({
                    "query_id": qid, "status": "INVALID_INPUT", "error_code": "LENGTH_MISMATCH",
                    "detail": f"{pf.name}: FASTA length ({len(fseq)}) != structure C-alpha count ({len(sseq)}).",
                })
            continue

        if fseq != sseq:
            diffs = [i + 1 for i, (a, b) in enumerate(zip(fseq, sseq)) if a != b]
            p0 = diffs[0]
            invalid_records.append({
                "query_id": qid, "status": "INVALID_INPUT", "error_code": "RESIDUE_SEQUENCE_MISMATCH",
                "detail": (
                    f"{pf.name}: equal length ({len(fseq)} aa) but {len(diffs)} residue mismatch(es); "
                    f"first at pos {p0} (FASTA '{fseq[p0-1]}' vs structure '{sseq[p0-1]}')."
                ),
            })
            continue

        valid_records.append((qid, pf, pts, fseq))

    return valid_records, invalid_records


def build_query_db_and_ca_from_pdb_dir(
    pdb_dir: Path,
    out_dir: Path,
    runner: CommandRunner,
    threads: int = 4,
    query_fasta_path: Path | None = None,
    quarantine_invalid_inputs: bool = False,
) -> tuple[Path, Path, Path | None, list[dict]]:
    """
    Validate FASTA-structure correspondence and build Foldseek query DB + mature C-alpha archive.
    Default strict mode (quarantine_invalid_inputs=False) fails fast with ValueError on ANY
    mismatch before executing any search. Quarantine mode isolates invalid entries to
    `invalid_inputs_audit.csv` and runs searches ONLY on validated queries.
    """
    db_dir = out_dir / "query_foldseek_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_prefix = db_dir / "query_db"
    ca_gz = out_dir / "query_mature_ca_coords.txt.gz"

    if query_fasta_path is None:
        raise ValueError("query_fasta_path is required to validate FASTA-to-structure correspondence.")

    valid_records, invalid_records = validate_fasta_and_structure_inputs(pdb_dir, query_fasta_path)
    n_total = len(valid_records) + len(invalid_records)
    print(
        f"  Input QC summary: total={n_total}, valid={len(valid_records)}, invalid={len(invalid_records)}",
        flush=True,
    )

    if invalid_records:
        inv_csv = out_dir / "invalid_inputs_audit.csv"
        pd.DataFrame(invalid_records).to_csv(inv_csv, index=False)
        msg_lines = [f"    - [{r['error_code']}] {r['query_id']}: {r['detail']}" for r in invalid_records[:20]]
        if not quarantine_invalid_inputs:
            raise ValueError(
                f"Input validation failed for {len(invalid_records)}/{n_total} queries (audit written to {inv_csv}):\n"
                + "\n".join(msg_lines)
            )
        print(
            f"  [QUARANTINE] Excluded {len(invalid_records)} INVALID_INPUT queries -> {inv_csv} "
            "(never mixed into valid Evidence Cards or rescue denominators).",
            flush=True,
        )

    if not valid_records:
        raise ValueError(f"Zero valid queries remain after input validation (invalid={len(invalid_records)}).")

    stage_struct_dir = out_dir / "validated_structures"
    if stage_struct_dir.exists():
        shutil.rmtree(stage_struct_dir)
    stage_struct_dir.mkdir(parents=True, exist_ok=True)
    valid_fasta_path = out_dir / "validated_queries.fasta"

    with (
        gzip.open(ca_gz, "wt", encoding="utf-8", newline="\n") as out_ca,
        open(valid_fasta_path, "w", encoding="utf-8", newline="\n") as out_fa,
    ):
        for qid, pf, pts, fseq in valid_records:
            shutil.copyfile(pf, stage_struct_dir / pf.name)
            out_fa.write(f">{qid}\n{fseq}\n")
            out_ca.write(f">{qid}\n")
            for x, y, z in pts:
                out_ca.write(f"{x:.3f} {y:.3f} {z:.3f}\n")

    runner.run(
        f"{runner.foldseek} createdb {shlex.quote(runner.path(stage_struct_dir))} {shlex.quote(runner.path(db_prefix))} --threads {threads} -v 1",
        f"Building Foldseek query DB from {len(valid_records)} validated PDB/mmCIF files",
    )
    return db_prefix, ca_gz, valid_fasta_path, invalid_records


# =============================================================================
# 3. End-to-End Query Pipeline
# =============================================================================
def run_query_pipeline(
    query_meta_path: Path | None,
    query_fasta_path: Path,
    query_fs_db: Path | None,
    query_ca_gz: Path | None,
    out_dir: Path,
    out_cards_gz: Path,
    atlas_dir: Path = DEFAULT_ATLAS_DIR,
    query_pdb_dir: Path | None = None,
    query_manifest_path: Path | None = None,
    backend: str = "auto",
    wsl_distro: str = "Ubuntu-22.04",
    threads: int = 4,
    force_seq: bool = False,
    force_struct: bool = False,
    run_reverse_seq: bool = False,
    atlas_fs_db_override: Path | None = None,
    pdb_fs_db_override: Path | None = None,
    pdb_dir_override: Path | None = None,
    atlas_fasta_override: Path | None = None,
    quarantine_invalid_inputs: bool = False,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = CommandRunner(backend=backend, wsl_distro=wsl_distro)

    invalid_ids: set[str] = set()
    if query_fs_db is None or query_ca_gz is None:
        if query_pdb_dir is None:
            raise ValueError("Provide either (--query-foldseek-db and --query-ca) OR --query-pdb-dir.")
        query_fs_db, query_ca_gz, valid_fa, invalid_records = build_query_db_and_ca_from_pdb_dir(
            query_pdb_dir,
            out_dir,
            runner,
            threads=threads,
            query_fasta_path=query_fasta_path,
            quarantine_invalid_inputs=quarantine_invalid_inputs,
        )
        if valid_fa is not None:
            query_fasta_path = valid_fa
        invalid_ids = {str(r["query_id"]) for r in invalid_records}

    def _resolve_ref(override: Path | None, rel_candidates: list[str], is_db_prefix: bool = False) -> Path:
        if override is not None:
            return override
        for rel in rel_candidates:
            cand = atlas_dir / rel
            if is_db_prefix:
                if Path(str(cand) + ".dbtype").exists() or cand.exists():
                    return cand
            elif cand.exists():
                return cand
        return atlas_dir / rel_candidates[0]

    atlas_fa = _resolve_ref(atlas_fasta_override, ["atlas_ref/mature_secretome_32sp.fasta", "data_curated/mature_secretome_32sp.fasta"])
    atlas_fs_db = _resolve_ref(atlas_fs_db_override, ["atlas_ref/foldseek_db/secretome_plddt70_db", "data_curated/foldseek_db/secretome_plddt70_db"], is_db_prefix=True)
    pdb_fs_db = _resolve_ref(pdb_fs_db_override, ["atlas_ref/foldseek_db/verified_effectors_v21_db", "data_curated/foldseek_db/verified_effectors_v21_db"], is_db_prefix=True)
    pdb_dir = _resolve_ref(pdb_dir_override, ["atlas_ref/verified_effector_pdbs_v21", "data_curated/verified_effector_pdbs_v21"])
    atlas_ca_gz = atlas_dir / "results" / "V23_mature_ca_coords_2520.txt.gz"
    atlas_csv = atlas_dir / "results" / "V23_secretome_32sp_accession_atlas.csv.gz"
    reg_csv = atlas_dir / "results" / "V30_regime_community_assignments_2520.csv.gz"

    missing_refs = []
    for lbl, p_chk, is_db in [
        ("atlas mature FASTA", atlas_fa, False),
        ("atlas Foldseek DB", atlas_fs_db, True),
        ("atlas C-alpha archive", atlas_ca_gz, False),
        ("atlas accession ledger", atlas_csv, False),
        ("atlas regime communities", reg_csv, False),
    ]:
        ok = (Path(str(p_chk) + ".dbtype").exists() or p_chk.exists()) if is_db else p_chk.exists()
        if not ok:
            missing_refs.append(f"  - {lbl}: expected at {p_chk}")
    if missing_refs:
        raise FileNotFoundError(
            "Missing required SUSS Atlas reference files under --atlas-dir:\n"
            + "\n".join(missing_refs)
            + "\nProvide --atlas-dir pointing to an unpacked release/review bundle containing atlas_ref/ and results/, "
            "or override paths via --atlas-fasta / --atlas-foldseek-db."
        )

    atlas_df = pd.read_csv(atlas_csv, low_memory=False)
    reg_df = pd.read_csv(reg_csv)

    tmp_tag = f"suss_q_{os.getpid()}"

    # -------------------------------------------------------------------------
    # 1. Frozen Sequence-Union Baseline WITH EXACT INTERNAL PARITY!
    #    Internal pairwise & 3-iter profile: -s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000
    # -------------------------------------------------------------------------
    seq_pw_tsv = out_dir / "ext_vs_atlas_seq_pw_parity.tsv"
    seq_p3_tsv = out_dir / "ext_vs_atlas_seq_prof3_parity.tsv"
    rev_pw_tsv = out_dir / "atlas_vs_ext_seq_pw_parity.tsv"
    rev_p3_tsv = out_dir / "atlas_vs_ext_seq_prof3_parity.tsv"

    wq_fa, wt_fa = runner.path(query_fasta_path), runner.path(atlas_fa)
    seq_fmt = "query,target,fident,alnlen,qcov,tcov,evalue,bits"
    if force_seq or not seq_pw_tsv.exists():
        runner.run(
            f"{runner.mmseqs} easy-search {shlex.quote(wq_fa)} {shlex.quote(wt_fa)} {shlex.quote(runner.path(seq_pw_tsv))} '/tmp/{tmp_tag}_pw' "
            f"-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000 --threads {threads} -v 1 --format-output '{seq_fmt}' "
            f"&& rm -rf '/tmp/{tmp_tag}_pw'",
            "MMseqs2 Pairwise (internal parity: -s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000) query -> atlas",
        )
    if force_seq or not seq_p3_tsv.exists():
        runner.run(
            f"{runner.mmseqs} easy-search {shlex.quote(wq_fa)} {shlex.quote(wt_fa)} {shlex.quote(runner.path(seq_p3_tsv))} '/tmp/{tmp_tag}_p3' "
            f"-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --num-iterations 3 --max-seqs 1000 --threads {threads} -v 1 --format-output '{seq_fmt}' "
            f"&& rm -rf '/tmp/{tmp_tag}_p3'",
            "MMseqs2 3-Iter Profile (internal parity: -s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000) query -> atlas",
        )
    if run_reverse_seq:
        if force_seq or not rev_pw_tsv.exists():
            runner.run(
                f"{runner.mmseqs} easy-search {shlex.quote(wt_fa)} {shlex.quote(wq_fa)} {shlex.quote(runner.path(rev_pw_tsv))} '/tmp/{tmp_tag}_rpw' "
                f"-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000 --threads {threads} -v 1 --format-output '{seq_fmt}' "
                f"&& rm -rf '/tmp/{tmp_tag}_rpw'",
                "MMseqs2 Pairwise Reverse Sensitivity (atlas -> query, identical parity flags)",
            )
        if force_seq or not rev_p3_tsv.exists():
            runner.run(
                f"{runner.mmseqs} easy-search {shlex.quote(wt_fa)} {shlex.quote(wq_fa)} {shlex.quote(runner.path(rev_p3_tsv))} '/tmp/{tmp_tag}_rp3' "
                f"-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --num-iterations 3 --max-seqs 1000 --threads {threads} -v 1 --format-output '{seq_fmt}' "
                f"&& rm -rf '/tmp/{tmp_tag}_rp3'",
                "MMseqs2 3-Iter Profile Reverse Sensitivity (atlas -> query, identical parity flags)",
            )

    # -------------------------------------------------------------------------
    # 2. Foldseek Type 1 (Global TM-align), Type 2 (Local 3Di+AA), & 13-chain PDB
    # -------------------------------------------------------------------------
    fs_t1_raw = out_dir / "ext_vs_atlas_fs_t1_raw.tsv"
    fs_t2_raw = out_dir / "ext_vs_atlas_fs_t2_raw.tsv"
    fs_pdb_raw = out_dir / "ext_vs_pdb_fs_t1_raw.tsv"
    wq_db, wt_db = runner.path(query_fs_db), runner.path(atlas_fs_db)
    has_pdb_db = Path(str(pdb_fs_db) + ".dbtype").exists() or pdb_fs_db.exists()
    wp_db = runner.path(pdb_fs_db) if has_pdb_db else ""

    if force_struct or not fs_t1_raw.exists():
        runner.run(
            f"{runner.foldseek} search {shlex.quote(wq_db)} {shlex.quote(wt_db)} '/tmp/{tmp_tag}_t1r' '/tmp/{tmp_tag}_t1t' "
            f"--alignment-type 1 -a --tmscore-threshold 0.40 -c 0.50 --cov-mode 0 -s 7.5 --max-seqs 200 --threads {threads} -v 1 && "
            f"{runner.foldseek} convertalis {shlex.quote(wq_db)} {shlex.quote(wt_db)} '/tmp/{tmp_tag}_t1r' {shlex.quote(runner.path(fs_t1_raw))} "
            f"--format-output '{FS_FMT}' --threads {threads} -v 1 && rm -rf '/tmp/{tmp_tag}_t1r'* '/tmp/{tmp_tag}_t1t'",
            "Foldseek Type 1 (Global TM-align) query vs frozen 2,520 atlas DB",
        )
    if force_struct or not fs_t2_raw.exists():
        runner.run(
            f"{runner.foldseek} search {shlex.quote(wq_db)} {shlex.quote(wt_db)} '/tmp/{tmp_tag}_t2r' '/tmp/{tmp_tag}_t2t' "
            f"--alignment-type 2 -a -e 1e-3 -c 0.50 --cov-mode 0 -s 7.5 --max-seqs 200 --threads {threads} -v 1 && "
            f"{runner.foldseek} convertalis {shlex.quote(wq_db)} {shlex.quote(wt_db)} '/tmp/{tmp_tag}_t2r' {shlex.quote(runner.path(fs_t2_raw))} "
            f"--format-output '{FS_FMT}' --threads {threads} -v 1 && rm -rf '/tmp/{tmp_tag}_t2r'* '/tmp/{tmp_tag}_t2t'",
            "Foldseek Type 2 (Local 3Di+AA, E<=1e-3) query vs frozen 2,520 atlas DB",
        )
    if has_pdb_db and (force_struct or not fs_pdb_raw.exists()):
        runner.run(
            f"{runner.foldseek} search {shlex.quote(wq_db)} {shlex.quote(wp_db)} '/tmp/{tmp_tag}_pbr' '/tmp/{tmp_tag}_pbt' "
            f"--alignment-type 1 -a --tmscore-threshold 0.40 -c 0.50 --cov-mode 0 -s 7.5 --max-seqs 50 --threads {threads} -v 1 && "
            f"{runner.foldseek} convertalis {shlex.quote(wq_db)} {shlex.quote(wp_db)} '/tmp/{tmp_tag}_pbr' {shlex.quote(runner.path(fs_pdb_raw))} "
            f"--format-output '{FS_FMT}' --threads {threads} -v 1 && rm -rf '/tmp/{tmp_tag}_pbr'* '/tmp/{tmp_tag}_pbt'",
            "Foldseek Type 1 query vs 13 entity-checked RCSB PDB effector archetypes",
        )

    # -------------------------------------------------------------------------
    # 3. Official TMalign.cpp (20220412) Rescoring of 100% of Candidate Hits
    # -------------------------------------------------------------------------
    t1_scored = out_dir / "ext_vs_atlas_t1_official_scored.tsv"
    t2_scored = out_dir / "ext_vs_atlas_t2_official_scored.tsv"
    pdb_scored = out_dir / "ext_vs_pdb_t1_official_scored.tsv"
    need_rescore = force_struct or not (t1_scored.exists() and t2_scored.exists() and ((not has_pdb_db) or pdb_scored.exists()))
    if need_rescore:
        comb_ca = out_dir / f"_tmp_combined_ca_{os.getpid()}.txt"
        seen_ca_ids: dict[str, int] = {}

        def _write_dedup_ca(fh_in, fh_out, source_label: str) -> None:
            cur_id = None
            buf: list[str] = []

            def _flush() -> None:
                if cur_id is None:
                    return
                if cur_id in seen_ca_ids:
                    if seen_ca_ids[cur_id] != len(buf):
                        raise ValueError(
                            f"Query/reference C-alpha ID collision on '{cur_id}' "
                            f"(existing={seen_ca_ids[cur_id]} vs {source_label}={len(buf)} residues). "
                            "Rename colliding query IDs before running query_suss_atlas.py."
                        )
                    return
                seen_ca_ids[cur_id] = len(buf)
                fh_out.write(f">{cur_id}\n")
                fh_out.writelines(buf)

            for ln in fh_in:
                if ln.startswith(">"):
                    _flush()
                    cur_id = ln[1:].strip().split()[0]
                    buf = []
                elif ln.strip():
                    buf.append(ln if ln.endswith("\n") else ln + "\n")
            _flush()

        with open(comb_ca, "w", encoding="utf-8", newline="\n") as out:
            for label, gz_p in (("atlas", atlas_ca_gz), ("query", query_ca_gz)):
                with gzip.open(gz_p, "rt", encoding="utf-8") as gz:
                    _write_dedup_ca(gz, out, label)
            if has_pdb_db and pdb_dir.exists():
                for pdb_f in sorted(pdb_dir.glob("*.pdb")):
                    pid = pdb_f.stem
                    if pid in seen_ca_ids:
                        continue
                    pts = extract_ca_from_pdb(pdb_f)
                    seen_ca_ids[pid] = len(pts)
                    out.write(f">{pid}\n")
                    for x, y, z in pts:
                        out.write(f"{x:.3f} {y:.3f} {z:.3f}\n")
        scorer_cpp = atlas_dir / "code" / "v23_official_tmscore8_scorer.cpp"
        tm_cpp = atlas_dir / "code" / "third_party" / "TMalign.cpp"
        sc_dir = f"/tmp/{tmp_tag}_scorer"
        pdb_cmd = ""
        if has_pdb_db and fs_pdb_raw.exists() and fs_pdb_raw.stat().st_size > 0:
            pdb_cmd = f"&& '{sc_dir}/v23_scorer' {shlex.quote(runner.path(comb_ca))} {shlex.quote(runner.path(fs_pdb_raw))} {shlex.quote(runner.path(pdb_scored))} --allow-self "
        elif has_pdb_db:
            pdb_scored.write_text("", encoding="utf-8")
        runner.run(
            f"mkdir -p '{sc_dir}/third_party' && "
            f"cp {shlex.quote(runner.path(scorer_cpp))} '{sc_dir}/v23_official_tmscore8_scorer.cpp' && "
            f"cp {shlex.quote(runner.path(tm_cpp))} '{sc_dir}/third_party/TMalign.cpp' && "
            f"{runner.cxx} -O3 -fopenmp -std=c++17 '{sc_dir}/v23_official_tmscore8_scorer.cpp' -o '{sc_dir}/v23_scorer' && "
            f"'{sc_dir}/v23_scorer' {shlex.quote(runner.path(comb_ca))} {shlex.quote(runner.path(fs_t1_raw))} {shlex.quote(runner.path(t1_scored))} --allow-self && "
            f"'{sc_dir}/v23_scorer' {shlex.quote(runner.path(comb_ca))} {shlex.quote(runner.path(fs_t2_raw))} {shlex.quote(runner.path(t2_scored))} --allow-self "
            f"{pdb_cmd}&& rm -rf '{sc_dir}'",
            "Official TMalign.cpp (20220412) exact rescoring of candidate T1, T2, & PDB alignments",
        )
        comb_ca.unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # 4. Assemble Decoupled Evidence Cards (100% Full Denominator!)
    # -------------------------------------------------------------------------
    if query_meta_path is not None and query_meta_path.exists():
        qmeta = pd.read_csv(query_meta_path, low_memory=False)
        man_p = query_manifest_path or (atlas_dir / "results" / "V30_external_mature_ca_manifest.csv")
        if man_p.exists() and "mean_plddt" not in qmeta.columns:
            qman = pd.read_csv(man_p)
            qmeta = qmeta.merge(qman[["accession", "pdb_found", "mean_plddt", "n_ca"]], on="accession", how="left")
            qmeta["direct_plddt70"] = (qmeta["pdb_found"] == True) & (qmeta["mean_plddt"] >= 70.0)
            eval_df = qmeta[qmeta["direct_plddt70"]].copy().reset_index(drop=True)
        else:
            eval_df = qmeta.copy().reset_index(drop=True)
        if invalid_ids:
            eval_df = eval_df[~eval_df["accession"].astype(str).isin(invalid_ids)].copy().reset_index(drop=True)
    else:
        # Standalone mode without metadata CSV: infer query list directly from query_ca_gz + FASTA!
        fa_seqs = {}
        cur_id, buf = None, []
        for ln in query_fasta_path.read_text(encoding="utf-8").splitlines():
            if ln.startswith(">"):
                if cur_id is not None:
                    fa_seqs[cur_id] = "".join(buf)
                cur_id = ln[1:].strip().split()[0]
                buf = []
            elif ln.strip():
                buf.append(ln.strip())
        if cur_id is not None:
            fa_seqs[cur_id] = "".join(buf)
        ca_ids = []
        with gzip.open(query_ca_gz, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith(">"):
                    ca_ids.append(ln[1:].strip().split()[0])
        rows_auto = []
        for acc in ca_ids:
            seq = fa_seqs.get(acc, "")
            cys_pct = round(100.0 * seq.count("C") / len(seq), 2) if seq else np.nan
            rows_auto.append({
                "accession": acc, "species": "Unknown", "short": "Query", "genus": "Unknown",
                "phylum": "Unknown", "class": "Unknown", "lifestyle": "Unknown",
                "kingdom_group": "Custom_Query", "gene_names": "", "mature_len": len(seq),
                "cys_pct": cys_pct, "mean_plddt": np.nan, "has_pfam_or_ipr": False,
                "gene3d": "", "supfam": "",
            })
        eval_df = pd.DataFrame(rows_auto)

    def read_seq(fp: Path, enforce_cov50: bool = True) -> pd.DataFrame:
        if not fp.exists() or fp.stat().st_size == 0:
            return pd.DataFrame(columns=SEQ_COLS)
        df = pd.read_csv(fp, sep="\t", names=SEQ_COLS)
        df["query"] = df["query"].astype(str)
        df["target"] = df["target"].astype(str)
        if enforce_cov50 and len(df):
            df = df[(df["evalue"] <= 1e-3) & (np.minimum(df["qcov"], df["tcov"]) >= 0.50)].copy()
        return df

    pw_df = read_seq(seq_pw_tsv, enforce_cov50=True)
    p3_df = read_seq(seq_p3_tsv, enforce_cov50=True)
    pw_hits = set(pw_df["query"])
    p3_hits = set(p3_df["query"])
    su_fwd_df = pd.concat([pw_df, p3_df], ignore_index=True)
    seq_union_best = (
        su_fwd_df.sort_values(["evalue", "bits"], ascending=[True, False])
        .drop_duplicates("query")
        .set_index("query")
        if len(su_fwd_df)
        else pd.DataFrame(columns=SEQ_COLS).set_index("query")
    )

    rev_pw_hits, rev_p3_hits = set(), set()
    if run_reverse_seq:
        rpw_df = read_seq(rev_pw_tsv, enforce_cov50=True)
        rp3_df = read_seq(rev_p3_tsv, enforce_cov50=True)
        # In reverse search (atlas -> query), the external protein is in the `target` column!
        rev_pw_hits = set(rpw_df["target"])
        rev_p3_hits = set(rp3_df["target"])

    def read_scored(fp: Path) -> pd.DataFrame:
        if not fp.exists() or fp.stat().st_size == 0:
            return pd.DataFrame(columns=SCORER_COLS + ["min_cov"])
        df = pd.read_csv(fp, sep="\t", names=SCORER_COLS)
        df["query"] = df["query"].astype(str)
        df["target"] = df["target"].astype(str)
        df["min_cov"] = np.minimum(df["qcov"], df["tcov"])
        return df

    t1 = read_scored(t1_scored)
    t2 = read_scored(t2_scored)
    pb = read_scored(pdb_scored) if has_pdb_db else pd.DataFrame(columns=SCORER_COLS + ["min_cov"])

    t1_aln = t1[(t1["alntm_exact_inclusive"] >= 0.50) & (t1["min_cov"] >= 0.50)].copy()
    t1_min = t1[(t1["mintm_exact"] >= 0.50) & (t1["min_cov"] >= 0.50)].copy()
    t2_pass = t2[(t2["evalue"] <= 1e-3) & (t2["alntm_exact_inclusive"] >= 0.50) & (t2["min_cov"] >= 0.50)].copy()
    pb_pass = pb[(pb["maxtm_exact"] >= 0.50) & (pb["min_cov"] >= 0.50)].copy()

    t1_best_aln = (
        t1_aln.sort_values(["alntm_exact_inclusive", "mintm_exact", "target"], ascending=[False, False, True])
        .drop_duplicates("query")
        .set_index("query")
        if len(t1_aln)
        else pd.DataFrame(columns=SCORER_COLS + ["min_cov"]).set_index("query")
    )
    t1_best_min = (
        t1_min.sort_values(["mintm_exact", "alntm_exact_inclusive", "target"], ascending=[False, False, True])
        .drop_duplicates("query")
        .set_index("query")
        if len(t1_min)
        else pd.DataFrame(columns=SCORER_COLS + ["min_cov"]).set_index("query")
    )
    t2_best = (
        t2_pass.sort_values(["evalue", "alntm_exact_inclusive", "target"], ascending=[True, False, True])
        .drop_duplicates("query")
        .set_index("query")
        if len(t2_pass)
        else pd.DataFrame(columns=SCORER_COLS + ["min_cov"]).set_index("query")
    )
    pb_best = (
        pb_pass.sort_values(["maxtm_exact", "mintm_exact", "target"], ascending=[False, False, True])
        .drop_duplicates("query")
        .set_index("query")
        if len(pb_pass)
        else pd.DataFrame(columns=SCORER_COLS + ["min_cov"]).set_index("query")
    )

    a_idx = atlas_df.set_index("accession")
    r_idx = reg_df.set_index("accession")

    cards = []
    # Explicit dict access avoids pandas itertuples renaming reserved keyword `class` to `_10`!
    for rec in eval_df.to_dict(orient="records"):
        acc = str(rec["accession"])
        in_pw = acc in pw_hits
        in_p3 = acc in p3_hits
        in_su = in_pw or in_p3
        in_su_sym = in_su or (acc in rev_pw_hits) or (acc in rev_p3_hits) if run_reverse_seq else in_su
        su_tgt = str(seq_union_best.loc[acc, "target"]) if in_su else ""
        su_ev = float(seq_union_best.loc[acc, "evalue"]) if in_su else np.nan

        has_t1_aln = acc in t1_best_aln.index
        has_t1_min = acc in t1_best_min.index
        has_t2 = acc in t2_best.index
        has_pb = acc in pb_best.index

        if has_t1_min:
            br = t1_best_min.loc[acc]
            best_tgt = str(br["target"])
            best_aln = float(br["alntm_exact_inclusive"])
            best_qtm = float(br["qtm_exact"])
            best_ttm = float(br["ttm_exact"])
            best_min = float(br["mintm_exact"])
            best_fid = float(br["fident"])
            best_cov = float(br["min_cov"])
            best_qspan = f"{int(br['qstart'])}-{int(br['qend'])}/{int(br['qlen'])}"
            best_tspan = f"{int(br['tstart'])}-{int(br['tend'])}/{int(br['tlen'])}"
        elif has_t1_aln:
            br = t1_best_aln.loc[acc]
            best_tgt = str(br["target"])
            best_aln = float(br["alntm_exact_inclusive"])
            best_qtm = float(br["qtm_exact"])
            best_ttm = float(br["ttm_exact"])
            best_min = float(br["mintm_exact"])
            best_fid = float(br["fident"])
            best_cov = float(br["min_cov"])
            best_qspan = f"{int(br['qstart'])}-{int(br['qend'])}/{int(br['qlen'])}"
            best_tspan = f"{int(br['tstart'])}-{int(br['tend'])}/{int(br['tlen'])}"
        else:
            best_tgt = ""
            best_aln = best_qtm = best_ttm = best_min = best_fid = best_cov = np.nan
            best_qspan = best_tspan = ""

        r1_tgt = str(t1_best_aln.loc[acc, "target"]) if has_t1_aln else ""
        r2_tgt = str(t1_best_min.loc[acc, "target"]) if has_t1_min else ""
        r1_alntm = float(t1_best_aln.loc[acc, "alntm_exact_inclusive"]) if has_t1_aln else np.nan
        r1_mintm = float(t1_best_aln.loc[acc, "mintm_exact"]) if has_t1_aln else np.nan
        r2_alntm = float(t1_best_min.loc[acc, "alntm_exact_inclusive"]) if has_t1_min else np.nan
        r2_mintm = float(t1_best_min.loc[acc, "mintm_exact"]) if has_t1_min else np.nan

        r1_comm = str(r_idx.loc[r1_tgt, "R1_alnTM_Louvain_res1"]) if r1_tgt in r_idx.index else ""
        r1_pur = str(r_idx.loc[r1_tgt, "R1_alnTM_Louvain_res1_purity_status"]) if r1_tgt in r_idx.index else "unassigned"
        r1_sf_name = str(a_idx.loc[r1_tgt, "struct_sf_tm1"]) if r1_tgt in a_idx.index else ""
        r2_comm = str(r_idx.loc[r2_tgt, "R2_minTM_Louvain_res1"]) if r2_tgt in r_idx.index else ""
        r2_pur = str(r_idx.loc[r2_tgt, "R2_minTM_Louvain_res1_purity_status"]) if r2_tgt in r_idx.index else "unassigned"

        best_tgt_phy = str(a_idx.loc[best_tgt, "phylum"]) if best_tgt in a_idx.index else ""
        best_tgt_sp = str(a_idx.loc[best_tgt, "short"]) if best_tgt in a_idx.index else ""
        best_tgt_g3d = str(a_idx.loc[best_tgt, "gene3d"]) if best_tgt in a_idx.index and pd.notna(a_idx.loc[best_tgt, "gene3d"]) else ""
        best_tgt_ssf = str(a_idx.loc[best_tgt, "supfam"]) if best_tgt in a_idx.index and pd.notna(a_idx.loc[best_tgt, "supfam"]) else ""
        r1_tgt_g3d = str(a_idx.loc[r1_tgt, "gene3d"]) if r1_tgt in a_idx.index and pd.notna(a_idx.loc[r1_tgt, "gene3d"]) else ""
        r2_tgt_g3d = str(a_idx.loc[r2_tgt, "gene3d"]) if r2_tgt in a_idx.index and pd.notna(a_idx.loc[r2_tgt, "gene3d"]) else ""

        pb_chain = str(pb_best.loc[acc, "target"]) if has_pb else ""
        pb_fam = PDB_FAM_MAP.get(pb_chain, "") if has_pb else ""
        pb_maxtm = float(pb_best.loc[acc, "maxtm_exact"]) if has_pb else np.nan
        pb_mintm = float(pb_best.loc[acc, "mintm_exact"]) if has_pb else np.nan

        cls = classify_query_evidence(
            has_t1_aln=has_t1_aln,
            has_t1_min=has_t1_min,
            r2_purity_status=(r2_pur if has_t1_min else r1_pur),
        )

        cls_val = "" if pd.isna(rec.get("class")) else str(rec.get("class"))
        cards.append({
            "accession": acc,
            "species": str(rec.get("species", "")),
            "short": str(rec.get("short", "")),
            "genus": str(rec.get("genus", "")),
            "phylum": str(rec.get("phylum", "")),
            "class": cls_val,
            "lifestyle": str(rec.get("lifestyle", "")),
            "kingdom_group": str(rec.get("kingdom_group", "")),
            "gene_names": "" if pd.isna(rec.get("gene_names")) else str(rec.get("gene_names")),
            "mature_len": int(rec["mature_len"]) if pd.notna(rec.get("mature_len")) else 0,
            "cys_pct": float(rec["cys_pct"]) if pd.notna(rec.get("cys_pct")) else np.nan,
            "mean_plddt": float(rec["mean_plddt"]) if pd.notna(rec.get("mean_plddt")) else np.nan,
            "has_pfam_or_ipr": bool(rec.get("has_pfam_or_ipr", False)),
            "query_gene3d": "" if pd.isna(rec.get("gene3d")) else str(rec.get("gene3d")),
            "query_supfam": "" if pd.isna(rec.get("supfam")) else str(rec.get("supfam")),
            "seq_pw_hit": in_pw,
            "seq_prof3_hit": in_p3,
            "seq_union_hit": in_su,
            "seq_union_hit_bidirectional_sym": in_su_sym,
            "best_seq_target": su_tgt,
            "best_seq_evalue": su_ev,
            "struct_t1_aln50_hit": has_t1_aln,
            "struct_t1_min50_hit": has_t1_min,
            "struct_t2_3diaa_hit": has_t2,
            "structure_only_rescue_aln50": (not in_su) and has_t1_aln,
            "structure_only_rescue_min50": (not in_su) and has_t1_min,
            "structure_only_rescue_3diaa": (not in_su) and has_t2,
            "structure_only_rescue_aln50_sym_seq": (not in_su_sym) and has_t1_aln,
            "structure_only_rescue_min50_sym_seq": (not in_su_sym) and has_t1_min,
            "best_atlas_target": best_tgt,
            "best_atlas_species": best_tgt_sp,
            "best_atlas_phylum": best_tgt_phy,
            "best_alntm": best_aln,
            "best_qtm": best_qtm,
            "best_ttm": best_ttm,
            "best_mintm": best_min,
            "best_fident": best_fid,
            "best_min_cov": best_cov,
            "best_query_aligned_span": best_qspan,
            "best_target_aligned_span": best_tspan,
            "r1_best_target": r1_tgt,
            "r1_best_alntm": r1_alntm,
            "r1_best_mintm": r1_mintm,
            "r1_best_target_gene3d": r1_tgt_g3d,
            "assigned_R1_sf": r1_sf_name,
            "assigned_R1_comm": r1_comm,
            "R1_purity_status": r1_pur,
            "r2_best_target": r2_tgt,
            "r2_best_alntm": r2_alntm,
            "r2_best_mintm": r2_mintm,
            "r2_best_target_gene3d": r2_tgt_g3d,
            "assigned_R2_comm": r2_comm,
            "R2_purity_status": r2_pur,
            "best_target_gene3d": best_tgt_g3d,
            "best_target_supfam": best_tgt_ssf,
            "best_pdb_chain": pb_chain,
            "best_pdb_archetype": pb_fam,
            "best_pdb_official_maxtm": pb_maxtm,
            "best_pdb_official_mintm": pb_mintm,
            # Strictly decoupled V3.1 classification fields:
            "struct_match_tier": cls["struct_match_tier"],
            "ref_comm_annotation_support": cls["ref_comm_annotation_support"],
            "usage_recommendation": cls["usage_recommendation"],
            "inference_scope": cls["inference_scope"],
            "expression_transfer_guidance": "DO_NOT_EXTRAPOLATE_CROSS_GENUS_BSI_USE_STRUCTURAL_HYPOTHESIS_ONLY",
        })

    cdf = pd.DataFrame(cards)
    out_cards_gz.parent.mkdir(parents=True, exist_ok=True)
    if str(out_cards_gz).endswith(".gz"):
        cdf.to_csv(out_cards_gz, index=False, compression="gzip")
    else:
        cdf.to_csv(out_cards_gz, index=False)
    print(f"  Saved {len(cdf):,} Decoupled External Evidence Cards -> {out_cards_gz}", flush=True)
    return cdf


def main():
    ap = argparse.ArgumentParser(description="Query any pathogen secretome against the frozen 32-species SUSS Atlas.")
    ap.add_argument("--query-meta", type=Path, default=None, help="Optional query metadata CSV/CSV.GZ.")
    ap.add_argument("--query-manifest", type=Path, default=None, help="Optional C-alpha pLDDT manifest CSV.")
    ap.add_argument("--query-fasta", type=Path, required=True, help="Query mature protein FASTA.")
    ap.add_argument("--query-pdb-dir", type=Path, default=None, help="Directory of query PDB/CIF structures (builds DB & CA automatically).")
    ap.add_argument("--query-foldseek-db", type=Path, default=None, help="Prebuilt query Foldseek DB prefix.")
    ap.add_argument("--query-ca", type=Path, default=None, help="Prebuilt query mature C-alpha coordinate archive (.txt.gz).")
    ap.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR, help="Path to frozen SUSS atlas directory.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Working/output directory for raw and scored TSVs.")
    ap.add_argument("--out-cards", type=Path, required=True, help="Output Evidence Cards (.csv or .csv.gz).")
    ap.add_argument("--backend", choices=["auto", "native", "wsl"], default="auto")
    ap.add_argument("--wsl-distro", default="Ubuntu-22.04")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force-seq", action="store_true", help="Force re-running MMseqs2 Sequence Union searches.")
    ap.add_argument("--force-struct", action="store_true", help="Force re-running Foldseek + official TMalign.cpp rescoring.")
    ap.add_argument("--run-reverse-seq", action="store_true", help="Also run reverse atlas->query MMseqs2 sensitivity.")
    ap.add_argument(
        "--quarantine-invalid-inputs",
        action="store_true",
        help="Isolate invalid FASTA/structure queries to invalid_inputs_audit.csv instead of failing fast on the whole batch.",
    )
    args = ap.parse_args()
    run_query_pipeline(
        query_meta_path=args.query_meta,
        query_fasta_path=args.query_fasta,
        query_fs_db=args.query_foldseek_db,
        query_ca_gz=args.query_ca,
        out_dir=args.out_dir,
        out_cards_gz=args.out_cards,
        atlas_dir=args.atlas_dir,
        query_pdb_dir=args.query_pdb_dir,
        query_manifest_path=args.query_manifest,
        backend=args.backend,
        wsl_distro=args.wsl_distro,
        threads=args.threads,
        force_seq=args.force_seq,
        force_struct=args.force_struct,
        run_reverse_seq=args.run_reverse_seq,
        quarantine_invalid_inputs=args.quarantine_invalid_inputs,
    )


if __name__ == "__main__":
    main()
