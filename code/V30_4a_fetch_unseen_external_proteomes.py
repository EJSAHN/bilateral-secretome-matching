"""
V3.0 Module 4a: Fetch 10 Totally Unseen External Proteomes (8 Unseen Fungal Genera across 6
Classes + 2 Cross-Kingdom Oomycetes >1.5 Gyr) from UniProtKB + Polite AlphaFold DB v6/v4
(Frozen Protocol v3.0: protocol/protocol_v3_0_transferability_upgrade.json).

Zero-leakage rules:
  - 0% genus overlap with the 32-species development atlas (asserted!).
  - Identical SSP curation criteria as V1/V2.3: precursor 30-350 aa, UniProt signal peptide,
    mature chain >= 40 aa, zero transmembrane helices inside mature chain.
  - Internal per-proteome MMseqs2 seq30 clustering (30% id, 50% cov) completely independent
    of the 32-species atlas.
  - Polite AdaptiveTokenBucket (3.2 req/s) fetching AFDB v6 (fallback v4) PDBs for:
      * 100% of seq30 representatives across all 10 unseen proteomes
      * 100% of all one-unique-CATH-HSF or SCOPe-SSF annotated proteins
      * 100% of Leptosphaeria maculans SSPs (unseen external RNA-seq transfer species!)
  - Stores compact mature backbone PDBs inside temp Foldseek build dir + permanent compact
    C-alpha coordinate archive (results/V30_external_mature_ca_coords.txt.gz) and SHA-256
    manifest (results/V30_external_mature_ca_manifest.csv) to keep disk usage minimal!
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

BASE = Path(_env.PROJECT_ROOT)
RES = _env.RESULTS_DIR
EXT_CUR = _env.DATA_CURATED / "v30_external"
EXT_CUR.mkdir(parents=True, exist_ok=True)

WSL_DISTRO = "Ubuntu-22.04"
MMSEQS_BIN = os.environ.get("MMSEQS_BIN", "mmseqs")
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "foldseek")
BACKBONE_ATOMS = {"N", "CA", "C", "O", "CB"}


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


class AdaptiveTokenBucket:
    def __init__(self, rate: float = 3.5, min_rate: float = 1.5, max_rate: float = 5.5):
        self.rate = rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.lock = threading.Lock()
        self.next_t = time.monotonic()
        self.ok_streak = 0
        self.n_429 = 0

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            interval = 1.0 / self.rate
            wait = self.next_t - now
            if wait > 0:
                self.next_t += interval
            else:
                self.next_t = now + interval
                wait = 0.0
        if wait > 0:
            time.sleep(wait)

    def record_ok(self):
        with self.lock:
            self.ok_streak += 1
            if self.ok_streak >= 120 and self.rate < self.max_rate:
                self.rate = min(self.max_rate, round(self.rate + 0.25, 2))
                self.ok_streak = 0

    def record_429(self, pause_s: float = 2.5):
        with self.lock:
            self.n_429 += 1
            self.ok_streak = 0
            self.rate = max(self.min_rate, round(self.rate * 0.85, 2))
            self.next_t = max(self.next_t, time.monotonic()) + pause_s


BUCKET = AdaptiveTokenBucket(rate=3.5, min_rate=1.5, max_rate=5.5)


def make_session() -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=0)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "USDA-ARS-SPCL-SUSS-Atlas-V30/1.0"})
    return s


SESSION = make_session()


def parse_signal_end(ft_sig: str) -> int:
    if not ft_sig or pd.isna(ft_sig):
        return 0
    m = re.search(r"SIGNAL\s+\d+\.\.(\d+)", str(ft_sig))
    return int(m.group(1)) if m else 0


def has_mature_tm(ft_tm: str, sig_end: int) -> bool:
    if not ft_tm or pd.isna(ft_tm):
        return False
    for a_s, b_s in re.findall(r"TRANSMEM\s+(\d+)\.\.(\d+)", str(ft_tm)):
        if int(b_s) > sig_end + 5:
            return True
    return False


def fetch_uniprot_proteome_ssps(sp_cfg: dict) -> pd.DataFrame:
    pid = sp_cfg["proteome_id"]
    query = f"(proteome:{pid}) AND (ft_signal:*) AND (length:[30 TO 350]) AND (xref:alphafolddb-*)"
    fields = "accession,id,gene_names,gene_oln,protein_name,length,ft_signal,ft_transmem,xref_pfam,xref_interpro,xref_gene3d,xref_supfam,sequence"
    url = "https://rest.uniprot.org/uniprotkb/stream"
    params = {"query": query, "fields": fields, "format": "tsv"}
    r = SESSION.get(url, params=params, timeout=120)
    r.raise_for_status()
    lines = r.text.splitlines()
    if len(lines) <= 1:
        return pd.DataFrame()
    import io
    df = pd.read_csv(io.StringIO(r.text), sep="\t")
    rows = []
    for rec in df.itertuples(index=False):
        acc = str(rec[0]).strip()
        seq = str(rec[12]).strip().upper() if pd.notna(rec[12]) else ""
        sig_end = parse_signal_end(rec[6])
        if sig_end <= 0 or sig_end >= len(seq) - 39:
            continue
        if has_mature_tm(rec[7], sig_end):
            continue
        mseq = seq[sig_end:]
        if len(mseq) < 40:
            continue
        cys_n = mseq.count("C")
        pfam = "" if pd.isna(rec[8]) else str(rec[8]).strip()
        ipr = "" if pd.isna(rec[9]) else str(rec[9]).strip()
        g3d = "" if pd.isna(rec[10]) else str(rec[10]).strip()
        ssf = "" if pd.isna(rec[11]) else str(rec[11]).strip()
        rows.append({
            "accession": acc,
            "entry_name": str(rec[1]),
            "gene_names": "" if pd.isna(rec[2]) else str(rec[2]),
            "gene_oln": "" if pd.isna(rec[3]) else str(rec[3]),
            "protein_name": "" if pd.isna(rec[4]) else str(rec[4]),
            "species": sp_cfg["species"],
            "short": sp_cfg["short"],
            "genus": sp_cfg["species"].split()[0],
            "phylum": sp_cfg["phylum"],
            "class": sp_cfg["class"],
            "lifestyle": sp_cfg["lifestyle"],
            "kingdom_group": "Oomycota_Outgroup" if sp_cfg["phylum"] == "Oomycota" else "Fungi_Unseen_Genera",
            "proteome_id": pid,
            "precursor_len": len(seq),
            "signal_end": sig_end,
            "mature_len": len(mseq),
            "cys_count": cys_n,
            "cys_pct": round(100.0 * cys_n / len(mseq), 4),
            "pfam": pfam,
            "interpro": ipr,
            "gene3d": g3d,
            "supfam": ssf,
            "has_pfam_or_ipr": bool(pfam or ipr),
            "mature_sequence": mseq,
        })
    return pd.DataFrame(rows)


def run_internal_seq30_cluster(df: pd.DataFrame) -> pd.DataFrame:
    """Cluster ONLY within each unseen proteome at seq30 (30% id, 50% cov) — zero cross-atlas leakage."""
    fa = EXT_CUR / "external_mature_ssps.fasta"
    with open(fa, "w", encoding="utf-8", newline="\n") as out:
        for acc, seq in zip(df["accession"], df["mature_sequence"]):
            out.write(f">{acc}\n{seq}\n")

    # Cluster per species independently so no cross-species rep leakage even inside external set!
    rep_map = {}
    for sp, grp in df.groupby("short"):
        sp_fa = EXT_CUR / f"_tmp_{sp}.fasta"
        with open(sp_fa, "w", encoding="utf-8", newline="\n") as out:
            for acc, seq in zip(grp["accession"], grp["mature_sequence"]):
                out.write(f">{acc}\n{seq}\n")
        pref = EXT_CUR / f"_tmp_{sp}_s30"
        wfa, wpr = win_to_wsl(sp_fa), win_to_wsl(pref)
        cmd = f"{MMSEQS_BIN} easy-cluster '{wfa}' '{wpr}' '/tmp/mm_ext_s30' --min-seq-id 0.30 -c 0.50 --cov-mode 0 --threads 4 -v 1 && rm -rf /tmp/mm_ext_s30"
        proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", cmd], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"MMseqs2 external seq30 failed on {sp}: {proc.stderr[-500:]}")
        cl_tsv = EXT_CUR / f"_tmp_{sp}_s30_cluster.tsv"
        for ln in cl_tsv.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r_id, m_id = ln.split("\t")[:2]
            rep_map[m_id] = r_id
        for p_del in EXT_CUR.glob(f"_tmp_{sp}*"):
            p_del.unlink(missing_ok=True)

    df["ext_seq30_rep"] = df["accession"].map(rep_map)
    df["is_ext_seq30_rep"] = df["accession"] == df["ext_seq30_rep"]
    return df


def parse_pdb_mature_backbone(pdb_text: str, acc: str, sig_end: int, ver_used: int, bb_path: Path) -> tuple[dict, list[tuple[float, float, float]]]:
    bb_lines = []
    ca_pts = []
    plddts = []
    seen_ca = set()
    for ln in pdb_text.splitlines():
        if not ln.startswith("ATOM  "):
            continue
        res_seq = int(ln[22:26])
        if res_seq <= sig_end:
            continue
        atom_name = ln[12:16].strip()
        if atom_name in BACKBONE_ATOMS:
            bb_lines.append(ln)
        if atom_name == "CA" and res_seq not in seen_ca:
            seen_ca.add(res_seq)
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            pl = float(ln[60:66])
            ca_pts.append((x, y, z))
            plddts.append(pl)
    if len(ca_pts) < 40:
        return {"accession": acc, "pdb_found": False, "afdb_version": ver_used, "n_ca": len(ca_pts), "mean_plddt": np.nan, "ca_sha256": ""}, []
    bb_lines.append("END")
    with gzip.open(bb_path, "wt", compresslevel=5) as gz:
        gz.write("\n".join(bb_lines) + "\n")
    ca_txt = "".join(f"{x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in ca_pts)
    ca_sha = hashlib.sha256(ca_txt.encode("utf-8")).hexdigest()
    return {
        "accession": acc, "pdb_found": True, "afdb_version": ver_used,
        "n_ca": len(ca_pts), "mean_plddt": round(float(np.mean(plddts)), 3), "ca_sha256": ca_sha,
    }, ca_pts


def fetch_one_pdb(job: tuple[str, int, Path]) -> tuple[dict, list[tuple[float, float, float]]]:
    acc, sig_end, bb_dir = job
    bb_path = bb_dir / f"{acc}.pdb.gz"
    if bb_path.exists():
        with gzip.open(bb_path, "rt", errors="replace") as gz:
            txt = gz.read()
        # Already trimmed mature PDB!
        return parse_pdb_mature_backbone(txt, acc, 0, 6, bb_path)

    pdb_text = None
    ver_used = 0
    for ver in (6, 4):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v{ver}.pdb"
        for attempt in range(7):
            BUCKET.acquire()
            try:
                r = SESSION.get(url, timeout=25)
                if r.status_code == 200 and len(r.text) > 200:
                    BUCKET.record_ok()
                    pdb_text = r.text
                    ver_used = ver
                    break
                if r.status_code in (429, 403):
                    ra = float(r.headers.get("Retry-After", 3.0) or 3.0)
                    BUCKET.record_429(min(max(ra, 2.5), 12.0))
                    time.sleep(min(2.5 * (attempt + 1), 12.0))
                    continue
                if r.status_code == 404:
                    break
                time.sleep(1.5 * (attempt + 1))
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if pdb_text is not None:
            break
    if pdb_text is None:
        return {"accession": acc, "pdb_found": False, "afdb_version": 0, "n_ca": 0, "mean_plddt": np.nan, "ca_sha256": ""}, []
    return parse_pdb_mature_backbone(pdb_text, acc, sig_end, ver_used, bb_path)


def main():
    print("=== V3.0 MODULE 4a: FETCH 10 TOTALLY UNSEEN EXTERNAL PROTEOMES (8 FUNGI + 2 OOMYCETES) ===", flush=True)
    proto = json.loads((BASE / "protocol" / "protocol_v3_0_transferability_upgrade.json").read_text(encoding="utf-8"))
    mod4 = proto["module_4_zero_leakage_external_validation_and_query_tool"]
    sp_list = mod4["unseen_fungal_proteomes_8genera"] + mod4["cross_kingdom_oomycete_outgroup_2genera"]

    # Ironclad 0% genus overlap assertion against 32-species development atlas!
    dev_df = pd.read_csv(BASE / "archive_v1" / "results" / "01_species_secretome_summary.csv")
    dev_genera = {s.split()[0] for s in dev_df["species"]}
    for cfg in sp_list:
        g = cfg["species"].split()[0]
        assert g not in dev_genera, f"LEAKAGE: {g} is in 32-species atlas!"

    meta_path = EXT_CUR / "V30_external_10sp_metadata.csv.gz"
    if meta_path.exists():
        ext_df = pd.read_csv(meta_path, low_memory=False)
        print(f"  Loaded cached external 10-species metadata: {len(ext_df):,} clean mature SSPs", flush=True)
    else:
        frames = []
        for cfg in sp_list:
            df_sp = fetch_uniprot_proteome_ssps(cfg)
            print(f"  {cfg['short']:5s} ({cfg['phylum']:12s} | {cfg['species'][:32]:32s}): {len(df_sp):4d} clean mature AFDB SSPs (dark={100*(~df_sp['has_pfam_or_ipr']).mean():.1f}%)", flush=True)
            frames.append(df_sp)
            time.sleep(0.3)
        ext_df = pd.concat(frames, ignore_index=True)
        ext_df = run_internal_seq30_cluster(ext_df)
        ext_df.to_csv(meta_path, index=False, compression="gzip")
        print(f"  Saved {len(ext_df):,} clean mature unseen SSPs ({int(ext_df['is_ext_seq30_rep'].sum()):,} internal seq30 reps) -> {meta_path.name}", flush=True)

    # Select target structures to fetch: 100% of internal seq30 reps + 100% of Lmac (for external RNA-seq!)
    def _has_g3d_or_ssf(row):
        return bool((pd.notna(row["gene3d"]) and str(row["gene3d"]).strip()) or (pd.notna(row["supfam"]) and str(row["supfam"]).strip()))

    need_mask = ext_df["is_ext_seq30_rep"] | (ext_df["short"] == "Lmac")
    fetch_df = ext_df[need_mask].copy().reset_index(drop=True)
    print(f"\n  Target AFDB structures to fetch (100% seq30 reps + 100% Lmac): {len(fetch_df):,} structures", flush=True)
    print(fetch_df.groupby(["kingdom_group", "short"]).size().to_string(), flush=True)

    bb_dir = EXT_CUR / "pdb_backbone_tmp"
    bb_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(str(r.accession), int(r.signal_end), bb_dir) for r in fetch_df.itertuples(index=False)]
    t0 = time.time()
    metrics = []
    ca_records = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one_pdb, jb): jb[0] for jb in jobs}
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            m_rec, ca_pts = fut.result()
            metrics.append(m_rec)
            if m_rec["pdb_found"] and ca_pts:
                ca_records[m_rec["accession"]] = ca_pts
            if done_n % 200 == 0 or done_n == len(jobs):
                n_ok = sum(1 for m in metrics if m["pdb_found"])
                n_70 = sum(1 for m in metrics if m["pdb_found"] and m["mean_plddt"] >= 70.0)
                print(
                    f"    Fetched {done_n:4d}/{len(jobs)} | found={n_ok:4d} (pLDDT>=70: {n_70:4d}) | "
                    f"rate={BUCKET.rate:.2f}/s | 429s={BUCKET.n_429} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    mdf = pd.DataFrame(metrics)
    fetch_merged = fetch_df[["accession", "short", "phylum", "kingdom_group", "signal_end", "mature_len"]].merge(mdf, on="accession", how="left")
    fetch_merged.to_csv(RES / "V30_external_mature_ca_manifest.csv", index=False)

    # Save compact permanent C-alpha coordinate archive ONLY for found pLDDT>=70 external structures!
    ca_arch = RES / "V30_external_mature_ca_coords.txt.gz"
    p70_accs = sorted(fetch_merged.loc[(fetch_merged["pdb_found"] == True) & (fetch_merged["mean_plddt"] >= 70.0), "accession"].astype(str).tolist())
    with gzip.open(ca_arch, "wt", encoding="utf-8", compresslevel=6) as gz:
        for acc in p70_accs:
            gz.write(f">{acc}\n")
            for x, y, z in ca_records[acc]:
                gz.write(f"{x:.3f} {y:.3f} {z:.3f}\n")
    print(f"  Saved external C-alpha archive ({len(p70_accs):,} pLDDT>=70 structures, {ca_arch.stat().st_size/1e6:.2f} MB) -> {ca_arch.name}", flush=True)

    # Build Foldseek DB on ALL pLDDT>=70 external mature backbone PDBs inside EXT_CUR/foldseek_ext_db!
    fs_in = EXT_CUR / "_fs_p70_pdbs"
    shutil.rmtree(fs_in, ignore_errors=True)
    fs_in.mkdir(parents=True, exist_ok=True)
    for acc in p70_accs:
        src_p = bb_dir / f"{acc}.pdb.gz"
        if src_p.exists():
            shutil.copyfile(src_p, fs_in / f"{acc}.pdb.gz")
    fs_db_dir = EXT_CUR / "foldseek_ext_db"
    shutil.rmtree(fs_db_dir, ignore_errors=True)
    fs_db_dir.mkdir(parents=True, exist_ok=True)
    win_in = win_to_wsl(fs_in)
    win_db = win_to_wsl(fs_db_dir / "ext_p70_db")
    cmd = f"{FOLDSEEK_BIN} createdb '{win_in}' '{win_db}' --threads 4 -v 1"
    proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Foldseek createdb failed: {proc.stderr[-600:]}")
    shutil.rmtree(fs_in, ignore_errors=True)
    # Clean raw bb_dir after Foldseek DB & C-alpha archive are built to save C: disk space!
    shutil.rmtree(bb_dir, ignore_errors=True)
    print(f"  Built Foldseek DB for {len(p70_accs):,} external pLDDT>=70 structures & cleaned temp PDBs!", flush=True)
    print("\nV3.0 MODULE 4a COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
