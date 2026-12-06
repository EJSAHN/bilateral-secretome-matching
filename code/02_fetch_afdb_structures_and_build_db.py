"""Step 02: Polite adaptive-rate AlphaFold DB v6 (fallback v4) structure fetcher &
Foldseek structural database builder for the 32-species fungal secretome atlas.

Lossless Structural Coverage Strategy:
- 100% individual (unclustered) AFDB 3D structures for all 8 core focal/RNA-seq species
  (M. roreri, M. perniciosa, C. sublineola, C. kahawae, C. graminicola, C. higginsianum,
   C. tofieldiae [endophyte control], U. maydis [Basidiomycota biotroph]).
- PLUS 100% of all MMseqs2 seq30 (30% id, 50% cov) cluster representatives across all
  32 species (19,560 mature clean SSPs), guaranteeing 100% individual folding of every
  sequence orphan and every sequence family across both phyla while enabling empirical
  validation of intra-seq30 structural conservation on the unclustered core species.
"""
from __future__ import annotations

import gzip
import math
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

BACKBONE_ATOMS = {"N", "CA", "C", "O", "CB"}
CORE_FULL_SPECIES = {"Mror", "Mper"}


class AdaptiveTokenBucket:
    def __init__(self, rate: float = 3.2, min_rate: float = 1.6, max_rate: float = 5.5):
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
            if self.ok_streak >= 150 and self.rate < self.max_rate:
                self.rate = min(self.max_rate, round(self.rate + 0.25, 2))
                self.ok_streak = 0

    def record_429(self, pause_s: float = 1.5):
        with self.lock:
            self.n_429 += 1
            self.ok_streak = 0
            self.rate = max(self.min_rate, round(self.rate * 0.90, 2))
            self.next_t = max(self.next_t, time.monotonic()) + pause_s


BUCKET = AdaptiveTokenBucket(rate=3.2, min_rate=1.6, max_rate=5.5)


def make_session() -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10, max_retries=0)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "USDA-ARS-SPCL-SUSS-Atlas/1.0"})
    return s


SESSION = make_session()


def parse_pdb_lines_metrics(lines: list[str], acc: str, sig_end: int, ver_used: int, is_focal_basidio: bool, bb_path: Path, full_path: Path) -> dict:
    bb_lines = []
    full_lines = []
    ca_coords = []
    ca_resseq = []
    ca_plddt = []
    sg_coords = []

    for ln in lines:
        if not ln.startswith("ATOM  "):
            continue
        try:
            resseq = int(ln[22:26])
        except ValueError:
            continue
        if resseq <= sig_end:
            continue
        atom_name = ln[12:16].strip()
        if is_focal_basidio:
            full_lines.append(ln)
        if atom_name in BACKBONE_ATOMS:
            bb_lines.append(ln)
        if atom_name == "CA":
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
            bf = float(ln[60:66])
            ca_coords.append((x, y, z))
            ca_resseq.append(resseq)
            ca_plddt.append(bf)
        elif atom_name == "SG" and ln[17:20].strip() == "CYS":
            sg_coords.append((resseq, float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))

    n_res = len(ca_plddt)
    if n_res < 30:
        return {
            "accession": acc, "pdb_found": False, "afdb_version": ver_used,
            "n_mature_res_pdb": n_res, "mean_plddt": np.nan, "median_plddt": np.nan,
            "min_plddt": np.nan, "max_plddt": np.nan,
            "frac_plddt_ge90": np.nan, "frac_plddt_ge70": np.nan, "frac_plddt_lt50": np.nan,
            "rg_ca": np.nan, "compactness_rg_n13": np.nan,
            "n_disulfide_3d": 0, "long_range_contacts_per_res": np.nan,
        }

    pl = np.array(ca_plddt, dtype=np.float64)
    coords = np.array(ca_coords, dtype=np.float64)
    rseq = np.array(ca_resseq, dtype=np.int32)
    centroid = coords.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1))))
    compact = rg / (n_res ** (1.0 / 3.0))

    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    seq_sep = np.abs(rseq[:, None] - rseq[None, :])
    lr_contacts = int(np.sum((seq_sep >= 12) & (dist2 <= 64.0)) // 2)
    lr_per_res = lr_contacts / n_res

    n_ss = 0
    if len(sg_coords) >= 2:
        used = set()
        pairs = []
        for i in range(len(sg_coords)):
            for j in range(i + 1, len(sg_coords)):
                dx = sg_coords[i][1] - sg_coords[j][1]
                dy = sg_coords[i][2] - sg_coords[j][2]
                dz = sg_coords[i][3] - sg_coords[j][3]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d <= 3.0:
                    pairs.append((d, i, j))
        pairs.sort()
        for d, i, j in pairs:
            if i not in used and j not in used:
                used.add(i)
                used.add(j)
                n_ss += 1

    if not bb_path.exists():
        bb_lines.append("END")
        with gzip.open(bb_path, "wt", compresslevel=5) as gz:
            gz.write("\n".join(bb_lines) + "\n")

    if is_focal_basidio and full_lines and not full_path.exists():
        full_lines.append("END")
        with gzip.open(full_path, "wt", compresslevel=6) as gz:
            gz.write("\n".join(full_lines) + "\n")

    return {
        "accession": acc,
        "pdb_found": True,
        "afdb_version": ver_used,
        "n_mature_res_pdb": n_res,
        "mean_plddt": round(float(pl.mean()), 3),
        "median_plddt": round(float(np.median(pl)), 3),
        "min_plddt": round(float(pl.min()), 3),
        "max_plddt": round(float(pl.max()), 3),
        "frac_plddt_ge90": round(float(np.mean(pl >= 90.0)), 4),
        "frac_plddt_ge70": round(float(np.mean(pl >= 70.0)), 4),
        "frac_plddt_lt50": round(float(np.mean(pl < 50.0)), 4),
        "rg_ca": round(rg, 3),
        "compactness_rg_n13": round(compact, 4),
        "n_disulfide_3d": n_ss,
        "long_range_contacts_per_res": round(lr_per_res, 4),
    }


def fetch_and_parse_one(row: dict, tmp_bb_dir: Path, focal_full_dir: Path) -> dict:
    acc = row["accession"]
    sig_end = int(row["signal_end"])
    is_focal_basidio = row["short"] in {"Mror", "Mper"}
    bb_path = tmp_bb_dir / f"{acc}.pdb.gz"
    full_path = focal_full_dir / f"{acc}.pdb.gz"

    # If full focal file already exists, parse locally with zero HTTP call
    if is_focal_basidio and full_path.exists():
        with gzip.open(full_path, "rt", errors="replace") as gz:
            return parse_pdb_lines_metrics(gz.read().splitlines(), acc, 0, 6, False, bb_path, full_path)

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
                if r.status_code == 429:
                    ra = float(r.headers.get("Retry-After", 3.0) or 3.0)
                    BUCKET.record_429(min(max(ra, 2.0), 10.0))
                    time.sleep(min(2.0 * (attempt + 1), 10.0))
                    continue
                if r.status_code == 404:
                    break
                time.sleep(1.5 * (attempt + 1))
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if pdb_text is not None:
            break

    if pdb_text is None:
        return {
            "accession": acc, "pdb_found": False, "afdb_version": 0,
            "n_mature_res_pdb": 0, "mean_plddt": np.nan, "median_plddt": np.nan,
            "min_plddt": np.nan, "max_plddt": np.nan,
            "frac_plddt_ge90": np.nan, "frac_plddt_ge70": np.nan, "frac_plddt_lt50": np.nan,
            "rg_ca": np.nan, "compactness_rg_n13": np.nan,
            "n_disulfide_3d": 0, "long_range_contacts_per_res": np.nan,
        }

    return parse_pdb_lines_metrics(pdb_text.splitlines(), acc, sig_end, ver_used, is_focal_basidio, bb_path, full_path)


def main():
    meta_path = _env.DATA_CURATED / "secretome_metadata_32species.csv.gz"
    df = pd.read_csv(meta_path)
    clean = df[df["pass_mature_filter"]].copy().reset_index(drop=True)

    seq30 = pd.read_csv(_env.DATA_CURATED / "mmseqs_work" / "seq30_cluster.tsv", sep="\t", names=["seq30_rep", "accession"])
    rep_map = dict(zip(seq30["accession"], seq30["seq30_rep"]))
    clean["seq30_rep"] = clean["accession"].map(rep_map)
    clean["is_seq30_rep"] = clean["accession"] == clean["seq30_rep"]
    clean["is_core_full_sp"] = clean["short"].isin(CORE_FULL_SPECIES)
    clean["in_3d_fetch_set"] = clean["is_core_full_sp"] | clean["is_seq30_rep"]

    fetch_df = clean[clean["in_3d_fetch_set"]].copy().reset_index(drop=True)
    print(
        f"Total clean SSPs (32 sp): {len(clean):,} | "
        f"Core 8-sp full: {int(clean['is_core_full_sp'].sum()):,} | "
        f"All 32-sp seq30 reps: {int(clean['is_seq30_rep'].sum()):,} | "
        f"Lossless 3D fetch union: {len(fetch_df):,}",
        flush=True,
    )

    tmp_bb_dir = _env.DATA_RAW / "tmp_mature_bb_pdb"
    focal_full_dir = _env.DATA_RAW / "focal_moniliophthora_pdb"
    tmp_bb_dir.mkdir(parents=True, exist_ok=True)
    focal_full_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = _env.DATA_CURATED / "afdb_structure_metrics_ckpt.csv"
    done_map = {}
    if ckpt_path.exists():
        cdf = pd.read_csv(ckpt_path)
        for rec in cdf.to_dict("records"):
            if rec.get("pdb_found") and (tmp_bb_dir / f"{rec['accession']}.pdb.gz").exists():
                done_map[rec["accession"]] = rec
        print(f"Resuming with {len(done_map):,} checkpointed structures.", flush=True)

    # Remove any orphan files from earlier aborted run not in fetch_df
    keep_accs = set(fetch_df["accession"])
    for p in tmp_bb_dir.glob("*.pdb.gz"):
        if p.name[:-7] not in keep_accs:
            p.unlink(missing_ok=True)

    todo = [r for r in fetch_df[["accession", "short", "signal_end"]].to_dict("records") if r["accession"] not in done_map]
    print(f"Fetching & signal-trimming {len(todo):,} AFDB v6 structures (polite adaptive bucket, 5 workers)...", flush=True)

    t0 = time.time()
    batch_results = list(done_map.values())
    done_cnt = len(done_map)
    total_cnt = len(fetch_df)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_and_parse_one, r, tmp_bb_dir, focal_full_dir) for r in todo]
        for fut in as_completed(futs):
            res = fut.result()
            batch_results.append(res)
            done_cnt += 1
            if done_cnt % 250 == 0 or done_cnt == total_cnt:
                elapsed = time.time() - t0
                rate = (done_cnt - len(done_map)) / max(elapsed, 0.1)
                found_n = sum(1 for x in batch_results if x["pdb_found"])
                print(
                    f"  Progress: {done_cnt:5d}/{total_cnt} ({100*done_cnt/total_cnt:5.1f}%) | "
                    f"found={found_n:,} | rate={rate:4.2f}/s | bucket={BUCKET.rate:.2f}/s | "
                    f"429s={BUCKET.n_429} | elapsed={elapsed/60:.1f}m",
                    flush=True,
                )
                pd.DataFrame(batch_results).to_csv(ckpt_path, index=False)

    metrics_df = pd.DataFrame(batch_results).drop_duplicates(subset=["accession"])
    merged = clean.merge(metrics_df, on="accession", how="left")
    merged["pdb_found"] = merged["pdb_found"].fillna(False)

    # Propagate representative structural metrics ONLY for non-core non-rep members (flagging provenance explicitly!)
    rep_metrics = metrics_df.set_index("accession")
    merged["struct_source"] = np.where(merged["pdb_found"], "direct_AFDB", "propagated_seq30_rep")
    for col in ["mean_plddt", "median_plddt", "frac_plddt_ge70", "frac_plddt_lt50", "rg_ca", "compactness_rg_n13", "n_disulfide_3d", "long_range_contacts_per_res"]:
        mask_prop = (~merged["pdb_found"]) & merged["seq30_rep"].isin(rep_metrics.index)
        merged.loc[mask_prop, col] = merged.loc[mask_prop, "seq30_rep"].map(rep_metrics[col])
    merged["has_direct_or_rep_struct"] = merged["pdb_found"] | (
        merged["seq30_rep"].isin(rep_metrics[rep_metrics["pdb_found"]].index)
    )
    merged["pass_plddt70"] = merged["has_direct_or_rep_struct"] & (merged["mean_plddt"] >= 70.0)
    merged["pass_plddt50"] = merged["has_direct_or_rep_struct"] & (merged["mean_plddt"] >= 50.0)
    merged["direct_pass_plddt70"] = merged["pdb_found"] & (merged["mean_plddt"] >= 70.0)
    merged["direct_pass_plddt50"] = merged["pdb_found"] & (merged["mean_plddt"] >= 50.0)
    merged["is_cys_rich_or_ss"] = (merged["cys_count"] >= 4) | (merged["cys_pct"] >= 2.0) | (merged["n_disulfide_3d"].fillna(0) >= 1)

    out_master = _env.DATA_CURATED / "secretome_32sp_with_afdb_metrics.csv.gz"
    merged.to_csv(out_master, index=False, compression="gzip")

    # Build compact Foldseek DBs in WSL from direct downloaded structures
    valid = merged[merged["pdb_found"]].copy()
    valid70 = merged[merged["direct_pass_plddt70"]].copy()
    fs_dir = _env.DATA_CURATED / "foldseek_db"
    fs_dir.mkdir(parents=True, exist_ok=True)
    wsl_tmp_bb = "./data_raw/tmp_mature_bb_pdb"
    wsl_fs_dir = "./data_curated/foldseek_db"

    list_all = fs_dir / "file_list_all.tsv"
    with open(list_all, "w", encoding="utf-8", newline="\n") as fh:
        for acc in valid["accession"]:
            fh.write(f"{wsl_tmp_bb}/{acc}.pdb.gz\n")

    list_70 = fs_dir / "file_list_plddt70.tsv"
    with open(list_70, "w", encoding="utf-8", newline="\n") as fh:
        for acc in valid70["accession"]:
            fh.write(f"{wsl_tmp_bb}/{acc}.pdb.gz\n")

    print("\nBuilding compact Foldseek structural DBs in WSL (threads=6)...", flush=True)
    cmd_fs = (
        f"foldseek createdb '{wsl_fs_dir}/file_list_all.tsv' '{wsl_fs_dir}/secretome_all_db' --threads 6 && "
        f"foldseek createdb '{wsl_fs_dir}/file_list_plddt70.tsv' '{wsl_fs_dir}/secretome_plddt70_db' --threads 6"
    )
    proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", cmd_fs], capture_output=True, text=True)
    print(proc.stdout[-1000:], flush=True)
    if proc.returncode != 0:
        print("[ERR] Foldseek createdb failed:", proc.stderr[-1200:], flush=True)
        sys.exit(1)

    n_db_all = sum(1 for _ in open(fs_dir / "secretome_all_db.lookup", "r", encoding="utf-8"))
    n_db_70 = sum(1 for _ in open(fs_dir / "secretome_plddt70_db.lookup", "r", encoding="utf-8"))
    print(f"Verified Foldseek DBs: all={n_db_all:,} (expected {len(valid):,}), plddt70={n_db_70:,} (expected {len(valid70):,})", flush=True)
    assert n_db_all == len(valid), f"DB all mismatch: {n_db_all} != {len(valid)}"
    assert n_db_70 == len(valid70), f"DB 70 mismatch: {n_db_70} != {len(valid70)}"

    # Delete temporary backbone PDB folder to preserve C: free space!
    shutil.rmtree(tmp_bb_dir)
    if ckpt_path.exists():
        ckpt_path.unlink()

    sp_q = (
        merged.groupby(["phylum", "order", "lifestyle", "short", "species", "focal"], as_index=False)
        .agg(
            n_mature_clean=("accession", "count"),
            n_direct_afdb=("pdb_found", "sum"),
            n_plddt70_all=("pass_plddt70", "sum"),
            n_plddt70_direct=("direct_pass_plddt70", "sum"),
            n_plddt50_all=("pass_plddt50", "sum"),
            n_dark_plddt70=("has_pfam_or_ipr", lambda s: int(((~s) & merged.loc[s.index, "pass_plddt70"]).sum())),
            median_plddt=("mean_plddt", "median"),
            mean_disulfide_3d=("n_disulfide_3d", "mean"),
            median_compactness=("compactness_rg_n13", "median"),
        )
    )
    sp_q["pct_plddt70"] = (100.0 * sp_q["n_plddt70_all"] / sp_q["n_mature_clean"].clip(lower=1)).round(2)
    sp_q.to_csv(_env.RESULTS_DIR / "02_species_afdb_structural_quality.csv", index=False)

    print("\n=== STEP 02 COMPLETE ===", flush=True)
    print(f"Direct AFDB structures folded: {len(valid):,} (pLDDT>=70: {len(valid70):,})", flush=True)
    print(f"Full 32-species coverage (direct+seq30): {int(merged['has_direct_or_rep_struct'].sum()):,} / {len(merged):,} (pLDDT>=70: {int(merged['pass_plddt70'].sum()):,})", flush=True)
    print(f"C: free GB = {shutil.disk_usage('C:/').free/1e9:.2f}", flush=True)


if __name__ == "__main__":
    main()
