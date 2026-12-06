"""
V2.1 Step 2: Fix Curation Provenance, Mutually Exclusive Sequence Union Baseline, Strict minTM & Type 2
Unique Pair Ledgers, H2 Replay Count Matrix, and Complete 10-Species Out-of-Moniliophthora Propagation
Validation (Using Local Rep Cache + AFDB API + Foldseek --exact-tmscore 1).

Closes V2 Audit Exit Criteria 3, 7, 8, and H1/H2 replay ledgers.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

CUR = _env.DATA_CURATED
RES = _env.RESULTS_DIR
WSL_DISTRO = "Ubuntu-22.04"
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "foldseek")
THREADS = 6

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "USDA-ARS-SPCL-SUSS-Atlas/2.1 (mailto:ezekiel.ahn@usda.gov)"})


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def run_wsl(cmd: str, desc: str = "") -> str:
    if desc:
        print(f"[WSL] {desc}", flush=True)
    proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL failed ({desc}):\n{proc.stderr[-1200:]}")
    return proc.stdout


def strip_fs_id(s: str) -> str:
    s = str(s)
    for suf in (".pdb.gz", ".pdb", ".cif.gz", ".cif"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    return s


def locate_local_pdb(acc: str, out_p: Path) -> tuple[bool, float]:
    """Check local AFDB mature-chain PDB cache FIRST before any network call!"""
    for d in [CUR / "afdb_bb_pdb", CUR / "afdb_full_pdb", CUR / "afdb_pdb", CUR / "afdb_structures"]:
        if not d.exists():
            continue
        p_gz = d / f"{acc}.pdb.gz"
        p_raw = d / f"{acc}.pdb"
        txt = None
        if p_raw.exists() and p_raw.stat().st_size > 200:
            txt = p_raw.read_text(encoding="utf-8", errors="replace")
        elif p_gz.exists() and p_gz.stat().st_size > 100:
            with gzip.open(p_gz, "rt", errors="replace") as fh:
                txt = fh.read()
        if txt and "ATOM  " in txt:
            bf = [float(ln[60:66]) for ln in txt.splitlines() if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA"]
            if len(bf) >= 35:
                out_p.write_text(txt, encoding="utf-8")
                return True, float(np.mean(bf))
    return False, np.nan


def fetch_afdb_via_api(acc: str, sig_end: int, out_p: Path) -> tuple[str, float]:
    """Fetch mature-chain AFDB PDB using official /api/prediction/{acc} endpoint with retries and exact reason logging."""
    if out_p.exists() and out_p.stat().st_size > 300:
        bf = [float(ln[60:66]) for ln in out_p.read_text(encoding="utf-8", errors="replace").splitlines()
              if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA"]
        if len(bf) >= 35:
            return "fetched_cached", float(np.mean(bf))

    ok_loc, pl_loc = locate_local_pdb(acc, out_p)
    if ok_loc:
        return "local_cache_ok", pl_loc

    # Query AFDB prediction API for exact pdbUrl
    pdb_url = None
    last_code = None
    for attempt in range(3):
        try:
            r = SESSION.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=20)
            last_code = r.status_code
            if r.status_code == 200:
                arr = r.json()
                if isinstance(arr, list) and len(arr) > 0:
                    pdb_url = arr[0].get("pdbUrl")
                    if pdb_url:
                        break
                return "api_empty_entry", np.nan
            elif r.status_code == 404:
                return "not_in_afdb_404", np.nan
            else:
                time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    if not pdb_url:
        return f"api_http_{last_code or 'err'}", np.nan

    for attempt in range(3):
        try:
            r2 = SESSION.get(pdb_url, timeout=25)
            if r2.status_code == 200 and "ATOM  " in r2.text:
                lines, bf = [], []
                for ln in r2.text.splitlines():
                    if ln.startswith("ATOM  "):
                        resseq = int(ln[22:26])
                        if resseq > sig_end:
                            lines.append(ln)
                            if ln[12:16].strip() == "CA":
                                bf.append(float(ln[60:66]))
                if len(bf) >= 35:
                    out_p.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
                    return "fetched_afdb_api_ok", float(np.mean(bf))
                return "mature_ca_lt_35", np.nan
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return "pdb_download_failed", np.nan


def run_complete_10sp_propagation_validation(atlas: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run stratified out-of-Moniliophthora validation across ALL 10 species (incl. Csub, Ckah, Cgra)
    using local cached reps + official AFDB API + Foldseek --exact-tmscore 1 --tmalign-fast 0!"""
    print("\n=== 1. Complete 10-Species Out-of-Moniliophthora Direct-AFDB Validation (Exact TM-Align) ===", flush=True)
    # Reuse the EXACT same 150 sampled pairs from V2 R2_stratified_seq30_propagation_validation.csv!
    v2_val = pd.read_csv(ROOT / "archive_v2" / "results" / "R2_stratified_seq30_propagation_validation.csv")
    sig_map = dict(zip(atlas["accession"], atlas["signal_end"].fillna(0).astype(int)))

    val_dir = CUR / "stratified_val_v21"
    rep_dir = val_dir / "reps"
    qry_dir = val_dir / "qrys"
    rep_dir.mkdir(parents=True, exist_ok=True)
    qry_dir.mkdir(parents=True, exist_ok=True)

    rep_status, rep_plddt = {}, {}
    for rep in sorted(v2_val["seq30_rep"].unique()):
        st, pl = fetch_afdb_via_api(rep, sig_map.get(rep, 0), rep_dir / f"{rep}.pdb")
        rep_status[rep] = st
        rep_plddt[rep] = pl
        if st.startswith("fetched_afdb"):
            time.sleep(0.10)
    print(f"  Reps ready: {sum(np.isfinite(list(rep_plddt.values())))}/{len(rep_plddt)} "
          f"(local cache: {sum(v == 'local_cache_ok' for v in rep_status.values())})", flush=True)

    qry_status, qry_plddt = {}, {}
    for idx_q, acc in enumerate(v2_val["accession"], start=1):
        st, pl = fetch_afdb_via_api(acc, sig_map.get(acc, 0), qry_dir / f"{acc}.pdb")
        qry_status[acc] = st
        qry_plddt[acc] = pl
        if st.startswith("fetched_afdb"):
            time.sleep(0.10)
        if idx_q % 30 == 0:
            print(f"    fetched {idx_q}/{len(v2_val)} members (ok={sum(np.isfinite(list(qry_plddt.values())))})...", flush=True)

    # Run direct pairwise official /usr/bin/TMalign on EVERY fetched (member, rep) pair!
    # Eliminates Foldseek 3Di prefilter dropouts and guarantees strictly bounded TM <= 1.0000 (Zhang & Skolnick 2005).
    tm_out_dir = val_dir / "tm_out"
    tm_out_dir.mkdir(parents=True, exist_ok=True)
    tm_cmds = []
    for idx_v, r in v2_val.iterrows():
        acc, rep = r["accession"], r["seq30_rep"]
        qp = qry_dir / f"{acc}.pdb"
        rp = rep_dir / f"{rep}.pdb"
        if np.isfinite(qry_plddt.get(acc, np.nan)) and np.isfinite(rep_plddt.get(rep, np.nan)) and qp.exists() and rp.exists():
            out_txt = tm_out_dir / f"pair_{idx_v}.txt"
            tm_cmds.append(f"/usr/bin/TMalign '{win_to_wsl(qp)}' '{win_to_wsl(rp)}' > '{win_to_wsl(out_txt)}'")
    batch_sh = val_dir / "run_tm_val.sh"
    batch_sh.write_text("#!/usr/bin/env bash\nset -e\n" + "\n".join(tm_cmds) + "\n", encoding="utf-8", newline="\n")
    run_wsl(f"bash '{win_to_wsl(batch_sh)}'", f"Direct pairwise official /usr/bin/TMalign on {len(tm_cmds)}/{len(v2_val)} non-Moniliophthora pairs")

    import re as _re
    rows = []
    for idx_v, r in v2_val.iterrows():
        acc, rep = r["accession"], r["seq30_rep"]
        qpl = qry_plddt.get(acc, np.nan)
        rpl = rep_plddt.get(rep, np.nan)
        qst = qry_status.get(acc, "unknown")
        rst = rep_status.get(rep, "unknown")
        out_txt = tm_out_dir / f"pair_{idx_v}.txt"
        qtm = ttm = maxtm = mintm = rmsd = np.nan
        if out_txt.exists():
            txt = out_txt.read_text(encoding="utf-8", errors="replace")
            tms = _re.findall(r"TM-score=\s*([\d.]+)\s*\(if normalized by length of Chain_(\d)", txt)
            m_aln = _re.search(r"RMSD=\s*([\d.]+)", txt)
            if any(c == "1" for _, c in tms) and any(c == "2" for _, c in tms):
                qtm = float([v for v, c in tms if c == "1"][0])
                ttm = float([v for v, c in tms if c == "2"][0])
                maxtm = max(qtm, ttm)
                mintm = min(qtm, ttm)
            if m_aln:
                rmsd = float(m_aln.group(1))
        assert not (np.isfinite(maxtm) and maxtm > 1.0000), f"TMalign exceeded 1.0 for {acc} vs {rep}: {maxtm}"
        eval_status = "aligned_ok" if np.isfinite(maxtm) else (
            f"member_{qst}" if not np.isfinite(qpl) else (
                f"rep_{rst}" if not np.isfinite(rpl) else "tmalign_failed"
            )
        )
        rows.append({
            "accession": acc,
            "short": r["short"],
            "genus": r["genus"],
            "phylum": r["phylum"],
            "seq30_rep": rep,
            "seq_fident_mmseqs": r["seq_fident_mmseqs"],
            "id_bin": r["id_bin"],
            "member_fetch_status": qst,
            "rep_fetch_status": rst,
            "eval_status": eval_status,
            "member_direct_plddt": round(qpl, 2) if np.isfinite(qpl) else np.nan,
            "rep_direct_plddt": round(rpl, 2) if np.isfinite(rpl) else np.nan,
            "both_plddt70": bool(np.isfinite(qpl) and np.isfinite(rpl) and qpl >= 70.0 and rpl >= 70.0),
            "tmalign_qtm": round(qtm, 4) if np.isfinite(qtm) else np.nan,
            "tmalign_ttm": round(ttm, 4) if np.isfinite(ttm) else np.nan,
            "max_qtm_ttm_exact": round(maxtm, 4) if np.isfinite(maxtm) else np.nan,
            "min_qtm_ttm_exact": round(mintm, 4) if np.isfinite(mintm) else np.nan,
            "tmalign_rmsd": round(rmsd, 3) if np.isfinite(rmsd) else np.nan,
            "pass_maxtm50": bool(np.isfinite(maxtm) and maxtm >= 0.50),
            "pass_mintm50": bool(np.isfinite(mintm) and mintm >= 0.50),
        })
    vdf = pd.DataFrame(rows)
    vdf.to_csv(RES / "V21_stratified_seq30_propagation_validation.csv", index=False)

    # Per-species attrition table (EXACTLY answering Exit Criterion 8!)
    att_rows = []
    for sp, grp in vdf.groupby("short", sort=False):
        aln = grp[grp["max_qtm_ttm_exact"].notna()]
        b70 = grp[grp["both_plddt70"]]
        att_rows.append({
            "short": sp,
            "genus": grp["genus"].iloc[0],
            "phylum": grp["phylum"].iloc[0],
            "n_sampled": len(grp),
            "n_member_fetched": int(grp["member_direct_plddt"].notna().sum()),
            "n_rep_ready": int(grp["rep_direct_plddt"].notna().sum()),
            "n_aligned_pairs": len(aln),
            "n_both_plddt70": len(b70),
            "n_pass_maxtm50_all_aligned": int(aln["pass_maxtm50"].sum()),
            "n_pass_maxtm50_both70": int(b70["pass_maxtm50"].sum()),
            "n_pass_mintm50_both70": int(b70["pass_mintm50"].sum()),
            "med_maxtm_both70": round(float(b70["max_qtm_ttm_exact"].median()), 4) if len(b70) else np.nan,
            "unaligned_reasons": "; ".join(f"{k}:{v}" for k, v in grp[grp["eval_status"] != "aligned_ok"]["eval_status"].value_counts().items()),
        })
    att_df = pd.DataFrame(att_rows)
    att_df.to_csv(RES / "V21_propagation_validation_attrition_by_species.csv", index=False)
    print("\n=== 10-SPECIES PROPAGATION VALIDATION ATTRITION & EXACT TM-ALIGN RESULTS ===", flush=True)
    print(att_df[["short", "n_sampled", "n_member_fetched", "n_aligned_pairs", "n_both_plddt70", "n_pass_maxtm50_both70", "n_pass_mintm50_both70", "med_maxtm_both70"]].to_string(index=False), flush=True)
    aln_all = vdf[vdf["max_qtm_ttm_exact"].notna()]
    b70_all = vdf[vdf["both_plddt70"]]
    print(f"  TOTAL: sampled={len(vdf)}, member_fetched={vdf['member_direct_plddt'].notna().sum()}, aligned={len(aln_all)} "
          f"(maxTM>=0.50: {int(aln_all['pass_maxtm50'].sum())}/{len(aln_all)} = {100*aln_all['pass_maxtm50'].mean():.1f}%), "
          f"both>=70={len(b70_all)} (maxTM>=0.50: {int(b70_all['pass_maxtm50'].sum())}/{len(b70_all)} = {100*b70_all['pass_maxtm50'].mean():.1f}%, "
          f"minTM>=0.50: {int(b70_all['pass_mintm50'].sum())}/{len(b70_all)} = {100*b70_all['pass_mintm50'].mean():.1f}%, max qTM/tTM={aln_all['max_qtm_ttm_exact'].max():.4f})", flush=True)

    shutil.rmtree(val_dir, ignore_errors=True)
    return vdf, att_df


def build_clean_accession_atlas_and_h1_h2_replay_ledgers(atlas: pd.DataFrame):
    """Build clean V2.1 accession provenance atlas (fixing direct_AFDB case & separating member vs rep columns),
    mutually exclusive Sequence Union (Pairwise U Profile-3) H1 tables, all 3 unique-pair ledgers,
    and replayable H2 species x SF count matrix."""
    print("\n=== 2. Building V2.1 Provenance Accession Atlas, Mutually Exclusive H1 Ledgers & H2 Count Matrix ===", flush=True)
    # Audit exact curation criteria (precursor/mature lengths & KDEL/HDEL count!)
    n_kdel_hdel = int(atlas["mature_sequence"].astype(str).str.endswith(("KDEL", "HDEL")).sum())
    curation_audit = {
        "n_total_clean_ssps": len(atlas),
        "precursor_len_min_actual": int(atlas["precursor_len"].min()),
        "precursor_len_max_actual": int(atlas["precursor_len"].max()),
        "mature_len_min_actual": int(atlas["mature_len"].min()),
        "mature_len_max_actual": int(atlas["mature_len"].max()),
        "n_ending_KDEL_or_HDEL_retained": n_kdel_hdel,
        "pct_ending_KDEL_or_HDEL_retained": round(100.0 * n_kdel_hdel / len(atlas), 3),
        "seq30_mmseqs_params_executed": "--min-seq-id 0.30 -c 0.50 --cov-mode 0",
        "nr70_mmseqs_params_executed": "--min-seq-id 0.70 -c 0.85 --cov-mode 0",
        "direct_afdb_count": int((atlas["struct_source"] == "direct_AFDB").sum()),
        "direct_pass_plddt70_count": int((atlas["direct_pass_plddt70"] == True).sum()),
        "propagated_inclusive_pass_plddt70_count": int((atlas["pass_plddt70"] == True).sum()),
    }
    (RES / "V21_curation_and_provenance_audit.json").write_text(json.dumps(curation_audit, indent=2) + "\n", encoding="utf-8")
    print(f"  Curation audit: precursor [{curation_audit['precursor_len_min_actual']}, {curation_audit['precursor_len_max_actual']}], "
          f"mature [{curation_audit['mature_len_min_actual']}, {curation_audit['mature_len_max_actual']}], "
          f"KDEL/HDEL retained = {n_kdel_hdel} ({curation_audit['pct_ending_KDEL_or_HDEL_retained']:.2f}%)", flush=True)

    # Fix structure_source case and separate member vs representative columns cleanly!
    is_direct = atlas["struct_source"].astype(str).str.lower() == "direct_afdb"
    assert int(is_direct.sum()) == 6685, f"Unexpected direct_AFDB count: {is_direct.sum()}"
    assert int((is_direct & (atlas["mean_plddt"] >= 70.0)).sum()) == 2520, "Direct pLDDT>=70 count mismatch!"

    atlas["structure_source"] = np.where(is_direct, "direct_AFDB", np.where(atlas["mean_plddt"].notna(), "propagated_from_seq30_rep", "unmodeled"))
    atlas["is_direct_afdb_struct"] = is_direct
    atlas["representative_accession"] = atlas["seq30_rep"]
    atlas["member_direct_plddt"] = np.where(is_direct, atlas["mean_plddt"], np.nan)
    rep_pl_map = dict(zip(atlas.loc[is_direct, "accession"], atlas.loc[is_direct, "mean_plddt"]))
    atlas["representative_plddt"] = atlas["seq30_rep"].map(rep_pl_map)
    atlas["member_direct_disulfide_3d"] = np.where(is_direct, atlas["n_disulfide_3d"], np.nan)
    atlas["direct_pass_plddt70"] = is_direct & (atlas["member_direct_plddt"] >= 70.0)
    atlas["representative_pass_plddt70"] = atlas["pass_plddt70"].astype(bool)

    # Update verified PDB effector hits from clean V2.1 exact ledger!
    ref_v21 = pd.read_csv(RES / "V21_verified_effector_hits_ledger.csv")
    prim_ref = ref_v21[ref_v21["hit_tier"] == "primary_pass_alnTM50_cov45"].set_index("query")
    atlas["verified_pdb_effector_hit"] = atlas["accession"].map(prim_ref["target"].to_dict())
    atlas["verified_pdb_effector_tm_exact"] = atlas["accession"].map(prim_ref["v21_foldseek_exact_alntm"].to_dict())
    atlas["verified_pdb_effector_tmalign_max"] = atlas["accession"].map(prim_ref["tmalign_max_tm"].to_dict())

    # Load pairwise & profile-3 MMseqs2 pairs and construct STRICT UNION (Pairwise U Profile-3)!
    acc_to_gen = dict(zip(atlas["accession"], atlas["genus"]))
    acc_to_phy = dict(zip(atlas["accession"], atlas["phylum"]))
    acc_to_sf1 = dict(zip(atlas["accession"], atlas["struct_sf_tm1"]))
    acc_to_sf2 = dict(zip(atlas["accession"], atlas["struct_sf"]))
    acc_to_pl = dict(zip(atlas["accession"], atlas["mean_plddt"]))

    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw_df = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pw_df = pw_df[(pw_df["q"] != pw_df["t"]) & (pw_df["evalue"] <= 1e-3) & (np.minimum(pw_df["qcov"], pw_df["tcov"]) >= 0.50)]
    pw_pairs = set(zip(pw_df["q"], pw_df["t"])) | set(zip(pw_df["t"], pw_df["q"]))

    pr_path = CUR / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz"
    pr_df = pd.read_csv(pr_path, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pr_df = pr_df[(pr_df["q"] != pr_df["t"]) & (pr_df["evalue"] <= 1e-3) & (np.minimum(pr_df["qcov"], pr_df["tcov"]) >= 0.50)]
    pr_pairs = set(zip(pr_df["q"], pr_df["t"])) | set(zip(pr_df["t"], pr_df["q"]))

    union_pairs = pw_pairs | pr_pairs

    pw_og, pr_og, un_og = set(), set(), set()
    for q, t in pw_pairs:
        if acc_to_gen.get(q) != acc_to_gen.get(t):
            pw_og.add(q); pw_og.add(t)
    for q, t in pr_pairs:
        if acc_to_gen.get(q) != acc_to_gen.get(t):
            pr_og.add(q); pr_og.add(t)
    un_og = pw_og | pr_og

    atlas["pw_other_genus_sym"] = atlas["accession"].isin(pw_og)
    atlas["prof3_other_genus_sym"] = atlas["accession"].isin(pr_og)
    atlas["union_seq_other_genus_sym"] = atlas["accession"].isin(un_og)
    n_non_nest_orph = int((atlas["representative_pass_plddt70"] & atlas["pw_other_genus_sym"] & (~atlas["prof3_other_genus_sym"])).sum())
    print(f"  Non-nesting check (pairwise hit but profile-3 missed among 11,875 folded): n = {n_non_nest_orph} proteins", flush=True)

    # Load Type 1 & Type 2 raw directed edges to build ALL 3 exact symmetric pair ledgers & reachability flags!
    fs_cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits",
               "alntmscore", "qtmscore", "ttmscore", "rmsd", "prob", "lddt"]
    tm1 = pd.read_csv(CUR / "foldseek_work" / "all_vs_all_global_tmalign_type1_plddt70.tsv.gz", sep="\t", names=fs_cols)
    tm1["query"] = tm1["query"].map(strip_fs_id)
    tm1["target"] = tm1["target"].map(strip_fs_id)
    tm1 = tm1[tm1["query"] != tm1["target"]].copy()
    tm1["min_cov"] = np.minimum(tm1["qcov"], tm1["tcov"])
    tm1["min_tm"] = np.minimum(tm1["qtmscore"], tm1["ttmscore"])
    tm1["q_gen"] = tm1["query"].map(acc_to_gen); tm1["t_gen"] = tm1["target"].map(acc_to_gen)
    tm1["q_phy"] = tm1["query"].map(acc_to_phy); tm1["t_phy"] = tm1["target"].map(acc_to_phy)

    tm1_prim = tm1[(tm1["alntmscore"] >= 0.50) & (tm1["min_cov"] >= 0.50)].copy()
    tm1_strict = tm1[(tm1["min_tm"] >= 0.50) & (tm1["min_cov"] >= 0.50)].copy()

    tm2 = pd.read_csv(CUR / "foldseek_work" / "all_vs_all_struct_all.tsv.gz", sep="\t", names=fs_cols)
    tm2["query"] = tm2["query"].map(strip_fs_id)
    tm2["target"] = tm2["target"].map(strip_fs_id)
    tm2 = tm2[tm2["query"] != tm2["target"]].copy()
    tm2["min_cov"] = np.minimum(tm2["qcov"], tm2["tcov"])
    tm2["min_tm"] = np.minimum(tm2["qtmscore"], tm2["ttmscore"])
    tm2["q_gen"] = tm2["query"].map(acc_to_gen); tm2["t_gen"] = tm2["target"].map(acc_to_gen)
    tm2["q_phy"] = tm2["query"].map(acc_to_phy); tm2["t_phy"] = tm2["target"].map(acc_to_phy)
    tm2_prim = tm2[
        (tm2["query"].map(acc_to_pl) >= 70.0) & (tm2["target"].map(acc_to_pl) >= 70.0)
        & (tm2["alntmscore"] >= 0.50) & (tm2["min_cov"] >= 0.50) & (tm2["evalue"] <= 1e-3)
    ].copy()

    def build_pair_ledger(edf: pd.DataFrame, mode_label: str, sf_map: dict, sort_col: str = "alntmscore"):
        cp = edf[edf["q_phy"] != edf["t_phy"]].copy()
        cp["in_pw_seq"] = [(q, t) in pw_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_prof3_seq"] = [(q, t) in pr_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_union_seq"] = cp["in_pw_seq"] | cp["in_prof3_seq"]
        cp["strict_suss_vs_pw"] = (~cp["in_pw_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_prof3"] = (~cp["in_prof3_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_union"] = (~cp["in_union_seq"]) & (cp["fident"] < 0.25)
        cp["same_sf"] = [sf_map.get(q) == sf_map.get(t) for q, t in zip(cp["query"], cp["target"])]

        # Mutually exclusive 3-tier classification summing to EXACT total!
        cp["seq_visibility_tier"] = np.where(
            cp["in_pw_seq"], "Pairwise_MMseqs2_Visible",
            np.where(cp["strict_suss_vs_union"], "Strict_SUSS_vs_Union", "Profile3_or_Id25_Only")
        )
        cp["pair_key"] = [tuple(sorted((q, t))) for q, t in zip(cp["query"], cp["target"])]
        dir_cnt = cp["pair_key"].value_counts().to_dict()
        cpu = cp.sort_values(sort_col, ascending=False).drop_duplicates("pair_key").copy()
        cpu["both_dirs_passed"] = [dir_cnt[k] >= 2 for k in cpu["pair_key"]]

        # Verify strict mutual exclusivity!
        tier_sum = int(cpu["seq_visibility_tier"].value_counts().sum())
        assert tier_sum == len(cpu), "Mutually exclusive tier sum mismatch!"
        return {
            "mode": mode_label,
            "n_directed_cp_edges": len(cp),
            "n_unique_cp_pairs": len(cpu),
            "n_unique_both_dirs": int(cpu["both_dirs_passed"].sum()),
            "n_unique_pw_visible": int((cpu["seq_visibility_tier"] == "Pairwise_MMseqs2_Visible").sum()),
            "n_unique_prof3_or_id25_only": int((cpu["seq_visibility_tier"] == "Profile3_or_Id25_Only").sum()),
            "n_unique_suss_vs_union": int((cpu["seq_visibility_tier"] == "Strict_SUSS_vs_Union").sum()),
            "pct_unique_suss_vs_pw": round(100.0 * cpu["strict_suss_vs_pw"].mean(), 2),
            "pct_unique_suss_vs_prof3": round(100.0 * cpu["strict_suss_vs_prof3"].mean(), 2),
            "pct_unique_suss_vs_union": round(100.0 * cpu["strict_suss_vs_union"].mean(), 2),
        }, cpu.drop(columns=["pair_key"])

    s_t1, cpu_t1 = build_pair_ledger(tm1_prim, "Type1_GlobalTMalign_alnTM50_cov50", acc_to_sf1, "alntmscore")
    s_t1m, cpu_t1m = build_pair_ledger(tm1_strict, "Type1_GlobalTMalign_minTM50_cov50", acc_to_sf1, "min_tm")
    s_t2, cpu_t2 = build_pair_ledger(tm2_prim, "Type2_Local3DiAA_alnTM50_cov50_E1e-3", acc_to_sf2, "alntmscore")

    cpu_t1.to_csv(RES / "V21_cross_phylum_unique_pair_ledger_tm1.csv.gz", index=False, compression="gzip")
    cpu_t1m.to_csv(RES / "V21_cross_phylum_unique_pair_ledger_tm1_strict_minTM.csv.gz", index=False, compression="gzip")
    cpu_t2.to_csv(RES / "V21_cross_phylum_unique_pair_ledger_tm2.csv.gz", index=False, compression="gzip")
    edge_df = pd.DataFrame([s_t1, s_t1m, s_t2])
    edge_df.to_csv(RES / "V21_h1_edge_ledger_method_comparison.csv", index=False)
    print("\n=== V2.1 MUTUALLY EXCLUSIVE CROSS-PHYLUM PAIR LEDGERS ===", flush=True)
    print(edge_df[["mode", "n_unique_cp_pairs", "n_unique_suss_vs_union", "n_unique_prof3_or_id25_only", "n_unique_pw_visible", "pct_unique_suss_vs_union", "pct_unique_suss_vs_prof3"]].to_string(index=False), flush=True)

    # Add exact per-accession cross-genus 3D reachability flags into accession atlas so H1 is 100% replayable!
    def build_rg(edf):
        rg = defaultdict(set)
        for q, t, qg, tg in zip(edf["query"], edf["target"], edf["q_gen"], edf["t_gen"]):
            rg[q].add(tg); rg[t].add(qg)
        return rg

    rg_t1, rg_t1m, rg_t2 = build_rg(tm1_prim), build_rg(tm1_strict), build_rg(tm2_prim)
    for col_out, rdict in [("struct_other_genus_t1_aln50", rg_t1), ("struct_other_genus_t1_min50", rg_t1m), ("struct_other_genus_t2_aln50", rg_t2)]:
        flags = []
        for acc, rep, direct, g_own, p70 in zip(atlas["accession"], atlas["seq30_rep"], atlas["direct_pass_plddt70"], atlas["genus"], atlas["representative_pass_plddt70"]):
            if not p70:
                flags.append(False)
            else:
                k = acc if direct else rep
                flags.append(len(rdict.get(k, set()) - {g_own}) > 0)
        atlas[col_out] = flags

    # Confidence tier column per accession (Priority 1 upgrade!)
    val_spp = {"Mror", "Mper", "Csub", "Ckah", "Cgra", "Chig", "Pory", "Fgra", "Aost", "Umay", "Pgra", "Bcin"}
    atlas["confidence_tier"] = np.where(
        atlas["direct_pass_plddt70"], "Direct_AFDB_pLDDT70",
        np.where(
            atlas["representative_pass_plddt70"] & atlas["short"].isin(val_spp), "Propagated_Empirically_Sampled_Species_pLDDT70",
            np.where(atlas["representative_pass_plddt70"], "Propagated_Unsampled_Species_pLDDT70", "Low_Confidence_or_Unmodeled")
        )
    )

    # Save compact replayable accession atlas (drop full sequence strings to keep gzip compact ~1.1 MB!)
    replay_cols = [
        "accession", "short", "species", "genus", "phylum", "lifestyle",
        "precursor_len", "signal_end", "mature_len", "cys_pct", "has_pfam_or_ipr", "pfam", "protein_name",
        "structure_source", "representative_accession", "member_direct_plddt", "representative_plddt",
        "member_direct_disulfide_3d", "direct_pass_plddt70", "representative_pass_plddt70", "confidence_tier",
        "struct_sf_tm1", "struct_sf",
        "pw_other_genus_sym", "prof3_other_genus_sym", "union_seq_other_genus_sym",
        "struct_other_genus_t1_aln50", "struct_other_genus_t1_min50", "struct_other_genus_t2_aln50",
        "verified_pdb_effector_hit", "verified_pdb_effector_tm_exact", "verified_pdb_effector_tmalign_max",
    ]
    atlas_replay = atlas[replay_cols].copy()
    atlas_replay.to_csv(RES / "V21_secretome_32sp_accession_atlas.csv.gz", index=False, compression="gzip")
    atlas.to_csv(CUR / "secretome_32sp_suss_atlas_v21.csv.gz", index=False, compression="gzip")
    print(f"Saved V21_secretome_32sp_accession_atlas.csv.gz ({len(atlas_replay):,} rows, {(RES/'V21_secretome_32sp_accession_atlas.csv.gz').stat().st_size/1e6:.2f} MB)", flush=True)

    # Recompute H1 Benchmark Table (Direct vs Propagated x Pairwise vs Profile-3 vs Union!)
    h1_rows = []
    for label, sub in [
        ("Direct_AFDB_Only_pLDDT70", atlas_replay[atlas_replay["direct_pass_plddt70"]]),
        ("Propagated_Inclusive_pLDDT70", atlas_replay[atlas_replay["representative_pass_plddt70"]]),
    ]:
        o_pw = sub[~sub["pw_other_genus_sym"]]
        o_pr = sub[~sub["prof3_other_genus_sym"]]
        o_un = sub[~sub["union_seq_other_genus_sym"]]
        # Genus-balanced across genera with >=5 union orphans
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
    h1_df.to_csv(RES / "V21_h1_direct_vs_propagated_and_union_benchmark.csv", index=False)
    print("\n=== V2.1 H1 BENCHMARK (UNION PAIRWISE U PROFILE-3) ===", flush=True)
    print(h1_df.to_string(index=False), flush=True)

    # Per-species Union-orphan rescue table
    sp_rows = []
    for (phy, gen, sp), grp in atlas_replay[atlas_replay["representative_pass_plddt70"]].groupby(["phylum", "genus", "short"]):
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
    pd.DataFrame(sp_rows).to_csv(RES / "V21_h1_per_species_union_orphan_rescue.csv", index=False)

    # Export H2 Replay Count Matrix (31 complete proteomes x 69 cross-phylum SFs + metadata!)
    a31 = atlas_replay[(atlas_replay["representative_pass_plddt70"]) & (atlas_replay["short"] != "Mper")].copy()
    sf_phy = a31.groupby("struct_sf_tm1")["phylum"].nunique()
    sf_sz = a31.groupby("struct_sf_tm1").size()
    cand_sfs = sorted(sf_phy[(sf_phy == 2) & (sf_sz >= 10)].index.tolist())
    cnt_mat = a31[a31["struct_sf_tm1"].isin(cand_sfs)].groupby(["struct_sf_tm1", "short"]).size().unstack(fill_value=0)
    cnt_mat.to_csv(RES / "V21_h2_species_sf_counts_matrix.csv")

    sp_meta = a31.groupby(["short", "species", "genus", "phylum", "lifestyle"]).agg(
        n_folded_plddt70=("accession", "count"),
        n_direct_plddt70=("direct_pass_plddt70", "sum"),
    ).reset_index()
    sp_meta.to_csv(RES / "V21_h2_species_metadata.csv", index=False)
    print(f"Saved H2 replay matrices: V21_h2_species_sf_counts_matrix.csv ({cnt_mat.shape}) & V21_h2_species_metadata.csv ({len(sp_meta)} species)", flush=True)


def main():
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v2.csv.gz", low_memory=False)
    run_complete_10sp_propagation_validation(atlas)
    build_clean_accession_atlas_and_h1_h2_replay_ledgers(atlas)
    print("\nV2.1 STEP 2 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
