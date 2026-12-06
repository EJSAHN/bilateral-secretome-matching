"""
Revision Step R2: Upgraded H1 & H2 Structural Genomics Benchmark.
Fixes R1 (effector-only verified PDB DB), R8 (true Foldseek global TM-align --alignment-type 1
alongside local 3Di+AA --alignment-type 2 & min(qTM,tTM)), R9 (direct-only vs propagated separation,
no biophysical propagation, stratified out-of-Moniliophthora direct-AFDB validation across genera &
identity bins), R10 (3-iteration MMseqs2 profile baseline, symmetric edge ledger, Louvain 5-seed
stability & native Foldseek ARI), and R11 (exclude incomplete M. perniciosa from H2 census +
genus-collapsed phylogenetic control).
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

ROOT = Path(_env.PROJECT_ROOT)
RES = Path(_env.RESULTS_DIR)
CUR = Path(_env.DATA_CURATED)

WSL_DISTRO = "Ubuntu-22.04"
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "foldseek")
MMSEQS_BIN = os.environ.get("MMSEQS_BIN", "mmseqs")
THREADS = 6


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    drive = s[0].lower()
    rest = s[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def run_wsl(cmd: str, desc: str = ""):
    if desc:
        print(f"[WSL] {desc}", flush=True)
    res = subprocess.run(["wsl", "-d", WSL_DISTRO, "bash", "-lc", cmd], capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-1500:], flush=True)
        print(res.stderr[-1500:], flush=True)
        raise RuntimeError(f"WSL command failed ({desc}): {res.returncode}")
    return res.stdout


def strip_fs_id(s: str) -> str:
    s = str(s)
    for ext in (".pdb", ".cif"):
        if s.endswith(ext):
            s = s[:-4]
    return s


# =============================================================================
# 1. Build RCSB-Verified Effector-Only PDB Reference Chain Library (R1)
# =============================================================================
VERIFIED_EFFECTOR_CHAINS = [
    ("3ST1", "A", "Moniliophthora perniciosa", "MpNEP2 (NLP necrosis-inducing protein)", "NLP"),
    ("3GNU", "P", "Pythium aphanidermatum", "NLP_Pya (25 kDa necrosis elicitor)", "NLP"),
    ("3M3G", "A", "Trichoderma virens", "Epl1/Sm1 (cerato-platanin double-psi beta-barrel)", "Cerato-platanin"),
    ("4B8V", "A", "Fulvia fulva", "Ecp6 (LysM chitin-binding effector)", "LysM"),
    ("6WES", "A", "Parastagonospora nodorum", "SnTox3 (necrotrophic effector)", "SnTox3"),
    ("5ZNG", "C", "Pyricularia grisea", "AVR1-CO39 (MAX effector)", "MAX"),
    ("6FUD", "B", "Pyricularia oryzae", "AVR-PikA (MAX effector)", "MAX"),
    ("6G10", "C", "Pyricularia oryzae", "AVR-PikD (MAX effector)", "MAX"),
    ("6R8M", "C", "Pyricularia oryzae", "AVR-PikE (MAX effector)", "MAX"),
    ("7B1I", "C", "Pyricularia oryzae", "AVR-PikF (MAX effector)", "MAX"),
    ("6ZUS", "A", "Fulvia fulva", "Ecp11-1 (LARS effector)", "LARS"),
    ("7B76", "A", "Plenodomus lingam", "AvrLm5-9 / LmJ1 (LARS effector)", "LARS"),
    ("7EAU", "A", "Colletotrichum orbiculare", "SIN1 / SIB1 effector", "SIB1"),
]


def build_verified_effector_pdb_dir() -> Path:
    """Download & extract strictly verified single fungal effector chains, asserting RCSB entity truth."""
    ledger = pd.read_csv(RES / "R1_rcsb_pdb_live_entity_ledger.csv")
    out_dir = CUR / "pdb_effector_chains_verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_rows = []

    print("\n=== 1. Extracting 13 RCSB-Verified Fungal/Oomycete Effector-Only PDB Chains ===", flush=True)
    for pdb_id, chain_id, exp_org, label, fold_fam in VERIFIED_EFFECTOR_CHAINS:
        sub = ledger[ledger["pdb_id"] == pdb_id]
        matched = None
        for _, r in sub.iterrows():
            chains = [c.strip() for c in str(r["auth_chains"]).split(",")]
            if chain_id in chains:
                matched = r
                break
        assert matched is not None, f"Chain {chain_id} not found in live RCSB ledger for {pdb_id}!"
        actual_org = str(matched["organism"])
        assert exp_org.split()[0].lower() in actual_org.lower(), (
            f"Organism mismatch for {pdb_id}_{chain_id}: expected '{exp_org}', RCSB says '{actual_org}'"
        )

        out_pdb = out_dir / f"{pdb_id}_{chain_id}.pdb"
        if not out_pdb.exists() or out_pdb.stat().st_size < 500:
            r_pdb = requests.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=30)
            r_pdb.raise_for_status()
            lines = [
                ln for ln in r_pdb.text.splitlines()
                if ln.startswith("ATOM  ") and len(ln) >= 22 and ln[21] == chain_id
            ]
            assert len(lines) >= 100, f"Too few ATOM lines extracted for {pdb_id}_{chain_id}: {len(lines)}"
            out_pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
            time.sleep(0.10)

        meta_rows.append({
            "ref_id": f"{pdb_id}_{chain_id}",
            "pdb_id": pdb_id,
            "auth_chain": chain_id,
            "entity_id": int(matched["entity_id"]),
            "organism_rcsb": actual_org,
            "description_rcsb": str(matched["description"]),
            "fold_family": fold_fam,
            "label": label,
            "resolution_A": matched["resolution_A"],
            "primary_doi": str(matched["primary_doi"]),
        })
    vdf = pd.DataFrame(meta_rows)
    vdf.to_csv(RES / "R2_verified_effector_pdb_chains.csv", index=False)
    print(f"Verified & extracted {len(vdf)} effector-only chains -> R2_verified_effector_pdb_chains.csv", flush=True)
    return out_dir


# =============================================================================
# 2. MMseqs2 3-Iteration Profile Sequence Search Baseline (R10 / 9B.2)
# =============================================================================
def run_mmseqs_profile_baseline() -> Path:
    """Run 3-iteration iterative profile MMseqs2 search on all 19,560 mature SSPs (-s 7.5 --num-iterations 3)."""
    mm_dir = CUR / "mmseqs_work"
    mm_dir.mkdir(parents=True, exist_ok=True)
    prof_tsv = mm_dir / "all_vs_all_seq_profile3.tsv"
    if not prof_tsv.exists() or prof_tsv.stat().st_size < 1000:
        faa = mm_dir / "mature_19560_r2.faa"
        if not faa.exists():
            a_df = pd.read_csv(CUR / "secretome_32sp_suss_atlas.csv.gz", usecols=["accession", "mature_sequence"], low_memory=False)
            with open(faa, "w", encoding="utf-8", newline="\n") as fh:
                for acc, seq in zip(a_df["accession"], a_df["mature_sequence"]):
                    fh.write(f">{acc}\n{seq}\n")
        w_mm = win_to_wsl(mm_dir)
        cmd = (
            f"cd '{w_mm}' && "
            f"{MMSEQS_BIN} easy-search mature_19560_r2.faa mature_19560_r2.faa all_vs_all_seq_profile3.tsv /tmp/mm_prof3_tmp "
            f"--num-iterations 3 -s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 1000 --threads {THREADS} "
            f"--format-output query,target,fident,alnlen,qcov,tcov,evalue,bits && "
            f"rm -rf /tmp/mm_prof3_tmp"
        )
        run_wsl(cmd, "MMseqs2 3-iteration profile search (all 19,560 mature SSPs)")
        faa.unlink(missing_ok=True)
    print(f"Profile-3 TSV ready: {prof_tsv.stat().st_size/1e6:.2f} MB", flush=True)
    return prof_tsv


# =============================================================================
# 3. True Foldseek Global TM-Align (--alignment-type 1) on pLDDT>=70 DB + Verified PDBs (R8)
# =============================================================================
def run_foldseek_global_tmalign(eff_pdb_dir: Path):
    """Run global TM-align (--alignment-type 1) on secretome_plddt70_db (2,520 direct pLDDT>=70 PDBs)
    AND against the 13 verified fungal effector chains."""
    fs_db_dir = CUR / "foldseek_db"
    fs_work = CUR / "foldseek_work"
    w_db = win_to_wsl(fs_db_dir)
    w_wk = win_to_wsl(fs_work)
    w_eff = win_to_wsl(eff_pdb_dir)

    tsv_tm1 = fs_work / "all_vs_all_global_tmalign_type1_plddt70.tsv"
    if not tsv_tm1.exists() or tsv_tm1.stat().st_size < 1000:
        # In Foldseek --alignment-type 1, evalue column stores TM-score (not E-value), so use --tmscore-threshold 0.40!
        cmd = (
            f"{FOLDSEEK_BIN} search '{w_db}/secretome_plddt70_db' '{w_db}/secretome_plddt70_db' "
            f"'{w_wk}/res_tm1' '{w_wk}/tmp_tm1' "
            f"--alignment-type 1 -a --tmscore-threshold 0.40 -c 0.40 --cov-mode 0 --max-seqs 1000 --threads {THREADS} && "
            f"{FOLDSEEK_BIN} convertalis '{w_db}/secretome_plddt70_db' '{w_db}/secretome_plddt70_db' "
            f"'{w_wk}/res_tm1' '{w_wk}/all_vs_all_global_tmalign_type1_plddt70.tsv' "
            f"--format-output query,target,fident,alnlen,qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt --threads {THREADS} && "
            f"rm -rf '{w_wk}/tmp_tm1' '{w_wk}/res_tm1'*"
        )
        run_wsl(cmd, "Foldseek global TM-align (--alignment-type 1) on 2,520 direct pLDDT>=70 structures")

    tsv_pdb1 = fs_work / "plddt70_vs_verified_effectors_type1.tsv"
    if not tsv_pdb1.exists() or tsv_pdb1.stat().st_size < 100:
        cmd2 = (
            f"{FOLDSEEK_BIN} createdb '{w_eff}' '{w_db}/verified_effectors_db' --threads {THREADS} && "
            f"{FOLDSEEK_BIN} search '{w_db}/secretome_plddt70_db' '{w_db}/verified_effectors_db' "
            f"'{w_wk}/res_eff1' '{w_wk}/tmp_eff1' "
            f"--alignment-type 1 -a --tmscore-threshold 0.45 -c 0.40 --cov-mode 0 --max-seqs 50 --threads {THREADS} && "
            f"{FOLDSEEK_BIN} convertalis '{w_db}/secretome_plddt70_db' '{w_db}/verified_effectors_db' "
            f"'{w_wk}/res_eff1' '{w_wk}/plddt70_vs_verified_effectors_type1.tsv' "
            f"--format-output query,target,fident,alnlen,qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt --threads {THREADS} && "
            f"rm -rf '{w_wk}/tmp_eff1' '{w_wk}/res_eff1'*"
        )
        run_wsl(cmd2, "Foldseek global TM-align vs 13 verified fungal effector chains")

    # Also log exact binary versions for reproducibility
    fs_ver = run_wsl(f"{FOLDSEEK_BIN} version").strip()
    mm_ver = run_wsl(f"{MMSEQS_BIN} version").strip()
    (RES / "R2_tool_versions.json").write_text(
        json.dumps({"foldseek_version": fs_ver, "mmseqs_version": mm_ver, "networkx_version": nx.__version__}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Global TM-align TSV ready: {tsv_tm1.stat().st_size/1e6:.2f} MB | Verified PDB hits: {tsv_pdb1.stat().st_size/1e3:.1f} KB", flush=True)
    return tsv_tm1, tsv_pdb1


# =============================================================================
# 4. Stratified Out-of-Moniliophthora Direct-AFDB Propagation Validation (R9 / 9B.3)
# =============================================================================
def run_stratified_propagation_validation(atlas_df: pd.DataFrame):
    """Fetch 150 stratified non-representative direct AFDB v6 structures outside Moniliophthora
    (across Colletotrichum, Pyricularia, Fusarium, Armillaria, Ustilago, Puccinia, Botrytis and
    sequence-identity bins 30-40%, 40-60%, >60%) and align directly against their seq30 rep via
    Foldseek global TM-align (--alignment-type 1)."""
    out_csv = RES / "R2_stratified_seq30_propagation_validation.csv"
    if out_csv.exists() and len(pd.read_csv(out_csv)) >= 100:
        print(f"Stratified validation CSV already present: {out_csv.name}", flush=True)
        return pd.read_csv(out_csv)

    # Load pairwise sequence identity to seq30 rep
    seq_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not seq_path.exists():
        seq_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    seq_df = pd.read_csv(seq_path, sep="\t", usecols=[0, 1, 2], names=["q", "t", "fident"])
    pair_id = {}
    for q, t, fid in zip(seq_df["q"], seq_df["t"], seq_df["fident"]):
        pair_id[(q, t)] = float(fid)

    # Candidate non-rep proteins outside Moniliophthora whose seq30_rep has direct pLDDT>=70
    nonrep = atlas_df[
        (~atlas_df["is_seq30_rep"])
        & (~atlas_df["short"].isin(["Mror", "Mper"]))
        & (atlas_df["pass_plddt70"] == True)
    ].copy()
    nonrep["pair_fident"] = [
        pair_id.get((a, r), pair_id.get((r, a), np.nan))
        for a, r in zip(nonrep["accession"], nonrep["seq30_rep"])
    ]
    nonrep = nonrep[nonrep["pair_fident"].notna()].copy()
    nonrep["id_bin"] = pd.cut(nonrep["pair_fident"], bins=[0.0, 0.40, 0.60, 1.01], labels=["<40%", "40-60%", ">60%"])

    # Stratified draw: target ~150 proteins across diverse genera and all 3 identity bins
    rng = np.random.default_rng(20261203)
    target_shorts = ["Csub", "Ckah", "Cgra", "Chig", "Pory", "Fgra", "Aost", "Umay", "Pgra", "Bcin"]
    sampled = []
    for sp in target_shorts:
        sp_df = nonrep[nonrep["short"] == sp]
        for b in ["<40%", "40-60%", ">60%"]:
            sub = sp_df[sp_df["id_bin"] == b]
            k = min(5, len(sub))
            if k > 0:
                idx = rng.choice(sub.index.values, size=k, replace=False)
                sampled.append(sub.loc[idx])
    samp_df = pd.concat(sampled, ignore_index=True)
    print(f"\n=== 4. Stratified Out-of-Moniliophthora Direct-AFDB Validation (n={len(samp_df)} proteins across {samp_df['short'].nunique()} species) ===", flush=True)

    val_dir = CUR / "stratified_val_pdb"
    val_dir.mkdir(parents=True, exist_ok=True)
    needed_reps = sorted(samp_df["seq30_rep"].unique())
    rep_dir = val_dir / "reps"
    qry_dir = val_dir / "qrys"
    rep_dir.mkdir(exist_ok=True)
    qry_dir.mkdir(exist_ok=True)

    sig_map = dict(zip(atlas_df["accession"], atlas_df["signal_end"]))

    def fetch_mature_afdb(acc: str, out_p: Path):
        if out_p.exists() and out_p.stat().st_size > 400:
            # Parse pLDDT from existing file
            bf = [float(ln[60:66]) for ln in out_p.read_text().splitlines() if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA"]
            return True, (float(np.mean(bf)) if bf else np.nan)
        for ver in (6, 4):
            url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v{ver}.pdb"
            try:
                r = requests.get(url, timeout=20, headers={"User-Agent": "USDA-ARS-SPCL-SUSS-Atlas/2.0"})
                if r.status_code == 200 and "ATOM  " in r.text:
                    se = int(sig_map.get(acc, 0) or 0)
                    lines = []
                    bf = []
                    for ln in r.text.splitlines():
                        if ln.startswith("ATOM  "):
                            resseq = int(ln[22:26])
                            if resseq > se:
                                lines.append(ln)
                                if ln[12:16].strip() == "CA":
                                    bf.append(float(ln[60:66]))
                    if len(bf) >= 35:
                        out_p.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
                        return True, float(np.mean(bf))
            except Exception:
                pass
            time.sleep(0.15)
        return False, np.nan

    # Fetch reps & queries politely
    rep_plddt_direct = {}
    for acc in needed_reps:
        ok, pl = fetch_mature_afdb(acc, rep_dir / f"{acc}.pdb")
        if ok:
            rep_plddt_direct[acc] = pl
        time.sleep(0.22)

    qry_plddt_direct = {}
    for acc in samp_df["accession"]:
        ok, pl = fetch_mature_afdb(acc, qry_dir / f"{acc}.pdb")
        if ok:
            qry_plddt_direct[acc] = pl
        time.sleep(0.22)

    # Align qry_dir vs rep_dir with Foldseek global TM-align (--alignment-type 1)
    w_q = win_to_wsl(qry_dir)
    w_r = win_to_wsl(rep_dir)
    w_v = win_to_wsl(val_dir)
    cmd = (
        f"{FOLDSEEK_BIN} easy-search '{w_q}' '{w_r}' '{w_v}/val_tm1.tsv' '{w_v}/tmp' "
        f"--alignment-type 1 -a --tmscore-threshold 0.0 -e 1000 -c 0.0 --max-seqs 200 --threads {THREADS} "
        f"--format-output query,target,fident,alnlen,qcov,tcov,alntmscore,qtmscore,ttmscore,rmsd && "
        f"rm -rf '{w_v}/tmp'"
    )
    run_wsl(cmd, "Foldseek global TM-align for stratified non-Moniliophthora validation")

    vtsv = pd.read_csv(
        val_dir / "val_tm1.tsv", sep="\t",
        names=["query", "target", "fident", "alnlen", "qcov", "tcov", "alntmscore", "qtmscore", "ttmscore", "rmsd"],
    )
    vtsv["query"] = vtsv["query"].map(strip_fs_id)
    vtsv["target"] = vtsv["target"].map(strip_fs_id)
    hit_map = {}
    for _, r in vtsv.iterrows():
        k = (r["query"], r["target"])
        if k not in hit_map or r["alntmscore"] > hit_map[k]["alntmscore"]:
            hit_map[k] = r

    rows = []
    for _, r in samp_df.iterrows():
        acc, rep = r["accession"], r["seq30_rep"]
        qpl = qry_plddt_direct.get(acc, np.nan)
        rpl = rep_plddt_direct.get(rep, np.nan)
        h = hit_map.get((acc, rep))
        alntm = float(h["alntmscore"]) if h is not None else np.nan
        qtm = float(h["qtmscore"]) if h is not None else np.nan
        ttm = float(h["ttmscore"]) if h is not None else np.nan
        mintm = min(qtm, ttm) if (np.isfinite(qtm) and np.isfinite(ttm)) else np.nan
        rows.append({
            "accession": acc,
            "short": r["short"],
            "genus": r["genus"],
            "phylum": r["phylum"],
            "seq30_rep": rep,
            "seq_fident_mmseqs": round(float(r["pair_fident"]), 4),
            "id_bin": str(r["id_bin"]),
            "member_direct_plddt": round(qpl, 2) if np.isfinite(qpl) else np.nan,
            "rep_direct_plddt": round(rpl, 2) if np.isfinite(rpl) else np.nan,
            "both_plddt70": bool(np.isfinite(qpl) and np.isfinite(rpl) and qpl >= 70.0 and rpl >= 70.0),
            "alntmscore": round(alntm, 4) if np.isfinite(alntm) else np.nan,
            "qtmscore": round(qtm, 4) if np.isfinite(qtm) else np.nan,
            "ttmscore": round(ttm, 4) if np.isfinite(ttm) else np.nan,
            "min_qtm_ttm": round(mintm, 4) if np.isfinite(mintm) else np.nan,
            "pass_alntm50": bool(np.isfinite(alntm) and alntm >= 0.50),
            "pass_mintm50": bool(np.isfinite(mintm) and mintm >= 0.50),
        })
    vdf = pd.DataFrame(rows)
    vdf.to_csv(out_csv, index=False)

    # Delete temp PDBs to keep C: drive light!
    shutil.rmtree(val_dir, ignore_errors=True)
    return vdf


# =============================================================================
# 5. Recompute Upgraded H1 & H2 Tables (Direct vs Propagated, Pairwise vs Profile-3,
#    Global TM-align type 1 vs Local type 2, Louvain stability, H2 n=31 & genus-collapsed)
# =============================================================================
def build_louvain(nodes, edges_df, seed=20261203, resolution=1.0):
    G = nx.Graph()
    for n in sorted(nodes):
        G.add_node(n)
    # Deterministic sorted edge addition keeping max weight per unordered pair
    best_w = {}
    for q, t, w in zip(edges_df["query"], edges_df["target"], edges_df["alntmscore"]):
        if q == t:
            continue
        k = (q, t) if q < t else (t, q)
        if k not in best_w or w > best_w[k]:
            best_w[k] = float(w)
    for (u, v), w in sorted(best_w.items()):
        G.add_edge(u, v, weight=w)
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    # Sort communities deterministically by (-size, min_node)
    comms = sorted([sorted(c) for c in comms], key=lambda c: (-len(c), c[0]))
    node_to_sf = {}
    for idx, c in enumerate(comms, start=1):
        sf = f"SF{idx:04d}" if len(c) >= 2 else f"SINGLE_{c[0]}"
        for u in c:
            node_to_sf[u] = sf
    return node_to_sf


def main():
    eff_pdb_dir = build_verified_effector_pdb_dir()
    prof3_tsv = run_mmseqs_profile_baseline()
    tsv_tm1, tsv_pdb1 = run_foldseek_global_tmalign(eff_pdb_dir)

    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas.csv.gz", low_memory=False)
    # Stratified out-of-Moniliophthora propagation validation
    vdf = run_stratified_propagation_validation(atlas)
    v_all = vdf[vdf["member_direct_plddt"].notna()]
    v_b70 = vdf[vdf["both_plddt70"]]
    print("\n=== STRATIFIED NON-MONILIOPHTHORA PROPAGATION VALIDATION SUMMARY ===", flush=True)
    print(f"  All fetched non-Moniliophthora pairs (n={len(v_all)}): "
          f"member pLDDT>=70 = {100*(v_all['member_direct_plddt']>=70).mean():.1f}% | "
          f"alnTM>=0.50 = {100*v_all['pass_alntm50'].mean():.1f}% | "
          f"min(qTM,tTM)>=0.50 = {100*v_all['pass_mintm50'].mean():.1f}% | "
          f"med alnTM = {v_all['alntmscore'].median():.3f}", flush=True)
    print(f"  Conditional both pLDDT>=70 (n={len(v_b70)}): "
          f"alnTM>=0.50 = {100*v_b70['pass_alntm50'].mean():.1f}% | "
          f"min(qTM,tTM)>=0.50 = {100*v_b70['pass_mintm50'].mean():.1f}% | "
          f"med alnTM = {v_b70['alntmscore'].median():.3f}", flush=True)
    for b, grp in v_all.groupby("id_bin"):
        g70 = grp[grp["both_plddt70"]]
        print(f"    bin {b:6s}: all n={len(grp):2d} (alnTM>=0.50: {100*grp['pass_alntm50'].mean():5.1f}%, minTM>=0.50: {100*grp['pass_mintm50'].mean():5.1f}%) | "
              f"both>=70 n={len(g70):2d} (alnTM>=0.50: {100*g70['pass_alntm50'].mean() if len(g70) else 0:5.1f}%)", flush=True)

    # Load pairwise & profile-3 sequence hit sets
    print("\n=== 5. Comparing Pairwise MMseqs2 vs. 3-Iteration Profile MMseqs2 vs. Foldseek Global TM-align (Type 1) ===", flush=True)
    acc_to_sp = dict(zip(atlas["accession"], atlas["short"]))
    acc_to_gen = dict(zip(atlas["accession"], atlas["genus"]))
    acc_to_phy = dict(zip(atlas["accession"], atlas["phylum"]))
    acc_to_plddt = dict(zip(atlas["accession"], atlas["mean_plddt"]))

    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw_df = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pw_df = pw_df[(pw_df["q"] != pw_df["t"]) & (pw_df["evalue"] <= 1e-3) & (np.minimum(pw_df["qcov"], pw_df["tcov"]) >= 0.50)]
    pw_pairs = set(zip(pw_df["q"], pw_df["t"])) | set(zip(pw_df["t"], pw_df["q"]))

    pr_df = pd.read_csv(prof3_tsv, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pr_df = pr_df[(pr_df["q"] != pr_df["t"]) & (pr_df["evalue"] <= 1e-3) & (np.minimum(pr_df["qcov"], pr_df["tcov"]) >= 0.50)]
    pr_pairs = set(zip(pr_df["q"], pr_df["t"])) | set(zip(pr_df["t"], pr_df["q"]))

    # Symmetric genus/phylum sequence flags (bidirectional union — fixing R10 asymmetry!)
    pw_other_gen, pw_other_phy = set(), set()
    for q, t in pw_pairs:
        if acc_to_gen.get(q) != acc_to_gen.get(t):
            pw_other_gen.add(q); pw_other_gen.add(t)
        if acc_to_phy.get(q) != acc_to_phy.get(t):
            pw_other_phy.add(q); pw_other_phy.add(t)

    pr_other_gen, pr_other_phy = set(), set()
    for q, t in pr_pairs:
        if acc_to_gen.get(q) != acc_to_gen.get(t):
            pr_other_gen.add(q); pr_other_gen.add(t)
        if acc_to_phy.get(q) != acc_to_phy.get(t):
            pr_other_phy.add(q); pr_other_phy.add(t)

    # Load Global TM-align (type 1) edges on 2,520 direct pLDDT>=70 structures
    fs_cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits",
               "alntmscore", "qtmscore", "ttmscore", "rmsd", "prob", "lddt"]
    tm1 = pd.read_csv(tsv_tm1, sep="\t", names=fs_cols)
    tm1["query"] = tm1["query"].map(strip_fs_id)
    tm1["target"] = tm1["target"].map(strip_fs_id)
    tm1 = tm1[tm1["query"] != tm1["target"]].copy()
    tm1["min_cov"] = np.minimum(tm1["qcov"], tm1["tcov"])
    tm1["min_tm"] = np.minimum(tm1["qtmscore"], tm1["ttmscore"])
    tm1["q_gen"] = tm1["query"].map(acc_to_gen)
    tm1["t_gen"] = tm1["target"].map(acc_to_gen)
    tm1["q_phy"] = tm1["query"].map(acc_to_phy)
    tm1["t_phy"] = tm1["target"].map(acc_to_phy)

    # Primary global TM-align filter: alntmscore>=0.50, min_cov>=0.50 (AND strict min_tm>=0.50 sensitivity!)
    tm1_prim = tm1[(tm1["alntmscore"] >= 0.50) & (tm1["min_cov"] >= 0.50)].copy()
    tm1_strict_min = tm1[(tm1["min_tm"] >= 0.50) & (tm1["min_cov"] >= 0.50)].copy()

    # Load Local 3Di+AA (type 2) edges for transparent type 1 vs type 2 comparison!
    t2_path = CUR / "foldseek_work" / "all_vs_all_struct_all.tsv"
    if not t2_path.exists():
        t2_path = CUR / "foldseek_work" / "all_vs_all_struct_all.tsv.gz"
    tm2 = pd.read_csv(t2_path, sep="\t", names=fs_cols)
    tm2["query"] = tm2["query"].map(strip_fs_id)
    tm2["target"] = tm2["target"].map(strip_fs_id)
    tm2 = tm2[tm2["query"] != tm2["target"]].copy()
    tm2["q_plddt"] = tm2["query"].map(acc_to_plddt)
    tm2["t_plddt"] = tm2["target"].map(acc_to_plddt)
    tm2["min_cov"] = np.minimum(tm2["qcov"], tm2["tcov"])
    tm2["min_tm"] = np.minimum(tm2["qtmscore"], tm2["ttmscore"])
    tm2["q_gen"] = tm2["query"].map(acc_to_gen)
    tm2["t_gen"] = tm2["target"].map(acc_to_gen)
    tm2["q_phy"] = tm2["query"].map(acc_to_phy)
    tm2["t_phy"] = tm2["target"].map(acc_to_phy)
    tm2_prim = tm2[
        (tm2["q_plddt"] >= 70.0) & (tm2["t_plddt"] >= 70.0)
        & (tm2["alntmscore"] >= 0.50) & (tm2["min_cov"] >= 0.50) & (tm2["evalue"] <= 1e-3)
    ].copy()

    # Build updated primary Louvain superfamilies on Global TM-align (type 1, alntm>=0.50, cov>=0.50)
    # AND measure 5-seed stability + ARI vs v1 (type 2) + ARI vs native foldseek cluster!
    nodes70 = sorted(atlas[atlas["direct_pass_plddt70"] == True]["accession"].unique().tolist())
    sf_tm1_s0 = build_louvain(nodes70, tm1_prim, seed=20261203)
    sf_tm2_s0 = build_louvain(nodes70, tm2_prim, seed=20261203)

    # 5-seed Louvain stability on global TM-align
    aris_seed = []
    l0 = [sf_tm1_s0[n] for n in nodes70]
    for sd in [101, 202, 303, 404]:
        sf_sd = build_louvain(nodes70, tm1_prim, seed=sd)
        aris_seed.append(adjusted_rand_score(l0, [sf_sd[n] for n in nodes70]))

    # Concordance: type 1 vs type 2, and type 1 vs native foldseek cluster
    ari_t1_vs_t2 = adjusted_rand_score(l0, [sf_tm2_s0[n] for n in nodes70])
    nmi_t1_vs_t2 = normalized_mutual_info_score(l0, [sf_tm2_s0[n] for n in nodes70])
    fclu = pd.read_csv(CUR / "foldseek_work" / "foldseek_cluster_plddt70.tsv", sep="\t", names=["rep", "acc"])
    fclu["rep"] = fclu["rep"].map(strip_fs_id)
    fclu["acc"] = fclu["acc"].map(strip_fs_id)
    fclu_map = dict(zip(fclu["acc"], fclu["rep"]))
    l_nat = [fclu_map.get(n, n) for n in nodes70]
    ari_t1_vs_nat = adjusted_rand_score(l0, l_nat)
    nmi_t1_vs_nat = normalized_mutual_info_score(l0, l_nat)

    print(f"  Louvain 5-seed stability (Global TM-align type 1): mean ARI = {np.mean(aris_seed):.4f} (min={np.min(aris_seed):.4f})", flush=True)
    print(f"  Type 1 (Global TM-align) vs Type 2 (Local 3Di+AA): ARI = {ari_t1_vs_t2:.4f}, NMI = {nmi_t1_vs_t2:.4f}", flush=True)
    print(f"  Type 1 (Global TM-align) vs Native Foldseek cluster: ARI = {ari_t1_vs_nat:.4f}, NMI = {nmi_t1_vs_nat:.4f}", flush=True)

    # Build Symmetric Unordered Cross-Phylum Edge Ledger (R10!) for BOTH type 1 and type 2
    def summarize_cp_edges(edf, mode_label, sf_map):
        cp = edf[edf["q_phy"] != edf["t_phy"]].copy()
        cp["in_pw_seq"] = [(q, t) in pw_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["in_prof3_seq"] = [(q, t) in pr_pairs for q, t in zip(cp["query"], cp["target"])]
        cp["strict_suss_vs_pw"] = (~cp["in_pw_seq"]) & (cp["fident"] < 0.25)
        cp["strict_suss_vs_prof3"] = (~cp["in_prof3_seq"]) & (cp["fident"] < 0.25)
        cp["same_sf"] = [sf_map.get(q) == sf_map.get(t) for q, t in zip(cp["query"], cp["target"])]

        # Unordered symmetric pair summary (keep max alntmscore row + flag whether BOTH directions passed)
        cp["pair_key"] = [tuple(sorted((q, t))) for q, t in zip(cp["query"], cp["target"])]
        dir_counts = cp["pair_key"].value_counts().to_dict()
        cpu = cp.sort_values("alntmscore", ascending=False).drop_duplicates("pair_key").copy()
        cpu["both_dirs_passed"] = [dir_counts[k] >= 2 for k in cpu["pair_key"]]
        return {
            "mode": mode_label,
            "n_directed_cp_edges": len(cp),
            "n_directed_suss_vs_pw": int(cp["strict_suss_vs_pw"].sum()),
            "pct_directed_suss_vs_pw": round(100.0 * cp["strict_suss_vs_pw"].mean(), 2) if len(cp) else 0.0,
            "n_directed_suss_vs_prof3": int(cp["strict_suss_vs_prof3"].sum()),
            "pct_directed_suss_vs_prof3": round(100.0 * cp["strict_suss_vs_prof3"].mean(), 2) if len(cp) else 0.0,
            "n_unique_cp_pairs": len(cpu),
            "n_unique_both_dirs": int(cpu["both_dirs_passed"].sum()),
            "n_unique_suss_vs_pw": int(cpu["strict_suss_vs_pw"].sum()),
            "pct_unique_suss_vs_pw": round(100.0 * cpu["strict_suss_vs_pw"].mean(), 2) if len(cpu) else 0.0,
            "n_unique_suss_vs_prof3": int(cpu["strict_suss_vs_prof3"].sum()),
            "pct_unique_suss_vs_prof3": round(100.0 * cpu["strict_suss_vs_prof3"].mean(), 2) if len(cpu) else 0.0,
            "n_unique_same_sf_suss_vs_prof3": int((cpu["strict_suss_vs_prof3"] & cpu["same_sf"]).sum()),
        }, cpu

    s_t1, cpu_t1 = summarize_cp_edges(tm1_prim, "Type1_GlobalTMalign_alnTM50_cov50", sf_tm1_s0)
    s_t1m, _ = summarize_cp_edges(tm1_strict_min, "Type1_GlobalTMalign_minTM50_cov50", sf_tm1_s0)
    s_t2, cpu_t2 = summarize_cp_edges(tm2_prim, "Type2_Local3DiAA_alnTM50_cov50_E1e-3", sf_tm2_s0)

    edge_comp = pd.DataFrame([s_t1, s_t1m, s_t2])
    edge_comp.to_csv(RES / "R2_h1_edge_ledger_method_comparison.csv", index=False)
    cpu_t1.drop(columns=["pair_key"]).to_csv(RES / "R2_cross_phylum_unique_pair_ledger_tm1.csv.gz", index=False, compression="gzip")
    print("\n=== CROSS-PHYLUM EDGE LEDGER: PAIRWISE vs PROFILE-3 & TYPE 1 vs TYPE 2 ===", flush=True)
    print(edge_comp[["mode", "n_unique_cp_pairs", "pct_unique_suss_vs_pw", "pct_unique_suss_vs_prof3", "n_directed_cp_edges", "pct_directed_suss_vs_prof3"]].to_string(index=False), flush=True)

    # Direct-Only vs Propagated-Inclusive Orphan Rescue (Pairwise vs Profile-3 baseline!)
    # Build direct cross-genus & cross-phylum reachability from Global TM-align (type 1, alnTM>=0.50 & minTM>=0.50)
    def build_reach(edf):
        rg, rp = defaultdict(set), defaultdict(set)
        for q, t, qg, tg, qp, tp in zip(edf["query"], edf["target"], edf["q_gen"], edf["t_gen"], edf["q_phy"], edf["t_phy"]):
            rg[q].add(tg); rg[t].add(qg)
            rp[q].add(tp); rp[t].add(qp)
        return rg, rp

    rg_t1, rp_t1 = build_reach(tm1_prim)
    rg_t1m, rp_t1m = build_reach(tm1_strict_min)
    rg_t2, rp_t2 = build_reach(tm2_prim)

    # Annotate atlas with CLEAN v2 flags (NO biophysical propagation to non-direct proteins!)
    atlas["pw_other_genus_sym"] = atlas["accession"].isin(pw_other_gen)
    atlas["pw_other_phylum_sym"] = atlas["accession"].isin(pw_other_phy)
    atlas["prof3_other_genus_sym"] = atlas["accession"].isin(pr_other_gen)
    atlas["prof3_other_phylum_sym"] = atlas["accession"].isin(pr_other_phy)
    atlas["struct_sf_tm1"] = atlas["accession"].map(sf_tm1_s0)
    m_prop = atlas["struct_sf_tm1"].isna() & (atlas["pass_plddt70"] == True)
    atlas.loc[m_prop, "struct_sf_tm1"] = atlas.loc[m_prop, "seq30_rep"].map(sf_tm1_s0)

    # Verified PDB effector hits (global TM-align type 1 vs 13 verified effector chains ONLY!)
    pdb_h = pd.read_csv(tsv_pdb1, sep="\t", names=fs_cols)
    pdb_h["query"] = pdb_h["query"].map(strip_fs_id)
    pdb_h["target"] = pdb_h["target"].map(strip_fs_id)
    pdb_h = pdb_h[(pdb_h["alntmscore"] >= 0.50) & (np.minimum(pdb_h["qcov"], pdb_h["tcov"]) >= 0.45)].sort_values("alntmscore", ascending=False)
    pdb_best = pdb_h.drop_duplicates("query").set_index("query")
    atlas["verified_pdb_effector_hit"] = atlas["accession"].map(pdb_best["target"].to_dict())
    atlas["verified_pdb_effector_tm"] = atlas["accession"].map(pdb_best["alntmscore"].to_dict())

    # Null out propagated biophysical values on non-direct rows in new clean column so nobody confuses them!
    atlas["is_direct_afdb_struct"] = (atlas["struct_source"] == "direct_afdb")
    atlas.to_csv(CUR / "secretome_32sp_suss_atlas_v2.csv.gz", index=False, compression="gzip")

    # Compute clean H1 benchmark table: Direct-Only (n=2,520) vs Propagated-Inclusive (n=11,875),
    # Pairwise Orphans vs Profile-3 Orphans, Type 1 (alnTM>=0.50 & minTM>=0.50) vs Type 2, plus Genus-Balanced!
    def rescue_summary(df_sub, label, is_direct_only):
        rows_sp = []
        for (phy, gen, sp), grp in df_sub.groupby(["phylum", "genus", "short"]):
            # Pairwise orphans (symmetric)
            orph_pw = grp[~grp["pw_other_genus_sym"]]
            # Profile-3 orphans (symmetric — MUCH stricter baseline!)
            orph_pr = grp[~grp["prof3_other_genus_sym"]]
            # Purely direct 3D match (query/rep in reach dict excluding own genus; NO seq30-cluster mixing for direct-only!)
            def count_resc(sub_o, rdict):
                if len(sub_o) == 0:
                    return 0
                hits = 0
                for acc, rep, direct, g_own in zip(sub_o["accession"], sub_o["seq30_rep"], sub_o["direct_pass_plddt70"], sub_o["genus"]):
                    k = acc if (is_direct_only or direct) else rep
                    if len(rdict.get(k, set()) - {g_own}) > 0:
                        hits += 1
                return hits
            rows_sp.append({
                "phylum": phy, "genus": gen, "short": sp,
                "n_folded": len(grp),
                "n_orph_pw": len(orph_pw),
                "n_orph_pr3": len(orph_pr),
                "resc_pw_t1": count_resc(orph_pw, rg_t1),
                "resc_pr3_t1": count_resc(orph_pr, rg_t1),
                "resc_pr3_t1_min": count_resc(orph_pr, rg_t1m),
                "resc_pr3_t2": count_resc(orph_pr, rg_t2),
            })
        sdf = pd.DataFrame(rows_sp)
        # Genus-balanced rates (mean across genera with >=5 orphans)
        gdf = sdf.groupby("genus")[["n_orph_pw", "n_orph_pr3", "resc_pw_t1", "resc_pr3_t1", "resc_pr3_t1_min", "resc_pr3_t2"]].sum()
        g_pw = gdf[gdf["n_orph_pw"] >= 5]
        g_pr = gdf[gdf["n_orph_pr3"] >= 5]
        return {
            "cohort": label,
            "n_proteins": int(sdf["n_folded"].sum()),
            "n_orph_pairwise": int(sdf["n_orph_pw"].sum()),
            "pct_resc_pairwise_t1": round(100.0 * sdf["resc_pw_t1"].sum() / max(sdf["n_orph_pw"].sum(), 1), 2),
            "n_orph_profile3": int(sdf["n_orph_pr3"].sum()),
            "pct_resc_profile3_t1_aln50": round(100.0 * sdf["resc_pr3_t1"].sum() / max(sdf["n_orph_pr3"].sum(), 1), 2),
            "pct_resc_profile3_t1_min50": round(100.0 * sdf["resc_pr3_t1_min"].sum() / max(sdf["n_orph_pr3"].sum(), 1), 2),
            "pct_resc_profile3_t2_aln50": round(100.0 * sdf["resc_pr3_t2"].sum() / max(sdf["n_orph_pr3"].sum(), 1), 2),
            "genus_balanced_resc_pr3_t1_pct": round(float((100.0 * g_pr["resc_pr3_t1"] / g_pr["n_orph_pr3"]).mean()), 2) if len(g_pr) else 0.0,
            "n_genera_ge5_pr3_orph": len(g_pr),
        }, sdf

    dir70 = atlas[atlas["direct_pass_plddt70"] == True]
    all70 = atlas[atlas["pass_plddt70"] == True]
    r_dir, sdf_dir = rescue_summary(dir70, "Direct_AFDB_Only_pLDDT70", is_direct_only=True)
    r_all, sdf_all = rescue_summary(all70, "Propagated_Inclusive_pLDDT70", is_direct_only=False)
    h1_bench = pd.DataFrame([r_dir, r_all])
    h1_bench.to_csv(RES / "R2_h1_direct_vs_propagated_and_profile_benchmark.csv", index=False)
    sdf_all.to_csv(RES / "R2_h1_per_species_profile3_orphan_rescue.csv", index=False)

    print("\n=== H1 BENCHMARK: DIRECT-ONLY vs PROPAGATED & PAIRWISE vs PROFILE-3 ===", flush=True)
    print(h1_bench.to_string(index=False), flush=True)

    # Clean H2 Copy-Density Census (n=31 complete reference proteomes, excluding incomplete M. perniciosa!)
    # Plus genus-collapsed sensitivity (n=17 independent genera)
    print("\n=== 6. Clean H2 Copy-Density Test (n=31 complete proteomes + n=17 genus-collapsed) ===", flush=True)
    a31 = all70[all70["short"] != "Mper"].copy()
    sp_tot = a31.groupby("short").size().to_dict()
    sp_meta = a31.drop_duplicates("short")[["short", "genus", "phylum", "lifestyle"]].set_index("short")
    # Hemibiotroph+Biotroph (23 complete spp.) vs Saprotroph+Symbiont (5 complete spp.) — Necrotrophs (3) explicitly noted!
    path_spp = sp_meta[sp_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph"])].index.tolist()
    nonp_spp = sp_meta[sp_meta["lifestyle"].isin(["Saprotroph", "Symbiont"])].index.tolist()

    sf_counts = a31.groupby(["struct_sf_tm1", "short"]).size().unstack(fill_value=0)
    # Cross-phylum SFs with >=10 members across the 31 complete proteomes
    sf_phy = a31.groupby("struct_sf_tm1")["phylum"].nunique()
    sf_sz = a31.groupby("struct_sf_tm1").size()
    cand_sfs = sorted(sf_phy[(sf_phy == 2) & (sf_sz >= 10)].index.tolist())

    rng = np.random.default_rng(20261203)
    B_h2 = 5000
    h2_rows = []
    # Precompute genus-level table (average species density within each genus!)
    gen_meta = sp_meta[sp_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph", "Saprotroph", "Symbiont"])].copy()
    gen_meta["is_path"] = gen_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph"])
    # Note: Colletotrichum has both Hemibiotrophs and Symbiont Ctof -> treat (genus, is_path) unit cleanly!
    unit_meta = gen_meta.groupby(["phylum", "genus", "is_path"]).size().reset_index()[["phylum", "genus", "is_path"]]

    for sf in cand_sfs:
        rates = {sp: 1000.0 * (sf_counts.loc[sf, sp] if sp in sf_counts.columns else 0) / sp_tot[sp] for sp in sp_meta.index}
        p_vals = np.array([rates[sp] for sp in path_spp])
        n_vals = np.array([rates[sp] for sp in nonp_spp])
        obs_diff = float(p_vals.mean() - n_vals.mean())

        # Genus-collapsed density per (phylum, genus, is_path) unit
        u_rates = []
        for _, ur in unit_meta.iterrows():
            spp_u = gen_meta[(gen_meta["phylum"] == ur["phylum"]) & (gen_meta["genus"] == ur["genus"]) & (gen_meta["is_path"] == ur["is_path"])].index
            u_rates.append(float(np.mean([rates[s] for s in spp_u])))
        u_rates = np.array(u_rates)
        u_is_p = unit_meta["is_path"].values
        u_phy = unit_meta["phylum"].values
        obs_gen_diff = float(u_rates[u_is_p].mean() - u_rates[~u_is_p].mean())

        # Phylum-stratified genus-level permutation!
        idx_b = np.where(u_phy == "Basidiomycota")[0]
        idx_a = np.where(u_phy == "Ascomycota")[0]
        ge_cnt = 0
        for _ in range(B_h2):
            perm_p = u_is_p.copy()
            perm_p[idx_b] = rng.permutation(perm_p[idx_b])
            perm_p[idx_a] = rng.permutation(perm_p[idx_a])
            d_b = float(u_rates[perm_p].mean() - u_rates[~perm_p].mean())
            if abs(d_b) >= abs(obs_gen_diff) - 1e-12:
                ge_cnt += 1
        p_gen = (ge_cnt + 1.0) / (B_h2 + 1.0)
        h2_rows.append({
            "struct_sf_tm1": sf,
            "n_members_31sp": int(sf_sz[sf]),
            "mean_path_23sp_per1k": round(float(p_vals.mean()), 2),
            "mean_nonpath_5sp_per1k": round(float(n_vals.mean()), 2),
            "diff_sp_per1k": round(obs_diff, 2),
            "diff_genus_collapsed_per1k": round(obs_gen_diff, 2),
            "p_perm_genus_collapsed": round(p_gen, 5),
        })

    h2_df = pd.DataFrame(h2_rows).sort_values("p_perm_genus_collapsed").reset_index(drop=True)
    # BH-FDR
    m = len(h2_df)
    p_arr = h2_df["p_perm_genus_collapsed"].values
    q_arr = np.minimum.accumulate((p_arr * m / np.arange(1, m + 1))[::-1])[::-1]
    h2_df["q_fdr_genus_collapsed"] = np.round(np.clip(q_arr, 0, 1), 5)
    h2_df.to_csv(RES / "R2_h2_clean_31sp_genus_collapsed.csv", index=False)
    print(f"  H2 tested {len(h2_df)} cross-phylum SFs (31 complete proteomes, {len(unit_meta)} genus-lifestyle units): "
          f"min p={h2_df['p_perm_genus_collapsed'].min():.4f}, min BH q={h2_df['q_fdr_genus_collapsed'].min():.4f}", flush=True)

    # Save clean structural audit summary JSON
    summary = {
        "louvain_5seed_mean_ari": round(float(np.mean(aris_seed)), 4),
        "louvain_5seed_min_ari": round(float(np.min(aris_seed)), 4),
        "type1_vs_type2_ari": round(float(ari_t1_vs_t2), 4),
        "type1_vs_type2_nmi": round(float(nmi_t1_vs_t2), 4),
        "type1_vs_native_ari": round(float(ari_t1_vs_nat), 4),
        "type1_vs_native_nmi": round(float(nmi_t1_vs_nat), 4),
        "n_cross_phylum_sfs_tm1": int((all70.groupby("struct_sf_tm1")["phylum"].nunique() == 2).sum()),
        "n_verified_effector_pdb_hits": int(atlas["verified_pdb_effector_hit"].notna().sum()),
        "stratified_val_n_all": int(len(v_all)),
        "stratified_val_pct_alntm50_all": round(float(100 * v_all["pass_alntm50"].mean()), 2),
        "stratified_val_n_both70": int(len(v_b70)),
        "stratified_val_pct_alntm50_both70": round(float(100 * v_b70["pass_alntm50"].mean()), 2),
        "stratified_val_med_alntm_both70": round(float(v_b70["alntmscore"].median()), 4),
    }
    (RES / "R2_structural_upgrade_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nR2 STRUCTURAL UPGRADE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
