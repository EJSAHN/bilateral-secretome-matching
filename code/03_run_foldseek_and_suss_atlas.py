"""Step 03: All-vs-all local WSL Foldseek (--alignment-type 2 TM-align) structural clustering,
MMseqs2 vs Foldseek orphan rescue benchmark (H1), cross-phylum SUSS superfamily atlas,
intra-seq30 structural fidelity validation, and lifestyle fold-expansion testing (H2).
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def strip_fs_id(s: str) -> str:
    s = str(s).strip()
    for suf in (".pdb.gz", ".pdb", ".cif.gz", ".cif"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    return s


def run_wsl_foldseek_searches(fs_dir: Path, out_dir: Path) -> tuple[Path, Path, Path]:
    wsl_fs = "./data_curated/foldseek_db"
    wsl_out = "./data_curated/foldseek_work"
    wsl_pdb = "./data_curated/pdb_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    tsv_all = out_dir / "all_vs_all_struct_all.tsv"
    tsv_pdb = out_dir / "struct_vs_pdb_benchmarks.tsv"
    tsv_clu = out_dir / "foldseek_cluster_plddt70.tsv"

    fmt = "query,target,fident,alnlen,qcov,tcov,evalue,bits,alntmscore,qtmscore,ttmscore,rmsd,prob,lddt"

    if not tsv_all.exists() or tsv_all.stat().st_size == 0:
        print("Running WSL Foldseek all-vs-all (--alignment-type 2 TM-align, -a, -s 7.5, -e 1e-2) on ALL direct AFDB structures...", flush=True)
        cmd1 = (
            f"rm -rf /tmp/fs_res_all* /tmp/fs_tmp_all && "
            f"foldseek search '{wsl_fs}/secretome_all_db' '{wsl_fs}/secretome_all_db' "
            f"'/tmp/fs_res_all' '/tmp/fs_tmp_all' --alignment-type 2 -a -s 7.5 -e 1e-2 --max-seqs 500 "
            f"-c 0.40 --cov-mode 0 --threads 6 -v 1 && "
            f"foldseek convertalis '{wsl_fs}/secretome_all_db' '{wsl_fs}/secretome_all_db' "
            f"'/tmp/fs_res_all' '{wsl_out}/all_vs_all_struct_all.tsv' --format-output '{fmt}' --threads 6 -v 1 && "
            f"rm -rf /tmp/fs_res_all* /tmp/fs_tmp_all"
        )
        p1 = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", cmd1], capture_output=True, text=True)
        if p1.returncode != 0:
            raise RuntimeError(f"Foldseek all-vs-all failed:\n{p1.stderr[-1500:]}")
        print(f"  -> Saved {tsv_all.name} ({tsv_all.stat().st_size/1e6:.2f} MB)", flush=True)

    if not tsv_pdb.exists() or tsv_pdb.stat().st_size == 0:
        print("Running WSL Foldseek search against experimental PDB fungal effector benchmarks...", flush=True)
        cmd2 = (
            f"rm -rf /tmp/fs_pdb_bench_db* /tmp/fs_res_pdb* /tmp/fs_tmp_pdb && "
            f"foldseek createdb '{wsl_pdb}' '/tmp/fs_pdb_bench_db' --threads 4 -v 1 && "
            f"foldseek search '{wsl_fs}/secretome_all_db' '/tmp/fs_pdb_bench_db' "
            f"'/tmp/fs_res_pdb' '/tmp/fs_tmp_pdb' --alignment-type 2 -a -s 7.5 -e 1e-1 --max-seqs 20 --threads 6 -v 1 && "
            f"foldseek convertalis '{wsl_fs}/secretome_all_db' '/tmp/fs_pdb_bench_db' "
            f"'/tmp/fs_res_pdb' '{wsl_out}/struct_vs_pdb_benchmarks.tsv' --format-output '{fmt}' --threads 6 -v 1 && "
            f"rm -rf /tmp/fs_pdb_bench_db* /tmp/fs_res_pdb* /tmp/fs_tmp_pdb"
        )
        p2 = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", cmd2], capture_output=True, text=True)
        if p2.returncode != 0:
            raise RuntimeError(f"Foldseek PDB benchmark search failed:\n{p2.stderr[-1500:]}")
        print(f"  -> Saved {tsv_pdb.name} ({tsv_pdb.stat().st_size/1e6:.2f} MB)", flush=True)

    if not tsv_clu.exists() or tsv_clu.stat().st_size == 0:
        print("Running native Foldseek cluster on pLDDT>=70 DB (benchmarking native clustering vs graph communities)...", flush=True)
        cmd3 = (
            f"foldseek cluster '{wsl_fs}/secretome_plddt70_db' '/tmp/fs_clu70' '/tmp/fs_tmp_c' "
            f"--alignment-type 2 --tmscore-threshold 0.50 -c 0.50 --cov-mode 0 -e 1e-3 --threads 6 -v 1 && "
            f"foldseek createtsv '{wsl_fs}/secretome_plddt70_db' '{wsl_fs}/secretome_plddt70_db' "
            f"'/tmp/fs_clu70' '{wsl_out}/foldseek_cluster_plddt70.tsv' -v 1 && "
            f"rm -rf /tmp/fs_clu70* /tmp/fs_tmp_c"
        )
        p3 = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", cmd3], capture_output=True, text=True)
        if p3.returncode != 0:
            raise RuntimeError(f"Foldseek cluster failed:\n{p3.stderr[-1500:]}")
        print(f"  -> Saved {tsv_clu.name}", flush=True)

    return tsv_all, tsv_pdb, tsv_clu


def build_superfamilies(nodes: list[str], edges_df: pd.DataFrame, seed: int = 20261203) -> dict[str, str]:
    """Build structural superfamilies via connected components + Louvain community refinement
    on large components (>25 nodes) to avoid domain chaining while preserving true fold families.
    """
    G = nx.Graph()
    G.add_nodes_from(nodes)
    # Symmetrize: keep max alntmscore per unordered pair
    for q, t, tm in zip(edges_df["query"], edges_df["target"], edges_df["alntmscore"]):
        if q == t:
            continue
        if G.has_edge(q, t):
            if tm > G[q][t]["weight"]:
                G[q][t]["weight"] = float(tm)
        else:
            G.add_edge(q, t, weight=float(tm))

    communities = []
    for comp in nx.connected_components(G):
        if len(comp) == 1:
            communities.append(sorted(comp))
        elif len(comp) <= 30:
            communities.append(sorted(comp))
        else:
            subG = G.subgraph(comp)
            parts = nx.community.louvain_communities(subG, weight="weight", resolution=1.0, seed=seed)
            for p in parts:
                communities.append(sorted(p))

    # Sort deterministically by size desc then lexicographically by first member
    communities.sort(key=lambda c: (-len(c), c[0]))
    acc_to_sf = {}
    for idx, comm in enumerate(communities, start=1):
        sf_id = f"SF{idx:04d}"
        for acc in comm:
            acc_to_sf[acc] = sf_id
    return acc_to_sf


def main():
    meta = pd.read_csv(_env.DATA_CURATED / "secretome_32sp_with_afdb_metrics.csv.gz")
    meta["genus"] = meta["species"].str.split().str[0]
    acc_to_sp = dict(zip(meta["accession"], meta["short"]))
    acc_to_genus = dict(zip(meta["accession"], meta["genus"]))
    acc_to_phylum = dict(zip(meta["accession"], meta["phylum"]))
    acc_to_rep = dict(zip(meta["accession"], meta["seq30_rep"]))
    acc_to_plddt = dict(zip(meta["accession"], meta["mean_plddt"]))

    fs_dir = _env.DATA_CURATED / "foldseek_db"
    fs_work = _env.DATA_CURATED / "foldseek_work"
    tsv_all, tsv_pdb, tsv_clu = run_wsl_foldseek_searches(fs_dir, fs_work)

    # Load MMseqs2 ultra-sensitive all-vs-all sequence hits (-s 7.5, E<=1e-3, cov>=0.50)
    print("\nLoading MMseqs2 all-vs-all sequence homology graph...", flush=True)
    seq_cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    seq_df = pd.read_csv(_env.DATA_CURATED / "mmseqs_work" / "all_vs_all_seq.tsv", sep="\t", names=seq_cols)
    seq_df = seq_df[seq_df["query"] != seq_df["target"]].copy()
    seq_df["q_sp"] = seq_df["query"].map(acc_to_sp)
    seq_df["t_sp"] = seq_df["target"].map(acc_to_sp)
    seq_df["q_gen"] = seq_df["query"].map(acc_to_genus)
    seq_df["t_gen"] = seq_df["target"].map(acc_to_genus)
    seq_df["q_phy"] = seq_df["query"].map(acc_to_phylum)
    seq_df["t_phy"] = seq_df["target"].map(acc_to_phylum)

    # Sequence homology status for every protein in 32 species
    has_seq_other_sp = set(seq_df[seq_df["q_sp"] != seq_df["t_sp"]]["query"])
    has_seq_other_gen = set(seq_df[seq_df["q_gen"] != seq_df["t_gen"]]["query"])
    has_seq_other_phy = set(seq_df[seq_df["q_phy"] != seq_df["t_phy"]]["query"])

    # Also build pairwise sequence-hit set (unordered) for exact SUSS checking
    seq_pairs = set(zip(seq_df["query"], seq_df["target"])) | set(zip(seq_df["target"], seq_df["query"]))

    meta["seq_has_other_sp"] = meta["accession"].isin(has_seq_other_sp)
    meta["seq_has_other_genus"] = meta["accession"].isin(has_seq_other_gen)
    meta["seq_has_other_phylum"] = meta["accession"].isin(has_seq_other_phy)
    meta["is_species_seq_orphan"] = ~meta["seq_has_other_sp"]
    meta["is_genus_seq_orphan"] = ~meta["seq_has_other_genus"]
    meta["is_phylum_restricted_seq"] = ~meta["seq_has_other_phylum"]

    # Load Foldseek all-vs-all structural hits
    print("Loading Foldseek all-vs-all 3D structural alignments...", flush=True)
    fs_cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits", "alntmscore", "qtmscore", "ttmscore", "rmsd", "prob", "lddt"]
    fs_df = pd.read_csv(tsv_all, sep="\t", names=fs_cols)
    fs_df["query"] = fs_df["query"].map(strip_fs_id)
    fs_df["target"] = fs_df["target"].map(strip_fs_id)
    fs_df = fs_df[fs_df["query"] != fs_df["target"]].copy()
    fs_df["q_plddt"] = fs_df["query"].map(acc_to_plddt)
    fs_df["t_plddt"] = fs_df["target"].map(acc_to_plddt)
    fs_df["q_sp"] = fs_df["query"].map(acc_to_sp)
    fs_df["t_sp"] = fs_df["target"].map(acc_to_sp)
    fs_df["q_gen"] = fs_df["query"].map(acc_to_genus)
    fs_df["t_gen"] = fs_df["target"].map(acc_to_genus)
    fs_df["q_phy"] = fs_df["query"].map(acc_to_phylum)
    fs_df["t_phy"] = fs_df["target"].map(acc_to_phylum)
    fs_df["min_cov"] = np.minimum(fs_df["qcov"], fs_df["tcov"])

    # 1. Empirical intra-seq30 structural fidelity validation on unclustered Moniliophthora proteins!
    print("\n=== 1. Empirical Intra-seq30 Structural Fidelity Validation (M. roreri & M. perniciosa) ===", flush=True)
    m_nonrep = meta[(meta["short"].isin(["Mror", "Mper"])) & (~meta["is_seq30_rep"]) & (meta["direct_pass_plddt70"])]
    val_rows = []
    pair_tm = {}
    for q, t, tm, fid, ev in zip(fs_df["query"], fs_df["target"], fs_df["alntmscore"], fs_df["fident"], fs_df["evalue"]):
        k = (q, t)
        if k not in pair_tm or tm > pair_tm[k][0]:
            pair_tm[k] = (tm, fid, ev)
    for _, r in m_nonrep.iterrows():
        acc, rep = r["accession"], r["seq30_rep"]
        hit = pair_tm.get((acc, rep)) or pair_tm.get((rep, acc))
        val_rows.append({
            "accession": acc, "short": r["short"], "seq30_rep": rep,
            "mean_plddt": r["mean_plddt"], "rep_plddt": acc_to_plddt.get(rep, np.nan),
            "alntmscore": hit[0] if hit else np.nan,
            "fident": hit[1] if hit else np.nan,
            "matched_tm50": bool(hit and hit[0] >= 0.50),
        })
    vdf = pd.DataFrame(val_rows)
    vdf.to_csv(_env.RESULTS_DIR / "03_intra_seq30_structural_validation.csv", index=False)
    v_valid = vdf[vdf["rep_plddt"] >= 70.0]
    print(
        f"  Non-rep Moniliophthora proteins (both pLDDT>=70): n={len(v_valid)} | "
        f"TM>=0.50 agreement={100*v_valid['matched_tm50'].mean():.1f}% | "
        f"median TM-score={v_valid['alntmscore'].median():.3f} (IQR {v_valid['alntmscore'].quantile(0.25):.3f}-{v_valid['alntmscore'].quantile(0.75):.3f})",
        flush=True,
    )

    # 2. Primary Superfamily Clustering on pLDDT>=70 direct structures (TM>=0.50, min_cov>=0.50, E<=1e-3)
    print("\n=== 2. Building Primary 3D Structural Superfamilies (pLDDT>=70, TM>=0.50, cov>=0.50, E<=1e-3) ===", flush=True)
    nodes70 = sorted(meta[meta["direct_pass_plddt70"]]["accession"].tolist())
    edges70_primary = fs_df[
        (fs_df["q_plddt"] >= 70.0) & (fs_df["t_plddt"] >= 70.0)
        & (fs_df["alntmscore"] >= 0.50) & (fs_df["min_cov"] >= 0.50) & (fs_df["evalue"] <= 1e-3)
    ].copy()
    acc_to_sf = build_superfamilies(nodes70, edges70_primary, seed=20261203)

    # Assign SF to ALL 32-sp pLDDT>=70 proteins (direct first, else via seq30_rep)
    meta["struct_sf"] = meta["accession"].map(acc_to_sf)
    mask_prop_sf = meta["struct_sf"].isna() & meta["pass_plddt70"]
    meta.loc[mask_prop_sf, "struct_sf"] = meta.loc[mask_prop_sf, "seq30_rep"].map(acc_to_sf)

    # Also store native Foldseek cluster ID for sensitivity comparison
    fclu = pd.read_csv(tsv_clu, sep="\t", names=["fs_clu_rep", "acc"])
    fclu["fs_clu_rep"] = fclu["fs_clu_rep"].map(strip_fs_id)
    fclu["acc"] = fclu["acc"].map(strip_fs_id)
    fclu_map = dict(zip(fclu["acc"], fclu["fs_clu_rep"]))
    meta["foldseek_native_clu"] = meta["accession"].map(fclu_map)
    mask_prop_fc = meta["foldseek_native_clu"].isna() & meta["pass_plddt70"]
    meta.loc[mask_prop_fc, "foldseek_native_clu"] = meta.loc[mask_prop_fc, "seq30_rep"].map(fclu_map)

    # Propagate structural cross-genus / cross-phylum reachability from direct hits & seq30_rep
    # A protein has a cross-genus/cross-phylum 3D structural match if its own direct structure OR its seq30_rep
    # shares a Foldseek superfamily (or direct TM>=0.50 edge) with another genus / phylum!
    p70 = meta[meta["pass_plddt70"] & meta["struct_sf"].notna()].copy()
    sf_genera = p70.groupby("struct_sf")["genus"].nunique().to_dict()
    sf_phyla = p70.groupby("struct_sf")["phylum"].nunique().to_dict()
    sf_species = p70.groupby("struct_sf")["short"].nunique().to_dict()
    sf_sizes = p70.groupby("struct_sf")["accession"].count().to_dict()

    meta["sf_size"] = meta["struct_sf"].map(sf_sizes).fillna(0).astype(int)
    meta["sf_n_species"] = meta["struct_sf"].map(sf_species).fillna(0).astype(int)
    meta["sf_n_genera"] = meta["struct_sf"].map(sf_genera).fillna(0).astype(int)
    meta["sf_n_phyla"] = meta["struct_sf"].map(sf_phyla).fillna(0).astype(int)

    # Strict direct-edge structural rescue flags (no chaining!) on primary TM>=0.50
    dir_other_sp = set(edges70_primary[edges70_primary["q_sp"] != edges70_primary["t_sp"]]["query"]) | set(edges70_primary[edges70_primary["q_sp"] != edges70_primary["t_sp"]]["target"])
    dir_other_gen = set(edges70_primary[edges70_primary["q_gen"] != edges70_primary["t_gen"]]["query"]) | set(edges70_primary[edges70_primary["q_gen"] != edges70_primary["t_gen"]]["target"])
    dir_other_phy = set(edges70_primary[edges70_primary["q_phy"] != edges70_primary["t_phy"]]["query"]) | set(edges70_primary[edges70_primary["q_phy"] != edges70_primary["t_phy"]]["target"])

    # For seq30 members, inherit direct-edge reachability of rep (conservative: check actual genus/phylum in edges!)
    # Even cleaner: map rep -> set of matched genera/phyla in direct edges!
    rep_gen_hits = defaultdict(set)
    rep_phy_hits = defaultdict(set)
    for q, t, qg, tg, qp, tp in zip(
        edges70_primary["query"], edges70_primary["target"],
        edges70_primary["q_gen"], edges70_primary["t_gen"],
        edges70_primary["q_phy"], edges70_primary["t_phy"],
    ):
        rep_gen_hits[q].add(tg)
        rep_gen_hits[t].add(qg)
        rep_phy_hits[q].add(tp)
        rep_phy_hits[t].add(qp)
    # Also include own seq30 cluster genera/phyla
    s30_gen = meta.groupby("seq30_rep")["genus"].apply(set).to_dict()
    s30_phy = meta.groupby("seq30_rep")["phylum"].apply(set).to_dict()
    for rep, gs in s30_gen.items():
        rep_gen_hits[rep].update(gs)
    for rep, ps in s30_phy.items():
        rep_phy_hits[rep].update(ps)

    def has_direct_other_gen(row) -> bool:
        if not row["pass_plddt70"]:
            return False
        key = row["accession"] if row["direct_pass_plddt70"] else row["seq30_rep"]
        return len(rep_gen_hits.get(key, set()) - {row["genus"]}) > 0

    def has_direct_other_phy(row) -> bool:
        if not row["pass_plddt70"]:
            return False
        key = row["accession"] if row["direct_pass_plddt70"] else row["seq30_rep"]
        return len(rep_phy_hits.get(key, set()) - {row["phylum"]}) > 0

    meta["struct_direct_other_genus"] = meta.apply(has_direct_other_gen, axis=1)
    meta["struct_direct_other_phylum"] = meta.apply(has_direct_other_phy, axis=1)
    meta["struct_sf_other_genus"] = meta["sf_n_genera"] >= 2
    meta["struct_sf_other_phylum"] = meta["sf_n_phyla"] >= 2

    # 3. H1: Orphan Rescue Summary by Species & Phylum (Primary TM>=0.50 + Sensitivity Sweep!)
    print("\n=== 3. H1: MMseqs2 vs Foldseek Orphan Rescue Benchmark (pLDDT>=70) ===", flush=True)
    p70_all = meta[meta["pass_plddt70"]].copy()
    rescue_rows = []
    for sp, grp in p70_all.groupby("short", sort=False):
        n_tot = len(grp)
        gen_orph = grp[grp["is_genus_seq_orphan"]]
        phy_rest = grp[grp["is_phylum_restricted_seq"]]
        dark = grp[~grp["has_pfam_or_ipr"]]
        n_go = len(gen_orph)
        n_pr = len(phy_rest)
        n_dk = len(dark)
        rescue_rows.append({
            "phylum": grp["phylum"].iloc[0],
            "lifestyle": grp["lifestyle"].iloc[0],
            "short": sp,
            "species": grp["species"].iloc[0],
            "focal": bool(grp["focal"].iloc[0]),
            "n_folded_plddt70": n_tot,
            "n_genus_seq_orphans": n_go,
            "pct_genus_seq_orphans": round(100.0 * n_go / max(n_tot, 1), 2),
            "n_gen_orph_rescued_direct_genus": int(gen_orph["struct_direct_other_genus"].sum()),
            "pct_gen_orph_rescued_direct_genus": round(100.0 * gen_orph["struct_direct_other_genus"].mean(), 2) if n_go else 0.0,
            "n_gen_orph_rescued_sf_genus": int(gen_orph["struct_sf_other_genus"].sum()),
            "pct_gen_orph_rescued_sf_genus": round(100.0 * gen_orph["struct_sf_other_genus"].mean(), 2) if n_go else 0.0,
            "n_gen_orph_rescued_cross_phylum_direct": int(gen_orph["struct_direct_other_phylum"].sum()),
            "pct_gen_orph_rescued_cross_phylum_direct": round(100.0 * gen_orph["struct_direct_other_phylum"].mean(), 2) if n_go else 0.0,
            "n_phylum_restricted_seq": n_pr,
            "pct_phylum_restricted_seq": round(100.0 * n_pr / max(n_tot, 1), 2),
            "n_phy_rest_rescued_cross_phylum_direct": int(phy_rest["struct_direct_other_phylum"].sum()),
            "pct_phy_rest_rescued_cross_phylum_direct": round(100.0 * phy_rest["struct_direct_other_phylum"].mean(), 2) if n_pr else 0.0,
            "n_phy_rest_rescued_cross_phylum_sf": int(phy_rest["struct_sf_other_phylum"].sum()),
            "pct_phy_rest_rescued_cross_phylum_sf": round(100.0 * phy_rest["struct_sf_other_phylum"].mean(), 2) if n_pr else 0.0,
            "n_dark_matter": n_dk,
            "n_dark_rescued_cross_phylum_direct": int(dark["struct_direct_other_phylum"].sum()),
            "pct_dark_rescued_cross_phylum_direct": round(100.0 * dark["struct_direct_other_phylum"].mean(), 2) if n_dk else 0.0,
        })
    rdf = pd.DataFrame(rescue_rows)
    rdf.to_csv(_env.RESULTS_DIR / "03_h1_orphan_rescue_by_species.csv", index=False)

    for sc in ["Mror", "Mper", "Csub", "Ckah", "Cgra", "Chig", "Ctof", "Pory", "Umay", "Abis", "Ncra"]:
        r = rdf[rdf["short"] == sc]
        if len(r):
            r = r.iloc[0]
            print(
                f"  {sc:5s} ({r['phylum'][:5]}|{r['lifestyle'][:7]:7s}) | folded={r['n_folded_plddt70']:3d} | "
                f"GenOrph={r['n_genus_seq_orphans']:3d} ({r['pct_genus_seq_orphans']:4.1f}%) -> "
                f"3D_Rescued={r['pct_gen_orph_rescued_direct_genus']:4.1f}% (SF:{r['pct_gen_orph_rescued_sf_genus']:4.1f}%) | "
                f"CrossPhy_SUSS={r['pct_phy_rest_rescued_cross_phylum_direct']:4.1f}% (SF:{r['pct_phy_rest_rescued_cross_phylum_sf']:4.1f}%)",
                flush=True,
            )

    # Global totals + sensitivity sweep across TM in {0.45, 0.50, 0.55, 0.60} and pLDDT in {70, 50}
    sens_rows = []
    for plddt_thr in (70.0, 50.0):
        sub_m = meta[(meta["has_direct_or_rep_struct"]) & (meta["mean_plddt"] >= plddt_thr)].copy()
        for tm_thr in (0.45, 0.50, 0.55, 0.60):
            e_sub = fs_df[
                (fs_df["q_plddt"] >= plddt_thr) & (fs_df["t_plddt"] >= plddt_thr)
                & (fs_df["alntmscore"] >= tm_thr) & (fs_df["min_cov"] >= 0.50) & (fs_df["evalue"] <= 1e-3)
            ]
            rg = defaultdict(set)
            rp = defaultdict(set)
            for q, t, qg, tg, qp, tp in zip(e_sub["query"], e_sub["target"], e_sub["q_gen"], e_sub["t_gen"], e_sub["q_phy"], e_sub["t_phy"]):
                rg[q].add(tg); rg[t].add(qg)
                rp[q].add(tp); rp[t].add(qp)
            for rep, gs in s30_gen.items():
                rg[rep].update(gs)
            for rep, ps in s30_phy.items():
                rp[rep].update(ps)
            go = sub_m[sub_m["is_genus_seq_orphan"]]
            pr = sub_m[sub_m["is_phylum_restricted_seq"]]
            mror_go = go[go["short"] == "Mror"]
            csub_go = go[go["short"] == "Csub"]
            ckah_go = go[go["short"] == "Ckah"]

            def pct_hit(df_sub, hdict, col_name):
                if len(df_sub) == 0:
                    return 0.0
                hits = 0
                for acc, rep, direct, val in zip(df_sub["accession"], df_sub["seq30_rep"], df_sub["pdb_found"], df_sub[col_name]):
                    k = acc if (direct and acc_to_plddt.get(acc, 0) >= plddt_thr) else rep
                    if len(hdict.get(k, set()) - {val}) > 0:
                        hits += 1
                return round(100.0 * hits / len(df_sub), 2)

            # Strict SUSS cross-phylum edges (TM>=tm_thr, seq_id < 0.25, NOT in MMseqs2 seq_pairs)
            cp_e = e_sub[e_sub["q_phy"] != e_sub["t_phy"]]
            suss_e = cp_e[(cp_e["fident"] < 0.25) & (~cp_e.apply(lambda r: (r["query"], r["target"]) in seq_pairs, axis=1))]
            sens_rows.append({
                "plddt_min": plddt_thr,
                "tm_min": tm_thr,
                "n_folded_32sp": len(sub_m),
                "n_genus_orphans": len(go),
                "pct_all_gen_orph_rescued": pct_hit(go, rg, "genus"),
                "pct_Mror_gen_orph_rescued": pct_hit(mror_go, rg, "genus"),
                "pct_Csub_gen_orph_rescued": pct_hit(csub_go, rg, "genus"),
                "pct_Ckah_gen_orph_rescued": pct_hit(ckah_go, rg, "genus"),
                "pct_all_phy_rest_rescued_cross_phylum": pct_hit(pr, rp, "phylum"),
                "n_cross_phylum_edges": len(cp_e),
                "n_strict_suss_cross_phylum_edges": len(suss_e),
                "pct_cross_phylum_edges_strict_suss": round(100.0 * len(suss_e) / max(len(cp_e), 1), 2),
            })
    sdf = pd.DataFrame(sens_rows)
    sdf.to_csv(_env.RESULTS_DIR / "03_h1_threshold_sensitivity_sweep.csv", index=False)
    print("\n=== Sensitivity Sweep (pLDDT x TM-score) ===", flush=True)
    print(sdf.to_string(index=False), flush=True)

    # 4. Catalog Cross-Phylum SUSS Superfamilies + PDB Benchmark Matches + Medoids
    print("\n=== 4. Cataloging Cross-Phylum SUSS Superfamilies ===", flush=True)
    pdb_df = pd.read_csv(tsv_pdb, sep="\t", names=fs_cols) if tsv_pdb.exists() and tsv_pdb.stat().st_size > 0 else pd.DataFrame(columns=fs_cols)
    if len(pdb_df):
        pdb_df["query"] = pdb_df["query"].map(strip_fs_id)
        pdb_df["target"] = pdb_df["target"].map(strip_fs_id)
        pdb_df = pdb_df[pdb_df["alntmscore"] >= 0.45].sort_values("alntmscore", ascending=False)
    pdb_best = pdb_df.drop_duplicates(subset=["query"]).set_index("query") if len(pdb_df) else pd.DataFrame()

    # Edge-level stats per superfamily
    acc_to_sf_all = dict(zip(meta["accession"], meta["struct_sf"]))
    edges70_primary["sf_q"] = edges70_primary["query"].map(acc_to_sf_all)
    edges70_primary["sf_t"] = edges70_primary["target"].map(acc_to_sf_all)
    same_sf_e = edges70_primary[edges70_primary["sf_q"] == edges70_primary["sf_t"]].copy()
    same_sf_e["is_cross_phylum"] = same_sf_e["q_phy"] != same_sf_e["t_phy"]
    same_sf_e["in_seq"] = [((q, t) in seq_pairs) for q, t in zip(same_sf_e["query"], same_sf_e["target"])]
    same_sf_e["is_strict_suss"] = same_sf_e["is_cross_phylum"] & (same_sf_e["fident"] < 0.25) & (~same_sf_e["in_seq"])

    # Save strict cross-phylum SUSS edge table (for top pairs inspection & viewer!)
    suss_edges_out = same_sf_e[same_sf_e["is_strict_suss"]].sort_values("alntmscore", ascending=False)
    suss_edges_out.to_csv(_env.DATA_CURATED / "strict_cross_phylum_suss_edges.csv.gz", index=False, compression="gzip")

    sf_rows = []
    for sf_id, grp in p70.groupby("struct_sf"):
        n_tot = len(grp)
        n_bas = int((grp["phylum"] == "Basidiomycota").sum())
        n_asc = int((grp["phylum"] == "Ascomycota").sum())
        n_mror = int((grp["short"] == "Mror").sum())
        n_mper = int((grp["short"] == "Mper").sum())
        n_csub = int((grp["short"] == "Csub").sum())
        n_ckah = int((grp["short"] == "Ckah").sum())
        n_coll = int((grp["genus"] == "Colletotrichum").sum())
        n_dark = int((~grp["has_pfam_or_ipr"]).sum())
        n_seq30 = grp["seq30_rep"].nunique()

        # Dominant Pfam / InterPro / protein_name
        pfams = [p.strip() for x in grp["pfam"].dropna() for p in str(x).split(";") if p.strip()]
        iprs = [p.strip() for x in grp["interpro"].dropna() for p in str(x).split(";") if p.strip()]
        g3ds = [p.strip() for x in grp["gene3d"].dropna() for p in str(x).split(";") if p.strip()]
        top_pfam = Counter(pfams).most_common(1)[0][0] if pfams else "None"
        top_ipr = Counter(iprs).most_common(1)[0][0] if iprs else "None"
        top_g3d = Counter(g3ds).most_common(1)[0][0] if g3ds else "None"

        # PDB benchmark hit
        dir_accs = grp[grp["direct_pass_plddt70"]]["accession"].tolist()
        best_pdb_id, best_pdb_tm = "None", 0.0
        if len(pdb_best):
            hits = pdb_best.loc[pdb_best.index.intersection(dir_accs)]
            if len(hits):
                top_h = hits.iloc[0]
                best_pdb_id = str(top_h["target"])
                best_pdb_tm = round(float(top_h["alntmscore"]), 3)

        # Medoid: highest degree + pLDDT direct member (plus focal Mror & Colletotrichum reps)
        sf_e = same_sf_e[same_sf_e["sf_q"] == sf_id]
        cp_e = sf_e[sf_e["is_cross_phylum"]]
        su_e = sf_e[sf_e["is_strict_suss"]]
        has_cp_seq = bool(len(cp_e) > 0 and cp_e["in_seq"].any())

        # Pick best medoid (prefer direct with high pLDDT & high mean TM in sf_e)
        deg = Counter(sf_e["query"].tolist() + sf_e["target"].tolist())
        direct_grp = grp[grp["direct_pass_plddt70"]].copy()
        if len(direct_grp):
            direct_grp["deg"] = direct_grp["accession"].map(deg).fillna(0)
            med_row = direct_grp.sort_values(["deg", "mean_plddt"], ascending=[False, False]).iloc[0]
            medoid_acc = med_row["accession"]
            medoid_sp = med_row["short"]
        else:
            medoid_acc = grp.sort_values("mean_plddt", ascending=False).iloc[0]["accession"]
            medoid_sp = grp.sort_values("mean_plddt", ascending=False).iloc[0]["short"]

        # Best Basidiomycota (prefer Mror/Mper) and best Ascomycota (prefer Csub/Ckah/Colletotrichum) direct reps
        bas_dir = direct_grp[direct_grp["phylum"] == "Basidiomycota"]
        if len(bas_dir):
            bas_dir = bas_dir.assign(is_mon=bas_dir["short"].isin(["Mror", "Mper"]).astype(int))
            bas_rep = bas_dir.sort_values(["is_mon", "deg", "mean_plddt"], ascending=[False, False, False]).iloc[0]["accession"]
        else:
            bas_rep = ""
        asc_dir = direct_grp[direct_grp["phylum"] == "Ascomycota"]
        if len(asc_dir):
            asc_dir = asc_dir.assign(is_col=(asc_dir["short"].isin(["Csub", "Ckah", "Cgra", "Chig"])).astype(int))
            asc_rep = asc_dir.sort_values(["is_col", "deg", "mean_plddt"], ascending=[False, False, False]).iloc[0]["accession"]
        else:
            asc_rep = ""

        # Common descriptive protein name (non-uncharacterized)
        pnames = [str(x).split("(")[0].strip() for x in grp["protein_name"].dropna() if "uncharacterized" not in str(x).lower() and str(x).strip()]
        top_name = Counter(pnames).most_common(1)[0][0][:75] if pnames else "Uncharacterized / Dark Matter"

        sf_rows.append({
            "struct_sf": sf_id,
            "n_members": n_tot,
            "n_species": grp["short"].nunique(),
            "n_genera": grp["genus"].nunique(),
            "n_phyla": grp["phylum"].nunique(),
            "n_basidio": n_bas,
            "n_asco": n_asc,
            "n_Mror": n_mror,
            "n_Mper": n_mper,
            "n_Csub": n_csub,
            "n_Ckah": n_ckah,
            "n_Colletotrichum": n_coll,
            "n_seq30_families": n_seq30,
            "seq_to_struct_collapse_ratio": round(n_seq30 / 1.0, 2),
            "n_dark_matter": n_dark,
            "pct_dark_matter": round(100.0 * n_dark / n_tot, 1),
            "median_mature_len": round(float(grp["mature_len"].median()), 1),
            "median_plddt": round(float(grp["mean_plddt"].median()), 1),
            "median_cys_pct": round(float(grp["cys_pct"].median()), 2),
            "mean_disulfide_3d": round(float(grp["n_disulfide_3d"].mean()), 2),
            "n_cross_phylum_edges": len(cp_e),
            "n_strict_suss_edges": len(su_e),
            "max_cross_phylum_tm": round(float(cp_e["alntmscore"].max()), 3) if len(cp_e) else 0.0,
            "median_cross_phylum_fident": round(float(cp_e["fident"].median()), 3) if len(cp_e) else np.nan,
            "has_any_cross_phylum_seq_hit": has_cp_seq,
            "is_pure_suss_cross_phylum": bool(n_bas > 0 and n_asc > 0 and (not has_cp_seq) and len(su_e) > 0),
            "is_suss_enriched_cross_phylum": bool(n_bas > 0 and n_asc > 0 and len(su_e) > 0),
            "top_pfam": top_pfam,
            "top_interpro": top_ipr,
            "top_gene3d": top_g3d,
            "pdb_benchmark_hit": best_pdb_id,
            "pdb_benchmark_tm": best_pdb_tm,
            "top_protein_name": top_name,
            "medoid_acc": medoid_acc,
            "medoid_sp": medoid_sp,
            "basidio_rep_acc": bas_rep,
            "asco_rep_acc": asc_rep,
        })

    sf_df = pd.DataFrame(sf_rows).sort_values(["n_phyla", "n_members"], ascending=[False, False]).reset_index(drop=True)
    sf_df.to_csv(_env.RESULTS_DIR / "03_structural_superfamilies_atlas.csv", index=False)

    cp_sfs = sf_df[sf_df["n_phyla"] == 2]
    pure_suss = sf_df[sf_df["is_pure_suss_cross_phylum"]]
    mon_col_sfs = cp_sfs[((cp_sfs["n_Mror"] + cp_sfs["n_Mper"]) > 0) & (cp_sfs["n_Colletotrichum"] > 0)]
    print(f"Total structural superfamilies (pLDDT>=70): {len(sf_df):,}", flush=True)
    print(f"  Cross-phylum superfamilies (Basidio + Asco): {len(cp_sfs):,} (covering {cp_sfs['n_members'].sum():,} proteins)", flush=True)
    print(f"  Shared by BOTH Moniliophthora AND Colletotrichum: {len(mon_col_sfs):,} superfamilies!", flush=True)
    print(f"  Pure SUSS cross-phylum superfamilies (ZERO cross-phylum MMseqs2 hits!): {len(pure_suss):,}", flush=True)
    print("\nTop 20 Cross-Phylum Superfamilies shared by Moniliophthora & Colletotrichum:", flush=True)
    cols_show = ["struct_sf", "n_members", "n_Mror", "n_Csub", "n_Ckah", "n_seq30_families", "pct_dark_matter", "max_cross_phylum_tm", "median_cross_phylum_fident", "is_pure_suss_cross_phylum", "top_pfam", "pdb_benchmark_hit", "top_protein_name"]
    print(mon_col_sfs[cols_show].head(20).to_string(index=False), flush=True)

    # 5. H2: Lifestyle-Convergent Fold Expansion Across 32 Species
    print("\n=== 5. H2: Lifestyle-Convergent Expansion of Cross-Phylum Superfamilies ===", flush=True)
    sp_meta = meta[["short", "species", "phylum", "lifestyle"]].drop_duplicates().set_index("short")
    sp_totals = p70.groupby("short")["accession"].count().to_dict()
    mat = p70.pivot_table(index="short", columns="struct_sf", values="accession", aggfunc="count", fill_value=0)
    # Normalize as copies per 1,000 folded SSPs
    mat_norm = mat.div(pd.Series(sp_totals), axis=0) * 1000.0

    hemi_sp = [s for s in mat.index if sp_meta.loc[s, "lifestyle"] == "Hemibiotroph"]
    path_sp = [s for s in mat.index if sp_meta.loc[s, "lifestyle"] in ("Hemibiotroph", "Biotroph")]
    nonpath_sp = [s for s in mat.index if sp_meta.loc[s, "lifestyle"] in ("Saprotroph", "Symbiont")]
    necro_sp = [s for s in mat.index if sp_meta.loc[s, "lifestyle"] == "Necrotroph"]

    exp_rows = []
    rng = np.random.default_rng(20261203)
    for sf_id in cp_sfs[cp_sfs["n_members"] >= 10]["struct_sf"]:
        vals_h = mat_norm.loc[hemi_sp, sf_id].values
        vals_p = mat_norm.loc[path_sp, sf_id].values
        vals_np = mat_norm.loc[nonpath_sp, sf_id].values
        vals_nc = mat_norm.loc[necro_sp, sf_id].values
        # Mann-Whitney Hemibiotroph vs Non-pathogen (Saprotroph+Symbiont)
        u_stat, p_mw = stats.mannwhitneyu(vals_h, vals_np, alternative="two-sided")
        # Phylum-stratified permutation test for diff in mean(Pathogen - NonPathogen)
        obs_diff = float(np.mean(vals_p) - np.mean(vals_np))
        # Permute lifestyle labels strictly WITHIN each phylum!
        b_idx = [s for s in mat.index if sp_meta.loc[s, "phylum"] == "Basidiomycota" and s in (path_sp + nonpath_sp)]
        a_idx = [s for s in mat.index if sp_meta.loc[s, "phylum"] == "Ascomycota" and s in (path_sp + nonpath_sp)]
        nb_p = sum(1 for s in b_idx if s in path_sp)
        na_p = sum(1 for s in a_idx if s in path_sp)
        vb = mat_norm.loc[b_idx, sf_id].values
        va = mat_norm.loc[a_idx, sf_id].values
        ge_cnt = 0
        B = 4999
        for _ in range(B):
            pb = rng.permutation(vb)
            pa = rng.permutation(va)
            p_vals = np.concatenate([pb[:nb_p], pa[:na_p]])
            np_vals = np.concatenate([pb[nb_p:], pa[na_p:]])
            if abs(float(p_vals.mean() - np_vals.mean())) >= abs(obs_diff) - 1e-12:
                ge_cnt += 1
        p_perm = (ge_cnt + 1.0) / (B + 1.0)

        # Also check direction separately in Basidiomycota and Ascomycota
        b_path = [s for s in b_idx if s in path_sp]
        b_nonp = [s for s in b_idx if s in nonpath_sp]
        a_path = [s for s in a_idx if s in path_sp]
        a_nonp = [s for s in a_idx if s in nonpath_sp]
        diff_b = float(mat_norm.loc[b_path, sf_id].mean() - mat_norm.loc[b_nonp, sf_id].mean())
        diff_a = float(mat_norm.loc[a_path, sf_id].mean() - mat_norm.loc[a_nonp, sf_id].mean())

        sf_info = sf_df[sf_df["struct_sf"] == sf_id].iloc[0]
        exp_rows.append({
            "struct_sf": sf_id,
            "n_members": int(sf_info["n_members"]),
            "top_pfam": sf_info["top_pfam"],
            "top_protein_name": sf_info["top_protein_name"],
            "mean_hemi_per1k": round(float(vals_h.mean()), 2),
            "mean_path_per1k": round(float(vals_p.mean()), 2),
            "mean_necro_per1k": round(float(vals_nc.mean()), 2),
            "mean_nonpath_per1k": round(float(vals_np.mean()), 2),
            "diff_path_minus_nonpath": round(obs_diff, 2),
            "diff_basidio": round(diff_b, 2),
            "diff_asco": round(diff_a, 2),
            "same_direction_both_phyla": bool((diff_b > 0 and diff_a > 0) or (diff_b < 0 and diff_a < 0)),
            "p_mw_hemi_vs_nonpath": round(float(p_mw), 5),
            "p_perm_phylum_strat": round(float(p_perm), 5),
        })

    edf = pd.DataFrame(exp_rows)
    if len(edf):
        edf["q_fdr_perm"] = bh_fdr(edf["p_perm_phylum_strat"].values).round(5)
        edf = edf.sort_values(["p_perm_phylum_strat", "diff_path_minus_nonpath"], ascending=[True, False])
    edf.to_csv(_env.RESULTS_DIR / "03_h2_lifestyle_fold_expansion.csv", index=False)
    print(f"Tested {len(edf)} cross-phylum superfamilies (n>=10); top 12 by phylum-stratified permutation P:", flush=True)
    print(edf.head(12).to_string(index=False), flush=True)

    # Save enriched master secretome table with superfamily & rescue annotations
    out_master = _env.DATA_CURATED / "secretome_32sp_suss_atlas.csv.gz"
    meta.to_csv(out_master, index=False, compression="gzip")
    print(f"\nSaved full annotated atlas -> {out_master} ({out_master.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
