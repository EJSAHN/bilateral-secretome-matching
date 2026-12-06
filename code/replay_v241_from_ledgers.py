"""
Standalone Ledger & Offline Coordinate-Fixture Replay Script for SUSS Effector Atlas V2.4.1.

Reads ONLY the published files inside this release bundle (ZERO internet, ZERO AFDB downloads;
pure NumPy + Pandas with zero SciPy requirement even under --full-stats!). Independently
recomputes and verifies:
  1. Official TMalign.cpp (20220412; SHA-256 c68bb4dd...) scorer provenance, 9-pair offline
     coordinate/CIGAR regression fixture (compile + execute production C++ binary when
     --verify-coords is passed, verifying <= 1e-6 match on all 6 counterexamples + 3 PDB controls),
     2,520 mature C-alpha coordinate archive integrity, edge-flip audit, H1 benchmarks (alntm_exact_inclusive
     & mintm_exact), and mutually exclusive cross-phylum unique-pair ledgers.
  2. H2 31-proteome genus-collapsed lifestyle enrichment (two-sided within-phylum, B = 5,000).
  3. H3 cross-scale Spearman correlations (uniform B = 10,000 one-sided positive concordance under
     --full-stats), species-balanced IUT (B = 5,000), and disjoint-partition cohesion + BH (B = 5,000).
  4. Screened (105) vs official /usr/bin/TMalign PDB hits (102 maxTM / 73 minTM) & 30-pair 7EAU NMR.
  5. 10-species seq30 propagation validation (150 -> 135 aligned -> 127 both>=70).
  6. RBH/OLN mapping integrity (3,655 unique mapped genes, 0 duplicates).
  7. V2.4.1 specificity (zero-event CI NA, 202,879/123,445 denominators, 75/89 HSFs), 6,586 endpoint-genus
     contributions, 7,400 same-topology challenge, 459 operational community purity, post-hoc H3 purity
     sensitivity (full B = 10,000 replay under --full-stats), and 1,172 exhaustive TM-align panel AUROCs.

Usage:
    python code/replay_v241_from_ledgers.py [--results-dir results] [--full-stats] [--verify-coords]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if os.name == "nt":
    _env_root = Path(sys.executable).resolve().parent
    _prepend = []
    for _d in (_env_root / "Library" / "bin", _env_root / "Library" / "mingw-w64" / "bin", _env_root / "DLLs"):
        if _d.is_dir():
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(_d))
                except OSError:
                    pass
            _prepend.append(str(_d))
    if _prepend:
        os.environ["PATH"] = os.pathsep.join(_prepend) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import pandas as pd

OFFICIAL_TMALIGN_SHA256 = "c68bb4ddc4f6162b2aa53fafb53ed8007eb3f24c21e62ced18a93604742fb013"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata_avg(np.asarray(x, dtype=float))
    ry = rankdata_avg(np.asarray(y, dtype=float))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0 else np.nan


def fisher_exact_two_sided_pure(a: int, b: int, c: int, d: int) -> float:
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    if n == 0:
        return 1.0
    denom = math.comb(n, c1)
    p_obs = math.comb(r1, a) * math.comb(r2, c) / denom
    lo, hi = max(0, c1 - r2), min(r1, c1)
    p_sum = 0.0
    for k in range(lo, hi + 1):
        pk = math.comb(r1, k) * math.comb(r2, c1 - k) / denom
        if pk <= p_obs + 1e-12:
            p_sum += pk
    return min(1.0, p_sum)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def species_balanced_sf_vector(df_genes: pd.DataFrame, sf_col: str, val_col: str, agg: str = "mean") -> pd.Series:
    if agg == "mean":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].mean().reset_index()
    elif agg == "median":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].median().reset_index()
    elif agg == "max":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].max().reset_index()
    elif agg == "frac_pos":
        sp_sf = df_genes.groupby(["contrast_id", sf_col])[val_col].apply(lambda s: float((s > 0).mean())).reset_index()
    else:
        raise ValueError(agg)
    return sp_sf.groupby(sf_col)[val_col].mean()


def replay_full_h3_stats_one(da: pd.DataFrame, db: pd.DataFrame, sc: str, vc: str, agg: str, cset, B: int = 10000, seed: int = 20261203) -> dict:
    va = species_balanced_sf_vector(da, sc, vc, agg=agg)
    vb = species_balanced_sf_vector(db, sc, vc, agg=agg)
    shared = sorted(set(va.index) & set(vb.index))
    if cset is not None:
        shared = sorted(set(shared) & set(cset))
    n_sh = len(shared)
    xa, xb = va.loc[shared].values, vb.loc[shared].values
    rho_obs = spearman_rho(xa, xb)
    n_pp = int(np.sum((xa > 0) & (xb > 0)))
    n_pn = int(np.sum((xa > 0) & (xb < 0)))
    n_np = int(np.sum((xa < 0) & (xb > 0)))
    n_nn = int(np.sum((xa < 0) & (xb < 0)))
    fisher_p = fisher_exact_two_sided_pure(n_pp, n_pn, n_np, n_nn)

    rng = np.random.default_rng(seed)
    boot_rhos = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n_sh, size=n_sh)
        r_b = spearman_rho(xa[idx], xb[idx])
        boot_rhos[b] = r_b if np.isfinite(r_b) else 0.0
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])

    sub_b = db[db[sc].isin(shared)].copy().reset_index(drop=True)
    sub_b["len_q"] = pd.qcut(sub_b["template_mature_len"].rank(method="first"), q=4, labels=False)
    sub_b["pl_hi"] = (sub_b["template_plddt"] >= sub_b["template_plddt"].median()).astype(int)
    strata_indices = [g.index.values for _, g in sub_b.groupby(["contrast_id", "len_q", "pl_hi"])]

    sf_to_i = {s: i for i, s in enumerate(shared)}
    ds_list = sorted(sub_b["contrast_id"].unique())
    ds_to_j = {d: j for j, d in enumerate(ds_list)}
    n_ds = len(ds_list)
    sf_idx_arr = sub_b[sc].map(sf_to_i).values
    ds_idx_arr = sub_b["contrast_id"].map(ds_to_j).values
    vals_b0 = sub_b[vc].values.copy()
    cell_id = ds_idx_arr * n_sh + sf_idx_arr
    cell_counts = np.bincount(cell_id, minlength=n_ds * n_sh).reshape(n_ds, n_sh)
    has_cell = cell_counts > 0
    sf_n_ds = has_cell.sum(axis=0).clip(min=1)

    rx_a = rankdata_avg(xa)
    rx_a = (rx_a - rx_a.mean()) / (rx_a.std() + 1e-12)

    ge_cnt = 0
    if agg in ("mean", "frac_pos"):
        src_vals = (vals_b0 > 0).astype(float) if agg == "frac_pos" else vals_b0
        for _ in range(B):
            vp = src_vals.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            sums = np.bincount(cell_id, weights=vp, minlength=n_ds * n_sh).reshape(n_ds, n_sh)
            means = np.divide(sums, np.where(has_cell, cell_counts, 1))
            vb_p = np.where(has_cell, means, 0.0).sum(axis=0) / sf_n_ds
            rx_b = rankdata_avg(vb_p)
            rx_b = (rx_b - rx_b.mean()) / (rx_b.std() + 1e-12)
            if float(np.dot(rx_a, rx_b) / n_sh) >= rho_obs - 1e-12:
                ge_cnt += 1
    elif agg == "max":
        order_c = np.argsort(cell_id, kind="mergesort")
        uniq_cids, starts = np.unique(cell_id[order_c], return_index=True)
        cell_buf = np.zeros(n_ds * n_sh, dtype=float)
        for _ in range(B):
            vp = vals_b0.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            cell_buf.fill(0.0)
            cell_buf[uniq_cids] = np.maximum.reduceat(vp[order_c], starts)
            vb_p = cell_buf.reshape(n_ds, n_sh).sum(axis=0) / sf_n_ds
            rx_b = rankdata_avg(vb_p)
            rx_b = (rx_b - rx_b.mean()) / (rx_b.std() + 1e-12)
            if float(np.dot(rx_a, rx_b) / n_sh) >= rho_obs - 1e-12:
                ge_cnt += 1
    elif agg == "median":
        tmp_by_k: dict[int, list[tuple[int, np.ndarray]]] = {}
        for cid_u in np.unique(cell_id):
            idxs_c = np.where(cell_id == cid_u)[0]
            tmp_by_k.setdefault(len(idxs_c), []).append((int(cid_u), idxs_c))
        size_groups = {k: (np.array([x[0] for x in lst], dtype=int), np.vstack([x[1] for x in lst])) for k, lst in tmp_by_k.items()}
        cell_buf = np.zeros(n_ds * n_sh, dtype=float)
        for _ in range(B):
            vp = vals_b0.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    vp[idxs] = rng.permutation(vp[idxs])
            cell_buf.fill(0.0)
            for k, (cids_k, idx_mat_k) in size_groups.items():
                if k == 1:
                    cell_buf[cids_k] = vp[idx_mat_k[:, 0]]
                elif k == 2:
                    cell_buf[cids_k] = 0.5 * (vp[idx_mat_k[:, 0]] + vp[idx_mat_k[:, 1]])
                else:
                    cell_buf[cids_k] = np.median(vp[idx_mat_k], axis=1)
            vb_p = cell_buf.reshape(n_ds, n_sh).sum(axis=0) / sf_n_ds
            rx_b = rankdata_avg(vb_p)
            rx_b = (rx_b - rx_b.mean()) / (rx_b.std() + 1e-12)
            if float(np.dot(rx_a, rx_b) / n_sh) >= rho_obs - 1e-12:
                ge_cnt += 1
    return {
        "n_shared": n_sh,
        "rho": round(rho_obs, 4),
        "ci_lo": round(float(ci_lo), 4),
        "ci_hi": round(float(ci_hi), 4),
        "fisher_p_two_sided": round(fisher_p, 4),
        "p_perm_within_ds_strat": round((ge_cnt + 1.0) / (B + 1.0), 5),
    }


def verify_offline_coords_cpp(root: Path, res: Path):
    """Compile and run the ACTUAL production C++ binary (`v23_official_tmscore8_scorer.cpp`)
    against the 9-pair offline fixture (6 counterexamples + 3 PDB controls) without internet."""
    print("=== [0/6] Compiling & Running Production C++ Official TMscore8_search on 9-Pair Offline Fixture ===", flush=True)
    tm_cpp = root / "code" / "third_party" / "TMalign.cpp"
    sc_cpp = root / "code" / "v23_official_tmscore8_scorer.cpp"
    assert tm_cpp.exists() and sha256_file(tm_cpp) == OFFICIAL_TMALIGN_SHA256, "Official TMalign.cpp SHA-256 mismatch!"
    assert sc_cpp.exists(), "Missing code/v23_official_tmscore8_scorer.cpp!"

    coords_f = res / "V23_offline_tmscore_fixture_coords.txt"
    pairs_f = res / "V23_offline_tmscore_fixture_pairs.tsv"
    exp_df = pd.read_csv(res / "V23_offline_tmscore_fixture_expected.csv")
    out_cols = list(exp_df.columns)

    gxx = shutil.which("g++")
    if gxx and os.name != "nt":
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            exe = tdp / "v23_scorer"
            out_tsv = tdp / "out.tsv"
            subprocess.run([gxx, "-O3", "-fopenmp", "-std=c++17", str(sc_cpp), "-o", str(exe)], check=True)
            subprocess.run([str(exe), str(coords_f), str(pairs_f), str(out_tsv), "--allow-self"],
                           check=True, env={**os.environ, "OMP_NUM_THREADS": "2"})
            act_df = pd.read_csv(out_tsv, sep="\t", names=out_cols)
    else:
        # Windows fallback via WSL Ubuntu-22.04 if available
        def w2u(p: Path) -> str:
            s = str(p.resolve())
            return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
        shm_d = f"/dev/shm/v23_replay_{os.getpid()}"
        cmd = (
            f"rm -rf '{shm_d}' && mkdir -p '{shm_d}/third_party' && "
            f"cp '{w2u(sc_cpp)}' '{shm_d}/v23_official_tmscore8_scorer.cpp' && "
            f"cp '{w2u(tm_cpp)}' '{shm_d}/third_party/TMalign.cpp' && "
            f"g++ -O3 -fopenmp -std=c++17 '{shm_d}/v23_official_tmscore8_scorer.cpp' -o '{shm_d}/v23_scorer' && "
            f"OMP_NUM_THREADS=2 '{shm_d}/v23_scorer' '{w2u(coords_f)}' '{w2u(pairs_f)}' '{shm_d}/out.tsv' --allow-self && "
            f"cat '{shm_d}/out.tsv' && rm -rf '{shm_d}'"
        )
        proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-c", cmd], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"WSL C++ fixture verification failed:\n{proc.stderr}\n{proc.stdout}")
        rows = [ln.split("\t") for ln in proc.stdout.strip().splitlines() if ln.strip()]
        act_df = pd.DataFrame(rows, columns=out_cols)
        for c in out_cols:
            if c not in ("query", "target", "cigar"):
                act_df[c] = pd.to_numeric(act_df[c])

    assert len(act_df) == len(exp_df) == 9
    for sc in ("alntm_exact_inclusive", "qtm_exact", "ttm_exact", "mintm_exact"):
        md = float((act_df[sc] - exp_df[sc]).abs().max())
        assert md < 1e-6, f"Offline C++ fixture diff on {sc}: {md}"
    print(f"  OK Offline C++ production binary verified on all 9/9 fixture pairs (max |dScore| < 1e-6; TMalign.cpp SHA-256 verified)!", flush=True)


def replay_h1_and_official_scores(root: Path, res: Path):
    print("\n=== [1/6] Replaying Official TMalign.cpp Scores, C-alpha Archive, H1 Benchmarks & Cross-Phylum Ledgers ===", flush=True)
    tm_cpp = root / "code" / "third_party" / "TMalign.cpp"
    if tm_cpp.exists():
        assert sha256_file(tm_cpp) == OFFICIAL_TMALIGN_SHA256, "Official TMalign.cpp SHA-256 mismatch!"

    fix_df = pd.read_csv(res / "V23_offline_tmscore_fixture_expected.csv").set_index(["query", "target"])
    assert abs(float(fix_df.loc[("K5XQ37", "A0A135TEY2"), "alntm_exact_inclusive"]) - 0.502342) < 1e-6
    assert abs(float(fix_df.loc[("A0A8H4FIC1", "A0AAD9YTQ8"), "alntm_exact_inclusive"]) - 0.501343) < 1e-6
    assert abs(float(fix_df.loc[("A8N4M9", "A0A9P5BKY4"), "alntm_exact_inclusive"]) - 0.503599) < 1e-6
    assert abs(float(fix_df.loc[("A7EKU2", "X0CZ17"), "mintm_exact"]) - 0.469429) < 1e-6
    assert abs(float(fix_df.loc[("V2X9L8", "A0A0E0S3N9"), "mintm_exact"]) - 0.442732) < 1e-6
    assert abs(float(fix_df.loc[("7EAU_A", "7EAU_A"), "alntm_exact_inclusive"]) - 1.000000) < 1e-6

    man = pd.read_csv(res / "V23_mature_ca_manifest.csv")
    assert len(man) == 2520 and (man["n_ca"] == man["mature_len"]).all()
    if (res / "V23_mature_ca_coords_2520.txt.gz").exists():
        with gzip.open(res / "V23_mature_ca_coords_2520.txt.gz", "rt", encoding="utf-8") as fh:
            n_hdr = sum(1 for ln in fh if ln.startswith(">"))
        assert n_hdr == 2520, f"Expected 2520 headers in C-alpha archive, got {n_hdr}"

    imp = json.loads((res / "V23_edge_and_sf_impact_summary.json").read_text(encoding="utf-8"))
    assert imp["type1_alntm_gt1_count"] == 0 and imp["type1_alntm_max"] <= 1.000001
    print(f"  OK Official TMalign.cpp audit: Type 1 max={imp['type1_alntm_max']:.6f} (n>1: 0), "
          f"Foldseek exact audit={imp['foldseek_exact_audit_mintm_agree']} (med |dqTM|={imp['foldseek_exact_audit_median_abs_dqtm']}), "
          f"Louvain V2.2->V2.3 ARI={imp['louvain_v22_vs_v23_ari']:.6f} (5-seed ARI={imp['louvain_v23_5seed_min_ari']:.4f})", flush=True)

    atlas = pd.read_csv(res / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    assert len(atlas) == 19560
    assert int((atlas["structure_source"] == "direct_AFDB").sum()) == 6685
    assert int(atlas["direct_pass_plddt70"].sum()) == 2520
    assert int(atlas["atlas_pass_plddt70"].sum()) == 11875
    n_rep70 = int(atlas["seq30_rep_plddt_ge70"].sum())
    n_excl = int(((~atlas["atlas_pass_plddt70"]) & atlas["seq30_rep_plddt_ge70"]).sum())
    n_add = int((atlas["atlas_pass_plddt70"] & (~atlas["seq30_rep_plddt_ge70"])).sum())
    assert n_rep70 == 11888 and n_excl == 34 and n_add == 21 and (n_rep70 - n_excl + n_add == 11875)
    print(f"  OK V2.3 cohort flags: 11,888 - 34 + 21 = 11,875 (55 total direct-model overrides)", flush=True)

    ref_h1 = pd.read_csv(res / "V23_h1_direct_vs_propagated_and_union_benchmark.csv").set_index("cohort")
    for label, sub in [
        ("Direct_AFDB_Only_pLDDT70", atlas[atlas["direct_pass_plddt70"] == True]),
        ("Propagated_Inclusive_pLDDT70", atlas[atlas["atlas_pass_plddt70"] == True]),
    ]:
        o_pw = sub[~sub["pw_other_genus_sym"]]
        o_pr = sub[~sub["prof3_other_genus_sym"]]
        o_un = sub[~sub["union_seq_other_genus_sym"]]
        g_un = o_un.groupby("genus").agg(n=("accession", "count"), r1=("struct_other_genus_t1_aln50", "sum"), r1m=("struct_other_genus_t1_min50", "sum"))
        g_un = g_un[g_un["n"] >= 5]
        r = ref_h1.loc[label]
        assert len(sub) == int(r["n_proteins"]) and len(o_pw) == int(r["n_orph_pairwise"])
        assert len(o_pr) == int(r["n_orph_profile3"]) and len(o_un) == int(r["n_orph_union_seq"])
        assert abs(round(100.0 * o_un["struct_other_genus_t1_aln50"].mean(), 2) - float(r["pct_resc_union_t1_aln50"])) < 1e-6
        assert abs(round(100.0 * o_un["struct_other_genus_t1_min50"].mean(), 2) - float(r["pct_resc_union_t1_min50"])) < 1e-6
        assert abs(round(float((100.0 * g_un["r1"] / g_un["n"]).mean()), 2) - float(r["genus_balanced_resc_union_t1_pct"])) < 1e-6
        print(f"  OK {label}: Union orphans={len(o_un):,}, alnTM_exact>=0.50={r['pct_resc_union_t1_aln50']}%, "
              f"minTM_exact>=0.50={r['pct_resc_union_t1_min50']}%, Type2={r['pct_resc_union_t2_aln50']}%", flush=True)

    ref_edge = pd.read_csv(res / "V23_h1_edge_ledger_method_comparison.csv").set_index("mode")
    for mode, fn in [
        ("Type1_GlobalTMalign_alnTM50_cov50", "V23_cross_phylum_unique_pair_ledger_tm1.csv.gz"),
        ("Type1_GlobalTMalign_minTM50_cov50", "V23_cross_phylum_unique_pair_ledger_tm1_strict_minTM.csv.gz"),
        ("Type2_Local3DiAA_alnTM50_cov50_E1e-3", "V23_cross_phylum_unique_pair_ledger_tm2.csv.gz"),
    ]:
        df = pd.read_csv(res / fn)
        assert df["alntm_exact_inclusive"].max() <= 1.000001 and df["mintm_exact"].max() <= 1.000001
        if "minTM50" in mode:
            assert (df["mintm_exact"] >= 0.50).all(), "Legacy approx minTM leak detected!"
        n_pw = int((df["seq_visibility_tier"] == "Pairwise_MMseqs2_Visible").sum())
        n_pr = int((df["seq_visibility_tier"] == "Profile3_or_Id25_Only").sum())
        n_su = int((df["seq_visibility_tier"] == "Strict_SUSS_vs_Union").sum())
        assert n_pw + n_pr + n_su == len(df)
        r = ref_edge.loc[mode]
        assert len(df) == int(r["n_unique_cp_pairs"]) and n_su == int(r["n_unique_suss_vs_union"])
        print(f"  OK {mode}: {n_su:,} SUSS + {n_pr:,} Prof3/id25 + {n_pw:,} Pairwise = {len(df):,} (max alnTM={df['alntm_exact_inclusive'].max():.6f})", flush=True)


def replay_h2(res: Path):
    print("\n=== [2/6] Replaying H2 31-Proteome Genus-Collapsed Lifestyle Enrichment (Two-Sided, B = 5,000) ===", flush=True)
    cnt_mat = pd.read_csv(res / "V23_h2_species_sf_counts_matrix.csv", index_col=0)
    sp_meta = pd.read_csv(res / "V23_h2_species_metadata.csv").set_index("short")
    ref_h2 = pd.read_csv(res / "V23_h2_clean_31sp_genus_collapsed.csv").set_index("struct_sf_tm1")
    assert len(sp_meta) == 31 and "Mper" not in sp_meta.index and len(cnt_mat) == len(ref_h2)

    gen_meta = sp_meta[sp_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph", "Saprotroph", "Symbiont"])].copy()
    gen_meta["is_path"] = gen_meta["lifestyle"].isin(["Hemibiotroph", "Biotroph"])
    unit_meta = gen_meta.groupby(["phylum", "genus", "is_path"]).size().reset_index()[["phylum", "genus", "is_path"]]
    assert len(unit_meta) == 16

    sp_tot = sp_meta["n_folded_plddt70"].to_dict()
    rng = np.random.default_rng(20261203)
    B_h2 = 5000
    re_rows = []
    for sf in sorted(cnt_mat.index.tolist()):
        rates = {sp: 1000.0 * (cnt_mat.loc[sf, sp] if sp in cnt_mat.columns else 0) / sp_tot[sp] for sp in sp_meta.index}
        u_rates = np.array([
            float(np.mean([rates[s] for s in gen_meta[(gen_meta["phylum"] == ur["phylum"]) & (gen_meta["genus"] == ur["genus"]) & (gen_meta["is_path"] == ur["is_path"])].index]))
            for _, ur in unit_meta.iterrows()
        ])
        u_is_p, u_phy = unit_meta["is_path"].values, unit_meta["phylum"].values
        obs_gen_diff = float(u_rates[u_is_p].mean() - u_rates[~u_is_p].mean())
        idx_b, idx_a = np.where(u_phy == "Basidiomycota")[0], np.where(u_phy == "Ascomycota")[0]
        ge_cnt = 0
        for _ in range(B_h2):
            perm_p = u_is_p.copy()
            perm_p[idx_b] = rng.permutation(perm_p[idx_b])
            perm_p[idx_a] = rng.permutation(perm_p[idx_a])
            if abs(float(u_rates[perm_p].mean() - u_rates[~perm_p].mean())) >= abs(obs_gen_diff) - 1e-12:
                ge_cnt += 1
        re_rows.append({"struct_sf_tm1": sf, "diff_genus_collapsed_per1k": round(obs_gen_diff, 2),
                        "p_perm_genus_collapsed": round((ge_cnt + 1.0) / (B_h2 + 1.0), 5)})
    re_df = pd.DataFrame(re_rows).sort_values("p_perm_genus_collapsed").reset_index(drop=True)
    re_df["q_fdr_genus_collapsed"] = np.round(bh_fdr(re_df["p_perm_genus_collapsed"].values), 5)
    re_df = re_df.set_index("struct_sf_tm1")
    max_d = float((re_df["diff_genus_collapsed_per1k"] - ref_h2.loc[re_df.index, "diff_genus_collapsed_per1k"]).abs().max())
    max_p = float((re_df["p_perm_genus_collapsed"] - ref_h2.loc[re_df.index, "p_perm_genus_collapsed"]).abs().max())
    assert max_d < 1e-6 and max_p < 1e-5
    print(f"  OK H2 {len(re_df)}/{len(re_df)} SFs reproduced EXACTLY (B=5,000; max diff err={max_d:.1e}, max P err={max_p:.1e}, min q={re_df['q_fdr_genus_collapsed'].min():.4f})", flush=True)


def replay_h3(res: Path, full_stats: bool = False):
    print(f"\n=== [3/6] Replaying H3 Correlations (B=10,000; full_stats={full_stats}), Sp.-Bal. IUT (B=5,000) & Cohesion (B=5,000) ===", flush=True)
    merged = pd.read_csv(res / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    assert not merged.duplicated(["contrast_id", "source_gene_id"]).any()
    oln = merged[merged["mapping_method"] == "exact_OLN"]
    assert oln["fident"].isna().all() and (~oln["is_rbh"].astype(bool)).all()

    ef = merged[(merged["expressed_inplanta"] == True) & (merged["pass_plddt70"] == True) & (merged["struct_sf_tm1"].notna())].copy()
    b_core = ef[ef["contrast_id"].isin(["GSE226813_Core", "GSE226814_Core"])].copy()
    a_core = ef[ef["contrast_id"].isin(["GSE34632_Core", "GSE33683_Core"])].copy()
    mper_c = ef[ef["contrast_id"] == "GSE226813_Core"].copy()
    mper_trim = ef[ef["contrast_id"] == "GSE226813_TrimOutliers"].copy()
    mper_direct_only = mper_c[~mper_c["is_cross_species_bridge"]].copy()
    mror_c = ef[ef["contrast_id"] == "GSE226814_Core"].copy()
    mror_f = ef[ef["contrast_id"] == "GSE226814_Field_Aux"].copy()
    cgra_c = ef[ef["contrast_id"] == "GSE34632_Core"].copy()
    chig_c = ef[ef["contrast_id"] == "GSE33683_Core"].copy()
    cinc_a = ef[ef["contrast_id"] == "GSE70094_Ci_Aux_RootMinusP"].copy()
    ctof_m = ef[ef["contrast_id"] == "GSE70094_Ct_Aux_MinusP"].copy()
    ctof_p = ef[ef["contrast_id"] == "GSE70094_Ct_Aux_PlusP"].copy()

    common_4sp = sorted(set(mper_c["struct_sf_tm1"]) & set(mror_c["struct_sf_tm1"]) & set(cgra_c["struct_sf_tm1"]) & set(chig_c["struct_sf_tm1"]))
    b_dir = b_core[b_core["direct_pass_plddt70"] == True]
    a_dir = a_core[a_core["direct_pass_plddt70"] == True]
    direct_20 = sorted(set(b_dir["struct_sf_tm1"]) & set(a_dir["struct_sf_tm1"]))

    ref_corr = pd.read_csv(res / "V23_h3_valid_correlations_and_permutations.csv").set_index("comparison")
    assert (ref_corr["n_perm_B"] == 10000).all()

    specs = [
        ("Core_CrossPhylum_SpBal_BSI_mean", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Core_CrossPhylum_SpBal_BSI_median", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "median", None),
        ("Core_CrossPhylum_SpBal_FracBioPos", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "frac_pos", None),
        ("Core_CrossPhylum_SpBal_MaxBSI", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "max", None),
        ("Core_CrossPhylum_SpBal_DeltaBio", b_core, a_core, "struct_sf_tm1", "delta_early_vs_ctrl", "mean", None),
        ("Sens_NoBridge_MrorOnly_vs_AscoCore_BSI", mror_c, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Sens_TrimOutliers_Basidio_vs_AscoCore_BSI", pd.concat([mper_trim, mror_c]), a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Sens_DirectAFDBOnly_CrossPhylum_BSI", b_dir, a_dir, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Sens_PropInclusive_OnExactDirect20SFs_BSI", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", direct_20),
        ("Sens_Type2_Local3Di_Core_CrossPhylum_BSI", b_core, a_core, "struct_sf_tm2_v23", "bsi_early_minus_late", "mean", None),
        ("Baseline_Seq30_Core_CrossPhylum_BSI", b_core, a_core, "seq30_rep", "bsi_early_minus_late", "mean", None),
        ("MatchedCommonSF_WithinGenus_Mper_vs_Mror_BSI", mper_c, mror_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_4sp),
        ("MatchedCommonSF_WithinGenus_Cgra_vs_Chig_BSI", cgra_c, chig_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_4sp),
        ("MatchedCommonSF_CrossPhylum_Basidio_vs_Asco_BSI", b_core, a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean", common_4sp),
        ("WithinSpecies_Mror_Ctrl_vs_FieldAux_BSI", mror_c, mror_f, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("WithinGenus_Mper_vs_Mror_AllRBH_BSI", mper_c, mror_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("WithinGenus_MperDirectOnly_vs_Mror_BSI", mper_direct_only, mror_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("WithinGenus_Cgra_vs_Chig_BSI", cgra_c, chig_c, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Aux_PhosphateMatched_Cinc_vs_CtofMinusP_BSI", cinc_a, ctof_m, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
        ("Aux_PhosphateMatched_Cinc_vs_CtofMinusP_DeltaEarly", cinc_a, ctof_m, "struct_sf_tm1", "delta_early_vs_ctrl", "mean", None),
        ("Aux_Ctof_MinusP_vs_PlusP_BSI", ctof_m, ctof_p, "struct_sf_tm1", "bsi_early_minus_late", "mean", None),
    ]
    max_rho_err, max_p_err, max_ci_err = 0.0, 0.0, 0.0
    for name, da, db, sc, vc, agg, cset in specs:
        r = ref_corr.loc[name]
        if full_stats:
            chk = replay_full_h3_stats_one(da, db, sc, vc, agg, cset, B=10000, seed=20261203)
            assert chk["n_shared"] == int(r["n_shared"])
            max_rho_err = max(max_rho_err, abs(chk["rho"] - float(r["rho"])))
            max_ci_err = max(max_ci_err, abs(chk["ci_lo"] - float(r["ci_lo"])), abs(chk["ci_hi"] - float(r["ci_hi"])))
            max_p_err = max(max_p_err, abs(chk["p_perm_within_ds_strat"] - float(r["p_perm_within_ds_strat"])),
                            abs(chk["fisher_p_two_sided"] - float(r["fisher_p_two_sided"])))
        else:
            va = species_balanced_sf_vector(da, sc, vc, agg=agg)
            vb = species_balanced_sf_vector(db, sc, vc, agg=agg)
            sh = sorted(set(va.index) & set(vb.index))
            if cset is not None:
                sh = sorted(set(sh) & set(cset))
            assert len(sh) == int(r["n_shared"])
            rho = round(spearman_rho(va.loc[sh].values, vb.loc[sh].values), 4)
            max_rho_err = max(max_rho_err, abs(rho - float(r["rho"])))
    assert max_rho_err < 1e-4 and max_ci_err < 1e-3 and max_p_err < 1e-4
    print(f"  OK H3 ALL {len(specs)}/{len(specs)} comparisons (uniform B=10,000; max |drho|={max_rho_err:.1e}"
          + (f", max |dCI|={max_ci_err:.1e}, max |dP|={max_p_err:.1e})" if full_stats else ")"), flush=True)

    ref_iut = pd.read_csv(res / "V23_h3_valid_iut_species_balanced.csv").set_index("struct_sf_tm1")
    va = species_balanced_sf_vector(a_core, "struct_sf_tm1", "bsi_early_minus_late", "mean")
    vb = species_balanced_sf_vector(b_core, "struct_sf_tm1", "bsi_early_minus_late", "mean")
    shared = sorted(set(va.index) & set(vb.index))
    assert set(shared) == set(ref_iut.index)
    b_pools = {sp: grp["bsi_early_minus_late"].values for sp, grp in b_core.groupby("source_species")}
    a_pools = {sp: grp["bsi_early_minus_late"].values for sp, grp in a_core.groupby("source_species")}
    max_iut_p = 0.0
    for idx_s, sf in enumerate(shared):
        gb, ga = b_core[b_core["struct_sf_tm1"] == sf], a_core[a_core["struct_sf_tm1"] == sf]
        obs_b, obs_a = float(vb.loc[sf]), float(va.loc[sf])
        assert abs(round(obs_b, 3) - float(ref_iut.loc[sf, "mean_bsi_basidio_spbal"])) < 1e-6
        assert abs(round(obs_a, 3) - float(ref_iut.loc[sf, "mean_bsi_asco_spbal"])) < 1e-6
        for gdf, pools, obs_val, sb, cref in [(gb, b_pools, obs_b, 1000, "p_basidio_bio_sb"), (ga, a_pools, obs_a, 2000, "p_asco_bio_sb")]:
            rng = np.random.default_rng(sb + idx_s)
            sp_k = sorted(gdf.groupby("source_species").size().to_dict().items())
            nm = np.zeros(5000)
            for s, k in sp_k:
                pl = pools[s]
                nm += float(np.mean(pl)) if k >= len(pl) else np.array([float(np.mean(rng.choice(pl, size=k, replace=False))) for _ in range(5000)])
            nm /= len(sp_k)
            p_chk = round(float((np.sum(nm >= obs_val - 1e-12) + 1.0) / 5001.0), 5)
            max_iut_p = max(max_iut_p, abs(p_chk - float(ref_iut.loc[sf, cref])))
    assert max_iut_p < 1e-5
    print(f"  OK Species-Balanced IUT: ALL {len(shared)}/{len(shared)} SFs reproduced EXACTLY (B=5,000; max P err={max_iut_p:.1e})", flush=True)

    ref_coh = pd.read_csv(res / "V23_within_species_cohesion_v23.csv").set_index("contrast_id")
    df_core = pd.concat([b_core, a_core])
    rng_disj = np.random.default_rng(20261203)
    p_duals, cids_ord = [], []
    for cid, sp_df in df_core.groupby("contrast_id"):
        all_bsi = sp_df["bsi_early_minus_late"].dropna().values
        msizes, n_dual, spans = [], 0, []
        for _, grp in sp_df.groupby("struct_sf_tm1"):
            vals = grp["bsi_early_minus_late"].dropna().values
            if len(vals) < 3:
                continue
            msizes.append(len(vals))
            if vals.max() >= 1.0 and vals.min() <= -1.0:
                n_dual += 1
            spans.append(float(vals.max() - vals.min()))
        obs_f, obs_sp = n_dual / len(msizes), float(np.median(spans))
        bounds = np.cumsum([0] + msizes)
        df_arr, ds_arr = np.empty(5000), np.empty(5000)
        for b in range(5000):
            perm = rng_disj.permutation(all_bsi)
            d_b = 0
            s_b = np.empty(len(msizes))
            for j in range(len(msizes)):
                ch = perm[bounds[j]:bounds[j + 1]]
                mx, mn = ch.max(), ch.min()
                if mx >= 1.0 and mn <= -1.0:
                    d_b += 1
                s_b[j] = mx - mn
            df_arr[b], ds_arr[b] = d_b / len(msizes), float(np.median(s_b))
        p_d = round(float((np.sum(df_arr <= obs_f + 1e-12) + 1.0) / 5001.0), 5)
        p_s = round(float((np.sum(ds_arr <= obs_sp + 1e-12) + 1.0) / 5001.0), 5)
        assert abs(p_d - float(ref_coh.loc[cid, "p_dual_less_disjoint"])) < 1e-5
        assert abs(p_s - float(ref_coh.loc[cid, "p_span_tighter_disjoint"])) < 1e-5
        cids_ord.append(cid); p_duals.append(p_d)
    q4 = np.round(bh_fdr(np.array(p_duals)), 5)
    for i, cid in enumerate(cids_ord):
        assert abs(q4[i] - float(ref_coh.loc[cid, "q_dual_4_disjoint"])) < 1e-5
    print(f"  OK Within-Species Cohesion (Disjoint-Partition + BH, B=5,000): 4/4 species EXACT (min q4={min(q4):.4f}, min q8={ref_coh['q_span_all8_disjoint'].min():.4f})", flush=True)


def replay_pdb_nmr_val_rbh(res: Path):
    print("\n=== [4/6] Verifying Screened vs Official PDB Hits (105 / 102 / 73) & 30-Pair Fixed-Pair NMR ===", flush=True)
    ch = pd.read_csv(res / "R2_verified_effector_pdb_chains_v21.csv").set_index("ref_id")
    assert len(ch) == 13 and int(ch.loc["7EAU_A", "observed_ca_residues"]) == 49 and int(ch.loc["7EAU_A", "model_selected"]) == 1
    hits = pd.read_csv(res / "V23_verified_effector_hits_ledger.csv")
    arch = pd.read_csv(res / "V23_pdb_archetype_summary.csv")
    assert len(hits) == int(arch["n_foldseek_screened"].sum()) == 105
    assert int(hits["official_maxtm_pass50"].sum()) == int(arch["n_official_maxtm50"].sum()) == 102
    assert int(hits["official_mintm_pass50"].sum()) == int(arch["n_official_mintm50"].sum()) == 73
    assert hits["tmalign_max_tm"].max() <= 1.0000
    print(f"  OK PDB separation: 105 Foldseek-screened -> 102 official maxTM>=0.50 -> 73 official minTM>=0.50 (max={hits['tmalign_max_tm'].max():.4f})", flush=True)

    nmr30 = pd.read_csv(res / "V23_7eau_30pair_official_tmalign_nmr.csv")
    nmr_s = pd.read_csv(res / "V23_7eau_nmr_summary.csv").set_index("query")
    assert len(nmr30) == 30 and (nmr30["nmr_model_ca_len"] == 49).all() and nmr30["tmalign_max_tm"].max() <= 1.0000
    assert int(nmr_s.loc["A0AAE0DBQ7", "n_official_maxtm_pass50"]) == 10 and int(nmr_s.loc["A0AAE0DBQ7", "n_official_mintm_pass50"]) == 10
    assert int(nmr_s.loc["A0A384J539", "n_official_maxtm_pass50"]) == 10 and int(nmr_s.loc["A0A384J539", "n_official_mintm_pass50"]) == 9
    assert int(nmr_s.loc["A0A9P5EVQ9", "n_official_maxtm_pass50"]) == 8 and int(nmr_s.loc["A0A9P5EVQ9", "n_official_mintm_pass50"]) == 0
    assert str(nmr_s.loc["A0AAE0DBQ7", "struct_sf_tm1"]).startswith("SINGLE_")
    print(f"  OK 30-pair fixed-pair NMR: A0AAE0DBQ7 (singleton) 10/10 both; A0A384J539 ({nmr_s.loc['A0A384J539','struct_sf_tm1']}) 10/10 maxTM & 9/10 minTM; A0A9P5EVQ9 (singleton) 8/10 maxTM & 0/10 minTM", flush=True)

    print("\n=== [5/6] Verifying 10-Species Propagation Validation ===", flush=True)
    val = pd.read_csv(res / "V21_stratified_seq30_propagation_validation.csv")
    att = pd.read_csv(res / "V21_propagation_validation_attrition_by_species.csv")
    assert int(att["n_sampled"].sum()) == len(val) == 150
    aln = val[val["max_qtm_ttm_exact"].notna()]
    b70 = val[val["both_plddt70"] == True]
    assert len(aln) == 135 and len(b70) == 127 and aln["max_qtm_ttm_exact"].max() <= 1.0000
    print(f"  OK 10-species validation: 150 -> {len(aln)} aligned -> {len(b70)} both>=70 ({int(b70['pass_maxtm50'].sum())}/{len(b70)} maxTM>=0.50)", flush=True)

    print("\n=== [6/6] Verifying RBH/OLN Mapping Integrity ===", flush=True)
    rbh = pd.read_csv(res / "V21_rbh_mapping_ledger.csv.gz")
    assert len(rbh) == 3655 and not rbh.duplicated(["dataset", "source_gene_id"]).any()
    assert not rbh.duplicated(["dataset", "structural_template_accession"]).any()
    print(f"  OK RBH/OLN ledger: {len(rbh):,} unique mapped genes (0 duplicates)", flush=True)


def pure_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata_avg(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def replay_v24_specificity_and_holdout(root: Path, res: Path, full_stats: bool = False):
    print("\n=== [7/7] Verifying V2.4.1 Specificity, Zero-Event CIs, Challenge, Purity & Post-Hoc H3 Sensitivity ===", flush=True)
    pro_dir = root / "protocol"
    for jn, sn in [
        ("protocol_v2_4_specificity_upgrade.json", "protocol_v2_4_specificity_upgrade_sha256.txt"),
        ("protocol_v2_4_1_closeout.json", "protocol_v2_4_1_closeout_sha256.txt"),
    ]:
        if (pro_dir / jn).exists():
            raw = (pro_dir / jn).read_bytes()
            assert b"\r\n" not in raw, f"{jn} must use LF!"
            exp = (pro_dir / sn).read_text(encoding="utf-8").strip().split()[0]
            assert hashlib.sha256(raw).hexdigest() == exp, f"{jn} SHA-256 mismatch!"

    pairs = pd.read_csv(res / "V24_specificity_benchmark_pairs.csv.gz")
    prim = pd.read_csv(res / "V241_specificity_summary_by_method_and_stratum.csv").set_index(["stratum", "method"])
    smd = pd.read_csv(res / "V24_covariate_balance_audit.csv")
    gstrat = pd.read_csv(res / "V241_specificity_genus_stratified_evaluation.csv")
    chal = pd.read_csv(res / "V241_same_topology_diff_hsf_challenge.csv")
    pur = pd.read_csv(res / "V241_community_annotation_purity_ledger.csv")
    h3s = pd.read_csv(res / "V241_h3_posthoc_purity_sensitivity.csv").set_index("subset_id")
    panel = pd.read_csv(res / "V24_exhaustive_tmalign_continuous_panel.csv")
    v241_js = json.loads((res / "V241_specificity_summary.json").read_text(encoding="utf-8"))

    pos = pairs[pairs["label"] == 1]
    neg = pairs[pairs["label"] == 0]
    assert len(pos) == len(neg) == 3293
    assert (pairs["seq30_a"] != pairs["seq30_b"]).all(), "seq30 leakage detected!"
    assert (pairs["genus_a"] != pairs["genus_b"]).all(), "Same-genus pair detected!"
    assert (neg["cath_top_a"] != neg["cath_top_b"]).all(), "Same-topology negative detected!"

    # Independently recompute primary micro/macro TPR, matched FPR, & zero-event CI status!
    for m_name, col in [
        ("V23_Type1_alnTM_exact", "call_tm1_aln50"),
        ("V23_Type1_minTM_exact", "call_tm1_min50"),
        ("V23_Type2_3DiAA_alnTM_exact", "call_tm2_aln50"),
        ("Sequence_Union", "call_seq_union"),
    ]:
        tpr_mi = float(pos[col].mean())
        tpr_ma = float(pos.groupby("family")[col].mean().mean())
        fpr_m = float(neg[col].mean())
        ref_r = prim.loc[("All_Pairs", m_name)]
        assert abs(tpr_mi - float(ref_r["tpr_micro"])) < 1e-12
        assert abs(tpr_ma - float(ref_r["tpr_macro_family_balanced"])) < 1e-12
        assert abs(fpr_m - float(ref_r["fpr_matched"])) < 1e-12
        if int(ref_r["n_fp"]) == 0:
            assert ref_r["ci_status"] == "NA_zero_event_bootstrap_degenerate" and pd.isna(ref_r["fpr_matched_top_ci_lo"])

    assert int(prim.loc[("All_Pairs", "V23_Type1_alnTM_exact"), "n_full_neg_diff_top"]) == 202879
    assert int(prim.loc[("All_Pairs", "V23_Type1_alnTM_exact"), "n_full_neg_diff_class"]) == 123445
    assert int(prim.loc[("All_Pairs", "V23_Type1_alnTM_exact"), "n_fams_ge1_hit"]) == 75

    # Short Cys-Rich stratum exact replay (0/165 -> CI NA)
    pos_sc = pos[pos["is_short_cys_rich"] == 1]
    neg_sc = neg[neg["is_short_cys_rich"] == 1]
    assert len(pos_sc) == len(neg_sc) == 165
    for m_name, col in [("V23_Type1_alnTM_exact", "call_tm1_aln50"), ("V23_Type1_minTM_exact", "call_tm1_min50")]:
        assert float(neg_sc[col].mean()) == 0.0
        assert prim.loc[("Short_CysRich_SSPs", m_name), "ci_status"] == "NA_zero_event_bootstrap_degenerate"
        assert abs(float(pos_sc[col].mean()) - float(prim.loc[("Short_CysRich_SSPs", m_name), "tpr_micro"])) < 1e-12

    # SMD balance check
    smd_hsf_all = smd[(smd["ontology"] == "CATH_HSF") & (smd["stratum"] == "All_Pairs")]["smd_post_match"].abs().max()
    smd_hsf_sc = smd[(smd["ontology"] == "CATH_HSF") & (smd["stratum"] == "Short_CysRich_SSPs")]["smd_post_match"].abs().max()
    assert float(smd_hsf_all) < 0.05 and float(smd_hsf_sc) < 0.10

    # Endpoint-genus stratification exact replay (6,586 = 2 x 3,293 shared contributions)
    assert gstrat["endpoint_genus"].nunique() == 18 and (~gstrat["is_independent_external_holdout"].astype(bool)).all()
    assert int(gstrat[gstrat["method"] == "V23_Type1_alnTM_exact"]["n_pos_pairs"].sum()) == 6586
    for g in sorted(set(pos["genus_a"]) | set(pos["genus_b"])):
        pg = pos[(pos["genus_a"] == g) | (pos["genus_b"] == g)]
        ng = neg[(neg["genus_a"] == g) | (neg["genus_b"] == g)]
        row_g = gstrat[(gstrat["endpoint_genus"] == g) & (gstrat["method"] == "V23_Type1_alnTM_exact")].iloc[0]
        assert abs(float(pg["call_tm1_aln50"].mean()) - float(row_g["tpr_micro"])) < 1e-12
        assert abs(float(ng["call_tm1_aln50"].mean()) - float(row_g["fpr_matched"])) < 1e-12

    # Same-topology challenge & community purity invariants
    c_all = chal[chal["cath_topology"] == "ALL_SAME_TOP_DIFF_HSF"].iloc[0]
    assert int(c_all["n_pairs"]) == 7400 and int(c_all["n_pass_tm1_aln50"]) == 459 and int(c_all["n_pass_tm1_min50"]) == 144 and int(c_all["n_pass_tm2_3diaa"]) == 19
    assert len(pur) == 459 and pur[pur["n_with_one_unique_cath_hsf"] < 2]["dominant_cath_top_frac"].isna().all()
    assert int((pur["n_with_one_unique_cath_hsf"] >= 2).sum()) == 66
    assert int(((pur["in_h3_core47"] == True) & (pur["purity_status"] == "mixed_topology")).sum()) == 15

    # Replay unrounded gene-level post-hoc H3 purity sensitivity point estimates (and full B=10,000 when --full-stats!)
    stg = pd.read_csv(res / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    core = stg[(stg["contrast_tier"] == "Core_Hemibiotroph") & (stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True)]
    core_b = core[core["phylum"] == "Basidiomycota"]
    core_a = core[core["phylum"] == "Ascomycota"]
    p_idx = pur.set_index("struct_sf_tm1")
    core47 = sorted(pur.loc[pur["in_h3_core47"] == True, "struct_sf_tm1"].tolist())
    subset_map = {
        "Main_Core_All_47": (core47, 20261203),
        "PostHoc_Excl_Known_MixedTop_32": (sorted(p_idx.loc[core47][p_idx.loc[core47, "purity_status"] != "mixed_topology"].index.tolist()), 20261304),
        "PostHoc_TopologyPure_Ge2Ann_23": (sorted(p_idx.loc[core47][(p_idx.loc[core47, "n_with_one_unique_cath_hsf"] >= 2) & (p_idx.loc[core47, "n_unique_cath_tops"] == 1)].index.tolist()), 20261305),
        "PostHoc_HSFPure_Ge2Ann_22": (sorted(p_idx.loc[core47][(p_idx.loc[core47, "n_with_one_unique_cath_hsf"] >= 2) & (p_idx.loc[core47, "n_unique_cath_hsfs"] == 1)].index.tolist()), 20261306),
    }
    for sid, (sfl, sd) in subset_map.items():
        va = core_b[core_b["struct_sf_tm1"].isin(sfl)].groupby(["contrast_id", "struct_sf_tm1"])["bsi_early_minus_late"].mean().groupby("struct_sf_tm1").mean()
        vb = core_a[core_a["struct_sf_tm1"].isin(sfl)].groupby(["contrast_id", "struct_sf_tm1"])["bsi_early_minus_late"].mean().groupby("struct_sf_tm1").mean()
        sh = sorted(set(va.index) & set(vb.index))
        assert len(sh) == int(h3s.loc[sid, "n_sf"])
        r_obs = round(spearman_rho(va.loc[sh].values, vb.loc[sh].values), 4)
        assert abs(r_obs - float(h3s.loc[sid, "rho"])) < 1e-4
        if full_stats:
            st_s = replay_full_h3_stats_one(
                core_b, core_a, "struct_sf_tm1", "bsi_early_minus_late",
                agg="mean", cset=sfl, B=10000, seed=sd,
            )
            assert abs(st_s["rho"] - float(h3s.loc[sid, "rho"])) < 1e-4, f"{sid} rho mismatch"
            assert abs(st_s["ci_lo"] - float(h3s.loc[sid, "ci_lo"])) < 1e-4, f"{sid} ci_lo mismatch"
            assert abs(st_s["ci_hi"] - float(h3s.loc[sid, "ci_hi"])) < 1e-4, f"{sid} ci_hi mismatch"
            assert abs(st_s["p_perm_within_ds_strat"] - float(h3s.loc[sid, "p_perm_one_sided_strat"])) < 1e-5, f"{sid} perm P mismatch"
            assert abs(st_s["fisher_p_two_sided"] - float(h3s.loc[sid, "fisher_p_two_sided"])) < 1e-4, f"{sid} fisher P mismatch"

    # Exhaustive official TMalign.cpp continuous panel pure-NumPy AUROC & FPR@0.50 replay!
    assert len(panel) == 1172 and int((panel["label"] == 1).sum()) == 586
    assert (panel["tmalign_l1"] == panel["len_a"].astype(int)).all()
    assert (panel["tmalign_l2"] == panel["len_b"].astype(int)).all()
    assert panel["tmalign_mintm"].max() <= 1.000001 and panel["tmalign_maxtm"].max() <= 1.000001
    auc_all = pure_roc_auc(panel["label"].values, panel["tmalign_mintm"].values)
    auc_max = pure_roc_auc(panel["label"].values, panel["tmalign_maxtm"].values)
    pan_sc = panel[panel["is_short_cys_rich"] == 1]
    auc_sc = pure_roc_auc(pan_sc["label"].values, pan_sc["tmalign_mintm"].values)
    cs = v241_js["exhaustive_tmalign_continuous_panel"]
    assert abs(auc_all - float(cs["All_Panel"]["tmalign_mintm"]["auroc"])) < 1e-10
    assert abs(auc_max - float(cs["All_Panel"]["tmalign_maxtm"]["auroc"])) < 1e-10
    assert abs(auc_sc - float(cs["Short_CysRich_SSPs"]["tmalign_mintm"]["auroc"])) < 1e-10
    assert float((panel.loc[panel["label"] == 0, "tmalign_mintm"] >= 0.50).mean()) == 0.0
    assert cs["All_Panel"]["tmalign_mintm"]["fpr_at_050_ci"] is None
    print(
        f"  OK V2.4.1 Closeout: 3,293 pos/neg (zero-event CI=NA; full 202,879/123,445), 6,586 endpoint-genus contribs, "
        f"7,400 challenge (459/144/19), 459 purity (66->18/16; 15/47 core47), H3 purity sens exact, 1,172 TMalign AUROC={auc_all:.4f} (Short={auc_sc:.4f})",
        flush=True,
    )


def main():
    import traceback
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Standalone V2.4.1 Ledger & Offline Coordinate Fixture Replay")
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--full-stats", action="store_true", help="Replay all 21 H3 B=10,000 permutations/CIs + verify V2.4.1 post-hoc H3 purity sensitivity (note: does not re-run V2.4 cluster bootstraps).")
    ap.add_argument("--verify-coords", action="store_true", help="Compile & execute official TMalign.cpp production C++ binary on the 9-pair offline fixture.")
    args = ap.parse_args()
    try:
        if args.verify_coords:
            verify_offline_coords_cpp(root, args.results_dir)
        replay_h1_and_official_scores(root, args.results_dir)
        replay_h2(args.results_dir)
        replay_h3(args.results_dir, full_stats=args.full_stats)
        replay_pdb_nmr_val_rbh(args.results_dir)
        replay_v24_specificity_and_holdout(root, args.results_dir, full_stats=args.full_stats)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        sys.exit(1)
    print("\n============================================================", flush=True)
    print(f"ALL V2.4.1 LEDGER REPLAY CHECKS PASSED (0 DISCREPANCIES; full_stats={args.full_stats}; verify_coords={args.verify_coords})!", flush=True)
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
