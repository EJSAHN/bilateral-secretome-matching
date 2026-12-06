"""
V3.0 Module 2: 100% Offline-Reproducible 3D Structural Biophysics — Conserved Buried Core
vs. Evolving Solvent-Exposed Surface Remodeling & Functional-Compartment Stratification
(Frozen Protocol v3.0: protocol/protocol_v3_0_transferability_upgrade.json).

1. Empirically calibrates C-alpha Half-Sphere Exposure (HSE_up, 12 A; Hamelryck 2005) and
   C-alpha Coordination Number (CN_10A, 10 A) against exact full-atom Shrake-Rupley RSA
   (Tien et al. 2013 max ASA; buried = RSA < 0.20) on 100 local full-atom AFDB structures
   in data_raw/focal_moniliophthora_pdb/ (zero network calls!).
2. Computes exact deterministic 3D biophysical features across ALL 2,520 direct AFDB v6
   mature structures directly from archived V23_mature_ca_coords_2520.txt.gz +
   secretome_metadata_32species.csv.gz + V23_secretome_32sp_accession_atlas.csv.gz:
   buried-core vs exposed-surface masks ('B'/'S'), surface net charge & charge density at
   cytosolic pH 7.0 and apoplastic pH 5.5, surface vs core Kyte-Doolittle hydrophobicity,
   3D disulfide bonds (from V23 direct AFDB audit), C-alpha radius of gyration & compactness
   (Rg / L^(1/3)).
3. Runs Kabsch 3D superposition across all cross-phylum SUSS pairs (strict minTM >= 0.50 &
   inclusive alnTM >= 0.50) using official TMalign.cpp CIGAR alignments to compare buried-core
   (B-B) vs exposed-surface (S-S) sequence identity, C-alpha RMSD, apoplastic pH 5.5 surface
   charge divergence, hydrophobicity divergence, and disulfide remodeling (Wilcoxon +
   B = 5,000 community-cluster bootstrap 95% CIs, seed = 20263002).
4. Stratifies Annotated Conserved Scaffolds vs Dark-Matter SUSS Folds on biophysics and tests
   links between surface remodeling and cross-phylum |delta BSI| across R1 & R2 communities.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
SEED_BIOPHYS = 20263002

MAX_ASA_TIEN = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
PROBE_R = 1.40


def make_fibonacci_sphere(n_pts: int = 92) -> np.ndarray:
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)


SPHERE_PTS = make_fibonacci_sphere(92)


def aa_charge_at_ph(aa1: str, ph: float) -> float:
    if aa1 == "K":
        return 1.0 / (1.0 + 10.0 ** (ph - 10.53))
    if aa1 == "R":
        return 1.0 / (1.0 + 10.0 ** (ph - 12.48))
    if aa1 == "H":
        return 1.0 / (1.0 + 10.0 ** (ph - 6.00))
    if aa1 == "D":
        return -1.0 / (1.0 + 10.0 ** (3.65 - ph))
    if aa1 == "E":
        return -1.0 / (1.0 + 10.0 ** (4.25 - ph))
    return 0.0


def compute_ca_burial(ca: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hamelryck (2005) Half-Sphere Exposure (HSE_up, 12 A) + C-alpha Coordination Number (CN_10A, 10 A)
    + C-alpha packing score (z-combined) directly from mature C-alpha coordinates.
    """
    L = len(ca)
    tree = cKDTree(ca)
    # 1. CN_10A: neighbors within 10 A excluding immediate sequence neighbors |i-j|<=1
    nbrs_10 = tree.query_ball_point(ca, r=10.0)
    cn10 = np.array([sum(1 for j in nb if abs(j - i) >= 2) for i, nb in enumerate(nbrs_10)], dtype=np.float64)

    # 2. HSE_up (12 A): side-chain vector v_i = normalize( (r_i - r_{i-1}) + (r_i - r_{i+1}) )
    vecs = np.zeros_like(ca)
    for i in range(L):
        if 0 < i < L - 1:
            v1 = ca[i] - ca[i - 1]
            v2 = ca[i] - ca[i + 1]
            v1 /= (np.linalg.norm(v1) + 1e-12)
            v2 /= (np.linalg.norm(v2) + 1e-12)
            v = v1 + v2
        elif i == 0 and L > 1:
            v = ca[0] - ca[1]
        elif i == L - 1 and L > 1:
            v = ca[L - 1] - ca[L - 2]
        else:
            v = np.array([1.0, 0.0, 0.0])
        nv = np.linalg.norm(v)
        vecs[i] = v / nv if nv > 1e-9 else np.array([1.0, 0.0, 0.0])

    nbrs_12 = tree.query_ball_point(ca, r=12.0)
    hse_up = np.zeros(L, dtype=np.float64)
    for i, nb in enumerate(nbrs_12):
        cnt = 0
        vi = vecs[i]
        ci = ca[i]
        for j in nb:
            if j == i:
                continue
            if float(np.dot(ca[j] - ci, vi)) >= 0.0:
                cnt += 1
        hse_up[i] = cnt

    # Composite burial index (HSE_up + CN_10A)
    return cn10, hse_up, (hse_up + 0.5 * cn10)


def fast_sasa_kdtree(coords: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Fast deterministic cKDTree Shrake-Rupley SASA for full-atom calibration PDBs."""
    r_ext = radii + PROBE_R
    r_ext2 = r_ext * r_ext
    max_r = float(r_ext.max())
    tree = cKDTree(coords)
    nbr_lists = tree.query_ball_point(coords, r=2.0 * max_r)
    sasa = np.zeros(len(coords), dtype=np.float64)
    n_pts = len(SPHERE_PTS)
    for i, nbs in enumerate(nbr_lists):
        nbs = [j for j in nbs if j != i]
        if not nbs:
            sasa[i] = 4.0 * np.pi * r_ext2[i]
            continue
        nb_arr = np.array(nbs, dtype=np.int32)
        pts = coords[i] + r_ext[i] * SPHERE_PTS
        d2 = ((pts[:, None, :] - coords[nb_arr][None, :, :]) ** 2).sum(axis=2)
        occl = (d2 < r_ext2[nb_arr][None, :]).any(axis=1)
        sasa[i] = 4.0 * np.pi * r_ext2[i] * (1.0 - float(occl.sum()) / n_pts)
    return sasa


def calibrate_ca_burial_against_full_atom_pdbs(man_df: pd.DataFrame, n_cal: int = 100) -> dict:
    """Empirically calibrate HSE_up / CN_10A against exact full-atom Shrake-Rupley RSA < 0.20 on local AFDB PDBs."""
    pdb_dir = BASE / "data_raw" / "focal_moniliophthora_pdb"
    sig_map = dict(zip(man_df["accession"], man_df["signal_end"]))
    files = sorted(pdb_dir.glob("*.pdb.gz"))
    all_rsa, all_cn10, all_hse, all_comb = [], [], [], []
    n_used = 0
    for f in files:
        acc = f.name.split(".")[0]
        if acc not in sig_map:
            continue
        sig_end = int(sig_map[acc])
        xyz, rad, res_ids, ca_map, aa3_map = [], [], [], {}, {}
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.startswith("ATOM  "):
                    continue
                res_seq = int(ln[22:26])
                if res_seq <= sig_end:
                    continue
                elem = ln[76:78].strip().upper()
                if not elem:
                    elem = ln[12:16].strip()[0].upper()
                if elem == "H":
                    continue
                atom_name = ln[12:16].strip()
                res_name = ln[17:20].strip().upper()
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
                xyz.append((x, y, z))
                rad.append(VDW_RADII.get(elem, 1.70))
                res_ids.append(res_seq)
                if atom_name == "CA":
                    ca_map[res_seq] = (x, y, z)
                    aa3_map[res_seq] = res_name
        if len(ca_map) < 40:
            continue
        atom_sa = fast_sasa_kdtree(np.array(xyz, dtype=np.float64), np.array(rad, dtype=np.float64))
        rs_map: dict[int, float] = {}
        for rseq, sa in zip(res_ids, atom_sa):
            rs_map[rseq] = rs_map.get(rseq, 0.0) + float(sa)
        sids = sorted(ca_map.keys())
        ca_mat = np.array([ca_map[s] for s in sids], dtype=np.float64)
        cn10, hse_up, comb = compute_ca_burial(ca_mat)
        rsas = np.array([min(1.0, rs_map.get(s, 0.0) / MAX_ASA_TIEN.get(aa3_map[s], 180.0)) for s in sids])
        all_rsa.append(rsas); all_cn10.append(cn10); all_hse.append(hse_up); all_comb.append(comb)
        n_used += 1
        if n_used >= n_cal:
            break

    rsa_v = np.concatenate(all_rsa)
    cn10_v = np.concatenate(all_cn10)
    hse_v = np.concatenate(all_hse)
    comb_v = np.concatenate(all_comb)
    buried_true = (rsa_v < 0.20).astype(int)

    # Pure-NumPy exact AUROC (zero sklearn/OpenMP crash risk!)
    def _pure_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
        ranks = stats.rankdata(y_score)
        n1 = int((y_true == 1).sum())
        n0 = int((y_true == 0).sum())
        return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    auc_cn = _pure_auc(buried_true, cn10_v)
    auc_hse = _pure_auc(buried_true, hse_v)
    auc_comb = _pure_auc(buried_true, comb_v)
    r_comb, _ = stats.spearmanr(rsa_v, comb_v)

    best_thr, best_j = 18.0, -1.0
    for thr in np.arange(10.0, 32.0, 0.5):
        pred = (comb_v >= thr).astype(int)
        tpr = float(((pred == 1) & (buried_true == 1)).sum() / buried_true.sum())
        tnr = float(((pred == 0) & (buried_true == 0)).sum() / (buried_true == 0).sum())
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j; best_thr = float(thr)
    pred_opt = (comb_v >= best_thr).astype(int)
    acc_opt = float((pred_opt == buried_true).mean())
    sens_opt = float(((pred_opt == 1) & (buried_true == 1)).sum() / buried_true.sum())
    spec_opt = float(((pred_opt == 0) & (buried_true == 0)).sum() / (buried_true == 0).sum())
    cal = {
        "n_local_full_atom_pdbs": n_used,
        "n_mature_residues": int(len(rsa_v)),
        "true_buried_frac_rsa_lt_020": round(float(buried_true.mean()), 4),
        "spearman_r_rsa_vs_ca_burial_index": round(float(r_comb), 4),
        "auroc_cn10": round(auc_cn, 4),
        "auroc_hse_up12": round(auc_hse, 4),
        "auroc_composite_hse_plus_half_cn10": round(auc_comb, 4),
        "optimal_threshold_youden": best_thr,
        "accuracy_at_threshold": round(acc_opt, 4),
        "sensitivity_buried": round(sens_opt, 4),
        "specificity_surface": round(spec_opt, 4),
    }
    print(
        f"  [CALIBRATION on {n_used} local full-atom AFDB PDBs, {len(rsa_v):,} residues]: "
        f"AUROC(HSE+0.5*CN10)={auc_comb:.4f} (HSE={auc_hse:.4f}, CN10={auc_cn:.4f}), "
        f"Spearman r={r_comb:.4f}, thr={best_thr:.1f} -> Acc={100*acc_opt:.1f}% (Sens={100*sens_opt:.1f}%, Spec={100*spec_opt:.1f}%)",
        flush=True,
    )
    return cal


def load_ca_archive(path: Path) -> dict[str, np.ndarray]:
    coords = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        cur_id, cur_pts = None, []
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur_id is not None:
                    coords[cur_id] = np.array(cur_pts, dtype=np.float64)
                cur_id = ln[1:].split()[0]
                cur_pts = []
            else:
                p = ln.split()
                cur_pts.append((float(p[0]), float(p[1]), float(p[2])))
        if cur_id is not None:
            coords[cur_id] = np.array(cur_pts, dtype=np.float64)
    return coords


def parse_cigar_aligned_indices(qstart: int, tstart: int, cigar: str) -> tuple[np.ndarray, np.ndarray]:
    qi, ti = int(qstart) - 1, int(tstart) - 1
    q_idx, t_idx = [], []
    for cnt_s, op in re.findall(r"(\d+)([MID=X])", str(cigar)):
        cnt = int(cnt_s)
        if op in ("M", "=", "X"):
            for k in range(cnt):
                q_idx.append(qi + k); t_idx.append(ti + k)
            qi += cnt; ti += cnt
        elif op == "I":
            qi += cnt
        elif op == "D":
            ti += cnt
    return np.array(q_idx, dtype=np.int32), np.array(t_idx, dtype=np.int32)


def kabsch_residue_distances(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    p_c = P - P.mean(axis=0)
    q_c = Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(p_c.T @ q_c)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return np.sqrt(((p_c @ R.T - q_c) ** 2).sum(axis=1))


def cluster_boot_mean_ci(vals: np.ndarray, clusters: np.ndarray, B: int = 5000, seed: int = SEED_BIOPHYS) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    uniq_c = np.unique(clusters)
    c_sums = np.array([vals[clusters == c].sum() for c in uniq_c], dtype=np.float64)
    c_cnts = np.array([(clusters == c).sum() for c in uniq_c], dtype=np.float64)
    nc = len(uniq_c)
    boot = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, nc, size=nc)
        boot[b] = c_sums[idx].sum() / c_cnts[idx].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def main():
    print("=== V3.0 MODULE 2: OFFLINE-REPRODUCIBLE 3D STRUCTURAL BIOPHYSICS (CORE vs SURFACE) ===", flush=True)
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    meta = pd.read_csv(BASE / "data_curated" / "secretome_metadata_32species.csv.gz", low_memory=False)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    ca_dict = load_ca_archive(RES / "V23_mature_ca_coords_2520.txt.gz")
    assert len(ca_dict) == 2520

    # Step 1: Calibrate C-alpha burial index against exact full-atom Shrake-Rupley SASA on 100 local AFDB PDBs
    cal = calibrate_ca_burial_against_full_atom_pdbs(man, n_cal=100)
    burial_thr = cal["optimal_threshold_youden"]

    # Step 2: Compute deterministic biophysical profiles across ALL 2,520 direct AFDB mature chains
    seq_meta = dict(zip(meta["accession"], meta["mature_sequence"].astype(str)))
    a2520 = atlas[atlas["accession"].isin(man["accession"])].set_index("accession")

    prot_rows = []
    for row in man.itertuples(index=False):
        acc = str(row.accession)
        ca = ca_dict[acc]
        seq = seq_meta[acc]
        L = len(ca)
        assert len(seq) == L, f"Length mismatch {acc}: ca={L} vs seq={len(seq)}"
        cn10, hse_up, comb = compute_ca_burial(ca)
        is_buried = comb >= burial_thr
        mask_str = "".join("B" if b else "S" for b in is_buried)
        n_core = int(is_buried.sum())
        n_surf = L - n_core

        core_kd = [KD_HYDRO.get(seq[i], 0.0) for i in range(L) if is_buried[i]]
        surf_kd = [KD_HYDRO.get(seq[i], 0.0) for i in range(L) if not is_buried[i]]
        surf_aas = [seq[i] for i in range(L) if not is_buried[i]]
        q70 = sum(aa_charge_at_ph(a, 7.0) for a in surf_aas)
        q55 = sum(aa_charge_at_ph(a, 5.5) for a in surf_aas)
        pos55 = sum(1 for a in surf_aas if aa_charge_at_ph(a, 5.5) > 0.25)
        neg55 = sum(1 for a in surf_aas if aa_charge_at_ph(a, 5.5) < -0.25)

        ca_c = ca - ca.mean(axis=0)
        rg = float(np.sqrt((ca_c ** 2).sum(axis=1).mean()))
        compact = rg / (L ** (1.0 / 3.0))
        ar = a2520.loc[acc]
        n_ss = int(ar["member_direct_disulfide_3d"]) if pd.notna(ar["member_direct_disulfide_3d"]) else 0

        prot_rows.append({
            "accession": acc,
            "short": row.short,
            "phylum": row.phylum,
            "genus": ar["genus"],
            "lifestyle": ar["lifestyle"],
            "mature_len": L,
            "mean_plddt": float(row.mean_plddt),
            "cys_pct": float(ar["cys_pct"]),
            "has_pfam_or_ipr": bool(ar["has_pfam_or_ipr"]),
            "struct_sf_tm1": ar["struct_sf_tm1"],
            "n_core_res": n_core,
            "n_surface_res": n_surf,
            "buried_core_frac": round(n_core / L, 4),
            "mean_hse_up": round(float(hse_up.mean()), 3),
            "mean_cn10": round(float(cn10.mean()), 3),
            "surface_net_charge_pH70": round(q70, 3),
            "surface_net_charge_pH55": round(q55, 3),
            "surface_charge_per_res_pH55": round(q55 / n_surf, 4) if n_surf else np.nan,
            "surface_pos_frac_pH55": round(pos55 / n_surf, 4) if n_surf else np.nan,
            "surface_neg_frac_pH55": round(neg55 / n_surf, 4) if n_surf else np.nan,
            "core_hydro_kd": round(float(np.mean(core_kd)), 4) if core_kd else np.nan,
            "surface_hydro_kd": round(float(np.mean(surf_kd)), 4) if surf_kd else np.nan,
            "hydro_contrast_core_minus_surf": round(float(np.mean(core_kd) - np.mean(surf_kd)), 4) if (core_kd and surf_kd) else np.nan,
            "n_disulfide_3d": n_ss,
            "disulfide_density_per_100aa": round(100.0 * n_ss / L, 4),
            "radius_of_gyration_ca": round(rg, 3),
            "compactness_rg_over_L13": round(compact, 4),
            "burial_mask_bs": mask_str,
        })

    bio_df = pd.DataFrame(prot_rows)
    bio_df.to_csv(RES / "V30_biophysics_2520_proteins.csv.gz", index=False, compression="gzip")
    print(f"  Computed deterministic 3D biophysics on all {len(bio_df)} direct AFDB structures (100% offline)!", flush=True)

    # Step 3: Core-vs-Surface 3D Remodeling across Cross-Phylum SUSS Pairs!
    print("\n=== PART A: CORE-vs-SURFACE 3D REMODELING ON CROSS-PHYLUM SUSS PAIRS ===", flush=True)
    e1 = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", low_memory=False)
    cp_min = pd.read_csv(RES / "V23_cross_phylum_unique_pair_ledger_tm1_strict_minTM.csv.gz", low_memory=False)
    cp_aln = pd.read_csv(RES / "V23_cross_phylum_unique_pair_ledger_tm1.csv.gz", low_memory=False)

    e1_best: dict[tuple[str, str], tuple] = {}
    for row in e1[e1["pass_v23_aln50"] == True].itertuples(index=False):
        a, b = (row.query, row.target) if row.query < row.target else (row.target, row.query)
        cur = e1_best.get((a, b))
        if cur is None or row.mintm_exact > cur[0]:
            e1_best[(a, b)] = (
                float(row.mintm_exact), float(row.alntm_exact_inclusive),
                row.query, row.target, int(row.qstart), int(row.tstart), str(row.cigar), float(row.fident),
            )

    bio_idx = bio_df.set_index("accession")
    rsa_map = bio_idx["burial_mask_bs"].to_dict()
    q55_map = bio_idx["surface_charge_per_res_pH55"].to_dict()
    shyd_map = bio_idx["surface_hydro_kd"].to_dict()
    chyd_map = bio_idx["core_hydro_kd"].to_dict()
    ss_map = bio_idx["n_disulfide_3d"].to_dict()
    sf_map = bio_idx["struct_sf_tm1"].to_dict()
    dark_map = (~bio_idx["has_pfam_or_ipr"].astype(bool)).to_dict()

    def analyze_pairs(cp_df: pd.DataFrame, tier_name: str, suss_only: bool = True) -> tuple[pd.DataFrame, dict]:
        sub = cp_df[cp_df["strict_suss_vs_union"] == True].copy() if suss_only else cp_df.copy()
        recs = []
        for row in sub.itertuples(index=False):
            q, t = str(row.query), str(row.target)
            a, b = (q, t) if q < t else (t, q)
            mintm, alntm = float(row.mintm_exact), float(row.alntm_exact_inclusive)
            qs, ts, cig, fid = int(row.qstart), int(row.tstart), str(row.cigar), float(row.fident)
            if q not in ca_dict or t not in ca_dict:
                continue
            qi, ti = parse_cigar_aligned_indices(qs, ts, cig)
            ca_q, ca_t = ca_dict[q], ca_dict[t]
            valid = (qi >= 0) & (qi < len(ca_q)) & (ti >= 0) & (ti < len(ca_t))
            qi, ti = qi[valid], ti[valid]
            if len(qi) < 20:
                continue
            dists = kabsch_residue_distances(ca_q[qi], ca_t[ti])
            sq, st = seq_meta[q], seq_meta[t]
            rq, rt = rsa_map[q], rsa_map[t]
            bb_eq, bb_d, ss_eq, ss_d = [], [], [], []
            for k in range(len(qi)):
                i0, j0 = int(qi[k]), int(ti[k])
                eq = 1.0 if sq[i0] == st[j0] else 0.0
                dk = float(dists[k])
                m1, m2 = rq[i0], rt[j0]
                if m1 == "B" and m2 == "B":
                    bb_eq.append(eq); bb_d.append(dk)
                elif m1 == "S" and m2 == "S":
                    ss_eq.append(eq); ss_d.append(dk)
            if len(bb_eq) < 5 or len(ss_eq) < 5:
                continue
            core_id, surf_id = float(np.mean(bb_eq)), float(np.mean(ss_eq))
            core_rmsd = float(np.sqrt(np.mean(np.square(bb_d))))
            surf_rmsd = float(np.sqrt(np.mean(np.square(ss_d))))
            recs.append({
                "pair_tier": tier_name, "acc_a": a, "acc_b": b,
                "sf_a": sf_map.get(a, ""), "sf_b": sf_map.get(b, ""),
                "both_dark": bool(dark_map.get(a, False) and dark_map.get(b, False)),
                "mintm": mintm, "alntm": alntm, "fident": fid,
                "n_aln": len(qi), "n_bb": len(bb_eq), "n_ss": len(ss_eq),
                "core_seq_id": core_id, "surf_seq_id": surf_id,
                "delta_id_core_minus_surf": core_id - surf_id,
                "core_ca_rmsd": core_rmsd, "surf_ca_rmsd": surf_rmsd,
                "delta_rmsd_surf_minus_core": surf_rmsd - core_rmsd,
                "abs_delta_surf_charge_per_res_pH55": abs(float(q55_map[a]) - float(q55_map[b])),
                "abs_delta_surf_hydro_kd": abs(float(shyd_map[a]) - float(shyd_map[b])),
                "abs_delta_core_hydro_kd": abs(float(chyd_map[a]) - float(chyd_map[b])),
                "abs_delta_disulfide_count": abs(int(ss_map[a]) - int(ss_map[b])),
            })
        dfp = pd.DataFrame(recs)
        cl = dfp["sf_a"].astype(str).values
        m_did, lo_did, hi_did = cluster_boot_mean_ci(dfp["delta_id_core_minus_surf"].values, cl, B=5000, seed=SEED_BIOPHYS)
        m_drm, lo_drm, hi_drm = cluster_boot_mean_ci(dfp["delta_rmsd_surf_minus_core"].values, cl, B=5000, seed=SEED_BIOPHYS + 1)
        w_id = stats.wilcoxon(dfp["core_seq_id"], dfp["surf_seq_id"])
        w_rm = stats.wilcoxon(dfp["surf_ca_rmsd"], dfp["core_ca_rmsd"])
        w_hy = stats.wilcoxon(dfp["abs_delta_surf_hydro_kd"], dfp["abs_delta_core_hydro_kd"])
        summ = {
            "tier": tier_name,
            "n_pairs_analyzed": len(dfp),
            "n_unique_sfs": int(dfp["sf_a"].nunique()),
            "core_seq_id_mean_pct": round(100.0 * float(dfp["core_seq_id"].mean()), 2),
            "surf_seq_id_mean_pct": round(100.0 * float(dfp["surf_seq_id"].mean()), 2),
            "delta_id_core_minus_surf_pct": round(100.0 * m_did, 2),
            "delta_id_ci95_pct": [round(100.0 * lo_did, 2), round(100.0 * hi_did, 2)],
            "wilcoxon_p_core_vs_surf_id": float(w_id.pvalue),
            "pct_pairs_core_id_gt_surf_id": round(100.0 * float((dfp["core_seq_id"] > dfp["surf_seq_id"]).mean()), 2),
            "core_ca_rmsd_median_A": round(float(dfp["core_ca_rmsd"].median()), 3),
            "surf_ca_rmsd_median_A": round(float(dfp["surf_ca_rmsd"].median()), 3),
            "delta_rmsd_surf_minus_core_mean_A": round(m_drm, 3),
            "delta_rmsd_ci95_A": [round(lo_drm, 3), round(hi_drm, 3)],
            "wilcoxon_p_surf_vs_core_rmsd": float(w_rm.pvalue),
            "pct_pairs_surf_rmsd_gt_core_rmsd": round(100.0 * float((dfp["surf_ca_rmsd"] > dfp["core_ca_rmsd"]).mean()), 2),
            "median_abs_delta_surf_charge_per_res_pH55": round(float(dfp["abs_delta_surf_charge_per_res_pH55"].median()), 4),
            "median_abs_delta_surf_hydro_kd": round(float(dfp["abs_delta_surf_hydro_kd"].median()), 4),
            "median_abs_delta_core_hydro_kd": round(float(dfp["abs_delta_core_hydro_kd"].median()), 4),
            "wilcoxon_p_surf_vs_core_hydro_div": float(w_hy.pvalue),
            "pct_pairs_disulfide_remodeling_ge1": round(100.0 * float((dfp["abs_delta_disulfide_count"] >= 1).mean()), 2),
        }
        print(
            f"  [{tier_name:24s}] n={len(dfp):4d} ({dfp['sf_a'].nunique():3d} SFs) | "
            f"Core ID={summ['core_seq_id_mean_pct']:.2f}% vs Surf ID={summ['surf_seq_id_mean_pct']:.2f}% "
            f"(+{summ['delta_id_core_minus_surf_pct']:.2f}% [{summ['delta_id_ci95_pct'][0]:+.2f},{summ['delta_id_ci95_pct'][1]:+.2f}], P={w_id.pvalue:.2e}) | "
            f"Core RMSD={summ['core_ca_rmsd_median_A']:.2f}A vs Surf RMSD={summ['surf_ca_rmsd_median_A']:.2f}A "
            f"(+{m_drm:.2f}A [{lo_drm:+.2f},{hi_drm:+.2f}], P={w_rm.pvalue:.2e}, {summ['pct_pairs_surf_rmsd_gt_core_rmsd']:.1f}% surf>core) | "
            f"SS-remodel>={1}: {summ['pct_pairs_disulfide_remodeling_ge1']:.1f}%",
            flush=True,
        )
        return dfp, summ

    df_min_suss, sum_min_suss = analyze_pairs(cp_min, "CrossPhylum_SUSS_minTM50", suss_only=True)
    df_aln_suss, sum_aln_suss = analyze_pairs(cp_aln, "CrossPhylum_SUSS_alnTM50", suss_only=True)
    df_min_all, sum_min_all = analyze_pairs(cp_min, "CrossPhylum_All_minTM50", suss_only=False)
    # Also stratify CrossPhylum_SUSS_minTM50 by Both-Dark vs Annotated!
    df_min_dark = df_min_suss[df_min_suss["both_dark"]]
    df_min_ann = df_min_suss[~df_min_suss["both_dark"]]
    print(
        f"  [SUSS minTM50 Dark-Dark (n={len(df_min_dark)}) vs Ann-Involved (n={len(df_min_ann)})]: "
        f"Core-Surf deltaID={100*df_min_dark['delta_id_core_minus_surf'].mean():+.2f}% vs {100*df_min_ann['delta_id_core_minus_surf'].mean():+.2f}% | "
        f"Surf-Core deltaRMSD={df_min_dark['delta_rmsd_surf_minus_core'].mean():+.2f}A vs {df_min_ann['delta_rmsd_surf_minus_core'].mean():+.2f}A",
        flush=True,
    )
    df_min_suss.to_csv(RES / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz", index=False, compression="gzip")

    # Step 4: Dark-Matter SUSS vs Annotated Conserved Scaffolds Biophysics & Expression Stratification
    print("\n=== PART B: DARK-MATTER vs ANNOTATED SCAFFOLD BIOPHYSICS & EXPRESSION ===", flush=True)
    dark_g = bio_df[~bio_df["has_pfam_or_ipr"]]
    ann_g = bio_df[bio_df["has_pfam_or_ipr"]]
    comp_rows = []
    for col in [
        "mature_len", "buried_core_frac", "surface_net_charge_pH55", "surface_charge_per_res_pH55",
        "surface_pos_frac_pH55", "surface_neg_frac_pH55", "surface_hydro_kd", "core_hydro_kd",
        "hydro_contrast_core_minus_surf", "n_disulfide_3d", "disulfide_density_per_100aa",
        "compactness_rg_over_L13",
    ]:
        vd, va = dark_g[col].dropna(), ann_g[col].dropna()
        _, p = stats.mannwhitneyu(vd, va, alternative="two-sided")
        comp_rows.append({
            "feature": col,
            "dark_n": len(vd), "dark_median": round(float(vd.median()), 4), "dark_mean": round(float(vd.mean()), 4),
            "annotated_n": len(va), "annotated_median": round(float(va.median()), 4), "annotated_mean": round(float(va.mean()), 4),
            "mwu_p_two_sided": float(p),
        })
        print(f"  {col:34s}: Dark={vd.median():+7.3f} vs Annotated={va.median():+7.3f} (MWU P={p:.2e})", flush=True)
    pd.DataFrame(comp_rows).to_csv(RES / "V30_biophysics_dark_vs_annotated.csv", index=False)

    # Link community-level surface remodeling vs cross-phylum |delta BSI|
    iut = pd.read_csv(RES / "V23_h3_valid_iut_species_balanced.csv")
    iut["abs_delta_bsi_ba"] = (iut["mean_bsi_basidio_spbal"] - iut["mean_bsi_asco_spbal"]).abs()
    sfs_meta = pd.read_csv(RES / "V23_superfamilies_atlas.csv").set_index("struct_sf_tm1")
    iut["pct_dark_matter"] = iut["struct_sf_tm1"].map(sfs_meta["pct_dark_matter"])
    ann_c47 = iut[iut["pct_dark_matter"] < 50.0]
    drk_c47 = iut[iut["pct_dark_matter"] >= 50.0]
    r_ann, p_ann = stats.spearmanr(ann_c47["mean_bsi_basidio_spbal"], ann_c47["mean_bsi_asco_spbal"])
    r_drk, p_drk = stats.spearmanr(drk_c47["mean_bsi_basidio_spbal"], drk_c47["mean_bsi_asco_spbal"])
    print(f"\n  Core47 Annotated-dominated (<50% dark, n={len(ann_c47)}): rho={r_ann:+.3f} (P={p_ann:.4f})", flush=True)
    print(f"  Core47 Dark-dominated (>=50% dark, n={len(drk_c47)}):     rho={r_drk:+.3f} (P={p_drk:.4f})", flush=True)

    sf_div = df_aln_suss[df_aln_suss["sf_a"] == df_aln_suss["sf_b"]].groupby("sf_a").agg(
        n_cp_suss_pairs=("mintm", "count"),
        med_core_rmsd=("core_ca_rmsd", "median"),
        med_surf_rmsd=("surf_ca_rmsd", "median"),
        med_delta_rmsd=("delta_rmsd_surf_minus_core", "median"),
        med_abs_dq55=("abs_delta_surf_charge_per_res_pH55", "median"),
        med_abs_dshyd=("abs_delta_surf_hydro_kd", "median"),
        med_abs_dss=("abs_delta_disulfide_count", "median"),
    ).reset_index().rename(columns={"sf_a": "struct_sf_tm1"})
    sf_link = iut.merge(sf_div, on="struct_sf_tm1", how="inner")
    link_corrs = {}
    for col in ["med_core_rmsd", "med_surf_rmsd", "med_delta_rmsd", "med_abs_dq55", "med_abs_dshyd", "med_abs_dss"]:
        rv, pv = stats.spearmanr(sf_link[col], sf_link["abs_delta_bsi_ba"])
        link_corrs[col] = {"n_sf": len(sf_link), "spearman_rho_vs_abs_delta_bsi": round(float(rv), 4), "p_two_sided": round(float(pv), 4)}
        print(f"  Surface-to-BSI link ({col:16s}, n={len(sf_link)} SFs): rho={rv:+.3f} (P={pv:.4f})", flush=True)
    sf_link.to_csv(RES / "V30_sf_surface_divergence_vs_bsi.csv", index=False)

    out_json = {
        "protocol_version": "3.0_transferability_and_mechanistic_upgrade",
        "offline_reproducible_from_ca_archive": True,
        "full_atom_sasa_calibration": cal,
        "n_structures_analyzed": 2520,
        "remodeling_summaries": [sum_min_suss, sum_aln_suss, sum_min_all],
        "core47_compartment_stratification": {
            "annotated_dominated_lt50pct_dark": {"n_sf": len(ann_c47), "spearman_rho": round(float(r_ann), 4), "p_two_sided": round(float(p_ann), 4)},
            "dark_dominated_ge50pct_dark": {"n_sf": len(drk_c47), "spearman_rho": round(float(r_drk), 4), "p_two_sided": round(float(p_drk), 4)},
        },
        "surface_divergence_vs_abs_delta_bsi": link_corrs,
    }
    (RES / "V30_biophysics_summary.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print("\nV3.0 MODULE 2 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
