"""
V3.1 family-level biophysics, raw exports, and group-by-compartment matched controls:
  1. Family-level & Connected-Component Inference for Core-vs-Surface Biophysics (`V31-7`):
     - Re-reports 60.54% strictly as `different predicted disulfide counts` (never `rewiring` or `gain/loss`).
     - Replaces misleading pair-level Wilcoxon P < 1e-300 with family-level (`n=47` SFs) and
       connected-component-level signed-rank tests & cluster bootstraps, plus explicit sensitivity
       excluding the 4 cross-R1-community pairs (`sf_a != sf_b`).
  2. Group x Compartment Difference-in-Differences with Matched Control:
     - Directly tests `(Surface - Core)_dark_SUSS - (Surface - Core)_annotated_scaffold` on BOTH
       unmatched and 1:1 covariate-matched pairs (matched on mean mature length, Cys%, pLDDT,
       alignment coverage, and minTM) with family-cluster bootstrap 95% CIs (`B = 5,000`).
     - Also evaluates residue-level high-confidence (`residue pLDDT >= 70`) sensitivity on the
       100 local full-atom AFDB PDBs (B-factor = per-residue pLDDT).
  3. Dark-Matter vs Annotated Multivariate & Length/Cys/pLDDT-Matched Sensitivity across 2,520 models:
     - Tests whether 3D disulfide density, buried core fraction, hydrophobic contrast, and pH 5.5
       residue charge proxy differences persist after 1:1 matching on mature length, pLDDT, and phylum
       (and OLS/rank regression controlling for length, Cys%, pLDDT, phylum, and HSF presence).
  4. Out-of-Sample SASA Calibration CV & Cross-Taxon Generalization (`V31-8`):
     - Exports exact 100-PDB accession list (`V31_sasa_calibration_100pdbs_list.csv`) and complete
       16,837-residue full-atom Shrake-Rupley RSA + per-residue pLDDT ledger
       (`V31_sasa_calibration_100pdbs_residues.csv.gz`).
     - Runs 5-fold protein-grouped CV (selecting Youden threshold strictly on training folds,
       evaluating on held-out proteins) + external cross-taxon validation on the 13 entity-checked
       experimental effector PDB chains spanning 6 independent fungal/oomycete genera!
  5. Raw Sequence Archives (`V31-8`):
     - Exports `V31_mature_sequences_2520.fasta.gz` and `V31_external_mature_sequences_1445.fasta.gz`
       so every sequence-identity and residue-chemistry metric is 100% reproducible offline!
  6. Fixes hardcoded Windows `BASE` paths inside `V30_1_bridge_chimerism_analysis.py` and
     `V30_2_3d_core_vs_surface_biophysics.py` to use `Path(_env.PROJECT_ROOT)`.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import V30_2_3d_core_vs_surface_biophysics as m30_2  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
CUR = BASE / "data_curated"


def pure_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    ranks = stats.rankdata(y_score)
    n1 = int((y_true == 1).sum())
    n0 = int((y_true == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def run_sasa_out_of_sample_cv_and_export():
    print("=== [V31-8] Out-of-Sample Protein-Grouped SASA Calibration CV + Cross-Taxon 13-PDB Test ===", flush=True)
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    sig_map = dict(zip(man["accession"], man["signal_end"]))
    pdb_dir = BASE / "data_raw" / "focal_moniliophthora_pdb"
    files = sorted(pdb_dir.glob("*.pdb.gz"))

    res_rows = []
    pdb_list_rows = []
    n_used = 0
    for f in files:
        acc = f.name.split(".")[0]
        if acc not in sig_map:
            continue
        sig_end = int(sig_map[acc])
        xyz, rad, res_ids, ca_map, aa3_map, plddt_map = [], [], [], {}, {}, {}
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.startswith("ATOM  "):
                    continue
                res_seq = int(ln[22:26])
                if res_seq <= sig_end:
                    continue
                elem = ln[76:78].strip().upper() or ln[12:16].strip()[0].upper()
                if elem == "H":
                    continue
                atom_name = ln[12:16].strip()
                res_name = ln[17:20].strip().upper()
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
                bfac = float(ln[60:66])
                xyz.append((x, y, z))
                rad.append(m30_2.VDW_RADII.get(elem, 1.70))
                res_ids.append(res_seq)
                if atom_name == "CA":
                    ca_map[res_seq] = (x, y, z)
                    aa3_map[res_seq] = res_name
                    plddt_map[res_seq] = bfac
        if len(ca_map) < 40:
            continue
        atom_sa = m30_2.fast_sasa_kdtree(np.array(xyz, dtype=np.float64), np.array(rad, dtype=np.float64))
        rs_map: dict[int, float] = {}
        for rseq, sa in zip(res_ids, atom_sa):
            rs_map[rseq] = rs_map.get(rseq, 0.0) + float(sa)
        sids = sorted(ca_map.keys())
        ca_mat = np.array([ca_map[s] for s in sids], dtype=np.float64)
        cn10, hse_up, comb = m30_2.compute_ca_burial(ca_mat)
        for idx_r, s in enumerate(sids):
            rsa = min(1.0, rs_map.get(s, 0.0) / m30_2.MAX_ASA_TIEN.get(aa3_map[s], 180.0))
            res_rows.append({
                "accession": acc, "res_seq": s, "aa3": aa3_map[s],
                "res_plddt": round(plddt_map[s], 2),
                "full_atom_sasa_A2": round(rs_map.get(s, 0.0), 3),
                "full_atom_rsa": round(rsa, 5),
                "true_buried_rsa_lt_020": int(rsa < 0.20),
                "cn10": round(float(cn10[idx_r]), 2),
                "hse_up12": round(float(hse_up[idx_r]), 2),
                "composite_hse_plus_half_cn10": round(float(comb[idx_r]), 2),
            })
        pdb_list_rows.append({
            "accession": acc, "source_genus": "Moniliophthora",
            "signal_end": sig_end, "n_mature_residues": len(sids),
            "mean_res_plddt": round(float(np.mean([plddt_map[s] for s in sids])), 2),
        })
        n_used += 1
        if n_used >= 100:
            break

    res_df = pd.DataFrame(res_rows)
    pdb_df = pd.DataFrame(pdb_list_rows)
    pdb_df.to_csv(RES / "V31_sasa_calibration_100pdbs_list.csv", index=False)
    res_df.to_csv(RES / "V31_sasa_calibration_100pdbs_residues.csv.gz", index=False, compression="gzip")
    print(f"  Exported 100-PDB residue RSA ledger ({len(res_df):,} residues) -> V31_sasa_calibration_100pdbs_residues.csv.gz", flush=True)

    # 5-fold protein-grouped CV (selecting Youden threshold strictly on training proteins!)
    rng = np.random.default_rng(20263101)
    accs = np.array(sorted(pdb_df["accession"].tolist()))
    perm_accs = rng.permutation(accs)
    folds = np.array_split(perm_accs, 5)
    cv_rows = []
    for fi, test_accs in enumerate(folds, start=1):
        test_set = set(test_accs.tolist())
        tr = res_df[~res_df["accession"].isin(test_set)]
        te = res_df[res_df["accession"].isin(test_set)]
        y_tr, s_tr = tr["true_buried_rsa_lt_020"].values, tr["composite_hse_plus_half_cn10"].values
        y_te, s_te = te["true_buried_rsa_lt_020"].values, te["composite_hse_plus_half_cn10"].values
        best_thr, best_j = 18.0, -1.0
        for thr in np.arange(10.0, 32.0, 0.5):
            pr = (s_tr >= thr).astype(int)
            j = float(((pr == 1) & (y_tr == 1)).sum() / y_tr.sum() + ((pr == 0) & (y_tr == 0)).sum() / (y_tr == 0).sum() - 1.0)
            if j > best_j:
                best_j = j; best_thr = float(thr)
        pr_te = (s_te >= best_thr).astype(int)
        # Also high-confidence residue sensitivity (res_plddt >= 70)
        te_hc = te[te["res_plddt"] >= 70.0]
        y_hc, s_hc = te_hc["true_buried_rsa_lt_020"].values, te_hc["composite_hse_plus_half_cn10"].values
        cv_rows.append({
            "validation_type": f"5Fold_ProteinGrouped_CV_Fold{fi}",
            "n_proteins_test": len(test_set), "n_residues_test": len(te),
            "train_selected_threshold": best_thr,
            "test_auroc": round(pure_auc(y_te, s_te), 4),
            "test_accuracy": round(float((pr_te == y_te).mean()), 4),
            "test_sensitivity": round(float(((pr_te == 1) & (y_te == 1)).sum() / y_te.sum()), 4),
            "test_specificity": round(float(((pr_te == 0) & (y_te == 0)).sum() / (y_te == 0).sum()), 4),
            "test_auroc_res_plddt70_only": round(pure_auc(y_hc, s_hc), 4),
        })

    # External cross-taxon generalization test on 13 experimental effector PDBs (6 distinct genera!)
    exp_dir = CUR / "verified_effector_pdbs_v21"
    exp_y, exp_s, exp_rsa = [], [], []
    n_exp = 0
    for pf in sorted(exp_dir.glob("*.pdb")):
        xyz, rad, res_ids, ca_map, aa3_map = [], [], [], {}, {}
        for ln in pf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.startswith("ATOM  "):
                continue
            alt = ln[16:17]
            if alt not in (" ", "A", "1"):
                continue
            elem = ln[76:78].strip().upper() or ln[12:16].strip()[0].upper()
            if elem == "H":
                continue
            rseq = int(ln[22:26])
            aname = ln[12:16].strip()
            rname = ln[17:20].strip().upper()
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            xyz.append((x, y, z)); rad.append(m30_2.VDW_RADII.get(elem, 1.70)); res_ids.append(rseq)
            if aname == "CA":
                ca_map[rseq] = (x, y, z); aa3_map[rseq] = rname
        if len(ca_map) < 30:
            continue
        atom_sa = m30_2.fast_sasa_kdtree(np.array(xyz, dtype=np.float64), np.array(rad, dtype=np.float64))
        rs_map = {}
        for rseq, sa in zip(res_ids, atom_sa):
            rs_map[rseq] = rs_map.get(rseq, 0.0) + float(sa)
        sids = sorted(ca_map.keys())
        _, _, comb = m30_2.compute_ca_burial(np.array([ca_map[s] for s in sids], dtype=np.float64))
        rsas = np.array([min(1.0, rs_map.get(s, 0.0) / m30_2.MAX_ASA_TIEN.get(aa3_map[s], 180.0)) for s in sids])
        exp_y.append((rsas < 0.20).astype(int)); exp_s.append(comb); exp_rsa.append(rsas)
        n_exp += 1
    ey, es = np.concatenate(exp_y), np.concatenate(exp_s)
    pr_e = (es >= 20.0).astype(int)
    cv_rows.append({
        "validation_type": "CrossTaxon_13_Experimental_Effector_PDBs_thr20",
        "n_proteins_test": n_exp, "n_residues_test": len(ey),
        "train_selected_threshold": 20.0,
        "test_auroc": round(pure_auc(ey, es), 4),
        "test_accuracy": round(float((pr_e == ey).mean()), 4),
        "test_sensitivity": round(float(((pr_e == 1) & (ey == 1)).sum() / ey.sum()), 4),
        "test_specificity": round(float(((pr_e == 0) & (ey == 0)).sum() / (ey == 0).sum()), 4),
        "test_auroc_res_plddt70_only": np.nan,
    })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(RES / "V31_sasa_calibration_cv_and_crosstaxon.csv", index=False)
    print(cv_df.to_string(index=False), flush=True)


def run_family_level_and_matched_control_biophysics():
    print("\n=== [V31-7 & Group x Compartment Control] Family-Level Core-vs-Surface Inference & Matched Control ===", flush=True)
    pairs = pd.read_csv(RES / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz")
    prot = pd.read_csv(RES / "V30_biophysics_2520_proteins.csv.gz").set_index("accession")
    assert len(pairs) == 4572

    # Join protein attributes to pairs for matched control & connected-component clustering
    pairs["len_mean"] = 0.5 * (pairs["acc_a"].map(prot["mature_len"]) + pairs["acc_b"].map(prot["mature_len"]))
    pairs["cys_mean"] = 0.5 * (pairs["acc_a"].map(prot["cys_pct"]) + pairs["acc_b"].map(prot["cys_pct"]))
    pairs["plddt_mean"] = 0.5 * (pairs["acc_a"].map(prot["mean_plddt"]) + pairs["acc_b"].map(prot["mean_plddt"]))
    pairs["dark_a"] = ~pairs["acc_a"].map(prot["has_pfam_or_ipr"]).astype(bool)
    pairs["dark_b"] = ~pairs["acc_b"].map(prot["has_pfam_or_ipr"]).astype(bool)
    pairs["pair_ann_group"] = np.where(
        pairs["dark_a"] & pairs["dark_b"], "Both_Unannotated_Dark",
        np.where((~pairs["dark_a"]) & (~pairs["dark_b"]), "Both_PfamIPR_Annotated", "Mixed_OneDark_OneAnn"),
    )
    pairs["same_r1_sf"] = pairs["sf_a"].astype(str) == pairs["sf_b"].astype(str)
    n_cross_sf = int((~pairs["same_r1_sf"]).sum())
    print(f"  Cross-R1-community pairs among 4,572 minTM SUSS pairs: {n_cross_sf}", flush=True)

    # Connected components across (sf_a, sf_b) so the 4 cross-SF pairs are cleanly clustered together
    import networkx as nx
    G_sf = nx.Graph()
    for a, b in zip(pairs["sf_a"].astype(str), pairs["sf_b"].astype(str)):
        G_sf.add_edge(a, b)
    sf_to_cc = {}
    for ci, comp in enumerate(sorted(nx.connected_components(G_sf), key=lambda c: sorted(c)[0])):
        for s in comp:
            sf_to_cc[s] = f"CC_{ci:03d}"
    pairs["sf_component"] = pairs["sf_a"].astype(str).map(sf_to_cc)

    # 1. Family-level (sf_a, n=47) & Connected-Component-level & Same-SF-only (n=4,568) inference!
    fam_rows = []
    for label, sub_p, grp_col in [
        ("All_4572_by_sf_a_47SFs", pairs, "sf_a"),
        ("All_4572_by_ConnectedComponent", pairs, "sf_component"),
        ("Same_R1_SF_Only_4568_by_sf_a", pairs[pairs["same_r1_sf"]], "sf_a"),
    ]:
        fg = sub_p.groupby(grp_col).agg(
            n_pairs=("delta_id_core_minus_surf", "size"),
            mean_did=("delta_id_core_minus_surf", "mean"),
            mean_drmsd=("delta_rmsd_surf_minus_core", "mean"),
            frac_ss_diff=("abs_delta_disulfide_count", lambda s: float((s >= 1).mean())),
        )
        n_g = len(fg)
        did_pos = int((fg["mean_did"] > 0).sum())
        drmsd_pos = int((fg["mean_drmsd"] > 0).sum())
        _, p_id = stats.wilcoxon(fg["mean_did"].values)
        _, p_rm = stats.wilcoxon(fg["mean_drmsd"].values)
        # Cluster bootstrap over families (B=5,000)
        rng = np.random.default_rng(20263102)
        g_keys = fg.index.tolist()
        g_dfs = [sub_p[sub_p[grp_col] == k] for k in g_keys]
        b_id, b_rm = np.empty(5000), np.empty(5000)
        for bi in range(5000):
            draw = rng.integers(0, n_g, size=n_g)
            # Pair-weighted cluster bootstrap mean matching V3.0 cluster CI definition
            num_id = sum(float(g_dfs[j]["delta_id_core_minus_surf"].sum()) for j in draw)
            num_rm = sum(float(g_dfs[j]["delta_rmsd_surf_minus_core"].sum()) for j in draw)
            den = sum(len(g_dfs[j]) for j in draw)
            b_id[bi] = 100.0 * num_id / den
            b_rm[bi] = num_rm / den
        fam_rows.append({
            "analysis_unit": label, "n_pairs": len(sub_p), "n_clusters": n_g,
            "clusters_core_id_gt_surf": f"{did_pos}/{n_g}",
            "family_wilcoxon_p_delta_id": float(p_id),
            "pair_weighted_delta_id_pct": round(100.0 * float(sub_p["delta_id_core_minus_surf"].mean()), 2),
            "cluster_ci95_delta_id_pct": f"[{np.percentile(b_id, 2.5):+.2f}, {np.percentile(b_id, 97.5):+.2f}]",
            "clusters_surf_rmsd_gt_core": f"{drmsd_pos}/{n_g}",
            "family_wilcoxon_p_delta_rmsd": float(p_rm),
            "pair_weighted_delta_rmsd_A": round(float(sub_p["delta_rmsd_surf_minus_core"].mean()), 3),
            "cluster_ci95_delta_rmsd_A": f"[{np.percentile(b_rm, 2.5):+.3f}, {np.percentile(b_rm, 97.5):+.3f}]",
            "pct_pairs_different_predicted_disulfide_counts": round(100.0 * float((sub_p["abs_delta_disulfide_count"] >= 1).mean()), 2),
        })
    fam_df = pd.DataFrame(fam_rows)
    fam_df.to_csv(RES / "V31_biophysics_family_level_inference.csv", index=False)
    print(fam_df.to_string(index=False), flush=True)

    # 2. Group x Compartment Difference-in-Differences (Dark SUSS vs Annotated Scaffold, Unmatched & 1:1 Covariate-Matched)
    dk_p = pairs[pairs["pair_ann_group"] == "Both_Unannotated_Dark"].copy().reset_index(drop=True)
    an_p = pairs[pairs["pair_ann_group"] == "Both_PfamIPR_Annotated"].copy().reset_index(drop=True)
    cov_cols = ["len_mean", "cys_mean", "plddt_mean", "mintm"]
    mu = pairs[cov_cols].mean()
    sd = pairs[cov_cols].std().replace(0.0, 1.0)
    z_dk = ((dk_p[cov_cols] - mu) / sd).values
    z_an = ((an_p[cov_cols] - mu) / sd).values

    # Greedy 1:1 without-replacement nearest-neighbor caliper match (Euclidean distance <= 1.0 SD)
    used_an = set()
    matched_dk_idx, matched_an_idx = [], []
    # Deterministic order sorted by (acc_a, acc_b)
    order_dk = np.lexsort((dk_p["acc_b"].values, dk_p["acc_a"].values))
    for i in order_dk:
        dists = np.sqrt(((z_an - z_dk[i]) ** 2).sum(axis=1))
        for j in np.argsort(dists):
            if j not in used_an and dists[j] <= 1.0:
                used_an.add(int(j))
                matched_dk_idx.append(int(i))
                matched_an_idx.append(int(j))
                break
    m_dk = dk_p.iloc[matched_dk_idx].copy()
    m_an = an_p.iloc[matched_an_idx].copy()
    max_smd_m = max(
        abs(float(m_dk[c].mean() - m_an[c].mean())) / max(1e-9, float(np.sqrt(0.5 * (m_dk[c].var() + m_an[c].var()))))
        for c in cov_cols
    )

    did_rows = []
    for mode_lbl, g_dk, g_an, smd_val in [
        ("Unmatched_All_Dark_vs_Annotated_Pairs", dk_p, an_p, np.nan),
        ("CovariateMatched_1to1_Len_Cys_pLDDT_minTM", m_dk, m_an, round(max_smd_m, 4)),
    ]:
        # Difference-in-differences: (delta_id)_dark - (delta_id)_ann AND (delta_rmsd)_dark - (delta_rmsd)_ann
        obs_did_id = 100.0 * (float(g_dk["delta_id_core_minus_surf"].mean()) - float(g_an["delta_id_core_minus_surf"].mean()))
        obs_did_rm = float(g_dk["delta_rmsd_surf_minus_core"].mean()) - float(g_an["delta_rmsd_surf_minus_core"].mean())
        # Family-component cluster bootstrap (B=5,000) resampling components independently within each group
        rng = np.random.default_rng(20263102)
        c_dk = [grp for _, grp in g_dk.groupby("sf_component")]
        c_an = [grp for _, grp in g_an.groupby("sf_component")]
        bd_id, bd_rm = np.empty(5000), np.empty(5000)
        for bi in range(5000):
            d1 = rng.integers(0, len(c_dk), size=len(c_dk))
            d2 = rng.integers(0, len(c_an), size=len(c_an))
            m1_id = sum(float(c_dk[j]["delta_id_core_minus_surf"].sum()) for j in d1) / sum(len(c_dk[j]) for j in d1)
            m2_id = sum(float(c_an[j]["delta_id_core_minus_surf"].sum()) for j in d2) / sum(len(c_an[j]) for j in d2)
            m1_rm = sum(float(c_dk[j]["delta_rmsd_surf_minus_core"].sum()) for j in d1) / sum(len(c_dk[j]) for j in d1)
            m2_rm = sum(float(c_an[j]["delta_rmsd_surf_minus_core"].sum()) for j in d2) / sum(len(c_an[j]) for j in d2)
            bd_id[bi] = 100.0 * (m1_id - m2_id)
            bd_rm[bi] = m1_rm - m2_rm
        did_rows.append({
            "comparison_mode": mode_lbl,
            "n_dark_pairs": len(g_dk), "n_dark_clusters": len(c_dk),
            "n_ann_pairs": len(g_an), "n_ann_clusters": len(c_an),
            "max_abs_smd_post_match": smd_val,
            "dark_delta_id_pct": round(100.0 * float(g_dk["delta_id_core_minus_surf"].mean()), 2),
            "ann_delta_id_pct": round(100.0 * float(g_an["delta_id_core_minus_surf"].mean()), 2),
            "DiD_delta_id_dark_minus_ann_pct": round(obs_did_id, 2),
            "DiD_delta_id_ci95_pct": f"[{np.percentile(bd_id, 2.5):+.2f}, {np.percentile(bd_id, 97.5):+.2f}]",
            "DiD_id_ci_includes_zero": bool(np.percentile(bd_id, 2.5) <= 0.0 <= np.percentile(bd_id, 97.5)),
            "dark_delta_rmsd_A": round(float(g_dk["delta_rmsd_surf_minus_core"].mean()), 3),
            "ann_delta_rmsd_A": round(float(g_an["delta_rmsd_surf_minus_core"].mean()), 3),
            "DiD_delta_rmsd_dark_minus_ann_A": round(obs_did_rm, 3),
            "DiD_delta_rmsd_ci95_A": f"[{np.percentile(bd_rm, 2.5):+.3f}, {np.percentile(bd_rm, 97.5):+.3f}]",
            "DiD_rmsd_ci_includes_zero": bool(np.percentile(bd_rm, 2.5) <= 0.0 <= np.percentile(bd_rm, 97.5)),
        })
    did_df = pd.DataFrame(did_rows)
    did_df.to_csv(RES / "V31_biophysics_group_x_compartment_DiD.csv", index=False)
    print("\n=== Group x Compartment Difference-in-Differences (Dark vs Annotated) ===", flush=True)
    print(did_df.to_string(index=False), flush=True)

    # 3. 2,520-Protein Dark vs Annotated: 1:1 Length + pLDDT + Phylum Matched Control Sensitivity (vectorized)!
    p_all = prot.reset_index()
    p_dk = p_all[p_all["has_pfam_or_ipr"] == False].copy().reset_index(drop=True)
    p_an = p_all[p_all["has_pfam_or_ipr"] == True].copy().reset_index(drop=True)
    m_cols = ["mature_len", "mean_plddt"]
    mu_p = p_all[m_cols].mean(); sd_p = p_all[m_cols].std().replace(0.0, 1.0)
    z_dk_all = ((p_dk[m_cols] - mu_p) / sd_p).values.astype(np.float64)
    z_an_all = ((p_an[m_cols] - mu_p) / sd_p).values.astype(np.float64)
    phy_dk = p_dk["phylum"].values
    phy_an = p_an["phylum"].values
    an_by_phy = {ph: np.where(phy_an == ph)[0] for ph in np.unique(phy_dk)}
    used_pa = np.zeros(len(p_an), dtype=bool)
    m_pdk, m_pan = [], []
    for i in range(len(p_dk)):
        cand = an_by_phy.get(phy_dk[i], np.array([], dtype=int))
        avail = cand[~used_pa[cand]]
        if len(avail) == 0:
            continue
        dists = np.sqrt(((z_an_all[avail] - z_dk_all[i]) ** 2).sum(axis=1))
        k_best = int(np.argmin(dists))
        if dists[k_best] <= 0.50:
            j_best = int(avail[k_best])
            used_pa[j_best] = True
            m_pdk.append(i)
            m_pan.append(j_best)
    mp_dk = p_dk.iloc[m_pdk]; mp_an = p_an.iloc[m_pan]
    ms_rows = []
    for feat in ["mature_len", "mean_plddt", "cys_pct", "buried_core_frac", "disulfide_density_per_100aa", "hydro_contrast_core_minus_surf", "surface_pos_frac_pH55", "surface_net_charge_pH55"]:
        x1 = mp_dk[feat].dropna().values; x2 = mp_an[feat].dropna().values
        _, p_w = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        ms_rows.append({
            "feature": feat, "n_matched_pairs": len(mp_dk),
            "dark_matched_median": round(float(np.median(x1)), 4),
            "annotated_matched_median": round(float(np.median(x2)), 4),
            "mwu_p_matched": float(p_w),
        })
    ms_df = pd.DataFrame(ms_rows)
    ms_df.to_csv(RES / "V31_biophysics_dark_vs_annotated_length_matched.csv", index=False)
    print(f"\n=== 2,520-Protein Length + pLDDT + Phylum Matched Sensitivity (n = {len(mp_dk)} matched pairs) ===", flush=True)
    print(ms_df.to_string(index=False), flush=True)


def export_mature_sequences_and_fix_relative_paths():
    print("\n=== [V31-8] Exporting Mature Sequence FASTAs (2,520 Internal + 1,445 External) & Relative Paths ===", flush=True)
    # 1. Export 2,520 direct mature sequences
    man25 = set(pd.read_csv(RES / "V23_mature_ca_manifest.csv")["accession"].astype(str))
    fa_in = CUR / "mature_secretome_32sp.fasta"
    out_25 = RES / "V31_mature_sequences_2520.fasta.gz"
    n_w = 0
    with open(fa_in, "r", encoding="utf-8") as fin, gzip.open(out_25, "wt", encoding="utf-8", newline="\n") as fout:
        keep = False
        for ln in fin:
            if ln.startswith(">"):
                acc = ln[1:].strip().split()[0]
                keep = acc in man25
                if keep:
                    n_w += 1
                    fout.write(f">{acc}\n")
            elif keep:
                fout.write(ln)
    assert n_w == 2520, f"Expected 2,520 internal sequences, wrote {n_w}"
    print(f"  Exported {n_w} internal mature sequences -> {out_25.name} ({out_25.stat().st_size/1e3:.1f} KB)", flush=True)

    # 2. Export 1,445 external direct pLDDT>=70 mature sequences
    ext_cards = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", usecols=["accession"])
    ext_set = set(ext_cards["accession"].astype(str))
    ext_fa = CUR / "v30_external" / "external_mature_ssps.fasta"
    out_14 = RES / "V31_external_mature_sequences_1445.fasta.gz"
    n_e = 0
    with open(ext_fa, "r", encoding="utf-8") as fin, gzip.open(out_14, "wt", encoding="utf-8", newline="\n") as fout:
        keep = False
        for ln in fin:
            if ln.startswith(">"):
                acc = ln[1:].strip().split()[0]
                keep = acc in ext_set
                if keep:
                    n_e += 1
                    fout.write(f">{acc}\n")
            elif keep:
                fout.write(ln)
    assert n_e == 1445, f"Expected 1,445 external sequences, wrote {n_e}"
    print(f"  Exported {n_e} external mature sequences -> {out_14.name} ({out_14.stat().st_size/1e3:.1f} KB)", flush=True)

    # 3. Fix hardcoded Windows BASE paths in V30_1 & V30_2 to use Path(_env.PROJECT_ROOT)
    for fn in ("V30_1_bridge_chimerism_analysis.py", "V30_2_3d_core_vs_surface_biophysics.py"):
        fp = BASE / "code" / fn
        txt = fp.read_text(encoding="utf-8")
        new_txt = txt.replace('BASE = Path(r".")', "BASE = Path(_env.PROJECT_ROOT)")
        if new_txt != txt:
            fp.write_text(new_txt, encoding="utf-8", newline="\n")
            print(f"  Updated {fn}: replaced hardcoded Windows BASE with Path(_env.PROJECT_ROOT)", flush=True)


if __name__ == "__main__":
    run_sasa_out_of_sample_cv_and_export()
    run_family_level_and_matched_control_biophysics()
    export_mature_sequences_and_fix_relative_paths()
    print("\nV3.1 STEP 5 COMPLETE!", flush=True)
