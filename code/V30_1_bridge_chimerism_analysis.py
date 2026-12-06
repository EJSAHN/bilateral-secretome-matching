"""
V3.0 Module 1: Partial-Domain Bridge Chimerism & Nested Structural Community Regimes
(Frozen Protocol v3.0: protocol/protocol_v3_0_transferability_upgrade.json).

Compares 4 strictly nested, prespecified community-construction regimes on the EXACT same
2,520 direct AFDB v6 pLDDT >= 70 SSPs using verified official TMalign.cpp edge ledgers:
  - R1_alnTM_Louvain_res1:      alntm_exact_inclusive >= 0.50 & cov >= 0.50 (V2.3 baseline)
  - R2_minTM_Louvain_res1:      mintm_exact >= 0.50 & cov >= 0.50 (bilateral full-length fold)
  - R3_minTM_BridgePruned_res1: R2 minus inter-modular bridge edges (Jaccard < 0.10 & min_deg >= 3)
  - R4_3DiAA_Local_Louvain_res1: official local 3Di+AA (E <= 1e-3, alnTM >= 0.50, cov >= 0.50)

Quantifies:
  1. Direct-AFDB orphan rescue vs Sequence Union across regimes.
  2. CATH HSF & Topology annotation purity (strict NaN when <2 eligible annotations, never 1.0).
  3. Mechanistic Bridge Anatomy: asymmetric length ratio, alnTM - minTM partial-domain gap,
     coverage asymmetry, and Jaccard neighborhood overlap for cross-topology vs same-topology edges.
  4. Hub decomposition of SF0001, SF0002, and SF0017 under R1 -> R2 -> R3 -> R4.
  5. Downstream H3 cross-phylum stage-expression concordance (B = 10,000 stratified permutations,
     seed = 20263001) across all 4 regimes.
"""
from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
SEED_LOUVAIN = 20261203
SEED_H3 = 20263001


def parse_cath_hsfs(val) -> list[str]:
    if pd.isna(val) or not str(val).strip():
        return []
    toks = re.findall(r"G3DSA:(\d+\.\d+\.\d+\.\d+)", str(val))
    if not toks:
        toks = re.findall(r"\b(\d+\.\d+\.\d+\.\d+)\b", str(val))
    return sorted(set(toks))


def cath_top(hsf: str) -> str:
    return ".".join(hsf.split(".")[:3])


def build_louvain_communities(nodes: list[str], edges_df: pd.DataFrame, weight_col: str, prune_bridges: bool = False) -> tuple[dict[str, str], nx.Graph, dict]:
    G = nx.Graph()
    for n in sorted(nodes):
        G.add_node(n)
    # Symmetrize identically to V2.3 (max weight per unordered pair)
    pair_w: dict[tuple[str, str], float] = {}
    for q, t, w in zip(edges_df["query"], edges_df["target"], edges_df[weight_col]):
        if q == t or q not in G or t not in G:
            continue
        a, b = (q, t) if q < t else (t, q)
        wf = float(w)
        if wf > pair_w.get((a, b), -1.0):
            pair_w[(a, b)] = wf
    for (a, b), wf in sorted(pair_w.items()):
        G.add_edge(a, b, weight=wf)

    n_edges_before = G.number_of_edges()
    n_pruned = 0
    if prune_bridges:
        deg = dict(G.degree())
        nbrs = {u: set(G.neighbors(u)) for u in G.nodes()}
        to_remove = []
        for u, v in list(G.edges()):
            if min(deg[u], deg[v]) >= 3:
                nu, nv = nbrs[u] - {v}, nbrs[v] - {u}
                union_sz = len(nu | nv)
                jacc = (len(nu & nv) / union_sz) if union_sz > 0 else 0.0
                if jacc < 0.10:
                    to_remove.append((u, v))
        G.remove_edges_from(to_remove)
        n_pruned = len(to_remove)

    # Louvain on non-isolated nodes; singletons get SINGLE_<acc>
    non_iso = [n for n in sorted(G.nodes()) if G.degree(n) > 0]
    G_sub = G.subgraph(non_iso).copy()
    comms = nx.community.louvain_communities(G_sub, weight="weight", resolution=1.0, seed=SEED_LOUVAIN)
    # Deterministic community ordering: descending size, then smallest accession
    comms_sorted = sorted([sorted(c) for c in comms], key=lambda c: (-len(c), c[0]))
    assign: dict[str, str] = {}
    for idx, members in enumerate(comms_sorted, start=1):
        cid = f"C{idx:04d}"
        for m in members:
            assign[m] = cid
    for n in sorted(G.nodes()):
        if n not in assign:
            assign[n] = f"SINGLE_{n}"

    stats_g = {
        "n_edges_before_prune": n_edges_before,
        "n_edges_pruned": n_pruned,
        "n_edges_final": G.number_of_edges(),
        "n_multi_member_comms": len(comms_sorted),
        "n_singletons": sum(1 for v in assign.values() if v.startswith("SINGLE_")),
        "n_total_comms": len(set(assign.values())),
        "largest_comm_size_direct": len(comms_sorted[0]) if comms_sorted else 0,
    }
    return assign, G, stats_g


def evaluate_purity(d2520: pd.DataFrame, comm_col: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for cid, grp in d2520.groupby(comm_col, sort=True):
        one_h = grp[grp["has_one_unique_cath_hsf"]]
        n_one = len(one_h)
        if n_one == 0:
            n_uh, n_ut = 0, 0
            dom_h, dom_hc, dom_hf = "NA_none", 0, np.nan
            dom_t, dom_tc, dom_tf = "NA_none", 0, np.nan
            p_stat = "no_eligible_hsf_indeterminate"
        elif n_one == 1:
            hsf0 = one_h["single_hsf"].iloc[0]
            top0 = one_h["single_top"].iloc[0]
            n_uh, n_ut = 1, 1
            dom_h, dom_hc, dom_hf = hsf0, 1, np.nan
            dom_t, dom_tc, dom_tf = top0, 1, np.nan
            p_stat = "single_eligible_indeterminate"
        else:
            hc = Counter(one_h["single_hsf"])
            tc = Counter(one_h["single_top"])
            n_uh, n_ut = len(hc), len(tc)
            dom_h, dom_hc = hc.most_common(1)[0]
            dom_t, dom_tc = tc.most_common(1)[0]
            dom_hf = dom_hc / n_one
            dom_tf = dom_tc / n_one
            if n_ut >= 2:
                p_stat = "mixed_topology"
            elif n_uh >= 2:
                p_stat = "top_pure_mixed_hsf"
            else:
                p_stat = "hsf_and_top_pure"
        rows.append({
            "comm_id": cid, "n_direct": len(grp), "n_eligible_one_hsf": n_one,
            "n_unique_hsfs": n_uh, "n_unique_tops": n_ut,
            "dom_hsf": dom_h, "dom_hsf_count": dom_hc, "dom_hsf_frac": dom_hf,
            "dom_top": dom_t, "dom_top_count": dom_tc, "dom_top_frac": dom_tf,
            "purity_status": p_stat,
        })
    pdf = pd.DataFrame(rows)
    ge2 = pdf[pdf["n_eligible_one_hsf"] >= 2]
    n_ge2 = len(ge2)
    n_mix_h = int((ge2["n_unique_hsfs"] >= 2).sum())
    n_mix_t = int((ge2["n_unique_tops"] >= 2).sum())
    n_pure_t = int((ge2["n_unique_tops"] == 1).sum())
    n_pure_h = int((ge2["n_unique_hsfs"] == 1).sum())
    tot_elig_ge2 = int(ge2["n_eligible_one_hsf"].sum())
    w_top_purity = float(ge2["dom_top_count"].sum() / tot_elig_ge2) if tot_elig_ge2 > 0 else np.nan
    w_hsf_purity = float(ge2["dom_hsf_count"].sum() / tot_elig_ge2) if tot_elig_ge2 > 0 else np.nan
    n_members_in_mixed_top = int(ge2.loc[ge2["n_unique_tops"] >= 2, "n_direct"].sum())
    summ = {
        "n_comms_ge2_eligible": n_ge2,
        "n_mixed_hsf": n_mix_h,
        "n_mixed_top": n_mix_t,
        "n_pure_top_ge2": n_pure_t,
        "n_pure_hsf_ge2": n_pure_h,
        "pct_comms_top_pure_ge2": round(100.0 * n_pure_t / n_ge2, 2) if n_ge2 else np.nan,
        "member_weighted_top_purity": round(w_top_purity, 4),
        "member_weighted_hsf_purity": round(w_hsf_purity, 4),
        "n_direct_members_in_mixed_top_comms": n_members_in_mixed_top,
        "pct_direct_members_in_mixed_top_comms": round(100.0 * n_members_in_mixed_top / len(d2520), 2),
    }
    return pdf, summ


def main():
    print("=== V3.0 MODULE 1: PARTIAL-DOMAIN BRIDGE CHIMERISM & NESTED REGIMES ===", flush=True)
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    e1 = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", low_memory=False)
    e2 = pd.read_csv(RES / "V23_edge_ledger_tm2_with_cigar.csv.gz", low_memory=False)

    nodes_2520 = sorted(man["accession"].astype(str).unique().tolist())
    assert len(nodes_2520) == 2520, f"Expected 2520 manifest nodes, got {len(nodes_2520)}"

    d2520 = atlas[atlas["accession"].isin(nodes_2520)].copy().reset_index(drop=True)
    assert len(d2520) == 2520
    d2520["uniq_hsfs"] = d2520["gene3d"].apply(parse_cath_hsfs)
    d2520["has_one_unique_cath_hsf"] = d2520["uniq_hsfs"].apply(lambda x: len(x) == 1)
    d2520["single_hsf"] = d2520["uniq_hsfs"].apply(lambda x: x[0] if len(x) == 1 else "")
    d2520["single_top"] = d2520["single_hsf"].apply(lambda x: cath_top(x) if x else "")
    acc_to_top = dict(zip(d2520["accession"], d2520["single_top"]))
    acc_to_hsf = dict(zip(d2520["accession"], d2520["single_hsf"]))
    acc_to_genus = dict(zip(d2520["accession"], d2520["genus"]))
    acc_to_v23sf = dict(zip(d2520["accession"], d2520["struct_sf_tm1"]))

    # Edge subsets for 4 regimes
    e_r1 = e1[e1["pass_v23_aln50"] == True].copy()
    e_r2 = e1[e1["pass_v23_min50"] == True].copy()
    e_r4 = e2[(e2["evalue"] <= 1e-3) & (e2["alntm_exact_inclusive"] >= 0.50) & (e2["min_cov"] >= 0.50)].copy()

    regimes = [
        ("R1_alnTM_Louvain_res1", e_r1, "alntm_exact_inclusive", False),
        ("R2_minTM_Louvain_res1", e_r2, "mintm_exact", False),
        ("R3_minTM_BridgePruned_res1", e_r2, "mintm_exact", True),
        ("R4_3DiAA_Local_Louvain_res1", e_r4, "alntm_exact_inclusive", False),
    ]

    # Import V23_2 stratified_perm_and_ci for exact consistent H3 inference (B=10,000, seed=20263001)
    spec = importlib.util.spec_from_file_location("v23_2", str(BASE / "code" / "V23_2_update_h2_h3_and_atlas.py"))
    m23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m23)

    stg = pd.read_csv(RES / "V23_rnaseq_per_gene_stage_profiles.csv.gz", low_memory=False)
    core = stg[(stg["contrast_tier"] == "Core_Hemibiotroph") & (stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True)].copy()

    # Map every protein in atlas (and core RNA-seq) to its seq30_rep for regime propagation
    # Direct union orphans among the 2,520 direct pLDDT>=70 proteins
    u_orph = d2520[d2520["union_seq_other_genus_sym"] == False].copy()
    n_u_orph = len(u_orph)
    print(f"  Direct pLDDT>=70 union orphans: {n_u_orph}", flush=True)

    regime_rows = []
    graphs = {}
    pur_tables = {}
    for r_id, edf, wcol, do_prune in regimes:
        assign, G, gstat = build_louvain_communities(nodes_2520, edf, wcol, prune_bridges=do_prune)
        graphs[r_id] = G
        d2520[r_id] = d2520["accession"].map(assign)
        # Keep exact V2.3 naming alias for R1 verification
        if r_id == "R1_alnTM_Louvain_res1":
            # Verify ARI = 1.0 against frozen V2.3 struct_sf_tm1!
            from sklearn.metrics import adjusted_rand_score
            ari_check = adjusted_rand_score(d2520["struct_sf_tm1"], d2520[r_id])
            print(f"  [SANITY] R1_alnTM vs frozen V2.3 struct_sf_tm1 ARI = {ari_check:.6f}", flush=True)
            assert ari_check > 0.999999, f"R1 mismatch vs V2.3! ARI={ari_check}"

        # Direct union orphan rescue: has >=1 cross-genus edge in G!
        rescued_set = set()
        for u, v in G.edges():
            if acc_to_genus[u] != acc_to_genus[v]:
                rescued_set.add(u); rescued_set.add(v)
        n_resc_u = int(u_orph["accession"].isin(rescued_set).sum())
        pct_resc_u = round(100.0 * n_resc_u / n_u_orph, 2)

        # Edge-level cross-topology vs same-topology counts among eligible 1-unique-HSF pairs
        n_ed_same_top, n_ed_diff_top, n_ed_same_hsf, n_ed_sametop_diffhsf = 0, 0, 0, 0
        for u, v in G.edges():
            tu, tv = acc_to_top[u], acc_to_top[v]
            if tu and tv:
                if tu == tv:
                    n_ed_same_top += 1
                    if acc_to_hsf[u] == acc_to_hsf[v]:
                        n_ed_same_hsf += 1
                    else:
                        n_ed_sametop_diffhsf += 1
                else:
                    n_ed_diff_top += 1

        pdf, psum = evaluate_purity(d2520, r_id)
        pur_tables[r_id] = pdf
        d2520[f"{r_id}_purity_status"] = d2520[r_id].map(dict(zip(pdf["comm_id"], pdf["purity_status"])))

        # Propagate regime community IDs identically to V2.3 (direct accession takes precedence over seq30_rep!)
        core_r = core.copy()
        core_r["reg_comm"] = core_r["structural_template_accession"].map(assign).fillna(core_r["seq30_rep"].map(assign))
        core_r = core_r[core_r["reg_comm"].notna()].copy()
        cb = core_r[core_r["phylum"] == "Basidiomycota"]
        ca = core_r[core_r["phylum"] == "Ascomycota"]
        # All shared communities under this regime
        res_all = m23.stratified_perm_and_ci(cb, ca, "reg_comm", "bsi_early_minus_late", agg="mean", B=10000, seed=SEED_H3)
        # Also excluding known mixed-topology communities under this regime
        non_mix_ids = set(pdf.loc[pdf["purity_status"] != "mixed_topology", "comm_id"])
        res_nomix = m23.stratified_perm_and_ci(
            cb, ca, "reg_comm", "bsi_early_minus_late", agg="mean",
            common_sfs=sorted(non_mix_ids), B=10000, seed=SEED_H3 + 10,
        )
        # Pure >=2 eligible annotated topology-pure communities
        pure_ids = set(pdf.loc[(pdf["n_eligible_one_hsf"] >= 2) & (pdf["n_unique_tops"] == 1), "comm_id"])
        res_pure = m23.stratified_perm_and_ci(
            cb, ca, "reg_comm", "bsi_early_minus_late", agg="mean",
            common_sfs=sorted(pure_ids), B=10000, seed=SEED_H3 + 20,
        )

        row = {
            "regime_id": r_id,
            **gstat,
            "direct_union_orphans_n": n_u_orph,
            "direct_union_orphans_rescued_n": n_resc_u,
            "direct_union_orphans_rescued_pct": pct_resc_u,
            "graph_edges_annotated_same_hsf": n_ed_same_hsf,
            "graph_edges_annotated_sametop_diffhsf": n_ed_sametop_diffhsf,
            "graph_edges_annotated_diff_top": n_ed_diff_top,
            **psum,
            "h3_all_n_shared": res_all["n_shared"],
            "h3_all_rho": res_all["rho"],
            "h3_all_ci_lo": res_all["ci_lo"],
            "h3_all_ci_hi": res_all["ci_hi"],
            "h3_all_p_strat_1sided": res_all["p_perm_within_ds_strat"],
            "h3_all_fisher_p": res_all["fisher_p_two_sided"],
            "h3_excl_mixedtop_n_shared": res_nomix["n_shared"],
            "h3_excl_mixedtop_rho": res_nomix["rho"],
            "h3_excl_mixedtop_ci_lo": res_nomix["ci_lo"],
            "h3_excl_mixedtop_ci_hi": res_nomix["ci_hi"],
            "h3_excl_mixedtop_p_strat_1sided": res_nomix["p_perm_within_ds_strat"],
            "h3_top_pure_ge2_n_shared": res_pure["n_shared"],
            "h3_top_pure_ge2_rho": res_pure["rho"],
            "h3_top_pure_ge2_ci_lo": res_pure["ci_lo"],
            "h3_top_pure_ge2_ci_hi": res_pure["ci_hi"],
            "h3_top_pure_ge2_p_strat_1sided": res_pure["p_perm_within_ds_strat"],
        }
        regime_rows.append(row)
        print(
            f"  [{r_id:27s}] edges={gstat['n_edges_final']:5d} | resc={pct_resc_u:5.2f}% | "
            f"mixedTop={psum['n_mixed_top']:2d}/{psum['n_comms_ge2_eligible']:2d} (wPur={psum['member_weighted_top_purity']:.4f}, "
            f"memInMix={psum['pct_direct_members_in_mixed_top_comms']:5.1f}%) | "
            f"H3 all (n={res_all['n_shared']:2d}): rho={res_all['rho']:+.3f} [{res_all['ci_lo']:+.3f},{res_all['ci_hi']:+.3f}] P={res_all['p_perm_within_ds_strat']:.4f} | "
            f"H3 nomix (n={res_nomix['n_shared']:2d}): rho={res_nomix['rho']:+.3f} P={res_nomix['p_perm_within_ds_strat']:.4f}",
            flush=True,
        )

    reg_df = pd.DataFrame(regime_rows)
    reg_df.to_csv(RES / "V30_bridge_chimerism_regime_summary.csv", index=False)

    # --- Mechanistic Bridge Edge Anatomy on R1_alnTM ---
    print("\n=== MECHANISTIC BRIDGE ANATOMY (CROSS-TOPOLOGY vs SAME-TOPOLOGY EDGES IN R1) ===", flush=True)
    G1 = graphs["R1_alnTM_Louvain_res1"]
    nbrs1 = {u: set(G1.neighbors(u)) for u in G1.nodes()}
    # Build unordered edge table with full official TM-align geometry
    pair_rec = {}
    for row in e_r1.itertuples(index=False):
        q, t = row.query, row.target
        if q == t or q not in G1 or t not in G1:
            continue
        a, b = (q, t) if q < t else (t, q)
        cur = pair_rec.get((a, b))
        if cur is None or row.alntm_exact_inclusive > cur["alntm"]:
            len_ratio = min(row.qlen, row.tlen) / max(row.qlen, row.tlen)
            pair_rec[(a, b)] = {
                "node_a": a, "node_b": b,
                "alntm": float(row.alntm_exact_inclusive),
                "mintm": float(row.mintm_exact),
                "maxtm": float(row.maxtm_exact),
                "alntm_minus_mintm": float(row.alntm_exact_inclusive - row.mintm_exact),
                "len_ratio": float(len_ratio),
                "cov_asym": float(abs(row.qcov - row.tcov)),
                "min_cov": float(row.min_cov),
                "fident": float(row.fident),
                "pass_mintm50": bool(row.pass_v23_min50),
                "same_v23_comm": acc_to_v23sf[a] == acc_to_v23sf[b],
                "v23_comm_a": acc_to_v23sf[a],
                "v23_comm_b": acc_to_v23sf[b],
            }

    anat_rows = []
    for (a, b), rec in pair_rec.items():
        ta, tb = acc_to_top[a], acc_to_top[b]
        if not (ta and tb):
            continue
        na, nb = nbrs1[a] - {b}, nbrs1[b] - {a}
        uni = len(na | nb)
        jacc = (len(na & nb) / uni) if uni > 0 else 0.0
        if ta != tb:
            cls = "cross_topology_bridge"
        elif acc_to_hsf[a] != acc_to_hsf[b]:
            cls = "same_topology_diff_hsf"
        else:
            cls = "same_hsf_core"
        rec["edge_class"] = cls
        rec["top_a"] = ta; rec["top_b"] = tb
        rec["hsf_a"] = acc_to_hsf[a]; rec["hsf_b"] = acc_to_hsf[b]
        rec["jaccard_r1"] = float(jacc)
        rec["survives_r2_minTM"] = (a, b) in graphs["R2_minTM_Louvain_res1"].edges()
        rec["survives_r3_pruned"] = (a, b) in graphs["R3_minTM_BridgePruned_res1"].edges()
        rec["survives_r4_3diaa"] = (a, b) in graphs["R4_3DiAA_Local_Louvain_res1"].edges()
        anat_rows.append(rec)

    anat_df = pd.DataFrame(anat_rows)
    anat_df.to_csv(RES / "V30_bridge_chimerism_edge_anatomy.csv", index=False)

    # Summary statistics comparing cross_topology_bridge vs same_hsf_core!
    same_c = anat_df[anat_df["edge_class"] == "same_hsf_core"]
    diff_t = anat_df[anat_df["edge_class"] == "cross_topology_bridge"]
    same_td = anat_df[anat_df["edge_class"] == "same_topology_diff_hsf"]
    anatomy_summary = {}
    for feat in ["alntm", "mintm", "alntm_minus_mintm", "len_ratio", "cov_asym", "jaccard_r1"]:
        u_stat, p_val = stats.mannwhitneyu(diff_t[feat], same_c[feat], alternative="two-sided")
        anatomy_summary[feat] = {
            "same_hsf_core_median": round(float(same_c[feat].median()), 4),
            "same_top_diff_hsf_median": round(float(same_td[feat].median()), 4),
            "cross_top_bridge_median": round(float(diff_t[feat].median()), 4),
            "mwu_p_cross_vs_core": float(p_val),
        }
        print(
            f"  Feature {feat:18s}: same_HSF={same_c[feat].median():.3f} | sameTop_diffHSF={same_td[feat].median():.3f} | "
            f"crossTop_bridge={diff_t[feat].median():.3f} (MWU P={p_val:.2e})",
            flush=True,
        )
    print(
        f"  Cross-topology bridge survival: R1={len(diff_t)} (100%) -> R2_minTM={int(diff_t['survives_r2_minTM'].sum())} "
        f"({100*diff_t['survives_r2_minTM'].mean():.1f}%) -> R3_pruned={int(diff_t['survives_r3_pruned'].sum())} "
        f"({100*diff_t['survives_r3_pruned'].mean():.1f}%) -> R4_3DiAA={int(diff_t['survives_r4_3diaa'].sum())} "
        f"({100*diff_t['survives_r4_3diaa'].mean():.1f}%)",
        flush=True,
    )
    print(
        f"  Same-HSF core survival:         R1={len(same_c)} (100%) -> R2_minTM={int(same_c['survives_r2_minTM'].sum())} "
        f"({100*same_c['survives_r2_minTM'].mean():.1f}%) -> R3_pruned={int(same_c['survives_r3_pruned'].sum())} "
        f"({100*same_c['survives_r3_pruned'].mean():.1f}%) -> R4_3DiAA={int(same_c['survives_r4_3diaa'].sum())} "
        f"({100*same_c['survives_r4_3diaa'].mean():.1f}%)",
        flush=True,
    )

    # --- Hub Decomposition of Top Mixed-Topology Mega-Communities (SF0001, SF0002, SF0017, SF0003, SF0005) ---
    hub_rows = []
    for sf_id in ["SF0001", "SF0002", "SF0003", "SF0004", "SF0005", "SF0017"]:
        sub = d2520[d2520["struct_sf_tm1"] == sf_id]
        for r_id, _, _, _ in regimes:
            sub_comms = sub[r_id].unique()
            pdf = pur_tables[r_id].set_index("comm_id")
            sub_p = pdf.loc[sub_comms]
            elig_ge2 = sub_p[sub_p["n_eligible_one_hsf"] >= 2]
            n_elig_mem = int(elig_ge2["n_eligible_one_hsf"].sum())
            w_pur = float(elig_ge2["dom_top_count"].sum() / n_elig_mem) if n_elig_mem > 0 else np.nan
            hub_rows.append({
                "v23_mega_hub": sf_id,
                "n_direct_members": len(sub),
                "regime_id": r_id,
                "n_sub_communities": len(sub_comms),
                "n_multi_member_sub_comms": int(sum(1 for c in sub_comms if not c.startswith("SINGLE_"))),
                "n_mixed_top_sub_comms": int((elig_ge2["n_unique_tops"] >= 2).sum()),
                "weighted_top_purity": round(w_pur, 4) if np.isfinite(w_pur) else np.nan,
            })
    hub_df = pd.DataFrame(hub_rows)
    hub_df.to_csv(RES / "V30_bridge_chimerism_hub_decomposition.csv", index=False)
    print("\n=== MEGA-HUB DECOMPOSITION (SF0001, SF0002, SF0017) ===", flush=True)
    print(hub_df[hub_df["v23_mega_hub"].isin(["SF0001", "SF0002", "SF0017"])].to_string(index=False), flush=True)

    # Save 2,520 regime community assignments + JSON summary
    keep_cols = [
        "accession", "short", "phylum", "genus", "lifestyle", "mature_len", "cys_pct",
        "has_pfam_or_ipr", "single_hsf", "single_top", "has_one_unique_cath_hsf", "struct_sf_tm1",
        "R1_alnTM_Louvain_res1", "R1_alnTM_Louvain_res1_purity_status",
        "R2_minTM_Louvain_res1", "R2_minTM_Louvain_res1_purity_status",
        "R3_minTM_BridgePruned_res1", "R3_minTM_BridgePruned_res1_purity_status",
        "R4_3DiAA_Local_Louvain_res1", "R4_3DiAA_Local_Louvain_res1_purity_status",
    ]
    d2520[keep_cols].to_csv(RES / "V30_regime_community_assignments_2520.csv.gz", index=False, compression="gzip")

    summary_json = {
        "protocol_version": "3.0_transferability_and_mechanistic_upgrade",
        "n_direct_nodes": 2520,
        "edge_anatomy_counts": {
            "n_same_hsf_core_r1": len(same_c),
            "n_same_top_diff_hsf_r1": len(same_td),
            "n_cross_top_bridge_r1": len(diff_t),
            "cross_top_survival_r2_pct": round(100.0 * float(diff_t["survives_r2_minTM"].mean()), 2),
            "cross_top_survival_r3_pct": round(100.0 * float(diff_t["survives_r3_pruned"].mean()), 2),
            "cross_top_survival_r4_pct": round(100.0 * float(diff_t["survives_r4_3diaa"].mean()), 2),
            "same_hsf_survival_r2_pct": round(100.0 * float(same_c["survives_r2_minTM"].mean()), 2),
            "same_hsf_survival_r3_pct": round(100.0 * float(same_c["survives_r3_pruned"].mean()), 2),
            "same_hsf_survival_r4_pct": round(100.0 * float(same_c["survives_r4_3diaa"].mean()), 2),
        },
        "edge_anatomy_features": anatomy_summary,
    }
    (RES / "V30_bridge_chimerism_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print("\nV3.0 MODULE 1 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
