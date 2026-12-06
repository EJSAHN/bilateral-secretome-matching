"""
V3.1 Step 3 (V31-2 & V31-4):
  1. External Risk-Coverage & Error Ablation (`V31-2`):
     - Independently decomposes R1_alnTM, R2_minTM alone (no purity filter), R2 same-target vs
       changed-top-target, and explicit V3.1 decoupled recommendation tiers (`HIGH_HSF_AND_TOP_PURE`,
       `HIGH_TOP_PURE_HSF_MIXED`, `STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED`, `CAUTION`, `ABSTAIN`).
     - Separates full-mode evaluations from strictly matched common-query evaluations.
     - Saves a per-query membership & evaluability ledger (`V31_external_mode_membership_ledger.csv.gz`)
       explicitly reconciling denominator shifts (e.g., R1=533 vs R1/R2 combined=538), plus
       `V31_external_four_errors_ablation.csv`, `V31_external_per_genus_and_hsf_breakdown.csv`,
       and `V31_external_pdb_archetypes_v31.csv` (separating P. nodorum SnTox3 same-genus
       positive control from B. graminis cross-genus structural candidates).
  2. Structural Graph Nesting, 5-Seed Louvain Stability & Full-vs-Pure H3 Audit (`V31-4`):
     - Verifies strict edge nesting R3 subset R2 subset R1 and quantifies R4 non-nested edges
       (1,767 not in R3, 1,722 not in R2, 104 not in R1), describing R4 as an alternative local
       3Di+AA graph rather than a nested regime.
     - Runs explicit 5-seed Louvain stability (primary seed 20261203 vs audit seeds 0, 1, 2, 3)
       independently for EACH of R1, R2, R3, and R4 (`V31_graph_5seed_louvain_stability.csv`).
     - Summarizes singleton growth (326 -> 680), evaluable denominators, same-HSF retention,
       and explicit full (53-60) vs annotation-pure topology-concordant (31-38) H3 results.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"


def parse_one_unique_cath(g3d_val) -> tuple[str | None, str | None]:
    if pd.isna(g3d_val) or not str(g3d_val).strip():
        return None, None
    toks = [t.strip() for t in re.split(r"[;,\s]+", str(g3d_val)) if t.strip()]
    hsfs = sorted({t.replace("G3DSA:", "") for t in toks if re.match(r"^(?:G3DSA:)?\d+\.\d+\.\d+\.\d+$", t)})
    if len(hsfs) != 1:
        return None, None
    hsf = hsfs[0]
    top = ".".join(hsf.split(".")[:3])
    return hsf, top


def run_v31_2_external_ablation():
    print("=== [V31-2] Running External Risk-Coverage, Common-Query & Error Ablation ===", flush=True)
    cards = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", low_memory=False)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    reg = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")

    # Indexed atlas targets (2,520 direct pLDDT>=70 models) with one unique CATH HSF
    a_dir = atlas[atlas["direct_pass_plddt70"] == True].copy()
    tgt_hsf, tgt_top = {}, {}
    for row in a_dir.to_dict(orient="records"):
        h, t = parse_one_unique_cath(row.get("gene3d"))
        if h is not None:
            tgt_hsf[str(row["accession"])] = h
            tgt_top[str(row["accession"])] = t
    atlas_hsf_set = set(tgt_hsf.values())
    print(f"  Indexed 2,520 atlas targets with 1 unique CATH HSF: {len(tgt_hsf)} ({len(atlas_hsf_set)} unique HSFs)", flush=True)

    # Parse query one-unique CATH HSF
    q_hsf_list, q_top_list = [], []
    for v in cards["query_gene3d"]:
        h, t = parse_one_unique_cath(v)
        q_hsf_list.append(h or "")
        q_top_list.append(t or "")
    cards["q_one_hsf"] = q_hsf_list
    cards["q_one_top"] = q_top_list
    cards["q_has_1hsf"] = cards["q_one_hsf"] != ""
    cards["q_hsf_in_atlas"] = cards["q_one_hsf"].isin(atlas_hsf_set)

    # Map R1 target, R2 target, and active best target CATH annotations
    cards["r1_tgt_hsf"] = cards["r1_best_target"].fillna("").astype(str).map(lambda x: tgt_hsf.get(x, ""))
    cards["r1_tgt_top"] = cards["r1_best_target"].fillna("").astype(str).map(lambda x: tgt_top.get(x, ""))
    cards["r2_tgt_hsf"] = cards["r2_best_target"].fillna("").astype(str).map(lambda x: tgt_hsf.get(x, ""))
    cards["r2_tgt_top"] = cards["r2_best_target"].fillna("").astype(str).map(lambda x: tgt_top.get(x, ""))
    cards["best_tgt_hsf"] = cards["best_atlas_target"].fillna("").astype(str).map(lambda x: tgt_hsf.get(x, ""))
    cards["best_tgt_top"] = cards["best_atlas_target"].fillna("").astype(str).map(lambda x: tgt_top.get(x, ""))

    cards["r1_evaluable"] = cards["q_has_1hsf"] & cards["struct_t1_aln50_hit"].astype(bool) & (cards["r1_tgt_hsf"] != "")
    cards["r2_evaluable"] = cards["q_has_1hsf"] & cards["struct_t1_min50_hit"].astype(bool) & (cards["r2_tgt_hsf"] != "")
    cards["best_evaluable"] = cards["q_has_1hsf"] & cards["struct_t1_aln50_hit"].astype(bool) & (cards["best_tgt_hsf"] != "")

    def outcome_label(qh, qt, th, tt, ev):
        if not ev:
            return "not_evaluable"
        if qh == th:
            return "same_hsf"
        if qt == tt:
            return "same_top_diff_hsf"
        return "diff_top_error"

    cards["r1_outcome"] = [outcome_label(qh, qt, th, tt, ev) for qh, qt, th, tt, ev in zip(cards["q_one_hsf"], cards["q_one_top"], cards["r1_tgt_hsf"], cards["r1_tgt_top"], cards["r1_evaluable"])]
    cards["r2_outcome"] = [outcome_label(qh, qt, th, tt, ev) for qh, qt, th, tt, ev in zip(cards["q_one_hsf"], cards["q_one_top"], cards["r2_tgt_hsf"], cards["r2_tgt_top"], cards["r2_evaluable"])]
    cards["best_outcome"] = [outcome_label(qh, qt, th, tt, ev) for qh, qt, th, tt, ev in zip(cards["q_one_hsf"], cards["q_one_top"], cards["best_tgt_hsf"], cards["best_tgt_top"], cards["best_evaluable"])]
    cards["r1_vs_r2_same_target"] = (cards["r1_best_target"].fillna("") == cards["r2_best_target"].fillna("")) & cards["struct_t1_min50_hit"].astype(bool)

    # Save complete per-query membership & evaluability ledger!
    mem_cols = [
        "accession", "short", "genus", "phylum", "class", "kingdom_group",
        "seq_union_hit", "seq_union_hit_bidirectional_sym",
        "struct_t1_aln50_hit", "struct_t1_min50_hit", "struct_t2_3diaa_hit",
        "struct_match_tier", "ref_comm_annotation_support", "usage_recommendation",
        "q_one_hsf", "q_one_top", "q_hsf_in_atlas",
        "r1_best_target", "r1_best_alntm", "r1_best_mintm", "r1_tgt_hsf", "r1_evaluable", "r1_outcome",
        "r2_best_target", "r2_best_alntm", "r2_best_mintm", "r2_tgt_hsf", "r2_evaluable", "r2_outcome",
        "best_atlas_target", "best_tgt_hsf", "best_evaluable", "best_outcome",
        "r1_vs_r2_same_target",
    ]
    cards[mem_cols].to_csv(RES / "V31_external_mode_membership_ledger.csv.gz", index=False, compression="gzip")

    # 1. Full-mode ablation table across kingdom groups & pooled
    mode_specs = [
        ("M1_R1_alnTM_AllAssigned", lambda df: df["struct_t1_aln50_hit"].astype(bool), "r1_evaluable", "r1_outcome", "r1_best_target"),
        ("M2_R2_minTM_Alone_NoPurityFilter", lambda df: df["struct_t1_min50_hit"].astype(bool), "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M2a_R2_minTM_SameTopTargetAsR1", lambda df: df["r1_vs_r2_same_target"].astype(bool), "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M2b_R2_minTM_ChangedTopTargetFromR1", lambda df: df["struct_t1_min50_hit"].astype(bool) & (~df["r1_vs_r2_same_target"].astype(bool)), "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M3a_V31_HIGH_HSF_AND_TOP_PURE", lambda df: df["usage_recommendation"] == "HIGH_CONFIDENCE_HSF_AND_TOP_PURE", "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M3b_V31_HIGH_TOP_PURE_HSF_MIXED", lambda df: df["usage_recommendation"] == "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED", "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M3c_V31_HIGH_ANY_ANNOTATED_PURE_TOP", lambda df: df["usage_recommendation"].isin(["HIGH_CONFIDENCE_HSF_AND_TOP_PURE", "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED"]), "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M3d_V31_STRUCT_MATCH_UNRESOLVED", lambda df: df["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED", "r2_evaluable", "r2_outcome", "r2_best_target"),
        ("M3e_V31_CAUTION_MIXED_OR_PARTIAL", lambda df: df["usage_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN", "best_evaluable", "best_outcome", "best_atlas_target"),
        ("M3f_V31_ABSTAIN_NO_MATCH", lambda df: df["usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH", "best_evaluable", "best_outcome", "best_atlas_target"),
    ]

    full_rows = []
    for kg_label, sub_all in [
        ("Fungi_Unseen_Genera", cards[cards["kingdom_group"] == "Fungi_Unseen_Genera"]),
        ("Oomycota_Outgroup", cards[cards["kingdom_group"] == "Oomycota_Outgroup"]),
        ("ALL_EXTERNAL_10SP", cards),
    ]:
        n_tot = len(sub_all)
        n_q1 = int(sub_all["q_has_1hsf"].sum())
        n_q_in_atl = int(sub_all["q_hsf_in_atlas"].sum())
        for mname, mask_fn, ev_col, out_col, tgt_col in mode_specs:
            sel = sub_all[mask_fn(sub_all)]
            ev = sel[sel[ev_col].astype(bool)]
            n_sel = len(sel)
            n_ev = len(ev)
            n_hsf = int((ev[out_col] == "same_hsf").sum())
            n_st = int((ev[out_col] == "same_top_diff_hsf").sum())
            n_dt = int((ev[out_col] == "diff_top_error").sum())
            tgts = sel[tgt_col].dropna().astype(str)
            tgts = tgts[tgts != ""]
            n_uniq_t = int(tgts.nunique())
            max_reuse = int(tgts.value_counts().max()) if len(tgts) else 0
            full_rows.append({
                "kingdom_group": kg_label,
                "evaluation_mode": mname,
                "n_total_queries": n_tot,
                "n_assigned_all": n_sel,
                "pct_coverage_all": round(100.0 * n_sel / n_tot, 2) if n_tot else 0.0,
                "n_queries_with_1hsf": n_q1,
                "n_queries_hsf_in_atlas": n_q_in_atl,
                "n_evaluable_both_1hsf": n_ev,
                "n_same_hsf": n_hsf,
                "pct_same_hsf_precision": round(100.0 * n_hsf / n_ev, 2) if n_ev else np.nan,
                "n_same_top_diff_hsf": n_st,
                "pct_same_top_diff_hsf": round(100.0 * n_st / n_ev, 2) if n_ev else np.nan,
                "n_diff_top_error": n_dt,
                "pct_diff_top_error": round(100.0 * n_dt / n_ev, 2) if n_ev else np.nan,
                "ci_status_diff_top": "NA_zero_event_bootstrap_degenerate" if (n_ev > 0 and n_dt == 0) else ("not_evaluable" if n_ev == 0 else "positive_event_observed"),
                "full_denom_same_hsf_recall_pct": round(100.0 * n_hsf / n_q_in_atl, 2) if n_q_in_atl else np.nan,
                "n_unique_targets_assigned": n_uniq_t,
                "max_target_reuse": max_reuse,
            })
    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(RES / "V31_external_ablation_full_modes.csv", index=False)

    # 2. Strictly matched common-query ablation & 533 vs 538 reconciliation!
    common_r1_r2 = cards[cards["r1_evaluable"] & cards["r2_evaluable"]].copy()
    r1_only_ev = cards[cards["r1_evaluable"] & (~cards["r2_evaluable"])].copy()
    r2_only_ev = cards[(~cards["r1_evaluable"]) & cards["r2_evaluable"]].copy()
    union_ev = cards[cards["r1_evaluable"] | cards["r2_evaluable"]].copy()
    best_ev = cards[cards["best_evaluable"]].copy()
    print(f"  Denominator reconciliation: R1 evaluable={int(cards['r1_evaluable'].sum())}, R2 evaluable={int(cards['r2_evaluable'].sum())}, "
          f"Both(common)={len(common_r1_r2)}, R1-only={len(r1_only_ev)}, R2-only={len(r2_only_ev)}, Union={len(union_ev)}, Best-target(R2-else-R1)={len(best_ev)}", flush=True)

    common_rows = []
    for subset_name, sub_df, out_col in [
        ("Common_R1_and_R2_Evaluable__Evaluated_by_R1", common_r1_r2, "r1_outcome"),
        ("Common_R1_and_R2_Evaluable__Evaluated_by_R2", common_r1_r2, "r2_outcome"),
        ("Common_R1_and_R2_SameTarget__Evaluated_by_R1_eq_R2", common_r1_r2[common_r1_r2["r1_vs_r2_same_target"]], "r2_outcome"),
        ("Common_R1_and_R2_ChangedTarget__Evaluated_by_R1", common_r1_r2[~common_r1_r2["r1_vs_r2_same_target"]], "r1_outcome"),
        ("Common_R1_and_R2_ChangedTarget__Evaluated_by_R2", common_r1_r2[~common_r1_r2["r1_vs_r2_same_target"]], "r2_outcome"),
        ("R1_Only_Evaluable_Dropped_by_minTM", r1_only_ev, "r1_outcome"),
        ("R2_Only_Evaluable_New_Annotated_Target_Under_minTM", r2_only_ev, "r2_outcome"),
        ("Best_Target_R2_else_R1_Full_Union_Split", best_ev, "best_outcome"),
    ]:
        n_q = len(sub_df)
        n_h = int((sub_df[out_col] == "same_hsf").sum())
        n_st = int((sub_df[out_col] == "same_top_diff_hsf").sum())
        n_dt = int((sub_df[out_col] == "diff_top_error").sum())
        common_rows.append({
            "comparison_slice": subset_name,
            "n_queries": n_q,
            "n_same_hsf": n_h,
            "pct_same_hsf": round(100.0 * n_h / n_q, 2) if n_q else np.nan,
            "n_same_top_diff_hsf": n_st,
            "n_diff_top_error": n_dt,
            "pct_diff_top_error": round(100.0 * n_dt / n_q, 2) if n_q else np.nan,
            "ci_status_diff_top": "NA_zero_event_bootstrap_degenerate" if (n_q > 0 and n_dt == 0) else "positive_event_observed",
        })
    common_df = pd.DataFrame(common_rows)
    common_df.to_csv(RES / "V31_external_ablation_common_query_set.csv", index=False)
    print("\n=== Common-Query & Target-Shift Ablation (Separating Score, Target Re-ranking & Purity) ===", flush=True)
    print(common_df.to_string(index=False), flush=True)

    # 3. Exact 4-error audit table (every R1 diff-top error query traced step-by-step!)
    err4 = cards[cards["r1_outcome"] == "diff_top_error"][[
        "accession", "short", "genus", "kingdom_group", "q_one_hsf", "q_one_top",
        "r1_best_target", "r1_best_alntm", "r1_best_mintm", "r1_tgt_hsf", "r1_tgt_top", "R1_purity_status",
        "struct_t1_min50_hit", "r2_best_target", "r2_best_alntm", "r2_best_mintm", "r2_tgt_hsf", "r2_tgt_top", "R2_purity_status",
        "r2_outcome", "r1_vs_r2_same_target", "struct_match_tier", "ref_comm_annotation_support", "usage_recommendation",
    ]].copy()
    err4.to_csv(RES / "V31_external_four_errors_ablation.csv", index=False)
    print(f"\n  Saved {len(err4)} R1 cross-topology error traces -> V31_external_four_errors_ablation.csv", flush=True)

    # 4. Per-genus & per-HSF breakdown (for R1, R2 alone, and V3.1 annotated-pure HIGH vs UNRESOLVED)
    g_rows = []
    for (kg, genus, short, cls_n), gdf in cards.groupby(["kingdom_group", "genus", "short", "class"]):
        ev_r1 = gdf[gdf["r1_evaluable"]]
        ev_r2 = gdf[gdf["r2_evaluable"]]
        ev_hc = gdf[gdf["r2_evaluable"] & gdf["usage_recommendation"].isin(["HIGH_CONFIDENCE_HSF_AND_TOP_PURE", "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED"])]
        orph_fwd = gdf[~gdf["seq_union_hit"].astype(bool)]
        orph_sym = gdf[~gdf["seq_union_hit_bidirectional_sym"].astype(bool)]
        g_rows.append({
            "kingdom_group": kg, "short": short, "genus": genus, "class": cls_n,
            "n_direct_plddt70": len(gdf),
            "n_orphans_v31_fwd": len(orph_fwd),
            "pct_resc_aln50_v31_fwd": round(100.0 * float(orph_fwd["struct_t1_aln50_hit"].mean()), 2) if len(orph_fwd) else np.nan,
            "pct_resc_min50_v31_fwd": round(100.0 * float(orph_fwd["struct_t1_min50_hit"].mean()), 2) if len(orph_fwd) else np.nan,
            "pct_resc_3diaa_v31_fwd": round(100.0 * float(orph_fwd["struct_t2_3diaa_hit"].mean()), 2) if len(orph_fwd) else np.nan,
            "n_orphans_v31_sym": len(orph_sym),
            "pct_resc_aln50_v31_sym": round(100.0 * float(orph_sym["struct_t1_aln50_hit"].mean()), 2) if len(orph_sym) else np.nan,
            "pct_resc_min50_v31_sym": round(100.0 * float(orph_sym["struct_t1_min50_hit"].mean()), 2) if len(orph_sym) else np.nan,
            "n_high_hsf_pure": int((gdf["usage_recommendation"] == "HIGH_CONFIDENCE_HSF_AND_TOP_PURE").sum()),
            "n_high_top_pure_hsf_mix": int((gdf["usage_recommendation"] == "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED").sum()),
            "n_struct_unresolved": int((gdf["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED").sum()),
            "n_caution": int((gdf["usage_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN").sum()),
            "n_abstain": int((gdf["usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH").sum()),
            "pct_abstain": round(100.0 * float((gdf["usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH").mean()), 2),
            "r1_ev_n": len(ev_r1), "r1_err_n": int((ev_r1["r1_outcome"] == "diff_top_error").sum()),
            "r2_ev_n": len(ev_r2), "r2_err_n": int((ev_r2["r2_outcome"] == "diff_top_error").sum()),
            "hc_ev_n": len(ev_hc), "hc_err_n": int((ev_hc["r2_outcome"] == "diff_top_error").sum()),
        })
    pd.DataFrame(g_rows).to_csv(RES / "V31_external_per_genus_and_hsf_breakdown.csv", index=False)

    # 5. External PDB archetypes explicitly separating same-genus/synonym PDB positive controls
    #    (P. nodorum -> 6WES_A; L. maculans -> 7B76_A [Plenodomus lingam = L. maculans]) vs cross-genus!
    pdb_hits = cards[cards["best_pdb_archetype"].fillna("") != ""].copy()
    pdb_led = pd.read_csv(RES / "R2_verified_effector_pdb_chains_v21.csv")
    pdb_ref_genera = {
        str(r.ref_id): str(r.organism_rcsb).split()[0]
        for r in pdb_led.itertuples(index=False)
    }
    # Taxonomic synonym map: Plenodomus lingam is the current synonym of Leptosphaeria maculans
    syn_canon = {"Plenodomus": "Leptosphaeria", "Passalora": "Fulvia"}
    pdb_hits["pdb_ref_genus"] = pdb_hits["best_pdb_chain"].map(lambda c: pdb_ref_genera.get(str(c), ""))
    q_canon = pdb_hits["genus"].astype(str).map(lambda g: syn_canon.get(g, g))
    r_canon = pdb_hits["pdb_ref_genus"].astype(str).map(lambda g: syn_canon.get(g, g))
    pdb_hits["is_same_genus_as_pdb_ref"] = q_canon == r_canon
    pdb_hits["pdb_validation_role"] = np.where(
        pdb_hits["is_same_genus_as_pdb_ref"],
        "same_genus_or_synonym_pdb_positive_control",
        "cross_genus_structural_candidate",
    )
    arch_rows = []
    for (kg, fam, role), grp in pdb_hits.groupby(["kingdom_group", "best_pdb_archetype", "pdb_validation_role"]):
        arch_rows.append({
            "kingdom_group": kg,
            "best_pdb_archetype": fam,
            "pdb_validation_role": role,
            "n_hits": len(grp),
            "n_min50": int((grp["best_pdb_official_mintm"] >= 0.50).sum()),
            "n_seq_orphans_v31_fwd": int((~grp["seq_union_hit"].astype(bool)).sum()),
            "max_tm": round(float(grp["best_pdb_official_maxtm"].max()), 4),
            "genera_detected": "; ".join(sorted(grp["genus"].unique())),
        })
    arch_df = pd.DataFrame(arch_rows).sort_values(["kingdom_group", "best_pdb_archetype", "pdb_validation_role"])
    arch_df.to_csv(RES / "V31_external_pdb_archetypes_v31.csv", index=False)
    print("\n=== External PDB Archetypes (Separating Same-Genus Positive Controls vs Cross-Genus Candidates) ===", flush=True)
    print(arch_df.to_string(index=False), flush=True)


def run_v31_4_graph_nesting_and_5seed_stability():
    print("\n=== [V31-4] Verifying Graph Edge Nesting (R1 supset R2 supset R3; Separate R4) & 5-Seed Louvain Stability ===", flush=True)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    nodes = sorted(atlas.loc[atlas["direct_pass_plddt70"] == True, "accession"].astype(str).tolist())
    node_set = set(nodes)
    assert len(nodes) == 2520

    e1_df = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", usecols=["query", "target", "alntm_exact_inclusive", "mintm_exact", "qcov", "tcov"])
    e2_df = pd.read_csv(RES / "V23_edge_ledger_tm2_with_cigar.csv.gz", usecols=["query", "target", "alntm_exact_inclusive", "evalue", "qcov", "tcov"])

    def build_undirected_edges(df, mask, weight_col: str) -> dict[tuple[str, str], float]:
        sub = df[mask]
        edges: dict[tuple[str, str], float] = {}
        for q, t, sc in zip(sub["query"].astype(str), sub["target"].astype(str), sub[weight_col].astype(float)):
            if q == t or q not in node_set or t not in node_set:
                continue
            u, v = (q, t) if q < t else (t, q)
            if (u, v) not in edges or sc > edges[(u, v)]:
                edges[(u, v)] = sc
        return edges

    min_c1 = np.minimum(e1_df["qcov"].values, e1_df["tcov"].values)
    min_c2 = np.minimum(e2_df["qcov"].values, e2_df["tcov"].values)
    E_R1 = build_undirected_edges(e1_df, (e1_df["alntm_exact_inclusive"].values >= 0.50) & (min_c1 >= 0.50), "alntm_exact_inclusive")
    E_R2 = build_undirected_edges(e1_df, (e1_df["mintm_exact"].values >= 0.50) & (min_c1 >= 0.50), "mintm_exact")

    # Build R3 by removing Jaccard < 0.10 bridges when min(deg_u, deg_v) >= 3 on R2 (excluding {u, v})
    G2 = nx.Graph()
    G2.add_nodes_from(nodes)
    for (u, v), w in sorted(E_R2.items()):
        G2.add_edge(u, v, weight=w)
    nbrs2 = {n: set(G2.neighbors(n)) for n in nodes}
    E_R3 = {}
    for (u, v), w in E_R2.items():
        if min(len(nbrs2[u]), len(nbrs2[v])) >= 3:
            nu, nv = nbrs2[u] - {v}, nbrs2[v] - {u}
            uni = len(nu | nv)
            jacc = len(nu & nv) / uni if uni else 0.0
            if jacc < 0.10:
                continue
        E_R3[(u, v)] = w

    E_R4 = build_undirected_edges(e2_df, (e2_df["evalue"].values <= 1e-3) & (e2_df["alntm_exact_inclusive"].values >= 0.50) & (min_c2 >= 0.50), "alntm_exact_inclusive")

    s1, s2, s3, s4 = set(E_R1), set(E_R2), set(E_R3), set(E_R4)
    assert s2.issubset(s1), "R2 must be a strict subset of R1!"
    assert s3.issubset(s2), "R3 must be a strict subset of R2!"
    n_r4_not_r3 = len(s4 - s3)
    n_r4_not_r2 = len(s4 - s2)
    n_r4_not_r1 = len(s4 - s1)
    print(f"  Edge counts: R1={len(s1):,}, R2={len(s2):,}, R3={len(s3):,}, R4={len(s4):,}", flush=True)
    print(f"  Strict nesting verified: R3 subset R2 subset R1 (0 violations)!", flush=True)
    print(f"  R4 (alternative local 3Di+AA graph): {n_r4_not_r3:,} edges not in R3, {n_r4_not_r2:,} not in R2, {n_r4_not_r1:,} not in R1!", flush=True)

    # 5-seed Louvain stability audit for EACH graph (primary seed 20261203 vs audit seeds 0, 1, 2, 3)
    assign_ref = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz").set_index("accession")
    reg_v30 = pd.read_csv(RES / "V30_bridge_chimerism_regime_summary.csv").set_index("regime_id")
    seeds = [20261203, 0, 1, 2, 3]
    stab_rows = []
    summary_rows = []
    for rid, ed, relation in [
        ("R1_alnTM_Louvain_res1", E_R1, "Base global aligned-span graph (R1)"),
        ("R2_minTM_Louvain_res1", E_R2, "Nested global full-length filter (R2 subset R1)"),
        ("R3_minTM_BridgePruned_res1", E_R3, "Nested global bridge-pruned filter (R3 subset R2 subset R1)"),
        ("R4_3DiAA_Local_Louvain_res1", E_R4, f"Alternative local 3Di+AA graph (NOT nested: {n_r4_not_r3} edges absent from R3)"),
    ]:
        G = nx.Graph()
        G.add_nodes_from(nodes)
        for (u, v), w in sorted(ed.items()):
            G.add_edge(u, v, weight=w)
        # Recompute primary seed 20261203 on non-isolated subgraph (exact V3.0 construction) and verify ARI = 1.0!
        non_iso = [n for n in nodes if G.degree(n) > 0]
        G_sub = G.subgraph(non_iso).copy()
        part_by_seed = {}
        for sd in seeds:
            comms = nx.community.louvain_communities(G_sub, weight="weight", resolution=1.0, seed=sd)
            lab = {}
            for ci, cset in enumerate(comms):
                for n in cset:
                    lab[n] = f"C{ci}"
            for n in nodes:
                if n not in lab:
                    lab[n] = f"SINGLE_{n}"
            part_by_seed[sd] = [lab[n] for n in nodes]

        saved_labels = assign_ref.loc[nodes, rid].astype(str).tolist()
        ari_vs_saved = float(adjusted_rand_score(saved_labels, part_by_seed[20261203]))
        assert abs(ari_vs_saved - 1.0) < 1e-12, f"{rid} primary seed ARI vs saved != 1.0 ({ari_vs_saved})"

        aris_audit = []
        for sd in seeds[1:]:
            a = float(adjusted_rand_score(part_by_seed[20261203], part_by_seed[sd]))
            aris_audit.append(a)
            stab_rows.append({"graph_id": rid, "primary_seed": 20261203, "audit_seed": sd, "ari_vs_primary": round(a, 6)})

        rr = reg_v30.loc[rid]
        r1_core_n = int(reg_v30.loc["R1_alnTM_Louvain_res1", "graph_edges_annotated_same_hsf"])
        r1_cross_n = int(reg_v30.loc["R1_alnTM_Louvain_res1", "graph_edges_annotated_diff_top"])
        summary_rows.append({
            "graph_id": rid,
            "graph_relationship": relation,
            "n_undirected_edges": len(ed),
            "n_edges_not_in_R1": len(set(ed) - s1),
            "n_edges_not_in_R2": len(set(ed) - s2),
            "n_edges_not_in_R3": len(set(ed) - s3),
            "n_total_comms": int(rr["n_total_comms"]),
            "n_multi_member_comms": int(rr["n_multi_member_comms"]),
            "n_singletons": int(rr["n_singletons"]),
            "pct_singletons": round(100.0 * int(rr["n_singletons"]) / 2520.0, 2),
            "n_comms_ge2_eligible_cath": int(rr["n_comms_ge2_eligible"]),
            "n_mixed_top_comms": int(rr["n_mixed_top"]),
            "n_direct_in_mixed_top_comms": int(rr["n_direct_members_in_mixed_top_comms"]),
            "pct_direct_in_mixed_top_comms": float(rr["pct_direct_members_in_mixed_top_comms"]),
            "member_weighted_top_purity": float(rr["member_weighted_top_purity"]),
            "same_hsf_edges": int(rr["graph_edges_annotated_same_hsf"]),
            "same_hsf_edge_retention_vs_R1_pct": round(100.0 * int(rr["graph_edges_annotated_same_hsf"]) / r1_core_n, 2),
            "cross_top_edges": int(rr["graph_edges_annotated_diff_top"]),
            "cross_top_edge_ratio_vs_R1_pct": round(100.0 * int(rr["graph_edges_annotated_diff_top"]) / r1_cross_n, 2),
            "louvain_ari_primary_vs_saved": round(ari_vs_saved, 6),
            "louvain_audit_4seed_min_ari": round(min(aris_audit), 4),
            "louvain_audit_4seed_median_ari": round(float(np.median(aris_audit)), 4),
            "h3_all_shared_n": int(rr["h3_all_n_shared"]),
            "h3_all_rho": float(rr["h3_all_rho"]),
            "h3_all_ci_lo": float(rr["h3_all_ci_lo"]),
            "h3_all_ci_hi": float(rr["h3_all_ci_hi"]),
            "h3_all_p_1sided": float(rr["h3_all_p_strat_1sided"]),
            "h3_top_pure_ge2_n": int(rr["h3_top_pure_ge2_n_shared"]),
            "h3_top_pure_ge2_rho": float(rr["h3_top_pure_ge2_rho"]),
            "h3_top_pure_ge2_ci_lo": float(rr["h3_top_pure_ge2_ci_lo"]),
            "h3_top_pure_ge2_ci_hi": float(rr["h3_top_pure_ge2_ci_hi"]),
            "h3_top_pure_ge2_p_1sided": float(rr["h3_top_pure_ge2_p_strat_1sided"]),
        })
        print(f"  {rid}: saved ARI={ari_vs_saved:.4f}, 4-seed audit min ARI={min(aris_audit):.4f}; "
              f"singletons={int(rr['n_singletons'])}, H3 all={int(rr['h3_all_n_shared'])} (rho={rr['h3_all_rho']:+.4f}), "
              f"H3 top-pure={int(rr['h3_top_pure_ge2_n_shared'])} (rho={rr['h3_top_pure_ge2_rho']:+.4f})", flush=True)

    pd.DataFrame(stab_rows).to_csv(RES / "V31_graph_5seed_louvain_stability.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(RES / "V31_graph_nesting_and_tradeoff_summary.csv", index=False)


if __name__ == "__main__":
    run_v31_2_external_ablation()
    run_v31_4_graph_nesting_and_5seed_stability()
    print("\nV3.1 STEP 3 COMPLETE!", flush=True)
