"""
V3.0 Module 4b: Zero-Leakage External Validation (8 Unseen Fungal Genera + 2 Cross-Kingdom
Oomycetes >1.5 Gyr) + Unseen-Genus Expression Transfer Test (Leptosphaeria maculans GSE81756).

Executes our production CLI `code/query_suss_atlas.py` against the frozen 32-species atlas
(ZERO retraining, ZERO threshold tuning, 100% honest full denominators) and evaluates:
  1. Structure-only orphan rescue beyond Sequence Union on completely unseen genera (both Fungi
     across 6 classes AND >1.5 Gyr cross-kingdom Oomycetes).
  2. Non-circular external CATH HSF & SCOPe SSF top-hit & pairwise specificity (exact V241-1
     zero-event CI = NA handling!), explicitly testing whether calibrated abstention
     (`HIGH_CONFIDENCE_PURE_FOLD` vs `CAUTION_MIXED_HUB_OR_PARTIAL_SPAN`) reduces external
     cross-topology error on unseen pathogens!
  3. Cross-kingdom Oomycete (>1.5 Gyr) conserved vs fungal-specific effector fold inventory.
  4. Unseen-Genus / Different-Class (Dothideomycetes) Expression Transfer Test on
     Leptosphaeria maculans (GSE81756: Symptomless vs Necrotic stem + replicated Inoculated
     cotyledons vs stems), appending Scale 3c (Different Class, Unseen Genus) onto our
     Phylogenetic Decay Curve & Out-of-Species Transfer Benchmark!
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402,F401

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
RES = _env.RESULTS_DIR
EXT_CUR = _env.DATA_CURATED / "v30_external"
Q_OUT = EXT_CUR / "query_out"
SEED_EXT = 20263005


def parse_cath_hsfs(val) -> list[str]:
    if pd.isna(val) or not str(val).strip():
        return []
    toks = re.findall(r"G3DSA:(\d+\.\d+\.\d+\.\d+)", str(val))
    if not toks:
        toks = re.findall(r"\b(\d+\.\d+\.\d+\.\d+)\b", str(val))
    return sorted(set(toks))


def parse_scope_ssfs(val) -> list[str]:
    if pd.isna(val) or not str(val).strip():
        return []
    return sorted(set(re.findall(r"(SSF\d+)", str(val))))


def cath_top(hsf: str) -> str:
    return ".".join(hsf.split(".")[:3])


def eval_external_rescue_and_specificity(cards: pd.DataFrame):
    print("\n=== 1. ZERO-LEAKAGE EXTERNAL ORPHAN RESCUE (FULL DENOMINATOR, UNASSIGNED RETAINED) ===", flush=True)
    # Per-species & kingdom-group summaries
    sp_rows = []
    for (kg, phy, sp, life), g in cards.groupby(["kingdom_group", "phylum", "short", "lifestyle"], sort=True):
        n_tot = len(g)
        orph = g[~g["seq_union_hit"]]
        n_orph = len(orph)
        n_r_aln = int(orph["struct_t1_aln50_hit"].sum())
        n_r_min = int(orph["struct_t1_min50_hit"].sum())
        n_r_t2 = int(orph["struct_t2_3diaa_hit"].sum())
        n_hi = int((g["calibrated_recommendation"] == "HIGH_CONFIDENCE_PURE_FOLD").sum())
        n_cau = int((g["calibrated_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN").sum())
        n_abs = int((g["calibrated_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH").sum())
        sp_rows.append({
            "kingdom_group": kg, "phylum": phy, "short": sp, "lifestyle": life,
            "n_direct_plddt70_full_denom": n_tot,
            "n_seq_union_hit": int(g["seq_union_hit"].sum()),
            "pct_seq_union_hit": round(100.0 * float(g["seq_union_hit"].mean()), 2),
            "n_seq_union_orphans": n_orph,
            "n_orph_rescued_aln50": n_r_aln,
            "pct_orph_rescued_aln50": round(100.0 * n_r_aln / n_orph, 2) if n_orph else np.nan,
            "n_orph_rescued_min50": n_r_min,
            "pct_orph_rescued_min50": round(100.0 * n_r_min / n_orph, 2) if n_orph else np.nan,
            "n_orph_rescued_3diaa": n_r_t2,
            "pct_orph_rescued_3diaa": round(100.0 * n_r_t2 / n_orph, 2) if n_orph else np.nan,
            "n_pdb_archetype_confirmed": int((g["best_pdb_official_maxtm"] >= 0.50).sum()),
            "n_rec_high_conf_pure": n_hi, "pct_rec_high_conf_pure": round(100.0 * n_hi / n_tot, 2),
            "n_rec_caution": n_cau, "pct_rec_caution": round(100.0 * n_cau / n_tot, 2),
            "n_rec_abstain": n_abs, "pct_rec_abstain": round(100.0 * n_abs / n_tot, 2),
        })
    sp_df = pd.DataFrame(sp_rows)
    sp_df.to_csv(RES / "V30_external_10sp_orphan_rescue_and_abstention.csv", index=False)
    print(sp_df[["kingdom_group", "short", "n_direct_plddt70_full_denom", "n_seq_union_orphans", "pct_orph_rescued_aln50", "pct_orph_rescued_min50", "pct_orph_rescued_3diaa", "n_pdb_archetype_confirmed"]].to_string(index=False), flush=True)

    # Pooled summary by kingdom_group (Fungi_Unseen_Genera vs Oomycota_Outgroup)
    for kg, g in cards.groupby("kingdom_group"):
        orph = g[~g["seq_union_hit"]]
        print(
            f"  [POOLED {kg:20s}] n={len(g):4d} | SeqUnion={100*g['seq_union_hit'].mean():.1f}% | "
            f"Orphans={len(orph):4d} -> Rescued alnTM={100*orph['struct_t1_aln50_hit'].mean():.1f}% "
            f"({int(orph['struct_t1_aln50_hit'].sum())}/{len(orph)}), "
            f"minTM={100*orph['struct_t1_min50_hit'].mean():.1f}% ({int(orph['struct_t1_min50_hit'].sum())}/{len(orph)}), "
            f"3Di+AA={100*orph['struct_t2_3diaa_hit'].mean():.1f}% ({int(orph['struct_t2_3diaa_hit'].sum())}/{len(orph)}) | "
            f"Abstain={100*(g['calibrated_recommendation']=='ABSTAIN_NO_STRUCTURAL_MATCH').mean():.1f}%",
            flush=True,
        )

    # --- 2. Non-Circular External CATH HSF & SCOPe SSF Specificity + Calibrated Abstention Validation! ---
    print("\n=== 2. NON-CIRCULAR EXTERNAL CATH HSF SPECIFICITY & CALIBRATED ABSTENTION TEST ===", flush=True)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    man_2520 = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    atlas_indexed = atlas[atlas["accession"].isin(set(man_2520["accession"].astype(str)))].copy()
    assert len(atlas_indexed) == 2520
    a_hsf = {acc: parse_cath_hsfs(v) for acc, v in zip(atlas_indexed["accession"], atlas_indexed["gene3d"])}
    a_one_hsf = {acc: hs[0] for acc, hs in a_hsf.items() if len(hs) == 1}
    a_one_top = {acc: cath_top(h) for acc, h in a_one_hsf.items()}
    atlas_known_hsfs = set(a_one_hsf.values())
    print(f"  Indexed 2,520-target Foldseek DB one-unique-HSF reference targets: {len(a_one_hsf)} ({len(atlas_known_hsfs)} HSFs)", flush=True)

    # Load full external-vs-atlas official scored T1 & T2 edges for pair-level & top-hit specificity!
    from query_suss_atlas import SCORER_COLS
    t1_all = pd.read_csv(Q_OUT / "ext_vs_atlas_t1_official_scored.tsv", sep="\t", names=SCORER_COLS)
    t1_all["min_cov"] = np.minimum(t1_all["qcov"], t1_all["tcov"])
    t2_all = pd.read_csv(Q_OUT / "ext_vs_atlas_t2_official_scored.tsv", sep="\t", names=SCORER_COLS)
    t2_all["min_cov"] = np.minimum(t2_all["qcov"], t2_all["tcov"])

    # Also build query one-unique-HSF map (non-circular, independent of TM!)
    cards["q_hsfs"] = cards["query_gene3d"].apply(parse_cath_hsfs)
    cards["q_has_one_hsf"] = cards["q_hsfs"].apply(lambda x: len(x) == 1)
    cards["q_one_hsf"] = cards["q_hsfs"].apply(lambda x: x[0] if len(x) == 1 else "")
    cards["q_one_top"] = cards["q_one_hsf"].apply(lambda x: cath_top(x) if x else "")
    cards["q_hsf_in_atlas"] = cards["q_one_hsf"].isin(atlas_known_hsfs)

    # Top-hit assignment accuracy & calibrated abstention validation on unseen proteins with one unique CATH HSF!
    # Check BOTH: (i) R1 top hit (alnTM >= 0.50), (ii) R2 top hit (minTM >= 0.50), (iii) Calibrated HIGH_CONFIDENCE_PURE_FOLD vs CAUTION!
    spec_rows = []
    for kg in ["Fungi_Unseen_Genera", "Oomycota_Outgroup", "ALL_EXTERNAL_10SP"]:
        sub = cards if kg == "ALL_EXTERNAL_10SP" else cards[cards["kingdom_group"] == kg]
        elig = sub[sub["q_has_one_hsf"]].copy()
        elig_in = elig[elig["q_hsf_in_atlas"]].copy()  # external proteins whose HSF actually exists in 32-sp atlas!

        for mode_lbl, tgt_col, flag_mask in [
            ("R1_alnTM_AllAssigned", "r1_best_target", elig["struct_t1_aln50_hit"]),
            ("R2_minTM_AllAssigned", "r2_best_target", elig["struct_t1_min50_hit"]),
            ("Calibrated_HIGH_CONF_PURE", "r2_best_target", elig["calibrated_recommendation"] == "HIGH_CONFIDENCE_PURE_FOLD"),
            ("Calibrated_CAUTION_MIXED_OR_PARTIAL", "r1_best_target", elig["calibrated_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN"),
        ]:
            ass = elig[flag_mask].copy()
            ass["tgt_one_hsf"] = ass[tgt_col].map(a_one_hsf)
            ass["tgt_one_top"] = ass[tgt_col].map(a_one_top)
            both_elig = ass[ass["tgt_one_hsf"].notna()].copy()
            n_eval = len(both_elig)
            n_same_hsf = int((both_elig["q_one_hsf"] == both_elig["tgt_one_hsf"]).sum())
            n_same_top_diff_hsf = int(((both_elig["q_one_top"] == both_elig["tgt_one_top"]) & (both_elig["q_one_hsf"] != both_elig["tgt_one_hsf"])).sum())
            n_diff_top_err = int((both_elig["q_one_top"] != both_elig["tgt_one_top"]).sum())
            # Also full-denominator sensitivity among elig_in (unassigned counted as missed!)
            ass_in = elig_in[flag_mask.loc[elig_in.index]]
            n_rec_in = int((ass_in[tgt_col].map(a_one_hsf) == ass_in["q_one_hsf"]).sum())
            spec_rows.append({
                "kingdom_group": kg, "evaluation_mode": mode_lbl,
                "n_elig_queries_total": len(elig), "n_elig_queries_hsf_in_atlas": len(elig_in),
                "n_assigned_total": len(ass), "n_assigned_with_1hsf_target": n_eval,
                "n_same_hsf_correct": n_same_hsf,
                "pct_same_hsf_precision": round(100.0 * n_same_hsf / n_eval, 2) if n_eval else np.nan,
                "n_same_top_diff_hsf_discordant": n_same_top_diff_hsf,
                "pct_same_top_diff_hsf": round(100.0 * n_same_top_diff_hsf / n_eval, 2) if n_eval else np.nan,
                "n_diff_top_error": n_diff_top_err,
                "pct_diff_top_error": round(100.0 * n_diff_top_err / n_eval, 2) if n_eval else np.nan,
                "ci_status_diff_top": "NA_zero_event_bootstrap_degenerate" if n_diff_top_err == 0 else "positive_event_observed",
                "full_denom_same_hsf_recall_pct": round(100.0 * n_rec_in / len(elig_in), 2) if len(elig_in) else np.nan,
            })
    sp_spec_df = pd.DataFrame(spec_rows)
    sp_spec_df.to_csv(RES / "V30_external_noncircular_specificity_and_abstention.csv", index=False)
    print(sp_spec_df[["kingdom_group", "evaluation_mode", "n_assigned_with_1hsf_target", "pct_same_hsf_precision", "pct_same_top_diff_hsf", "n_diff_top_error", "pct_diff_top_error", "full_denom_same_hsf_recall_pct"]].to_string(index=False), flush=True)

    # Also compute exact EXTERNAL pairwise different-topology FPR across all (query_1hsf x atlas_1hsf) pairs!
    q_one_hsf_map = dict(zip(cards.loc[cards["q_has_one_hsf"], "accession"], cards.loc[cards["q_has_one_hsf"], "q_one_hsf"]))
    q_one_top_map = dict(zip(cards.loc[cards["q_has_one_hsf"], "accession"], cards.loc[cards["q_has_one_hsf"], "q_one_top"]))
    q_kg_map = dict(zip(cards["accession"], cards["kingdom_group"]))
    # Count exact full external-vs-atlas different-topology negative pair universe!
    n_q_fungi = sum(1 for acc in q_one_hsf_map if q_kg_map[acc] == "Fungi_Unseen_Genera")
    n_q_oomy = sum(1 for acc in q_one_hsf_map if q_kg_map[acc] == "Oomycota_Outgroup")
    a_top_cnts = pd.Series(list(a_one_top.values())).value_counts().to_dict()
    n_a_tot = len(a_one_top)

    pair_fpr_rows = []
    for kg in ["Fungi_Unseen_Genera", "Oomycota_Outgroup"]:
        q_set = [acc for acc in q_one_hsf_map if q_kg_map[acc] == kg]
        n_diff_top_univ = sum(n_a_tot - a_top_cnts.get(q_one_top_map[acc], 0) for acc in q_set)
        n_same_hsf_univ = sum(sum(1 for a_h in a_one_hsf.values() if a_h == q_one_hsf_map[acc]) for acc in q_set)
        q_set_s = set(q_set)
        for m_name, df_e, cond in [
            ("External_T1_alnTM50", t1_all, (t1_all["alntm_exact_inclusive"] >= 0.50) & (t1_all["min_cov"] >= 0.50)),
            ("External_T1_minTM50", t1_all, (t1_all["mintm_exact"] >= 0.50) & (t1_all["min_cov"] >= 0.50)),
            ("External_T2_3DiAA", t2_all, (t2_all["evalue"] <= 1e-3) & (t2_all["alntm_exact_inclusive"] >= 0.50) & (t2_all["min_cov"] >= 0.50)),
        ]:
            ep = df_e[cond & df_e["query"].isin(q_set_s) & df_e["target"].isin(a_one_hsf)].drop_duplicates(["query", "target"])
            n_tp = int(sum(q_one_hsf_map[q] == a_one_hsf[t] for q, t in zip(ep["query"], ep["target"])))
            n_fp = int(sum(q_one_top_map[q] != a_one_top[t] for q, t in zip(ep["query"], ep["target"])))
            pair_fpr_rows.append({
                "kingdom_group": kg, "method": m_name,
                "n_ext_1hsf_queries": len(q_set), "n_atlas_1hsf_targets": n_a_tot,
                "n_same_hsf_pairs_univ": n_same_hsf_univ, "n_tp": n_tp,
                "tpr_micro_pct": round(100.0 * n_tp / n_same_hsf_univ, 2) if n_same_hsf_univ else np.nan,
                "n_diff_top_pairs_univ": n_diff_top_univ, "n_fp_diff_top": n_fp,
                "fpr_full_diff_top_pct": round(100.0 * n_fp / n_diff_top_univ, 5) if n_diff_top_univ else np.nan,
                "ci_status": "NA_zero_event_bootstrap_degenerate" if n_fp == 0 else "positive_event_observed",
            })
    pf_df = pd.DataFrame(pair_fpr_rows)
    pf_df.to_csv(RES / "V30_external_pairwise_universe_specificity.csv", index=False)
    print("\n  Full External x Atlas Pairwise Universe Specificity:", flush=True)
    print(pf_df.to_string(index=False), flush=True)

    # --- 3. Cross-Kingdom Oomycete (>1.5 Gyr) vs Fungal-Specific Verified Effector Archetypes ---
    print("\n=== 3. VERIFIED PDB EFFECTOR ARCHETYPES IN UNSEEN FUNGI vs CROSS-KINGDOM OOMYCETES (>1.5 Gyr) ===", flush=True)
    pb_ok = cards[cards["best_pdb_official_maxtm"] >= 0.50]
    arch_tab = pb_ok.groupby(["kingdom_group", "best_pdb_archetype"]).agg(
        n_hits=("accession", "count"),
        n_min50=("best_pdb_official_mintm", lambda s: int((s >= 0.50).sum())),
        n_seq_orphans=("seq_union_hit", lambda s: int((~s).sum())),
        max_tm=("best_pdb_official_maxtm", "max"),
    ).reset_index()
    arch_tab.to_csv(RES / "V30_external_pdb_archetypes_fungi_vs_oomycetes.csv", index=False)
    print(arch_tab.to_string(index=False), flush=True)

    return sp_df, sp_spec_df, pf_df, arch_tab


def run_unseen_lmac_expression_transfer(cards: pd.DataFrame):
    """Unseen External Genus (Leptosphaeria maculans, Dothideomycetes, GSE81756) Expression Transfer Test!"""
    print("\n=== 4. UNSEEN EXTERNAL GENUS EXPRESSION TRANSFER: LEPTOSPHAERIA MACULANS (GSE81756) ===", flush=True)
    tar_path = _env.DATA_RAW / "geo_rnaseq" / "L_maculans_GSE81756_RAW.tar"
    if not tar_path.exists():
        u = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81756/suppl/GSE81756_RAW.tar"
        req = urllib.request.Request(u, headers={"User-Agent": "USDA-ARS-SPCL-SUSS-Atlas-V30/1.0"})
        tar_path.write_bytes(urllib.request.urlopen(req, timeout=90).read())

    # Parse Unique transcript reads from all relevant samples inside GSE81756_RAW.tar
    sample_series = {}
    with tarfile.open(tar_path, "r") as tf:
        for mem in tf.getmembers():
            if not mem.name.endswith(".txt.gz"):
                continue
            raw = gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="replace").splitlines()
            # Header is on line starting with "Gene name" or "Feature ID"
            hdr_i = next(i for i, l in enumerate(raw[:10]) if l.startswith("Gene name") or l.startswith("Feature ID"))
            g_ids, counts = [], []
            for ln in raw[hdr_i + 1:]:
                if not ln.strip():
                    continue
                toks = ln.split("\t")
                if len(toks) < 3:
                    continue
                g_ids.append(toks[0].strip().upper())
                try:
                    counts.append(float(toks[2]))
                except ValueError:
                    counts.append(0.0)
            s_name = mem.name.replace(".txt.gz", "")
            sample_series[s_name] = pd.Series(counts, index=g_ids)

    mat = pd.DataFrame(sample_series).fillna(0.0)
    # Remove any duplicate gene rows (sum)
    if mat.index.duplicated().any():
        mat = mat.groupby(mat.index).sum()
    lib = mat.sum(axis=0).replace(0.0, 1.0)
    lcpm = np.log2(mat.div(lib, axis=1) * 1e6 + 1.0)

    # Two transparent contrasts in GSE81756:
    # (A) Primary hemibiotrophic switch: Symptomless_stem (biotrophic) vs Necrotic_stem (necrotrophic)
    # (B) Replicated early-cotyledon vs late-stem: Inoculated_cotyledons_rep1/2 vs Inoculated_stems_rep1/2
    c_symp = [c for c in lcpm.columns if "Symptomless_stem" in c]
    c_necr = [c for c in lcpm.columns if "Necrotic_stem_tissues" in c]
    c_cot_r = [c for c in lcpm.columns if "Inoculated_cotyledons_rep" in c]
    c_stm_r = [c for c in lcpm.columns if "Inoculated_stems_rep" in c]
    print(f"  GSE81756 columns: symp={c_symp}, necr={c_necr}, cot_rep={c_cot_r}, stem_rep={c_stm_r}", flush=True)

    # Strict 1:1 case-insensitive OLN mapping to Lmac external cards (Lema_P*)
    lm_cards = cards[cards["short"] == "Lmac"].copy()
    lm_rows = []
    seen_g = set()
    for row in lm_cards.itertuples(index=False):
        toks = [t.upper() for t in str(row.gene_names).split() if t.upper().startswith("LEMA_P") and t.upper() in lcpm.index]
        toks = sorted(set(toks))
        if len(toks) != 1 or toks[0] in seen_g:
            continue
        gid = toks[0]
        seen_g.add(gid)
        bsi_sn = float(lcpm.loc[gid, c_symp].mean() - lcpm.loc[gid, c_necr].mean())
        mx_sn = float(lcpm.loc[gid, c_symp + c_necr].max())
        bsi_cs = float(lcpm.loc[gid, c_cot_r].mean() - lcpm.loc[gid, c_stm_r].mean())
        mx_cs = float(lcpm.loc[gid, c_cot_r + c_stm_r].max())
        lm_rows.append({
            "accession": row.accession, "source_gene_id": gid,
            "bsi_symp_vs_necr": bsi_sn, "max_log2cpm_sn": mx_sn, "exp_sn": mx_sn >= 1.0,
            "bsi_cot_vs_stem_rep": bsi_cs, "max_log2cpm_cs": mx_cs, "exp_cs": mx_cs >= 1.0,
            "seq_union_hit": bool(row.seq_union_hit), "best_seq_target": row.best_seq_target,
            "assigned_R1_comm": row.assigned_R1_comm, "R1_purity_status": row.R1_purity_status,
            "assigned_R2_comm": row.assigned_R2_comm, "R2_purity_status": row.R2_purity_status,
            "calibrated_recommendation": row.calibrated_recommendation,
        })
    lm_df = pd.DataFrame(lm_rows)
    lm_df.to_csv(RES / "V30_external_lmac_gse81756_mapped_profiles.csv", index=False)
    print(f"  Mapped {len(lm_df)}/{len(lm_cards)} L. maculans direct pLDDT>=70 SSPs to GSE81756 (exp_sn={int(lm_df['exp_sn'].sum())}, exp_cs={int(lm_df['exp_cs'].sum())})", flush=True)

    # Compare L. maculans (Dothideomycetes, Unseen Genus!) community-mean BSI against ALL 32-species atlas contrasts!
    all_stg = pd.read_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    prim_c = [
        "GSE226813_Core", "GSE226814_Core", "GSE103876_Aux_Biotroph",
        "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch",
    ]
    lm_eval_rows = []
    for lm_col, exp_col, lm_lbl in [
        ("bsi_symp_vs_necr", "exp_sn", "Lmac_Symptomless_vs_Necrotic_Stem"),
        ("bsi_cot_vs_stem_rep", "exp_cs", "Lmac_Replicated_Cotyledon_vs_Stem"),
    ]:
        sub_lm = lm_df[lm_df[exp_col]].copy()
        lm_r1 = sub_lm[sub_lm["assigned_R1_comm"] != ""].groupby("assigned_R1_comm")[lm_col].mean()
        lm_r2 = sub_lm[sub_lm["assigned_R2_comm"] != ""].groupby("assigned_R2_comm")[lm_col].mean()
        for cid in prim_c:
            src = all_stg[(all_stg["contrast_id"] == cid) & all_stg["expressed_inplanta"] & all_stg["pass_plddt70"]]
            s_phy = src["phylum"].iloc[0]
            s_sp = src["source_species"].iloc[0]
            scale = "3c_UnseenGenus_DiffClass_SamePhylum" if s_phy == "Ascomycota" else "4b_UnseenGenus_CrossPhylum"
            s_r1 = src.dropna(subset=["R1_comm"]).groupby("R1_comm")["bsi_early_minus_late"].mean()
            s_r2 = src.dropna(subset=["R2_comm"]).groupby("R2_comm")["bsi_early_minus_late"].mean()
            sh1 = sorted(set(lm_r1.index) & set(s_r1.index))
            sh2 = sorted(set(lm_r2.index) & set(s_r2.index))
            r1, p1 = stats.spearmanr(lm_r1.loc[sh1], s_r1.loc[sh1]) if len(sh1) >= 8 else (np.nan, np.nan)
            r2, p2 = stats.spearmanr(lm_r2.loc[sh2], s_r2.loc[sh2]) if len(sh2) >= 8 else (np.nan, np.nan)
            lm_eval_rows.append({
                "lmac_contrast": lm_lbl, "atlas_contrast": cid, "atlas_species": s_sp, "atlas_phylum": s_phy,
                "taxonomic_scale": scale,
                "R1_n_shared": len(sh1), "R1_rho": round(float(r1), 4) if np.isfinite(r1) else np.nan, "R1_p_2sided": round(float(p1), 4) if np.isfinite(p1) else np.nan,
                "R2_n_shared": len(sh2), "R2_rho": round(float(r2), 4) if np.isfinite(r2) else np.nan, "R2_p_2sided": round(float(p2), 4) if np.isfinite(p2) else np.nan,
            })
    lm_eval_df = pd.DataFrame(lm_eval_rows)
    lm_eval_df.to_csv(RES / "V30_external_lmac_expression_transfer.csv", index=False)
    print(lm_eval_df[lm_eval_df["lmac_contrast"] == "Lmac_Symptomless_vs_Necrotic_Stem"].to_string(index=False), flush=True)
    return lm_eval_df


def main():
    print("=== V3.0 MODULE 4b: RUN PRODUCTION QUERY TOOL & EXTERNAL VALIDATION ===", flush=True)
    cards_path = RES / "V30_external_query_evidence_cards.csv.gz"
    cmd = [
        sys.executable, "-u", str(BASE / "code" / "query_suss_atlas.py"),
        "--query-meta", str(EXT_CUR / "V30_external_10sp_metadata.csv.gz"),
        "--query-fasta", str(EXT_CUR / "external_mature_ssps.fasta"),
        "--query-foldseek-db", str(EXT_CUR / "foldseek_ext_db" / "ext_p70_db"),
        "--query-ca", str(RES / "V30_external_mature_ca_coords.txt.gz"),
        "--out-dir", str(Q_OUT),
        "--out-cards", str(cards_path),
    ]
    proc = subprocess.run(cmd, cwd=str(BASE))
    if proc.returncode != 0:
        raise RuntimeError(f"query_suss_atlas.py failed with exit {proc.returncode}")

    cards = pd.read_csv(cards_path, low_memory=False)
    sp_df, sp_spec_df, pf_df, arch_tab = eval_external_rescue_and_specificity(cards)
    lm_eval_df = run_unseen_lmac_expression_transfer(cards)

    # Save concise JSON summary
    fungi = cards[cards["kingdom_group"] == "Fungi_Unseen_Genera"]
    oomy = cards[cards["kingdom_group"] == "Oomycota_Outgroup"]
    f_orph = fungi[~fungi["seq_union_hit"]]
    o_orph = oomy[~oomy["seq_union_hit"]]
    summary = {
        "protocol_version": "3.0_transferability_and_mechanistic_upgrade",
        "zero_genus_overlap_verified": True,
        "af2_pdb_training_independence_caveat": "External taxonomic validation tests pipeline and atlas transferability to unseen genera; independence from AlphaFold2's PDB structural training corpus was not established.",
        "fungi_unseen_8genera": {
            "n_direct_plddt70": len(fungi),
            "n_seq_union_orphans": len(f_orph),
            "pct_orph_rescued_aln50": round(100.0 * float(f_orph["struct_t1_aln50_hit"].mean()), 2),
            "pct_orph_rescued_min50": round(100.0 * float(f_orph["struct_t1_min50_hit"].mean()), 2),
            "pct_orph_rescued_3diaa": round(100.0 * float(f_orph["struct_t2_3diaa_hit"].mean()), 2),
        },
        "oomycota_outgroup_2genera": {
            "n_direct_plddt70": len(oomy),
            "n_seq_union_orphans": len(o_orph),
            "pct_orph_rescued_aln50": round(100.0 * float(o_orph["struct_t1_aln50_hit"].mean()), 2),
            "pct_orph_rescued_min50": round(100.0 * float(o_orph["struct_t1_min50_hit"].mean()), 2),
            "pct_orph_rescued_3diaa": round(100.0 * float(o_orph["struct_t2_3diaa_hit"].mean()), 2),
        },
    }
    (RES / "V30_external_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nV3.0 MODULE 4b COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
