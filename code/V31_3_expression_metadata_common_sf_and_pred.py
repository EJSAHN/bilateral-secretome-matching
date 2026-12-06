"""
V3.1 Step 4 (V31-5, V31-6, V31-8 raw-expression exports):
  1. Explicit `results/V31_contrast_metadata.csv` documenting every RNA-seq contrast's species,
     taxonomy, host species, host organ, sampled fraction, lifestyle, timepoints, replicate counts,
     confounders (C. orbiculare 3 dpi epidermal peel vs 7 dpi whole leaf; F. graminearum 48 vs
     120 hpi GEO characteristics conflict; M. roreri field confounding; L. maculans single-sample
     pooled stem), normalization, and primary citation (Zhao et al. 2024 BCG1 for GSE213960).
  2. Metadata-driven pairwise contrast binning (`results/V31_pairwise_contrast_bins_verified.csv` &
     `V31_pairwise_bin_summary.csv`): strictly separates root-foliar (9 pairs: R1 +0.0414,
     R2 +0.0243), root-root (2 pairs), cacao stem-pod core (1 pair), cacao stem-field pod (1 pair),
     foliar Colletotrichum (3 pairs), Basidiomycota diff-class (3 pairs), diff-order (6 pairs),
     within-species (2 pairs), and cross-phylum (28 pairs) -> 55/55 pairs accounted for!
     Reliability ceilings are stored separately as within-study baselines, NEVER connected onto
     the cross-species comparison curve.
  3. Formal common-community comparisons (`results/V31_common_community_expression_comparison.csv`
     & `V31_common_community_paired_bootstrap.csv`): Core-5 common R1 (n=31), R2 (n=29),
     annotation-pure topology-concordant R2 (n=22), plus Core-4 (excluding C. orbiculare
     peel-vs-leaf) and bridge-excluded sensitivities, with B=10,000 paired community bootstrap
     (seed=20261205, explicitly flagged post_audit_exploratory & 5-species conditional).
  4. Upgraded out-of-species gene-level transfer benchmark (`results/V31_out_of_species_prediction_benchmark.csv`,
     `V31_out_of_species_common_genes_benchmark.csv`, & `V31_out_of_species_gene_predictions.csv.gz`):
     - Covered-subset actual top-quartile prevalence null (not fixed 25%).
     - Exact analytical tie-aware expected top-quartile precision (eliminates argsort order bias).
     - Removes misleading `Pure` label from unfiltered R2 (`Struct_R2_minTM_All`) and adds actual
       annotation-pure `Struct_R2_minTM_TopPure_Ge2Ann`.
  5. Exports raw-to-result expression archives (`results/V31_rnaseq_11contrasts_replicate_log2.csv.gz`
     and `results/V31_lmac_mapped_gene_profiles.csv.gz`) for 100% offline raw-expression replay.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import V30_3_expanded_rnaseq_reliability_and_phylo_decay as m30_3  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
GEO_DIR = BASE / "data_raw" / "geo_rnaseq"


def build_contrast_metadata() -> pd.DataFrame:
    rows = [
        {
            "contrast_id": "GSE226813_Core", "geo_series": "GSE226813", "primary_citation_key": "minio2023",
            "species": "Moniliophthora perniciosa", "short": "Mper", "genus": "Moniliophthora",
            "phylum": "Basidiomycota", "class_name": "Agaricomycetes", "order_name": "Agaricales",
            "host_species": "Theobroma cacao", "host_organ": "stem_shoot", "sampled_fraction": "whole_broom_shoot",
            "lifestyle": "Hemibiotroph", "early_stage_time": "Green broom (biotrophic)", "late_stage_time": "Dry/necrotic broom (necrotrophic)",
            "k_early": 4, "k_late": 4, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Core_Hemibiotroph",
            "selection_rationale": "Primary Basidiomycota cacao hemibiotroph time-course (393/422 SSPs via 1:1 sister-species M. roreri RBH bridge; bridge-excluded sensitivity included).",
            "metadata_provenance_notes": "Shoot/stem organ (witches' broom); distinct host organ from M. roreri cacao pod.",
        },
        {
            "contrast_id": "GSE226814_Core", "geo_series": "GSE226814", "primary_citation_key": "minio2023",
            "species": "Moniliophthora roreri", "short": "Mror", "genus": "Moniliophthora",
            "phylum": "Basidiomycota", "class_name": "Agaricomycetes", "order_name": "Agaricales",
            "host_species": "Theobroma cacao", "host_organ": "pod", "sampled_fraction": "whole_pod_tissue",
            "lifestyle": "Hemibiotroph", "early_stage_time": "30 dpi controlled pod (biotrophic)", "late_stage_time": "60 dpi controlled pod (necrotrophic)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Core_Hemibiotroph",
            "selection_rationale": "Primary Basidiomycota cacao hemibiotroph controlled pod inoculation (exact OLN mapping, zero cross-species bridge).",
            "metadata_provenance_notes": "Pod organ; pairs with M. perniciosa stem/shoot as within-genus cacao stem-vs-pod comparison (not organ-matched foliar).",
        },
        {
            "contrast_id": "GSE226814_Field_Aux", "geo_series": "GSE226814", "primary_citation_key": "minio2023",
            "species": "Moniliophthora roreri", "short": "Mror", "genus": "Moniliophthora",
            "phylum": "Basidiomycota", "class_name": "Agaricomycetes", "order_name": "Agaricales",
            "host_species": "Theobroma cacao", "host_organ": "pod", "sampled_fraction": "field_pod_tissue",
            "lifestyle": "Hemibiotroph", "early_stage_time": "Field malformed pod", "late_stage_time": "Field necrotic pod",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": True,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Auxiliary_Field_Confounded",
            "selection_rationale": "Auxiliary within-species environmental comparison against controlled GSE226814_Core (field/cultivar confounding present).",
            "metadata_provenance_notes": "Separated from core hemibiotroph panel and root-foliar bin.",
        },
        {
            "contrast_id": "GSE34632_Core", "geo_series": "GSE34632", "primary_citation_key": "oconnell2012",
            "species": "Colletotrichum graminicola", "short": "Cgra", "genus": "Colletotrichum",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "host_species": "Zea mays", "host_organ": "foliar", "sampled_fraction": "infected_leaf",
            "lifestyle": "Hemibiotroph", "early_stage_time": "Biotrophic phase (BP, 36 hpi)", "late_stage_time": "Necrotrophic phase (NP, 60 hpi)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Core_Hemibiotroph",
            "selection_rationale": "Primary Ascomycota monocot foliar hemibiotroph (exact OLN mapping).",
            "metadata_provenance_notes": "Foliar maize leaf infection.",
        },
        {
            "contrast_id": "GSE33683_Core", "geo_series": "GSE33683", "primary_citation_key": "oconnell2012",
            "species": "Colletotrichum higginsianum", "short": "Chig", "genus": "Colletotrichum",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "host_species": "Arabidopsis thaliana", "host_organ": "foliar", "sampled_fraction": "infected_leaf",
            "lifestyle": "Hemibiotroph", "early_stage_time": "Biotrophic hyphae (BH, 40 hpi)", "late_stage_time": "Switch/necrotrophic (SW, 60 hpi)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Core_Hemibiotroph",
            "selection_rationale": "Primary Ascomycota dicot foliar hemibiotroph (exact OLN mapping).",
            "metadata_provenance_notes": "Foliar Arabidopsis leaf infection.",
        },
        {
            "contrast_id": "GSE178879_Corb_Core", "geo_series": "GSE178879", "primary_citation_key": "corb_gse178879",
            "species": "Colletotrichum orbiculare", "short": "Corb", "genus": "Colletotrichum",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "host_species": "Nicotiana benthamiana", "host_organ": "foliar", "sampled_fraction": "epidermal_peel_3dpi_vs_whole_leaf_7dpi",
            "lifestyle": "Hemibiotroph", "early_stage_time": "3 dpi infected epidermal peel", "late_stage_time": "7 dpi infected whole leaf",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": True, "normalization": "fungal_only_log2CPM", "contrast_tier": "Core_Hemibiotroph_Expanded",
            "selection_rationale": "Expanded Ascomycota dicot foliar hemibiotroph (exact OLN mapping); sensitivity excluding Corb (Core-4) explicitly reported.",
            "metadata_provenance_notes": "GEO SOFT records 3 dpi as infected epidermal peel and 7 dpi as infected leaf; timepoint and tissue-fraction differences co-vary.",
        },
        {
            "contrast_id": "GSE70094_Ci_Aux_RootMinusP", "geo_series": "GSE70094", "primary_citation_key": "hacquard2016",
            "species": "Colletotrichum incanum", "short": "Cinc", "genus": "Colletotrichum",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "host_species": "Arabidopsis thaliana", "host_organ": "root", "sampled_fraction": "infected_root",
            "lifestyle": "Hemibiotroph_Root", "early_stage_time": "10 dpi root (-P)", "late_stage_time": "24 dpi root (-P)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Auxiliary_Root_EarlyLate",
            "selection_rationale": "Auxiliary within-genus root-colonizing Colletotrichum pathogen.",
            "metadata_provenance_notes": "Root organ; pairs with foliar Colletotrichum in foliar-vs-root bin and with C. tofieldiae in root-vs-root bin.",
        },
        {
            "contrast_id": "GSE70094_Ct_Aux_MinusP", "geo_series": "GSE70094", "primary_citation_key": "hacquard2016",
            "species": "Colletotrichum tofieldiae", "short": "Ctof", "genus": "Colletotrichum",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "host_species": "Arabidopsis thaliana", "host_organ": "root", "sampled_fraction": "colonized_root",
            "lifestyle": "Endophyte_Root", "early_stage_time": "10 dpi root (-P)", "late_stage_time": "24 dpi root (-P)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Auxiliary_Endophyte_MinusP",
            "selection_rationale": "Auxiliary within-genus root endophyte (-P); phosphate-matched comparator for C. incanum.",
            "metadata_provenance_notes": "Root organ; pairs with Ctof +P as within-species phosphate condition shift (not independent lineage).",
        },
        {
            "contrast_id": "GSE70094_Ct_Aux_PlusP", "geo_series": "GSE70094", "primary_citation_key": "hacquard2016",
            "species": "Colletotrichum tofieldiae", "short": "Ctof", "genus": "Colletotrichum",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Glomerellales",
            "host_species": "Arabidopsis thaliana", "host_organ": "root", "sampled_fraction": "colonized_root",
            "lifestyle": "Endophyte_Root", "early_stage_time": "10 dpi root (+P)", "late_stage_time": "24 dpi root (+P)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Auxiliary_Endophyte_PlusP",
            "selection_rationale": "Auxiliary within-genus root endophyte (+P); within-species condition comparator for Ctof -P.",
            "metadata_provenance_notes": "Root organ; same species as GSE70094_Ct_Aux_MinusP.",
        },
        {
            "contrast_id": "GSE103876_Aux_Biotroph", "geo_series": "GSE103876", "primary_citation_key": "lanver2018",
            "species": "Ustilago maydis", "short": "Umay", "genus": "Ustilago",
            "phylum": "Basidiomycota", "class_name": "Ustilaginomycetes", "order_name": "Ustilaginales",
            "host_species": "Zea mays", "host_organ": "foliar", "sampled_fraction": "infected_seedling_leaf",
            "lifestyle": "Biotroph", "early_stage_time": "1-4 dpi early biotrophy (3 rep blocks)", "late_stage_time": "8-12 dpi tumor/sporogenesis (3 rep blocks)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "Auxiliary_Biotroph_EarlyLate",
            "selection_rationale": "Auxiliary Basidiomycota biotroph in an independent class (Ustilaginomycetes) enabling within-Basidiomycota cross-class comparison.",
            "metadata_provenance_notes": "Early vs late biotrophy (no necrotrophic switch); included consistently in Within_Phylum_Diff_Class_Basidio (3 pairs).",
        },
        {
            "contrast_id": "GSE213960_Fgra_EarlySwitch", "geo_series": "GSE213960", "primary_citation_key": "fgra_gse213960",
            "species": "Fusarium graminearum", "short": "Fgra", "genus": "Fusarium",
            "phylum": "Ascomycota", "class_name": "Sordariomycetes", "order_name": "Hypocreales",
            "host_species": "Triticum aestivum", "host_organ": "foliar", "sampled_fraction": "wheat_seedling_leaf",
            "lifestyle": "Hemibiotroph", "early_stage_time": "24 hpi wheat seedling leaf", "late_stage_time": "48 hpi wheat seedling leaf",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": False, "normalization": "author_log2TPM_flagged", "contrast_tier": "Expanded_Order_EarlySwitch",
            "selection_rationale": "Independent Sordariomycetes order (Hypocreales) for within-class different-order comparison; author TPM flagged separately from raw-count CPM.",
            "metadata_provenance_notes": "Primary source corrected to Zhao et al. 2024 Nat Commun 15:231 (DOI 10.1038/s41467-023-44491-6; BCG1 wheat seedling leaf RNA-seq, not ChIP wheat head). GEO sample characteristics list 120 hpi on the 3 late replicates while sample titles, TPM column headers, and primary Methods specify 48 hpi; 48 hpi label retained per primary paper and matrix header.",
        },
        {
            "contrast_id": "Lmac_Symptomless_vs_Necrotic_Stem", "geo_series": "GSE81756", "primary_citation_key": "lmac_gse81756",
            "species": "Leptosphaeria maculans", "short": "Lmac", "genus": "Leptosphaeria",
            "phylum": "Ascomycota", "class_name": "Dothideomycetes", "order_name": "Pleosporales",
            "host_species": "Brassica napus", "host_organ": "stem", "sampled_fraction": "pooled_stem_tissue",
            "lifestyle": "Hemibiotroph", "early_stage_time": "Symptomless stem (pooled n=1)", "late_stage_time": "Necrotic stem (pooled n=1)",
            "k_early": 1, "k_late": 1, "is_replicated": False, "field_or_cultivar_confounding": True,
            "fraction_confounding": False, "normalization": "fungal_only_log2CPM", "contrast_tier": "External_Unseen_Genus_Unreplicated",
            "selection_rationale": "External unseen-genus Dothideomycete expression transfer check; strictly separated from replicated contrasts (unreplicated pooled stem contrast).",
            "metadata_provenance_notes": "Single pooled sample per stage; no replicate reliability estimable.",
        },
        {
            "contrast_id": "Lmac_Replicated_Cotyledon_vs_Stem", "geo_series": "GSE81756", "primary_citation_key": "lmac_gse81756",
            "species": "Leptosphaeria maculans", "short": "Lmac", "genus": "Leptosphaeria",
            "phylum": "Ascomycota", "class_name": "Dothideomycetes", "order_name": "Pleosporales",
            "host_species": "Brassica napus", "host_organ": "cotyledon_vs_stem", "sampled_fraction": "cotyledon_vs_stem_tissue",
            "lifestyle": "Hemibiotroph", "early_stage_time": "Cotyledon (3 reps)", "late_stage_time": "Stem (3 reps)",
            "k_early": 3, "k_late": 3, "is_replicated": True, "field_or_cultivar_confounding": False,
            "fraction_confounding": True, "normalization": "fungal_only_log2CPM", "contrast_tier": "External_Unseen_Genus_OrganContrast",
            "selection_rationale": "Replicated organ contrast in unseen external genus L. maculans (explicitly an organ comparison, not stage transition).",
            "metadata_provenance_notes": "Cotyledon vs stem organ comparison.",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "V31_contrast_metadata.csv", index=False)
    print(f"Saved explicit contrast metadata ({len(df)} contrasts) -> V31_contrast_metadata.csv", flush=True)
    return df


def classify_pair_from_metadata(ma: pd.Series, mb: pd.Series) -> str:
    """Explicit metadata-driven contrast pair classification (zero complement-set bugs!)."""
    if ma["short"] == mb["short"]:
        return "1_Within_Species_Condition"
    if ma["genus"] == mb["genus"]:
        org_pair = tuple(sorted([str(ma["host_organ"]), str(mb["host_organ"])]))
        if org_pair == ("foliar", "foliar"):
            return "2a_Within_Genus_Foliar_Foliar"
        if org_pair == ("pod", "stem_shoot"):
            if bool(ma["field_or_cultivar_confounding"]) or bool(mb["field_or_cultivar_confounding"]):
                return "2c_Within_Genus_Cacao_Stem_vs_FieldPod"
            return "2b_Within_Genus_Cacao_Stem_vs_ControlledPod"
        if org_pair == ("root", "root"):
            return "2d_Within_Genus_Root_vs_Root"
        if org_pair == ("foliar", "root"):
            return "2e_Within_Genus_Foliar_vs_Root"
        raise ValueError(f"Unhandled within-genus organ pair: {org_pair}")
    if ma["phylum"] == mb["phylum"]:
        if ma["class_name"] == mb["class_name"]:
            return "3a_Within_Class_Diff_Order"
        return "3b_Within_Phylum_Diff_Class"
    return "4_Cross_Phylum_gt500Myr"


def run_verified_pairwise_bins(meta_df: pd.DataFrame):
    print("\n=== [V31-5] Reclassifying All 55 Replicated Contrast Pairs Strictly From Metadata ===", flush=True)
    pm = pd.read_csv(RES / "V30_phylogenetic_decay_pairwise_matrix.csv")
    m_idx = meta_df.set_index("contrast_id")
    assert len(pm) == 55

    bins, org_a, org_b, life_a, life_b, frac_conf = [], [], [], [], [], []
    for row in pm.to_dict(orient="records"):
        ma, mb = m_idx.loc[row["contrast_a"]], m_idx.loc[row["contrast_b"]]
        bins.append(classify_pair_from_metadata(ma, mb))
        org_a.append(str(ma["host_organ"]))
        org_b.append(str(mb["host_organ"]))
        life_a.append(str(ma["lifestyle"]))
        life_b.append(str(mb["lifestyle"]))
        frac_conf.append(bool(ma["fraction_confounding"]) or bool(mb["fraction_confounding"]))

    pm["host_organ_a"] = org_a
    pm["host_organ_b"] = org_b
    pm["lifestyle_a"] = life_a
    pm["lifestyle_b"] = life_b
    pm["either_fraction_confounded"] = frac_conf
    pm["v31_metadata_bin"] = bins
    pm.to_csv(RES / "V31_pairwise_contrast_bins_verified.csv", index=False)

    # Hard regression assertions matching V31-5!
    fr = pm[pm["v31_metadata_bin"] == "2e_Within_Genus_Foliar_vs_Root"]
    assert len(fr) == 9, f"Expected 9 foliar-vs-root pairs, got {len(fr)}"
    assert abs(float(fr["R1_rho"].median()) - 0.0414) < 1e-4
    assert abs(float(fr["R2_rho"].median()) - 0.0243) < 1e-4
    assert len(pm[pm["v31_metadata_bin"] == "2d_Within_Genus_Root_vs_Root"]) == 2
    assert len(pm[pm["v31_metadata_bin"] == "2c_Within_Genus_Cacao_Stem_vs_FieldPod"]) == 1
    assert len(pm[pm["v31_metadata_bin"] == "2b_Within_Genus_Cacao_Stem_vs_ControlledPod"]) == 1
    assert len(pm[pm["v31_metadata_bin"] == "2a_Within_Genus_Foliar_Foliar"]) == 3
    assert len(pm[pm["v31_metadata_bin"] == "3b_Within_Phylum_Diff_Class"]) == 3

    s_rows = []
    for b, grp in pm.groupby("v31_metadata_bin", sort=True):
        s_rows.append({
            "v31_metadata_bin": b,
            "n_contrast_pairs": len(grp),
            "n_unique_species_involved": len(set(grp["sp_a"]) | set(grp["sp_b"])),
            "R1_median_rho": round(float(grp["R1_rho"].median()), 4),
            "R1_min_rho": round(float(grp["R1_rho"].min()), 4),
            "R1_max_rho": round(float(grp["R1_rho"].max()), 4),
            "R2_median_rho": round(float(grp["R2_rho"].median()), 4),
            "R2_min_rho": round(float(grp["R2_rho"].min()), 4),
            "R2_max_rho": round(float(grp["R2_rho"].max()), 4),
            "R2_median_disatt": round(float(grp["R2_rho_disattenuated"].median()), 4),
        })
    sdf = pd.DataFrame(s_rows)
    sdf.to_csv(RES / "V31_pairwise_bin_summary.csv", index=False)
    print(sdf.to_string(index=False), flush=True)


def run_common_community_and_core4_sensitivities():
    print("\n=== [V31-6] Common-Community Comparisons & Core-4 / Peel-vs-Leaf / Bridge-Excluded Sensitivities ===", flush=True)
    stg = pd.read_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    reg = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")
    ef = stg[(stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True)].copy()

    # Map R2 purity status per R2 community (strictly >=2 eligible CATH annotations, topology concordant)
    r2_pur_map = dict(zip(reg["R2_minTM_Louvain_res1"], reg["R2_minTM_Louvain_res1_purity_status"]))
    r1_pur_map = dict(zip(reg["R1_alnTM_Louvain_res1"], reg["R1_alnTM_Louvain_res1_purity_status"]))
    top_pure_statuses = {"hsf_and_top_pure", "top_pure_mixed_hsf"}

    core5 = ["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core"]
    core4_no_corb = ["GSE226813_Core", "GSE226814_Core", "GSE34632_Core", "GSE33683_Core"]
    no_bridge4 = ["GSE226814_Core", "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core"]

    def build_comm_mat(cids: list[str], comm_col: str, only_top_pure: bool = False) -> pd.DataFrame:
        sub = ef[ef["contrast_id"].isin(cids)].dropna(subset=[comm_col]).copy()
        if only_top_pure:
            pmap = r2_pur_map if comm_col == "R2_comm" else r1_pur_map
            sub = sub[sub[comm_col].map(pmap).isin(top_pure_statuses)]
        piv = sub.groupby([comm_col, "contrast_id"])["bsi_early_minus_late"].mean().unstack("contrast_id")
        return piv.dropna(axis=0, how="any")[cids]

    pair_rows = []
    boot_rows = []
    configs = [
        ("Core5_Common_R1_All", core5, "R1_comm", False, "All 5 core hemibiotrophs (includes Corb peel-vs-leaf & Mper bridge)"),
        ("Core5_Common_R2_All", core5, "R2_comm", False, "All 5 core hemibiotrophs on common R2 communities (no purity filter)"),
        ("Core5_Common_R2_TopPureGe2", core5, "R2_comm", True, "All 5 core hemibiotrophs on annotation-pure (>=2 CATH, topology concordant) common R2 communities"),
        ("Core4_NoCorb_Common_R2_All", core4_no_corb, "R2_comm", False, "Core-4 sensitivity excluding C. orbiculare (removes peel-vs-leaf fraction co-variation)"),
        ("Core4_NoCorb_Common_R2_TopPureGe2", core4_no_corb, "R2_comm", True, "Core-4 sensitivity excluding C. orbiculare, annotation-pure common R2 communities"),
        ("NoBridge4_Common_R2_All", no_bridge4, "R2_comm", False, "Bridge-excluded sensitivity (M. roreri + 3 Colletotrichum spp., zero cross-species RBH)"),
    ]
    phyla_map = {
        "GSE226813_Core": "Basidiomycota", "GSE226814_Core": "Basidiomycota",
        "GSE34632_Core": "Ascomycota", "GSE33683_Core": "Ascomycota", "GSE178879_Corb_Core": "Ascomycota",
    }

    for cname, cids, ccol, pure_flag, desc in configs:
        mat = build_comm_mat(cids, ccol, only_top_pure=pure_flag)
        n_comm = len(mat)
        wg_pairs, cp_pairs = [], []
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ca, cb = cids[i], cids[j]
                r_obs, p_obs = stats.spearmanr(mat[ca].values, mat[cb].values)
                is_wg = (phyla_map[ca] == phyla_map[cb])
                (wg_pairs if is_wg else cp_pairs).append((ca, cb, float(r_obs)))
                pair_rows.append({
                    "config_id": cname, "comm_regime": ccol, "top_pure_ge2_only": pure_flag,
                    "n_common_comms": n_comm, "contrast_a": ca, "contrast_b": cb,
                    "pair_type": "Within_Genus" if is_wg else "Cross_Phylum",
                    "common_set_rho": round(float(r_obs), 4),
                    "common_set_p_2sided": round(float(p_obs), 5),
                })

        # Paired community bootstrap (B=10,000, seed=20261205) for mean(WG) - mean(CP)
        arr = mat.values  # shape (n_comm, len(cids))
        wg_idx = [(cids.index(a), cids.index(b)) for a, b, _ in wg_pairs]
        cp_idx = [(cids.index(a), cids.index(b)) for a, b, _ in cp_pairs]
        obs_wg = float(np.mean([r for _, _, r in wg_pairs]))
        obs_cp = float(np.mean([r for _, _, r in cp_pairs]))
        obs_diff = obs_wg - obs_cp

        rng = np.random.default_rng(20261205)
        B = 10000
        diffs = np.empty(B, dtype=float)
        for b in range(B):
            idx = rng.integers(0, n_comm, size=n_comm)
            sub_m = arr[idx]
            # Vectorized rank correlation across columns
            ranks = np.apply_along_axis(stats.rankdata, 0, sub_m)
            ranks -= ranks.mean(axis=0, keepdims=True)
            norms = np.sqrt((ranks ** 2).sum(axis=0))
            norms = np.where(norms > 0, norms, 1.0)
            rz = ranks / norms
            cmat = rz.T @ rz
            w_b = float(np.mean([cmat[u, v] for u, v in wg_idx]))
            c_b = float(np.mean([cmat[u, v] for u, v in cp_idx]))
            diffs[b] = w_b - c_b
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        boot_rows.append({
            "config_id": cname, "description": desc,
            "n_common_comms": n_comm, "n_wg_pairs": len(wg_pairs), "n_cp_pairs": len(cp_pairs),
            "mean_wg_rho": round(obs_wg, 4), "mean_cp_rho": round(obs_cp, 4),
            "diff_wg_minus_cp": round(obs_diff, 4),
            "boot_ci95_lo": round(float(ci_lo), 4), "boot_ci95_hi": round(float(ci_hi), 4),
            "ci_includes_zero": bool(ci_lo <= 0.0 <= ci_hi),
            "n_boot_B": B, "seed": 20261205,
            "analysis_status": "post_audit_exploratory_conditional_on_sampled_species",
        })
        print(f"  {cname:36s}: n={n_comm:2d} | mean_WG={obs_wg:+.3f}, mean_CP={obs_cp:+.3f}, diff={obs_diff:+.3f} 95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]", flush=True)

    pd.DataFrame(pair_rows).to_csv(RES / "V31_common_community_expression_comparison.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(RES / "V31_common_community_paired_bootstrap.csv", index=False)


def analytical_tie_aware_topq_precision(y_true_top: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Exact analytical expected top-k precision under uniform random tie-breaking at the boundary.
    Completely eliminates argsort input-order artifacts!"""
    n = len(scores)
    if n == 0 or k <= 0:
        return np.nan
    k = min(k, n)
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    cutoff = s_sorted[k - 1]
    strictly_above = scores > cutoff
    tied_at_cut = scores == cutoff
    n_above = int(strictly_above.sum())
    pos_above = int(y_true_top[strictly_above].sum())
    k_rem = k - n_above
    n_tie = int(tied_at_cut.sum())
    pos_tie = int(y_true_top[tied_at_cut].sum())
    expected_pos = pos_above + (k_rem * (pos_tie / n_tie) if n_tie > 0 else 0.0)
    return float(expected_pos / k)


def run_upgraded_out_of_species_prediction_benchmark():
    print("\n=== [V31-6 / R31-7] Upgraded Out-of-Species Gene Prediction Benchmark (Covered-Null & Tie-Aware Precision) ===", flush=True)
    stg = pd.read_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    reg = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", usecols=["accession", "seq30_rep"])

    r2_pur_map = dict(zip(reg["R2_minTM_Louvain_res1"], reg["R2_minTM_Louvain_res1_purity_status"]))
    r1_pur_map = dict(zip(reg["R1_alnTM_Louvain_res1"], reg["R1_alnTM_Louvain_res1_purity_status"]))
    top_pure_statuses = {"hsf_and_top_pure", "top_pure_mixed_hsf"}

    ef = stg[(stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True)].copy()
    ef["R2_purity_status"] = ef["R2_comm"].map(r2_pur_map).fillna("unassigned")

    # Sequence-Union cluster ID from connected components of internal Sequence Union pairs (or seq30_rep + prof3 edges)
    # Use the EXACT Sequence-Union clustering built in V30_3 (reloading directly from seq_union_cluster if built from all_vs_all_seq_profile3)
    seq_pw_p = BASE / "data_curated" / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    if not seq_pw_p.exists():
        seq_pw_p = BASE / "data_curated" / "mmseqs_work" / "all_vs_all_seq.tsv"
    seq_p3_p = BASE / "data_curated" / "mmseqs_work" / "all_vs_all_seq_profile3.tsv"
    if not seq_p3_p.exists():
        seq_p3_p = BASE / "data_curated" / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz"

    import networkx as nx
    G_su = nx.Graph()
    used_accs = set(ef["structural_template_accession"].astype(str)) | set(ef["seq30_rep"].astype(str))
    G_su.add_nodes_from(used_accs)
    for sp_f in (seq_pw_p, seq_p3_p):
        if sp_f.exists():
            for chunk in pd.read_csv(sp_f, sep="\t", usecols=[0, 1], names=["q", "t"], chunksize=250000):
                m = chunk["q"].isin(used_accs) & chunk["t"].isin(used_accs)
                sub = chunk[m]
                for q, t in zip(sub["q"], sub["t"]):
                    if q != t:
                        G_su.add_edge(q, t)
    su_comp = {}
    for ci, comp in enumerate(nx.connected_components(G_su)):
        for n in comp:
            su_comp[n] = f"SU_{ci:04d}"
    ef["seq_union_cluster"] = ef["structural_template_accession"].map(su_comp).fillna(ef["seq30_rep"].map(su_comp))

    targets = [
        "GSE226813_Core", "GSE226814_Core",
        "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core", "GSE213960_Fgra_EarlySwitch",
    ]
    phyla_map = {
        "GSE226813_Core": "Basidiomycota", "GSE226814_Core": "Basidiomycota",
        "GSE34632_Core": "Ascomycota", "GSE33683_Core": "Ascomycota",
        "GSE178879_Corb_Core": "Ascomycota", "GSE213960_Fgra_EarlySwitch": "Ascomycota",
    }
    genus_map = {
        "GSE226813_Core": "Moniliophthora", "GSE226814_Core": "Moniliophthora",
        "GSE34632_Core": "Colletotrichum", "GSE33683_Core": "Colletotrichum",
        "GSE178879_Corb_Core": "Colletotrichum", "GSE213960_Fgra_EarlySwitch": "Fusarium",
    }

    bench_rows = []
    common_rows = []
    gene_pred_frames = []

    for scope in ("Cross_Genus_AllSources", "Cross_Phylum_Only"):
        for tcid in targets:
            tdf = ef[ef["contrast_id"] == tcid].copy().reset_index(drop=True)
            if scope == "Cross_Phylum_Only":
                src_cids = [c for c in targets if phyla_map[c] != phyla_map[tcid]]
            else:
                src_cids = [c for c in targets if genus_map[c] != genus_map[tcid]]
            sdf = ef[ef["contrast_id"].isin(src_cids)].copy()

            # Species-balanced source community means for each method
            def src_means(col_name: str) -> dict[str, float]:
                sub_s = sdf.dropna(subset=[col_name])
                if len(sub_s) == 0:
                    return {}
                return sub_s.groupby(["contrast_id", col_name])["bsi_early_minus_late"].mean().groupby(col_name).mean().to_dict()

            m_su = src_means("seq_union_cluster")
            m_r1 = src_means("R1_comm")
            m_r2 = src_means("R2_comm")

            # Compute per-gene predictions for all 6 methods
            tdf["pred_Sequence_Union_Only"] = tdf["seq_union_cluster"].map(m_su)
            tdf["pred_Struct_R1_alnTM"] = tdf["R1_comm"].map(m_r1)
            tdf["pred_Struct_R1_NonMixed_Abstain"] = np.where(
                tdf["R1_purity_status"] != "mixed_topology", tdf["R1_comm"].map(m_r1), np.nan
            )
            tdf["pred_Struct_R2_minTM_All"] = tdf["R2_comm"].map(m_r2)
            tdf["pred_Struct_R2_minTM_TopPure_Ge2Ann"] = np.where(
                tdf["R2_purity_status"].isin(top_pure_statuses), tdf["R2_comm"].map(m_r2), np.nan
            )
            tdf["pred_Hybrid_Seq_then_R2_All"] = tdf["pred_Sequence_Union_Only"].combine_first(tdf["pred_Struct_R2_minTM_All"])

            y_true = tdf["bsi_early_minus_late"].values
            q75 = float(np.quantile(y_true, 0.75))
            is_topq = (y_true >= q75).astype(int)
            tdf["transfer_scope"] = scope
            tdf["is_true_topQ_all"] = is_topq
            gene_pred_frames.append(tdf[[
                "transfer_scope", "contrast_id", "source_species", "source_gene_id",
                "structural_template_accession", "bsi_early_minus_late", "is_true_topQ_all",
                "R1_comm", "R1_purity_status", "R2_comm", "R2_purity_status", "seq_union_cluster",
                "pred_Sequence_Union_Only", "pred_Struct_R1_alnTM", "pred_Struct_R1_NonMixed_Abstain",
                "pred_Struct_R2_minTM_All", "pred_Struct_R2_minTM_TopPure_Ge2Ann", "pred_Hybrid_Seq_then_R2_All",
            ]])

            methods = [
                ("Sequence_Union_Only", "pred_Sequence_Union_Only"),
                ("Struct_R1_alnTM", "pred_Struct_R1_alnTM"),
                ("Struct_R1_NonMixed_Abstain", "pred_Struct_R1_NonMixed_Abstain"),
                ("Struct_R2_minTM_All", "pred_Struct_R2_minTM_All"),
                ("Struct_R2_minTM_TopPure_Ge2Ann", "pred_Struct_R2_minTM_TopPure_Ge2Ann"),
                ("Hybrid_Seq_then_R2_All", "pred_Hybrid_Seq_then_R2_All"),
            ]

            for mname, pcol in methods:
                preds = tdf[pcol].values
                cov_mask = np.isfinite(preds)
                n_tot = len(tdf)
                n_cov = int(cov_mask.sum())
                if n_cov >= 10:
                    y_c, p_c, tq_c = y_true[cov_mask], preds[cov_mask], is_topq[cov_mask]
                    rho, p2 = stats.spearmanr(y_c, p_c)
                    mae = float(np.mean(np.abs(y_c - p_c)))
                    k_top = max(1, int(round(0.25 * n_cov)))
                    # Tie-aware exact expected top-Q precision & actual covered-subset prevalence null!
                    prec_exp = analytical_tie_aware_topq_precision(tq_c, p_c, k_top)
                    null_prev_cov = float(tq_c.mean())
                    lift_vs_cov_null = prec_exp - null_prev_cov
                    # Count boundary ties explicitly for audit transparency!
                    s_sort = np.sort(p_c)[::-1]
                    cut_v = s_sort[k_top - 1]
                    n_boundary_ties = int((p_c == cut_v).sum())
                    rec_full = float((prec_exp * k_top) / max(1, int(is_topq.sum())))
                else:
                    rho = p2 = mae = prec_exp = null_prev_cov = lift_vs_cov_null = rec_full = np.nan
                    n_boundary_ties = 0
                bench_rows.append({
                    "transfer_scope": scope, "target_contrast": tcid, "target_species": tdf["source_species"].iloc[0],
                    "method": mname, "n_total_expressed_folded": n_tot, "n_predicted": n_cov,
                    "coverage_pct": round(100.0 * n_cov / n_tot, 2),
                    "abstention_pct": round(100.0 * (n_tot - n_cov) / n_tot, 2),
                    "spearman_rho_covered": round(float(rho), 4) if np.isfinite(rho) else np.nan,
                    "p_2sided": round(float(p2), 4) if np.isfinite(p2) else np.nan,
                    "mae_log2fc": round(mae, 3) if np.isfinite(mae) else np.nan,
                    "null_topQ_prevalence_covered": round(null_prev_cov, 4) if np.isfinite(null_prev_cov) else np.nan,
                    "topQ_precision_tie_aware_expected": round(prec_exp, 4) if np.isfinite(prec_exp) else np.nan,
                    "topQ_precision_lift_vs_cov_null": round(lift_vs_cov_null, 4) if np.isfinite(lift_vs_cov_null) else np.nan,
                    "n_boundary_ties_at_topQ": n_boundary_ties,
                    "topQ_recall_full_denom_tie_aware": round(rec_full, 4) if np.isfinite(rec_full) else np.nan,
                })

            # Common-covered genes comparison (genes covered by ALL 3 core methods: Seq_Union, R1, R2_All)
            cmask = (
                np.isfinite(tdf["pred_Sequence_Union_Only"].values)
                & np.isfinite(tdf["pred_Struct_R1_alnTM"].values)
                & np.isfinite(tdf["pred_Struct_R2_minTM_All"].values)
            )
            n_cm = int(cmask.sum())
            if n_cm >= 10:
                y_cm, tq_cm = y_true[cmask], is_topq[cmask]
                k_cm = max(1, int(round(0.25 * n_cm)))
                null_cm = float(tq_cm.mean())
                for mname, pcol in [
                    ("Sequence_Union_Only", "pred_Sequence_Union_Only"),
                    ("Struct_R1_alnTM", "pred_Struct_R1_alnTM"),
                    ("Struct_R2_minTM_All", "pred_Struct_R2_minTM_All"),
                    ("Hybrid_Seq_then_R2_All", "pred_Hybrid_Seq_then_R2_All"),
                ]:
                    p_cm = tdf[pcol].values[cmask]
                    r_cm, _ = stats.spearmanr(y_cm, p_cm)
                    pr_cm = analytical_tie_aware_topq_precision(tq_cm, p_cm, k_cm)
                    common_rows.append({
                        "transfer_scope": scope, "target_contrast": tcid, "target_species": tdf["source_species"].iloc[0],
                        "n_common_covered_genes": n_cm, "method": mname,
                        "spearman_rho_common": round(float(r_cm), 4),
                        "null_topQ_prevalence_common": round(null_cm, 4),
                        "topQ_precision_tie_aware_common": round(pr_cm, 4),
                        "lift_vs_common_null": round(pr_cm - null_cm, 4),
                    })

    bdf = pd.DataFrame(bench_rows)
    bdf.to_csv(RES / "V31_out_of_species_prediction_benchmark.csv", index=False)
    cdf_cm = pd.DataFrame(common_rows)
    cdf_cm.to_csv(RES / "V31_out_of_species_common_genes_benchmark.csv", index=False)
    pd.concat(gene_pred_frames, ignore_index=True).to_csv(
        RES / "V31_out_of_species_gene_predictions.csv.gz", index=False, compression="gzip"
    )
    print("\n=== Cross-Phylum Out-of-Species Prediction Summary (Mean across 6 targets; Tie-Aware & Covered-Null) ===", flush=True)
    cp_b = bdf[bdf["transfer_scope"] == "Cross_Phylum_Only"].groupby("method")[[
        "coverage_pct", "spearman_rho_covered", "null_topQ_prevalence_covered",
        "topQ_precision_tie_aware_expected", "topQ_precision_lift_vs_cov_null",
    ]].mean().round(4)
    print(cp_b.to_string(), flush=True)


def export_raw_replicate_log2_and_lmac_profiles():
    print("\n=== [V31-8] Exporting 11-Contrast Replicate-Level log2 Matrices & Mapped L. maculans Gene Profiles ===", flush=True)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    meta = pd.read_csv(BASE / "data_curated" / "secretome_metadata_32species.csv.gz", low_memory=False)
    reg_map = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")
    stg = pd.read_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)

    raw_lcpm = m30_3.load_existing_raw_lcpm()
    _, new_lcpm = m30_3.load_new_corb_and_fgra(atlas, meta, reg_map)
    raw_lcpm.update(new_lcpm)

    # Export long-format replicate table (only mapped SSP genes per contrast -> compact ~0.8 MB!)
    rep_rows = []
    for cid, (mat, ec, lc) in sorted(raw_lcpm.items()):
        sub = stg[stg["contrast_id"] == cid]
        genes = [g for g in sub["source_gene_id"].astype(str) if g in mat.index]
        # Collapse Umay 9x6 into its exact 3+3 biological replicate blocks so replay reproduces r_1/r_kk identically!
        if len(ec) > 4 or len(lc) > 4:
            rep_e = {r: [c for c in ec if c.endswith(f"_{r}")] for r in ["1", "2", "3"]}
            rep_l = {r: [c for c in lc if c.endswith(f"_{r}")] for r in ["1", "2", "3"]}
            e_df = pd.DataFrame({f"early_rep{r}": mat.loc[genes, rep_e[r]].mean(axis=1) for r in ["1", "2", "3"]}, index=genes)
            l_df = pd.DataFrame({f"late_rep{r}": mat.loc[genes, rep_l[r]].mean(axis=1) for r in ["1", "2", "3"]}, index=genes)
        else:
            e_df = mat.loc[genes, ec].copy()
            e_df.columns = [f"early_rep{i+1}" for i in range(len(ec))]
            l_df = mat.loc[genes, lc].copy()
            l_df.columns = [f"late_rep{i+1}" for i in range(len(lc))]
        comb = pd.concat([e_df, l_df], axis=1)
        comb.insert(0, "source_gene_id", comb.index.astype(str))
        comb.insert(0, "contrast_id", cid)
        rep_rows.append(comb.reset_index(drop=True))
    rep_all = pd.concat(rep_rows, ignore_index=True)
    rep_p = RES / "V31_rnaseq_11contrasts_replicate_log2.csv.gz"
    rep_all.to_csv(rep_p, index=False, compression="gzip")
    print(f"  Saved replicate-level log2 expression ({len(rep_all):,} mapped SSP rows across 11 contrasts) -> {rep_p.name} ({rep_p.stat().st_size/1e6:.2f} MB)", flush=True)

    # Export mapped L. maculans GSE81756 gene profiles using V3.1 evidence cards
    cards = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", low_memory=False)
    lm_cards = cards[cards["short"] == "Lmac"].copy()
    lm_tar = GEO_DIR / "L_maculans_GSE81756_RAW.tar"
    sample_series = {}
    with tarfile.open(lm_tar, "r") as tf:
        for mem in tf.getmembers():
            if not mem.name.endswith(".txt.gz"):
                continue
            raw_lines = gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="replace").splitlines()
            hdr_i = next(i for i, l in enumerate(raw_lines[:10]) if l.startswith("Gene name") or l.startswith("Feature ID"))
            g_ids, cnts = [], []
            for ln in raw_lines[hdr_i + 1:]:
                if not ln.strip():
                    continue
                toks = ln.split("\t")
                if len(toks) < 3:
                    continue
                g_ids.append(toks[0].strip().upper())
                try:
                    cnts.append(float(toks[2]))
                except ValueError:
                    cnts.append(0.0)
            sample_series[mem.name.replace(".txt.gz", "")] = pd.Series(cnts, index=g_ids)
    mat_lm = pd.DataFrame(sample_series).fillna(0.0)
    if mat_lm.index.duplicated().any():
        mat_lm = mat_lm.groupby(mat_lm.index).sum()
    lcpm_lm = m30_3.log2_cpm(mat_lm)
    c_symp = [c for c in lcpm_lm.columns if "Symptomless_stem" in c]
    c_necr = [c for c in lcpm_lm.columns if "Necrotic_stem_tissues" in c]
    c_cot_r = [c for c in lcpm_lm.columns if "Inoculated_cotyledons_rep" in c]
    c_stm_r = [c for c in lcpm_lm.columns if "Inoculated_stems_rep" in c]
    lm_rows = []
    seen_g = set()
    for rec in lm_cards.to_dict(orient="records"):
        toks = sorted({t.upper() for t in str(rec["gene_names"]).split() if t.upper().startswith("LEMA_P") and t.upper() in lcpm_lm.index})
        if len(toks) != 1 or toks[0] in seen_g:
            continue
        gid = toks[0]
        seen_g.add(gid)
        bsi_sn = float(lcpm_lm.loc[gid, c_symp].mean() - lcpm_lm.loc[gid, c_necr].mean())
        mx_sn = float(lcpm_lm.loc[gid, c_symp + c_necr].max())
        bsi_cs = float(lcpm_lm.loc[gid, c_cot_r].mean() - lcpm_lm.loc[gid, c_stm_r].mean())
        mx_cs = float(lcpm_lm.loc[gid, c_cot_r + c_stm_r].max())
        lm_rows.append({
            "accession": rec["accession"], "source_gene_id": gid,
            "bsi_symp_vs_necr": bsi_sn, "max_log2cpm_sn": mx_sn, "exp_sn": mx_sn >= 1.0,
            "bsi_cot_vs_stem_rep": bsi_cs, "max_log2cpm_cs": mx_cs, "exp_cs": mx_cs >= 1.0,
            "seq_union_hit_v31_fwd": bool(rec["seq_union_hit"]),
            "assigned_R1_comm": rec["assigned_R1_comm"], "R1_purity_status": rec["R1_purity_status"],
            "assigned_R2_comm": rec["assigned_R2_comm"], "R2_purity_status": rec["R2_purity_status"],
            "usage_recommendation": rec["usage_recommendation"],
        })
    lm_df = pd.DataFrame(lm_rows)
    lm_p = RES / "V31_lmac_mapped_gene_profiles.csv.gz"
    lm_df.to_csv(lm_p, index=False, compression="gzip")
    print(f"  Saved mapped L. maculans GSE81756 profiles ({len(lm_df)}/{len(lm_cards)} mapped) -> {lm_p.name}", flush=True)


def run_context_aware_4model_transfer(meta_df: pd.DataFrame):
    """Context-aware transfer: 4-Model Context-Aware Expression Transfer Comparison on Held-Out Studies:
       M0 Baseline (Sequence Union) vs M1 Structure-Only (all out-of-genus sources) vs
       M2 Context-Only (organ/lifestyle-matched intercept) vs M3 Structure+Context (organ/lifestyle-matched R2)."""
    print("\n=== [Context-aware transfer] 4-Model Context-Aware Expression Transfer (Baseline / Struct / Context / Struct+Context) ===", flush=True)
    stg = pd.read_csv(RES / "V30_expanded_rnaseq_stage_profiles.csv.gz", low_memory=False)
    ef = stg[(stg["expressed_inplanta"] == True) & (stg["pass_plddt70"] == True)].copy()
    m_idx = meta_df.set_index("contrast_id")
    ef["host_organ"] = ef["contrast_id"].map(m_idx["host_organ"])
    ef["lifestyle"] = ef["contrast_id"].map(m_idx["lifestyle"])

    # Use all 9 primary non-field replicated contrasts spanning foliar, root, stem, pod, biotroph, endophyte
    pool_cids = [
        "GSE226813_Core", "GSE226814_Core", "GSE103876_Aux_Biotroph",
        "GSE34632_Core", "GSE33683_Core", "GSE178879_Corb_Core",
        "GSE70094_Ci_Aux_RootMinusP", "GSE70094_Ct_Aux_MinusP", "GSE213960_Fgra_EarlySwitch",
    ]
    ef_p = ef[ef["contrast_id"].isin(pool_cids)].copy()

    # Load exact Sequence-Union clusters from V31 gene predictions ledger
    gp = pd.read_csv(RES / "V31_out_of_species_gene_predictions.csv.gz", usecols=["contrast_id", "source_gene_id", "seq_union_cluster"]).drop_duplicates()
    su_map = dict(zip(zip(gp["contrast_id"], gp["source_gene_id"].astype(str)), gp["seq_union_cluster"]))
    ef_p["seq_union_cluster"] = [su_map.get((c, str(g)), s) for c, g, s in zip(ef_p["contrast_id"], ef_p["source_gene_id"], ef_p["seq30_rep"])]

    # Test held-out targets that have >= 2 organ-matched out-of-species sources (4 foliar hemibiotrophs + 2 root Colletotrichum!)
    test_targets = [
        ("GSE34632_Core", "foliar", "same_genus_allowed_excl_self_species"),
        ("GSE33683_Core", "foliar", "same_genus_allowed_excl_self_species"),
        ("GSE178879_Corb_Core", "foliar", "same_genus_allowed_excl_self_species"),
        ("GSE213960_Fgra_EarlySwitch", "foliar", "out_of_genus_only"),
        ("GSE70094_Ci_Aux_RootMinusP", "root", "same_genus_allowed_excl_self_species"),
        ("GSE70094_Ct_Aux_MinusP", "root", "same_genus_allowed_excl_self_species"),
    ]
    rows = []
    for tcid, t_org, split_note in test_targets:
        tdf = ef_p[ef_p["contrast_id"] == tcid].copy().reset_index(drop=True)
        t_sp = tdf["source_species"].iloc[0]
        # Exclude target species completely!
        src_all = ef_p[ef_p["source_species"] != t_sp].copy()
        src_ctx = src_all[src_all["host_organ"] == t_org].copy()

        def c_mean(df_s, col):
            ss = df_s.dropna(subset=[col])
            return ss.groupby(["contrast_id", col])["bsi_early_minus_late"].mean().groupby(col).mean().to_dict() if len(ss) else {}

        m_su_all = c_mean(src_all, "seq_union_cluster")
        m_r2_all = c_mean(src_all, "R2_comm")
        m_r2_ctx = c_mean(src_ctx, "R2_comm")
        ctx_global = float(src_ctx.groupby("contrast_id")["bsi_early_minus_late"].mean().mean())
        all_global = float(src_all.groupby("contrast_id")["bsi_early_minus_late"].mean().mean())

        y = tdf["bsi_early_minus_late"].values
        tq = (y >= float(np.quantile(y, 0.75))).astype(int)

        preds_map = {
            "M0a_Global_Mean_Baseline": np.full(len(tdf), all_global),
            "M0b_SeqUnion_AllSources": tdf["seq_union_cluster"].map(m_su_all).values,
            "M1_Structure_Only_R2_AllSources": tdf["R2_comm"].map(m_r2_all).values,
            "M2_Context_Only_OrganIntercept": np.full(len(tdf), ctx_global),
            "M3_Structure_Plus_Context_R2_OrganMatched": tdf["R2_comm"].map(m_r2_ctx).values,
        }
        # Common covered mask across M1 and M3 (fair paired comparison!)
        cm_13 = np.isfinite(preds_map["M1_Structure_Only_R2_AllSources"]) & np.isfinite(preds_map["M3_Structure_Plus_Context_R2_OrganMatched"])
        for mname, pr in preds_map.items():
            mask = np.isfinite(pr)
            n_cov = int(mask.sum())
            mae_all = float(np.mean(np.abs(y[mask] - pr[mask]))) if n_cov else np.nan
            rho_all = float(stats.spearmanr(y[mask], pr[mask])[0]) if (n_cov >= 10 and np.nanstd(pr[mask]) > 0) else 0.0
            k_top = max(1, int(round(0.25 * n_cov)))
            prec_exp = analytical_tie_aware_topq_precision(tq[mask], pr[mask], k_top) if n_cov >= 10 else np.nan
            null_cov = float(tq[mask].mean()) if n_cov >= 10 else np.nan
            # Also evaluate on common M1∩M3 genes!
            rho_cm = float(stats.spearmanr(y[cm_13], pr[cm_13])[0]) if (int(cm_13.sum()) >= 10 and np.nanstd(pr[cm_13]) > 0) else 0.0
            mae_cm = float(np.mean(np.abs(y[cm_13] - pr[cm_13]))) if int(cm_13.sum()) >= 10 else np.nan
            rows.append({
                "target_contrast": tcid, "target_species": t_sp, "target_organ": t_org,
                "split_regime": split_note, "n_ctx_sources": int(src_ctx["contrast_id"].nunique()),
                "method": mname, "n_total": len(tdf), "n_covered": n_cov,
                "coverage_pct": round(100.0 * n_cov / len(tdf), 2),
                "spearman_rho_covered": round(rho_all, 4),
                "mae_covered": round(mae_all, 3),
                "null_topQ_cov": round(null_cov, 4) if np.isfinite(null_cov) else np.nan,
                "topQ_prec_tie_aware": round(prec_exp, 4) if np.isfinite(prec_exp) else np.nan,
                "lift_vs_cov_null": round(prec_exp - null_cov, 4) if (np.isfinite(prec_exp) and np.isfinite(null_cov)) else np.nan,
                "n_common_M1_M3": int(cm_13.sum()),
                "spearman_rho_common_M1_M3": round(rho_cm, 4),
                "mae_common_M1_M3": round(mae_cm, 3),
            })
    df4 = pd.DataFrame(rows)
    df4.to_csv(RES / "V31_context_aware_4model_transfer.csv", index=False)
    print(df4.groupby("method")[["coverage_pct", "spearman_rho_covered", "spearman_rho_common_M1_M3", "mae_common_M1_M3", "lift_vs_cov_null"]].mean().round(4).to_string(), flush=True)


if __name__ == "__main__":
    meta_df = build_contrast_metadata()
    run_verified_pairwise_bins(meta_df)
    run_common_community_and_core4_sensitivities()
    run_upgraded_out_of_species_prediction_benchmark()
    export_raw_replicate_log2_and_lmac_profiles()
    run_context_aware_4model_transfer(meta_df)
    print("\nV3.1 STEP 4 COMPLETE!", flush=True)
