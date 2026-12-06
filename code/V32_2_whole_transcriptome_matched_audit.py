"""
V3.2 Step 2 (V32-1 + V32-2 + n-Matched Subsampling):
  Complete Reproducible Whole-Transcriptome Control, Full-Proteome-First Strict RBH
  (with Top-Bitscore Tie Exclusion), Mature-Length Cohort Harmonization (35-350 aa +
  Precursor Sensitivity), 1:1 Covariate-Matched & n-Matched Subsampled No-SP/TM Controls,
  Scale x Compartment Interaction, and Leave-One-Species-Out Sensitivities.

Exports complete self-contained reproducible ledgers:
  - results/V32_whole_proteome_6sp_provenance.json
  - results/V32_whole_proteome_6sp_gene_ledger.csv.gz
  - results/V32_whole_transcriptome_rbh_tie_audit.csv
  - results/V32_whole_transcriptome_rbh_pairs.csv.gz
  - results/V32_whole_transcriptome_reliability_by_tier.csv
  - results/V32_whole_transcriptome_direct_comparison.csv
  - results/V32_whole_transcriptome_scale_interaction_and_sens.csv
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import V30_3_expanded_rnaseq_reliability_and_phylo_decay as m30_3  # noqa: E402
import query_suss_atlas as qsa  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"
PROT_DIR = BASE / "data_raw" / "whole_proteomes"
WORK_V31 = BASE / "work" / "v31_whole_proteome_rbh"
WORK_V32 = BASE / "work" / "v32_full_proteome_rbh"
WORK_V32.mkdir(parents=True, exist_ok=True)

SEED_BOOT = 20261206
B_BOOT = 2000

PROTEOMES = {
    "Mror": ("UP000017559", "GSE226814_Core", "Basidiomycota", "Moniliophthora", "Agaricales", "Hemibiotroph"),
    "Cgra": ("UP000008782", "GSE34632_Core", "Ascomycota", "Colletotrichum", "Glomerellales", "Hemibiotroph"),
    "Chig": ("UP000092177", "GSE33683_Core", "Ascomycota", "Colletotrichum", "Glomerellales", "Hemibiotroph"),
    "Corb": ("UP000014480", "GSE178879_Corb_Core", "Ascomycota", "Colletotrichum", "Glomerellales", "Hemibiotroph"),
    "Fgra": ("UP000070720", "GSE213960_Fgra_EarlySwitch", "Ascomycota", "Fusarium", "Hypocreales", "Hemibiotroph"),
    "Umay": ("UP000000561", "GSE103876_Aux_Biotroph", "Basidiomycota", "Ustilago", "Ustilaginales", "Biotroph"),
}

PAIRS_15 = [
    ("Cgra", "Chig", "Within_Genus_Colletotrichum"),
    ("Cgra", "Corb", "Within_Genus_Colletotrichum"),
    ("Chig", "Corb", "Within_Genus_Colletotrichum"),
    ("Cgra", "Fgra", "Diff_Order_Ascomycota"),
    ("Chig", "Fgra", "Diff_Order_Ascomycota"),
    ("Corb", "Fgra", "Diff_Order_Ascomycota"),
    ("Mror", "Umay", "Basidiomycota_Diff_Class"),
    ("Mror", "Cgra", "Cross_Phylum_CoreHemibiotroph"),
    ("Mror", "Chig", "Cross_Phylum_CoreHemibiotroph"),
    ("Mror", "Corb", "Cross_Phylum_CoreHemibiotroph"),
    ("Mror", "Fgra", "Cross_Phylum_ExpandedOrder"),
    ("Umay", "Cgra", "Cross_Phylum_AuxBiotroph"),
    ("Umay", "Chig", "Cross_Phylum_AuxBiotroph"),
    ("Umay", "Corb", "Cross_Phylum_AuxBiotroph"),
    ("Umay", "Fgra", "Cross_Phylum_AuxBiotroph"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_signal_and_tm(ft_sig: str, ft_tm: str) -> tuple[bool, int, bool]:
    s_sig = "" if pd.isna(ft_sig) else str(ft_sig).strip()
    has_sig = bool(s_sig) and s_sig.lower() != "nan"
    sp_end = 0
    if has_sig:
        m = re.search(r"SIGNAL\s+\d+\.\.(\d+)", s_sig)
        if m:
            sp_end = int(m.group(1))
    s_tm = "" if pd.isna(ft_tm) else str(ft_tm).strip()
    if not s_tm or s_tm.lower() == "nan":
        return has_sig, sp_end, False
    starts = [int(x) for x in re.findall(r"TRANSMEM\s+(\d+)\.\.", s_tm)]
    if not starts:
        return has_sig, sp_end, bool(s_tm)
    if has_sig:
        return True, sp_end, any(st > sp_end for st in starts)
    return False, 0, True


def classify_tier_mature(has_sig: bool, has_tm_post: bool, mature_len: int, has_ann: bool) -> str:
    if not has_sig and not has_tm_post:
        return "NoSPTM_Operational"
    if not has_sig and has_tm_post:
        return "Membrane_NonSecreted"
    if has_sig and has_tm_post:
        return "Secreted_With_TM"
    if mature_len > 350:
        return "Secreted_Large_gt350_Mature"
    if mature_len < 35:
        return "Secreted_Short_lt35_Mature"
    return "Secreted_SSP_35_350_Mature_Annotated" if has_ann else "Secreted_SSP_35_350_Mature_Unannotated"


def classify_tier_precursor(has_sig: bool, has_tm_post: bool, prec_len: int, has_ann: bool) -> str:
    if not has_sig and not has_tm_post:
        return "NoSPTM_Operational"
    if not has_sig and has_tm_post:
        return "Membrane_NonSecreted"
    if has_sig and has_tm_post:
        return "Secreted_With_TM"
    if prec_len > 350:
        return "Secreted_Large_gt350_Precursor"
    return "Secreted_SSP_le350_Precursor_Annotated" if has_ann else "Secreted_SSP_le350_Precursor_Unannotated"


def extract_oln_tokens(short: str, oln_str: str, gn_str: str, expr_upper_map: dict[str, str]) -> list[str]:
    raw_toks = re.split(r"[\s;,]+", f"{oln_str} {gn_str}")
    hits = set()
    for t in raw_toks:
        t = t.strip()
        if not t:
            continue
        tu = t.upper()
        if tu in expr_upper_map:
            hits.add(expr_upper_map[tu])
        elif short == "Fgra" and tu.startswith("FGRAMPH1_"):
            tg = tu.replace("T", "G")
            if tg in expr_upper_map:
                hits.add(expr_upper_map[tg])
        elif short == "Umay" and re.match(r"^UM\d{5}$", tu):
            u2 = "UMAG_" + tu[2:]
            if u2 in expr_upper_map:
                hits.add(expr_upper_map[u2])
        elif short == "Cgra" and tu.startswith("GLRG_"):
            if (tu + "T0") in expr_upper_map:
                hits.add(expr_upper_map[tu + "T0"])
        elif short == "Corb":
            t2 = re.sub(r"\.T\d+$", "", tu)
            if t2 in expr_upper_map:
                hits.add(expr_upper_map[t2])
    return sorted(hits)


def pure_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def fisher_z_ci(rho: float, n: int) -> tuple[float, float]:
    if not np.isfinite(rho) or n < 4 or abs(rho) >= 1.0:
        return np.nan, np.nan
    z = np.arctanh(rho)
    se = 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - 1.959964 * se)), float(np.tanh(z + 1.959964 * se))


def fisher_z_pdiff(r1: float, n1: int, r2: float, n2: int) -> float:
    if not (np.isfinite(r1) and np.isfinite(r2)) or n1 < 4 or n2 < 4 or abs(r1) >= 1.0 or abs(r2) >= 1.0:
        return np.nan
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    se = np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    return float(2.0 * stats.norm.sf(abs(z1 - z2) / se))


def extract_strict_rbh_from_tsv(fwd_p: Path, rev_p: Path) -> tuple[dict[tuple[str, str], dict], dict]:
    """Strict 1:1 bidirectional RBH with explicit top-bitscore tie auditing and exclusion."""
    cols = ["q", "t", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]

    def best_no_ties(tsv_p: Path) -> tuple[dict[str, tuple], int, int]:
        df = pd.read_csv(tsv_p, sep="\t", header=None, names=cols)
        if df.empty:
            return {}, 0, 0
        df = df.sort_values(["q", "bits", "evalue", "fident"], ascending=[True, False, True, False])
        # Vectorized top-2 tie detection per query on bits!
        g_rank = df.groupby("q").cumcount()
        top1 = df[g_rank == 0].set_index("q")
        top2 = df[g_rank == 1].set_index("q")
        common = top1.index.intersection(top2.index)
        tied_q = set(common[top1.loc[common, "bits"].values == top2.loc[common, "bits"].values])
        clean = top1.loc[~top1.index.isin(tied_q)]
        out = {
            str(q): (str(r.t), float(r.fident), int(r.alnlen), float(r.qcov), float(r.tcov), float(r.evalue), float(r.bits))
            for q, r in clean.iterrows()
        }
        return out, len(top1), len(tied_q)

    f_best, f_n, f_ties = best_no_ties(fwd_p)
    r_best, r_n, r_ties = best_no_ties(rev_p)

    rbh = {}
    for qa, (tb, fid, aln, qc, tc, ev, bits) in f_best.items():
        if tb in r_best and r_best[tb][0] == qa:
            rbh[(qa, tb)] = {
                "fident": fid, "alnlen": aln, "qcov": qc, "tcov": tc,
                "evalue": ev, "bits_fwd": bits, "bits_rev": r_best[tb][6],
            }
    audit = {
        "n_queries_with_hit_fwd": f_n, "n_ties_excluded_fwd": f_ties,
        "n_queries_with_hit_rev": r_n, "n_ties_excluded_rev": r_ties,
        "n_strict_rbh_pairs": len(rbh),
    }
    return rbh, audit


def match_1to1_covariates(ssp_df: pd.DataFrame, pool_df: pd.DataFrame) -> pd.DataFrame:
    """
    Greedy 1:1 matching of No-SP/TM RBH pairs to SSP RBH pairs on standardized
    [fident, mean_max_expr, log_mean_mature_len, mean_abs_bsi] without replacement.
    """
    if len(ssp_df) == 0 or len(pool_df) < len(ssp_df):
        return pool_df.iloc[0:0].copy()

    def feat_mat(d: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            d["fident"].values.astype(float),
            0.5 * (d["max_expr_a"].values + d["max_expr_b"].values),
            np.log1p(0.5 * (d["mature_len_a"].values + d["mature_len_b"].values)),
            0.5 * (np.abs(d["bsi_a"].values) + np.abs(d["bsi_b"].values)),
        ])

    X_s = feat_mat(ssp_df)
    X_p = feat_mat(pool_df)
    mu = np.vstack([X_s, X_p]).mean(axis=0)
    sd = np.vstack([X_s, X_p]).std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z_s = (X_s - mu) / sd
    Z_p = (X_p - mu) / sd

    # Deterministic greedy matching ordered by hardest-to-match SSP first (furthest from pool centroid)
    order = np.argsort(-np.linalg.norm(Z_s - Z_p.mean(axis=0), axis=1))
    used = np.zeros(len(pool_df), dtype=bool)
    picked = []
    for i in order:
        dists = np.linalg.norm(Z_p - Z_s[i], axis=1)
        dists[used] = np.inf
        j = int(np.argmin(dists))
        used[j] = True
        picked.append(j)
    return pool_df.iloc[picked].copy()


def main():
    print("=== V3.2 STEP 2 (V32-1 & V32-2): REPRODUCIBLE WHOLE-TRANSCRIPTOME LEDGERS & MATCHED CONTROLS ===", flush=True)

    # 1. Load exact raw GEO normalized matrices (zero change to V3.0/V3.1 normalization)
    raw_lcpm = m30_3.load_existing_raw_lcpm()
    corb_df = pd.read_csv(BASE / "data_raw" / "geo_rnaseq" / "C_orbiculare_GSE178879_GSE178879_Corb.STAR.subreadscounts.csv.gz", index_col=0)
    corb_df.index = corb_df.index.astype(str).str.replace(r"\.t\d+$", "", regex=True)
    if corb_df.index.duplicated().any():
        corb_df = corb_df.groupby(corb_df.index).sum()
    ec_co = ["Co_3DPI.1", "Co_3DPI.2", "Co_3DPI.3"]
    lc_co = ["Co_7DPI.1", "Co_7DPI.2", "Co_7DPI.3"]
    cc_co = ["Co_C.1", "Co_C.2", "Co_C.3"]
    raw_lcpm["GSE178879_Corb_Core"] = (m30_3.log2_cpm(corb_df[ec_co + lc_co + cc_co]), ec_co, lc_co)

    fg_raw = pd.read_excel(BASE / "data_raw" / "geo_rnaseq" / "F_graminearum_GSE213960_PH1_0_24_48hpi_TPM.xlsx", skiprows=1)
    fg_raw.columns = ["gene_id", "0hpi_1", "0hpi_2", "0hpi_3", "24hpi_1", "24hpi_2", "24hpi_3", "48hpi_1", "48hpi_2", "48hpi_3"]
    fg_raw = fg_raw.dropna(subset=["gene_id"]).copy()
    fg_raw["gene_id"] = fg_raw["gene_id"].astype(str).str.strip()
    fg_raw = fg_raw[~fg_raw["gene_id"].duplicated(keep="first")].set_index("gene_id")
    ec_fg = ["24hpi_1", "24hpi_2", "24hpi_3"]
    lc_fg = ["48hpi_1", "48hpi_2", "48hpi_3"]
    cc_fg = ["0hpi_1", "0hpi_2", "0hpi_3"]
    raw_lcpm["GSE213960_Fgra_EarlySwitch"] = (m30_3.log2_tpm(fg_raw[ec_fg + lc_fg + cc_fg]), ec_fg, lc_fg)

    # 2. Build complete per-gene ledger across all 6 full UniProt proteomes (NO expression pre-filter!)
    prov = {"date_built": "2026-12-05", "proteomes": {}}
    all_gene_rows = []
    sp_gene_tables = {}
    full_fastas = {}
    rel_rows = []

    for short, (upid, cid, phy, gen, order, life) in PROTEOMES.items():
        tsv_p = PROT_DIR / f"{short}_{upid}_whole_proteome.tsv.gz"
        assert tsv_p.exists(), f"Missing UniProt proteome file: {tsv_p}"
        df = pd.read_csv(tsv_p, sep="\t", low_memory=False)
        lcpm, ec, lc = raw_lcpm[cid]
        expr_upper_map = {str(k).strip().upper(): str(k) for k in lcpm.index}

        rbh_map = {}
        if short in ("Mror", "Chig"):
            cdf = pd.read_csv(WORK_V31 / f"{short}_same_sp_rbh_map.csv")
            rbh_map = dict(zip(cdf["accession"].astype(str), cdf["gene_id"].astype(str)))

        prov["proteomes"][short] = {
            "proteome_id": upid, "contrast_id": cid, "phylum": phy,
            "tsv_filename": tsv_p.name, "tsv_sha256": sha256_file(tsv_p),
            "n_uniprot_entries": len(df),
            "mapping_method": "same_species_1to1_rbh_ge70id_ge60cov" if short in ("Mror", "Chig") else "verbatim_or_normalized_oln_1to1",
        }

        fa_full = WORK_V32 / f"{short}_full_proteome.fasta"
        full_fastas[short] = fa_full
        seen_g, seen_a = set(), set()
        sp_rows = []
        with open(fa_full, "w", encoding="utf-8", newline="\n") as fa_out:
            for row in df.itertuples(index=False):
                acc = str(row[0]).strip()
                oln = "" if pd.isna(row[1]) else str(row[1])
                gn = "" if pd.isna(row[2]) else str(row[2])
                prec_len = int(row[3]) if pd.notna(row[3]) else 0
                ft_sig = "" if pd.isna(row[4]) else str(row[4])
                ft_tm = "" if pd.isna(row[5]) else str(row[5])
                pfam = "" if pd.isna(row[6]) else str(row[6]).strip()
                ipr = "" if pd.isna(row[7]) else str(row[7]).strip()
                seq = "" if pd.isna(row[8]) else str(row[8]).strip()
                if not seq or prec_len < 30 or acc in seen_a:
                    continue
                seen_a.add(acc)
                fa_out.write(f">{acc}\n{seq}\n")

                has_sig, sp_end, has_tm_post = parse_signal_and_tm(ft_sig, ft_tm)
                mat_len = (prec_len - sp_end) if (has_sig and 0 < sp_end < prec_len) else prec_len
                has_ann = bool(pfam or ipr)
                t_mat = classify_tier_mature(has_sig, has_tm_post, mat_len, has_ann)
                t_prec = classify_tier_precursor(has_sig, has_tm_post, prec_len, has_ann)

                gid = ""
                map_stat = "unmapped"
                if short in ("Mror", "Chig"):
                    if acc in rbh_map:
                        cand_g = rbh_map[acc]
                        if cand_g not in seen_g and cand_g in lcpm.index:
                            gid = cand_g
                            seen_g.add(gid)
                            map_stat = "mapped_1to1_rbh"
                        else:
                            map_stat = "duplicate_or_absent_in_matrix"
                else:
                    hits = extract_oln_tokens(short, oln, gn, expr_upper_map)
                    if len(hits) == 1:
                        cand_g = hits[0]
                        if cand_g not in seen_g:
                            gid = cand_g
                            seen_g.add(gid)
                            map_stat = "mapped_1to1_oln"
                        else:
                            map_stat = "duplicate_gene_id_dropped"
                    elif len(hits) > 1:
                        map_stat = "ambiguous_multi_oln_dropped"

                rec = {
                    "short": short, "contrast_id": cid, "accession": acc, "source_gene_id": gid,
                    "mapping_status": map_stat, "precursor_len": prec_len, "sp_end": sp_end,
                    "mature_len": mat_len, "has_signal": has_sig, "has_tm_post_sig": has_tm_post,
                    "has_pfam_or_ipr": has_ann, "gene_tier_mature": t_mat, "gene_tier_precursor": t_prec,
                    "early_rep1": np.nan, "early_rep2": np.nan, "early_rep3": np.nan, "early_rep4": np.nan,
                    "late_rep1": np.nan, "late_rep2": np.nan, "late_rep3": np.nan, "late_rep4": np.nan,
                    "log2_early": np.nan, "log2_late": np.nan, "max_inplanta_log2": np.nan,
                    "bsi": np.nan, "expressed": False,
                }
                if gid:
                    ev = lcpm.loc[gid, ec].values.astype(float)
                    lv = lcpm.loc[gid, lc].values.astype(float)
                    for idx_r, val in enumerate(ev[:4], start=1):
                        rec[f"early_rep{idx_r}"] = round(float(val), 6)
                    for idx_r, val in enumerate(lv[:4], start=1):
                        rec[f"late_rep{idx_r}"] = round(float(val), 6)
                    em, lm = float(np.mean(ev)), float(np.mean(lv))
                    mx = float(max(np.max(ev), np.max(lv)))
                    rec["log2_early"] = round(em, 6)
                    rec["log2_late"] = round(lm, 6)
                    rec["max_inplanta_log2"] = round(mx, 6)
                    rec["bsi"] = round(em - lm, 6)
                    rec["expressed"] = bool(mx >= 1.0)
                sp_rows.append(rec)
                all_gene_rows.append(rec)

        sdf = pd.DataFrame(sp_rows)
        sp_gene_tables[short] = sdf
        exp_m = sdf[sdf["expressed"]]
        prov["proteomes"][short]["n_full_fasta_ge30aa"] = len(sdf)
        prov["proteomes"][short]["n_mapped_1to1"] = int((sdf["source_gene_id"] != "").sum())
        prov["proteomes"][short]["n_expressed_ge1"] = len(exp_m)
        print(f"  [{short}] full={len(sdf):,}, mapped_1to1={(sdf['source_gene_id']!='').sum():,}, expressed={len(exp_m):,}", flush=True)

        # Within-study reliability (r_kk) on mature-harmonized tiers
        for tlabel, mask in [
            ("NoSPTM_Operational", sdf["gene_tier_mature"] == "NoSPTM_Operational"),
            ("Membrane_NonSecreted", sdf["gene_tier_mature"] == "Membrane_NonSecreted"),
            ("Secreted_Large_gt350_Mature", sdf["gene_tier_mature"] == "Secreted_Large_gt350_Mature"),
            ("Secreted_SSP_35_350_Mature_All", sdf["gene_tier_mature"].isin(["Secreted_SSP_35_350_Mature_Annotated", "Secreted_SSP_35_350_Mature_Unannotated"])),
            ("Secreted_SSP_le350_Precursor_All", sdf["gene_tier_precursor"].isin(["Secreted_SSP_le350_Precursor_Annotated", "Secreted_SSP_le350_Precursor_Unannotated"])),
        ]:
            sub = sdf[mask & sdf["expressed"]]
            g2c = {str(g): str(g) for g in sub["source_gene_id"]}
            ri = m30_3.compute_disjoint_replicate_reliability(lcpm, ec, lc, g2c, set(g2c.keys()))
            rel_rows.append({
                "short": short, "contrast_id": cid, "phylum": phy, "gene_tier": tlabel,
                "n_expressed_genes": len(sub),
                "median_abs_bsi": round(float(sub["bsi"].abs().median()), 4) if len(sub) else np.nan,
                "iqr_bsi": round(float(sub["bsi"].quantile(0.75) - sub["bsi"].quantile(0.25)), 4) if len(sub) else np.nan,
                "sd_bsi": round(float(sub["bsi"].std()), 4) if len(sub) > 1 else np.nan,
                "gene_r1": ri["gene_r1"],
                "gene_rkk": ri["gene_rkk"],
            })

    (RES / "V32_whole_proteome_6sp_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8", newline="\n")
    gene_ledger = pd.DataFrame(all_gene_rows)
    gene_ledger.to_csv(RES / "V32_whole_proteome_6sp_gene_ledger.csv.gz", index=False, compression="gzip")
    rel_df = pd.DataFrame(rel_rows)
    rel_df.to_csv(RES / "V32_whole_transcriptome_reliability_by_tier.csv", index=False)
    print(f"  Exported V32_whole_proteome_6sp_gene_ledger.csv.gz ({len(gene_ledger):,} rows)", flush=True)

    # 3. Run FULL-PROTEOME-FIRST directional MMseqs2 searches in WSL (all 30 directions, --max-seqs 10 for tie audit!)
    def w2u(p: Path) -> str:
        return qsa.to_backend_path(p, use_wsl=True)

    needed_dirs = sorted({(a, b) for a, b, _ in PAIRS_15} | {(b, a) for a, b, _ in PAIRS_15})
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export PATH=\"$HOME/.local/bin:$PATH\"",
        "mkdir -p /tmp/suss_v32_full_rbh",
    ]
    n_run = 0
    for q, t in needed_dirs:
        out_tsv = WORK_V32 / f"mmseqs_full_{q}_vs_{t}.tsv"
        if out_tsv.exists() and out_tsv.stat().st_size > 1000:
            continue
        n_run += 1
        sh_lines.append(
            f"mmseqs easy-search '{w2u(full_fastas[q])}' '{w2u(full_fastas[t])}' '{w2u(out_tsv)}' /tmp/suss_v32_full_rbh/{q}_{t} "
            f"-s 5.7 -e 1e-5 --cov-mode 0 -c 0.50 --max-seqs 10 --threads 4 "
            f"--format-output 'query,target,fident,alnlen,qcov,tcov,evalue,bits' >/dev/null 2>&1"
        )
        sh_lines.append(f"rm -rf /tmp/suss_v32_full_rbh/{q}_{t}")
    sh_lines.append("rm -rf /tmp/suss_v32_full_rbh")
    if n_run > 0:
        print(f"  Running {n_run} full-proteome directional MMseqs2 searches in WSL (--max-seqs 10 for tie audit)...", flush=True)
        sh_p = WORK_V32 / "_run_full_mmseqs.sh"
        sh_p.write_text("\n".join(sh_lines) + "\n", encoding="utf-8", newline="\n")
        proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", w2u(sh_p)], capture_output=True, text=True)
        sh_p.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Full-proteome MMseqs2 failed: {proc.stderr[:1000]}")
        print("  Full-proteome MMseqs2 searches complete!", flush=True)

    # 4. Extract strict full-proteome-first RBH AND expressed-first RBH (both with strict tie audit!)
    pw_v31 = pd.read_csv(RES / "V31_pairwise_contrast_bins_verified.csv")
    r2_lookup = {}
    for r in pw_v31.itertuples(index=False):
        r2_lookup[(r.contrast_a, r.contrast_b)] = (float(r.R2_rho), int(r.R2_n_shared))
        r2_lookup[(r.contrast_b, r.contrast_a)] = (float(r.R2_rho), int(r.R2_n_shared))

    tie_audit_rows = []
    pair_ledger_rows = []
    direct_comp_rows = []
    rng = np.random.default_rng(SEED_BOOT)

    for a, b, scale in PAIRS_15:
        rbh_full, aud_full = extract_strict_rbh_from_tsv(
            WORK_V32 / f"mmseqs_full_{a}_vs_{b}.tsv",
            WORK_V32 / f"mmseqs_full_{b}_vs_{a}.tsv",
        )
        rbh_expr, aud_expr = extract_strict_rbh_from_tsv(
            WORK_V31 / f"mmseqs_{a}_vs_{b}.tsv",
            WORK_V31 / f"mmseqs_{b}_vs_{a}.tsv",
        )
        tie_audit_rows.append({
            "sp_a": a, "sp_b": b, "taxonomic_scale": scale,
            **{f"full_{k}": v for k, v in aud_full.items()},
            **{f"expr_{k}": v for k, v in aud_expr.items()},
            "n_shared_both_rbh_raw": len(set(rbh_full.keys()) & set(rbh_expr.keys())),
        })

        ga = sp_gene_tables[a].set_index("accession")
        gb = sp_gene_tables[b].set_index("accession")
        union_pairs = sorted(set(rbh_full.keys()) | set(rbh_expr.keys()))

        p_rows_this = []
        for qa, tb in union_pairs:
            if qa not in ga.index or tb not in gb.index:
                continue
            ra, rb = ga.loc[qa], gb.loc[tb]
            both_exp = bool(ra["expressed"]) and bool(rb["expressed"])
            if not both_exp:
                continue
            in_full = (qa, tb) in rbh_full
            in_expr = (qa, tb) in rbh_expr
            meta = rbh_full[(qa, tb)] if in_full else rbh_expr[(qa, tb)]

            def consensus(ta: str, tb_: str) -> str:
                if ta == tb_:
                    return ta
                if ta.startswith("Secreted_SSP_35_350_Mature") and tb_.startswith("Secreted_SSP_35_350_Mature"):
                    return "Secreted_SSP_35_350_Mature_MixedAnn"
                if ta.startswith("Secreted_SSP_le350_Precursor") and tb_.startswith("Secreted_SSP_le350_Precursor"):
                    return "Secreted_SSP_le350_Precursor_MixedAnn"
                return "Tier_Switched"

            rec = {
                "sp_a": a, "sp_b": b, "taxonomic_scale": scale,
                "acc_a": qa, "acc_b": tb,
                "gene_id_a": str(ra["source_gene_id"]), "gene_id_b": str(rb["source_gene_id"]),
                "in_full_proteome_rbh": in_full, "in_expressed_first_rbh": in_expr,
                "fident": round(meta["fident"], 4), "bits_fwd": meta["bits_fwd"], "bits_rev": meta["bits_rev"],
                "mature_len_a": int(ra["mature_len"]), "mature_len_b": int(rb["mature_len"]),
                "precursor_len_a": int(ra["precursor_len"]), "precursor_len_b": int(rb["precursor_len"]),
                "max_expr_a": float(ra["max_inplanta_log2"]), "max_expr_b": float(rb["max_inplanta_log2"]),
                "bsi_a": float(ra["bsi"]), "bsi_b": float(rb["bsi"]),
                "tier_a_mature": str(ra["gene_tier_mature"]), "tier_b_mature": str(rb["gene_tier_mature"]),
                "consensus_tier_mature": consensus(str(ra["gene_tier_mature"]), str(rb["gene_tier_mature"])),
                "consensus_tier_precursor": consensus(str(ra["gene_tier_precursor"]), str(rb["gene_tier_precursor"])),
            }
            p_rows_this.append(rec)
            pair_ledger_rows.append(rec)

        pdf_p = pd.DataFrame(p_rows_this)
        # Evaluate BOTH primary (full-proteome-first strict RBH + mature-length harmonized) AND sensitivities!
        for rbh_mode, rbh_col in [("FullProteome_StrictRBH", "in_full_proteome_rbh"), ("ExpressedFirst_StrictRBH", "in_expressed_first_rbh")]:
            sub_m = pdf_p[pdf_p[rbh_col]].copy()
            d_intra = sub_m[sub_m["consensus_tier_mature"] == "NoSPTM_Operational"].copy()
            d_large = sub_m[sub_m["consensus_tier_mature"] == "Secreted_Large_gt350_Mature"].copy()
            d_ssp_mat = sub_m[sub_m["consensus_tier_mature"].str.startswith("Secreted_SSP_35_350_Mature")].copy()
            d_ssp_pre = sub_m[sub_m["consensus_tier_precursor"].str.startswith("Secreted_SSP_le350_Precursor")].copy()

            # 1:1 Covariate-matched No-SP/TM control matched to mature SSPs on [fident, expr, mature_len, |BSI|]
            d_intra_matched = match_1to1_covariates(d_ssp_mat, d_intra)

            r_intra = pure_spearman(d_intra["bsi_a"].values, d_intra["bsi_b"].values)
            ci_i_lo, ci_i_hi = fisher_z_ci(r_intra, len(d_intra))
            r_ssp = pure_spearman(d_ssp_mat["bsi_a"].values, d_ssp_mat["bsi_b"].values)
            ci_s_lo, ci_s_hi = fisher_z_ci(r_ssp, len(d_ssp_mat))
            r_ssp_pre = pure_spearman(d_ssp_pre["bsi_a"].values, d_ssp_pre["bsi_b"].values)
            r_large = pure_spearman(d_large["bsi_a"].values, d_large["bsi_b"].values)
            r_im = pure_spearman(d_intra_matched["bsi_a"].values, d_intra_matched["bsi_b"].values)
            ci_im_lo, ci_im_hi = fisher_z_ci(r_im, len(d_intra_matched))

            # Bootstrap 95% CIs for direct differences (NoSPTM_All - SSP_Mature) and (NoSPTM_Matched - SSP_Mature)
            # PLUS B=2,000 n-matched random subsampling of NoSPTM_All at exact n = len(d_ssp_mat)!
            n_ssp = len(d_ssp_mat)
            sub_rhos = []
            diff_all_boot = []
            diff_mat_boot = []
            ia, ib = d_intra["bsi_a"].values, d_intra["bsi_b"].values
            sa, sb = d_ssp_mat["bsi_a"].values, d_ssp_mat["bsi_b"].values
            ma_, mb_ = d_intra_matched["bsi_a"].values, d_intra_matched["bsi_b"].values
            if n_ssp >= 5 and len(d_intra) >= n_ssp:
                for _ in range(B_BOOT):
                    # n-matched subsampling of NoSPTM without replacement
                    idx_sub = rng.choice(len(d_intra), size=n_ssp, replace=False)
                    sub_rhos.append(pure_spearman(ia[idx_sub], ib[idx_sub]))
                    # paired bootstrap for rho(NoSPTM_All) - rho(SSP)
                    bi = rng.integers(0, len(d_intra), size=len(d_intra))
                    bs = rng.integers(0, n_ssp, size=n_ssp)
                    r_bi = pure_spearman(ia[bi], ib[bi])
                    r_bs = pure_spearman(sa[bs], sb[bs])
                    diff_all_boot.append(r_bi - r_bs)
                    # paired bootstrap for rho(NoSPTM_Matched) - rho(SSP)
                    bm = rng.integers(0, len(d_intra_matched), size=len(d_intra_matched))
                    r_bm = pure_spearman(ma_[bm], mb_[bm])
                    diff_mat_boot.append(r_bm - r_bs)

            sub_arr = np.array([v for v in sub_rhos if np.isfinite(v)])
            da_arr = np.array([v for v in diff_all_boot if np.isfinite(v)])
            dm_arr = np.array([v for v in diff_mat_boot if np.isfinite(v)])

            def two_sided_boot_p(arr: np.ndarray) -> float:
                if len(arr) < 10:
                    return np.nan
                p_pos = (np.sum(arr >= 0) + 1) / (len(arr) + 1)
                p_neg = (np.sum(arr <= 0) + 1) / (len(arr) + 1)
                return float(min(1.0, 2.0 * min(p_pos, p_neg)))

            r2_rho, r2_n = r2_lookup.get((PROTEOMES[a][1], PROTEOMES[b][1]), (np.nan, 0))
            direct_comp_rows.append({
                "rbh_mode": rbh_mode,
                "sp_a": a, "sp_b": b, "taxonomic_scale": scale,
                "n_nosptm_all": len(d_intra), "rho_nosptm_all": round(r_intra, 4),
                "ci_nosptm_all_lo": round(ci_i_lo, 4), "ci_nosptm_all_hi": round(ci_i_hi, 4),
                "n_large_sec_mature": len(d_large), "rho_large_sec_mature": round(r_large, 4),
                "n_ssp_mature": n_ssp, "rho_ssp_mature": round(r_ssp, 4),
                "ci_ssp_mature_lo": round(ci_s_lo, 4), "ci_ssp_mature_hi": round(ci_s_hi, 4),
                "n_ssp_precursor": len(d_ssp_pre), "rho_ssp_precursor": round(r_ssp_pre, 4),
                "n_nosptm_matched": len(d_intra_matched), "rho_nosptm_matched": round(r_im, 4),
                "ci_nosptm_matched_lo": round(ci_im_lo, 4), "ci_nosptm_matched_hi": round(ci_im_hi, 4),
                "subsampled_nosptm_at_nssp_median": round(float(np.median(sub_arr)), 4) if len(sub_arr) else np.nan,
                "subsampled_nosptm_at_nssp_ci_lo": round(float(np.percentile(sub_arr, 2.5)), 4) if len(sub_arr) else np.nan,
                "subsampled_nosptm_at_nssp_ci_hi": round(float(np.percentile(sub_arr, 97.5)), 4) if len(sub_arr) else np.nan,
                "delta_rho_all_minus_ssp": round(r_intra - r_ssp, 4) if (np.isfinite(r_intra) and np.isfinite(r_ssp)) else np.nan,
                "delta_all_ci_lo": round(float(np.percentile(da_arr, 2.5)), 4) if len(da_arr) else np.nan,
                "delta_all_ci_hi": round(float(np.percentile(da_arr, 97.5)), 4) if len(da_arr) else np.nan,
                "p_diff_all_vs_ssp_fisherz": round(fisher_z_pdiff(r_intra, len(d_intra), r_ssp, n_ssp), 6),
                "p_diff_all_vs_ssp_boot": round(two_sided_boot_p(da_arr), 6),
                "delta_rho_matched_minus_ssp": round(r_im - r_ssp, 4) if (np.isfinite(r_im) and np.isfinite(r_ssp)) else np.nan,
                "delta_matched_ci_lo": round(float(np.percentile(dm_arr, 2.5)), 4) if len(dm_arr) else np.nan,
                "delta_matched_ci_hi": round(float(np.percentile(dm_arr, 97.5)), 4) if len(dm_arr) else np.nan,
                "p_diff_matched_vs_ssp_boot": round(two_sided_boot_p(dm_arr), 6),
                "r2_fold_comm_n_shared": r2_n, "r2_fold_comm_rho": round(r2_rho, 4) if pd.notna(r2_rho) else np.nan,
                "cov_balance_fident_ssp": round(float(d_ssp_mat["fident"].mean()), 3) if n_ssp else np.nan,
                "cov_balance_fident_matched": round(float(d_intra_matched["fident"].mean()), 3) if len(d_intra_matched) else np.nan,
                "cov_balance_absbsi_ssp": round(float(0.5 * (d_ssp_mat["bsi_a"].abs() + d_ssp_mat["bsi_b"].abs()).mean()), 3) if n_ssp else np.nan,
                "cov_balance_absbsi_matched": round(float(0.5 * (d_intra_matched["bsi_a"].abs() + d_intra_matched["bsi_b"].abs()).mean()), 3) if len(d_intra_matched) else np.nan,
                "cov_balance_len_ssp": round(float(0.5 * (d_ssp_mat["mature_len_a"] + d_ssp_mat["mature_len_b"]).mean()), 1) if n_ssp else np.nan,
                "cov_balance_len_matched": round(float(0.5 * (d_intra_matched["mature_len_a"] + d_intra_matched["mature_len_b"]).mean()), 1) if len(d_intra_matched) else np.nan,
            })

    tie_df = pd.DataFrame(tie_audit_rows)
    tie_df.to_csv(RES / "V32_whole_transcriptome_rbh_tie_audit.csv", index=False)
    pl_df = pd.DataFrame(pair_ledger_rows)
    pl_df.to_csv(RES / "V32_whole_transcriptome_rbh_pairs.csv.gz", index=False, compression="gzip")
    dc_df = pd.DataFrame(direct_comp_rows)
    dc_df.to_csv(RES / "V32_whole_transcriptome_direct_comparison.csv", index=False)

    # 5. Scale x Compartment Interaction & Leave-One-Species-Out Sensitivities
    sens_rows = []
    for rbh_mode in ["FullProteome_StrictRBH", "ExpressedFirst_StrictRBH"]:
        d0 = dc_df[dc_df["rbh_mode"] == rbh_mode]
        for sens_name, excl_sp in [
            ("All_6_Species", set()),
            ("Excl_Chig_NarrowWindow", {"Chig"}),
            ("Excl_Corb_PeelWholeLeaf", {"Corb"}),
            ("Excl_Umay_Biotroph", {"Umay"}),
        ]:
            d1 = d0[~d0["sp_a"].isin(excl_sp) & ~d0["sp_b"].isin(excl_sp)]
            wg = d1[d1["taxonomic_scale"] == "Within_Genus_Colletotrichum"]
            cp = d1[d1["taxonomic_scale"].str.startswith("Cross_Phylum")]
            if len(wg) == 0 or len(cp) == 0:
                continue
            wg_i, cp_i = float(wg["rho_nosptm_all"].median()), float(cp["rho_nosptm_all"].median())
            wg_im, cp_im = float(wg["rho_nosptm_matched"].median()), float(cp["rho_nosptm_matched"].median())
            wg_s, cp_s = float(wg["rho_ssp_mature"].median()), float(cp["rho_ssp_mature"].median())
            wg_sp, cp_sp = float(wg["rho_ssp_precursor"].median()), float(cp["rho_ssp_precursor"].median())
            wg_l, cp_l = float(wg["rho_large_sec_mature"].median()), float(cp["rho_large_sec_mature"].median())
            wg_r2, cp_r2 = float(wg["r2_fold_comm_rho"].median()), float(cp["r2_fold_comm_rho"].median())
            sens_rows.append({
                "rbh_mode": rbh_mode, "sensitivity_subset": sens_name,
                "n_wg_pairs": len(wg), "n_cp_pairs": len(cp),
                "wg_median_n_nosptm": round(float(wg["n_nosptm_all"].median()), 1),
                "cp_median_n_nosptm": round(float(cp["n_nosptm_all"].median()), 1),
                "wg_median_n_ssp_mature": round(float(wg["n_ssp_mature"].median()), 1),
                "cp_median_n_ssp_mature": round(float(cp["n_ssp_mature"].median()), 1),
                "ssp_1to1_unit_retention_pct": round(100.0 * float(cp["n_ssp_mature"].median()) / max(1.0, float(wg["n_ssp_mature"].median())), 2),
                "nosptm_1to1_unit_retention_pct": round(100.0 * float(cp["n_nosptm_all"].median()) / max(1.0, float(wg["n_nosptm_all"].median())), 2),
                "wg_med_rho_nosptm_all": round(wg_i, 4), "cp_med_rho_nosptm_all": round(cp_i, 4),
                "wg_med_rho_nosptm_matched": round(wg_im, 4), "cp_med_rho_nosptm_matched": round(cp_im, 4),
                "wg_med_rho_ssp_mature": round(wg_s, 4), "cp_med_rho_ssp_mature": round(cp_s, 4),
                "wg_med_rho_ssp_precursor": round(wg_sp, 4), "cp_med_rho_ssp_precursor": round(cp_sp, 4),
                "wg_med_rho_large_sec": round(wg_l, 4), "cp_med_rho_large_sec": round(cp_l, 4),
                "wg_med_rho_r2_fold_comm": round(wg_r2, 4), "cp_med_rho_r2_fold_comm": round(cp_r2, 4),
                "scale_x_comp_DiD_all_vs_ssp": round((cp_i - wg_i) - (cp_s - wg_s), 4),
                "scale_x_comp_DiD_matched_vs_ssp": round((cp_im - wg_im) - (cp_s - wg_s), 4),
                "cp_n_sig_pdiff_all_lt005": int((cp["p_diff_all_vs_ssp_boot"] < 0.05).sum()),
                "cp_n_sig_pdiff_matched_lt005": int((cp["p_diff_matched_vs_ssp_boot"] < 0.05).sum()),
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RES / "V32_whole_transcriptome_scale_interaction_and_sens.csv", index=False)

    print("\n=== PRIMARY FULL-PROTEOME STRICT RBH DIRECT COMPARISON (MATURE 35-350 AA SSPs) ===", flush=True)
    fp = dc_df[dc_df["rbh_mode"] == "FullProteome_StrictRBH"]
    print(fp[[
        "sp_a", "sp_b", "taxonomic_scale", "n_nosptm_all", "rho_nosptm_all",
        "n_ssp_mature", "rho_ssp_mature", "rho_nosptm_matched",
        "delta_rho_all_minus_ssp", "p_diff_all_vs_ssp_boot",
        "delta_rho_matched_minus_ssp", "p_diff_matched_vs_ssp_boot", "r2_fold_comm_rho"
    ]].to_string(index=False), flush=True)

    print("\n=== SCALE x COMPARTMENT & LEAVE-ONE-SPECIES-OUT SENSITIVITIES ===", flush=True)
    print(sens_df[[
        "rbh_mode", "sensitivity_subset", "wg_median_n_ssp_mature", "cp_median_n_ssp_mature",
        "ssp_1to1_unit_retention_pct", "nosptm_1to1_unit_retention_pct",
        "wg_med_rho_nosptm_all", "cp_med_rho_nosptm_all",
        "wg_med_rho_ssp_mature", "cp_med_rho_ssp_mature", "cp_med_rho_r2_fold_comm",
        "cp_n_sig_pdiff_all_lt005", "cp_n_sig_pdiff_matched_lt005"
    ]].to_string(index=False), flush=True)
    print(f"\nExported V32_whole_transcriptome_rbh_pairs.csv.gz ({len(pl_df):,} rows), tie audit, direct comparison & sensitivities!", flush=True)


if __name__ == "__main__":
    main()
