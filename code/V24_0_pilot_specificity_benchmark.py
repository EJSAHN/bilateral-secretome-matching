"""
V2.4 Step 0 (Feasibility Pilot): Inspect Independent Structural-Ontology Coverage
(CATH-Gene3D Topology C.A.T & SCOPe SUPERFAMILY SSF) Across the 2,520 Direct AFDB v6
Mature SSPs to Verify Benchmark Feasibility BEFORE Freezing Protocol v2.4.

Strictly read-only diagnostic pilot — does NOT tune thresholds or alter any V2.3 file!
Checks:
  1. Single-domain CATH-Gene3D (G3DSA:C.A.T.H -> topology C.A.T) & SCOPe SUPERFAMILY counts
     across the 2,520 direct pLDDT >= 70 mature SSPs.
  2. Number of independent CATH topologies spanning >= 2 distinct genera and >= 2 distinct
     seq30 clusters (and cross-phylum topologies!).
  3. Covariate distributions (mature_len, mean_plddt, cys_pct) of same-topology cross-genus
     cross-seq30 positive pairs vs strictly distinct-topology (0 shared CATH/SCOPe/Pfam/InterPro)
     covariate-matched negative pairs, including short & Cys-rich SSP strata.
  4. Sequence-identity distribution (<25% SUSS regime vs all) of positive pairs to confirm
     non-trivial remote-homology evaluation power.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

RES = Path(_env.RESULTS_DIR)
CUR = Path(_env.DATA_CURATED)


def parse_tokens(val) -> list[str]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [t.strip() for t in re.split(r"[;,\s]+", s) if t.strip()]


def cath_topologies(g3d_val) -> list[str]:
    # G3DSA:2.40.40.10 -> topology "2.40.40" (C.A.T)
    tops = []
    for tok in parse_tokens(g3d_val):
        m = re.match(r"^(?:G3DSA:)?(\d+\.\d+\.\d+)\.\d+$", tok)
        if m:
            tops.append(m.group(1))
    return sorted(set(tops))


def cath_homologous_sf(g3d_val) -> list[str]:
    sfs = []
    for tok in parse_tokens(g3d_val):
        m = re.match(r"^(?:G3DSA:)?(\d+\.\d+\.\d+\.\d+)$", tok)
        if m:
            sfs.append(m.group(1))
    return sorted(set(sfs))


def main():
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v23.csv.gz", low_memory=False)
    d2520 = atlas[atlas["direct_pass_plddt70"] == True].copy().reset_index(drop=True)
    assert len(d2520) == 2520

    d2520["cath_tops"] = d2520["gene3d"].map(cath_topologies)
    d2520["cath_hsfs"] = d2520["gene3d"].map(cath_homologous_sf)
    d2520["n_cath_tops"] = d2520["cath_tops"].map(len)
    d2520["supfam_set"] = d2520["supfam"].map(lambda x: sorted(set(parse_tokens(x))))
    d2520["n_supfam"] = d2520["supfam_set"].map(len)
    d2520["pfam_set"] = d2520["pfam"].map(lambda x: sorted(set(parse_tokens(x))))
    d2520["ipr_set"] = d2520["interpro"].map(lambda x: sorted(set(parse_tokens(x))))

    # Single-topology CATH proteins (unambiguous fold class/architecture/topology!)
    sing_cath = d2520[d2520["n_cath_tops"] == 1].copy()
    sing_cath["cath_top"] = sing_cath["cath_tops"].map(lambda x: x[0])
    sing_cath["cath_class"] = sing_cath["cath_top"].map(lambda x: x.split(".")[0])

    sing_ssf = d2520[d2520["n_supfam"] == 1].copy()
    sing_ssf["ssf_id"] = sing_ssf["supfam_set"].map(lambda x: x[0])

    print("=== V2.4 FEASIBILITY PILOT: INDEPENDENT STRUCTURAL ONTOLOGY COVERAGE (n=2,520 DIRECT SSPs) ===", flush=True)
    print(f"  Any CATH-Gene3D: {(d2520['n_cath_tops'] >= 1).sum()} | Exactly 1 CATH Topology (C.A.T): {len(sing_cath)} | Multi-top: {(d2520['n_cath_tops'] > 1).sum()}", flush=True)
    print(f"  Any SCOPe SUPERFAMILY: {(d2520['n_supfam'] >= 1).sum()} | Exactly 1 SSF: {len(sing_ssf)} | Multi-SSF: {(d2520['n_supfam'] > 1).sum()}", flush=True)
    print(f"  Single-CATH & Single-SSF overlap: {len(set(sing_cath['accession']) & set(sing_ssf['accession']))}", flush=True)

    # Topologies spanning >=2 genera AND >=2 distinct seq30 clusters
    top_stats = sing_cath.groupby("cath_top").agg(
        n_prots=("accession", "count"),
        n_seq30=("seq30_rep", "nunique"),
        n_genera=("genus", "nunique"),
        n_phyla=("phylum", "nunique"),
        med_len=("mature_len", "median"),
        med_plddt=("mean_plddt", "median"),
        med_cys_pct=("cys_pct", "median"),
        n_short_le150=("mature_len", lambda s: int((s <= 150).sum())),
        n_cys_ge3=("cys_pct", lambda s: int((s >= 3.0).sum())),
    ).reset_index()
    elig_tops = top_stats[(top_stats["n_genera"] >= 2) & (top_stats["n_seq30"] >= 2)].sort_values("n_prots", ascending=False)
    print(f"\n  Unique CATH topologies (single-domain): {len(top_stats)}", flush=True)
    print(f"  CATH topologies with >=2 genera & >=2 seq30 clusters: {len(elig_tops)} (covering {elig_tops['n_prots'].sum()} proteins; cross-phylum topologies: {(elig_tops['n_phyla']==2).sum()})", flush=True)
    print("\n  Top 20 eligible CATH Topologies:", flush=True)
    print(elig_tops.head(20).to_string(index=False), flush=True)

    # Check SCOPe SUPERFAMILY eligible families too
    ssf_stats = sing_ssf.groupby("ssf_id").agg(
        n_prots=("accession", "count"),
        n_seq30=("seq30_rep", "nunique"),
        n_genera=("genus", "nunique"),
        n_phyla=("phylum", "nunique"),
        med_len=("mature_len", "median"),
        med_cys_pct=("cys_pct", "median"),
    ).reset_index()
    elig_ssf = ssf_stats[(ssf_stats["n_genera"] >= 2) & (ssf_stats["n_seq30"] >= 2)].sort_values("n_prots", ascending=False)
    print(f"\n  Unique SCOPe SSFs (single-domain): {len(ssf_stats)} | Eligible (>=2 genera & >=2 seq30): {len(elig_ssf)} ({elig_ssf['n_prots'].sum()} proteins)", flush=True)

    # Count non-redundant cross-genus, cross-seq30 POSITIVE pairs (same CATH topology) and
    # check how many are in the SUSS (<25% seq identity / missed by Sequence Union) regime!
    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw_df = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pw_df = pw_df[(pw_df["q"] != pw_df["t"]) & (pw_df["evalue"] <= 1e-3) & (np.minimum(pw_df["qcov"], pw_df["tcov"]) >= 0.50)]
    pw_pairs = set(zip(pw_df["q"], pw_df["t"])) | set(zip(pw_df["t"], pw_df["q"]))

    pr_df = pd.read_csv(CUR / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz", sep="\t", usecols=[0, 1, 2, 4, 5, 6], names=["q", "t", "fident", "qcov", "tcov", "evalue"])
    pr_df = pr_df[(pr_df["q"] != pr_df["t"]) & (pr_df["evalue"] <= 1e-3) & (np.minimum(pr_df["qcov"], pr_df["tcov"]) >= 0.50)]
    pr_pairs = set(zip(pr_df["q"], pr_df["t"])) | set(zip(pr_df["t"], pr_df["q"]))
    union_seq_pairs = pw_pairs | pr_pairs

    # Deduplicate to 1 representative per (cath_top, seq30_rep) so NO seq30 cluster appears twice in the benchmark!
    # Pick highest pLDDT member deterministically per seq30_rep
    pool = sing_cath.sort_values(["mean_plddt", "accession"], ascending=[False, True]).drop_duplicates("seq30_rep").reset_index(drop=True)
    print(f"\n  De-duplicated single-CATH pool (<=1 protein per seq30 cluster): n = {len(pool)} proteins across {pool['cath_top'].nunique()} CATH topologies and {pool['genus'].nunique()} genera", flush=True)

    # Enumerate all cross-genus same-CATH-topology positive pairs in pool
    n_pos_all, n_pos_seq_union_missed, n_pos_cp, n_pos_short_cys = 0, 0, 0, 0
    pos_tops_used = set()
    pos_genera_used = set()
    pos_len_diffs, pos_plddt_diffs, pos_cys_diffs = [], [], []
    recs = pool.to_dict(orient="records")
    by_top = {}
    for r in recs:
        by_top.setdefault(r["cath_top"], []).append(r)

    for top, lst in by_top.items():
        if len(lst) < 2:
            continue
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if a["genus"] == b["genus"]:
                    continue
                n_pos_all += 1
                pos_tops_used.add(top)
                pos_genera_used.add(a["genus"]); pos_genera_used.add(b["genus"])
                if (a["accession"], b["accession"]) not in union_seq_pairs:
                    n_pos_seq_union_missed += 1
                if a["phylum"] != b["phylum"]:
                    n_pos_cp += 1
                if max(a["mature_len"], b["mature_len"]) <= 160 and min(a["cys_pct"], b["cys_pct"]) >= 2.0:
                    n_pos_short_cys += 1
                pos_len_diffs.append(abs(a["mature_len"] - b["mature_len"]))
                pos_plddt_diffs.append(abs(a["mean_plddt"] - b["mean_plddt"]))
                pos_cys_diffs.append(abs(a["cys_pct"] - b["cys_pct"]))

    # Enumerate candidate cross-genus DIFFERENT-CATH-topology negative pairs (strictly 0 shared CATH class/top, 0 shared SSF, 0 shared Pfam, 0 shared InterPro!)
    n_neg_diff_top, n_neg_diff_class = 0, 0
    n_neg_matched_caliper = 0
    for i in range(len(recs)):
        a = recs[i]
        s_a = set(a["supfam_set"]); p_a = set(a["pfam_set"]); ip_a = set(a["ipr_set"])
        for j in range(i + 1, len(recs)):
            b = recs[j]
            if a["genus"] == b["genus"] or a["cath_top"] == b["cath_top"]:
                continue
            if (s_a & set(b["supfam_set"])) or (p_a & set(b["pfam_set"])) or (ip_a & set(b["ipr_set"])):
                continue
            n_neg_diff_top += 1
            if a["cath_class"] != b["cath_class"]:
                n_neg_diff_class += 1
            # Check strict covariate caliper match (len ratio >=0.75 / |dlen|<=25, |dpLDDT|<=8, |dcys%|<=2.5)
            if (abs(a["mature_len"] - b["mature_len"]) <= 25 and
                abs(a["mean_plddt"] - b["mean_plddt"]) <= 8.0 and
                abs(a["cys_pct"] - b["cys_pct"]) <= 2.5):
                n_neg_matched_caliper += 1

    print(f"\n=== PILOT PAIR INVENTORY (ZERO seq30 OVERLAP, STRICTLY CROSS-GENUS) ===", flush=True)
    print(f"  Positives (same CATH C.A.T topology): {n_pos_all:,} pairs across {len(pos_tops_used)} independent CATH topologies & {len(pos_genera_used)} genera", flush=True)
    print(f"    - Missed by Sequence Union (Pairwise U Profile-3): {n_pos_seq_union_missed:,} ({100*n_pos_seq_union_missed/max(n_pos_all,1):.1f}%)", flush=True)
    print(f"    - Cross-phylum positives: {n_pos_cp:,} | Short (<=160aa) & Cys-rich (>=2% Cys) positives: {n_pos_short_cys:,}", flush=True)
    print(f"    - Positive median |dLen|={np.median(pos_len_diffs):.1f} aa, |dpLDDT|={np.median(pos_plddt_diffs):.1f}, |dCys%|={np.median(pos_cys_diffs):.2f}%", flush=True)
    print(f"  Negatives (distinct CATH C.A.T + 0 shared SSF/Pfam/InterPro): {n_neg_diff_top:,} pairs (distinct CATH Class: {n_neg_diff_class:,})", flush=True)
    print(f"    - Strictly covariate-matched negatives (|dLen|<=25, |dpLDDT|<=8, |dCys%|<=2.5): {n_neg_matched_caliper:,} pairs", flush=True)

    # Also check how many short/Cys-rich single-CATH proteins exist in distinct topologies
    sc_short = pool[(pool["mature_len"] <= 160) & (pool["cys_pct"] >= 2.0)]
    print(f"  Short (<=160aa) & Cys-rich (>=2% Cys) single-CATH non-redundant proteins: n={len(sc_short)} across {sc_short['cath_top'].nunique()} CATH topologies & {sc_short['genus'].nunique()} genera", flush=True)


if __name__ == "__main__":
    main()
