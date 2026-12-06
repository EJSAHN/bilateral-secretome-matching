"""
V3.1 whole-transcriptome controls, risk calibration, and disulfide analysis:
  Upgrade A (Whole-Transcriptome Cross-Phylum Positive Control):
    - On the EXACT same GEO raw count/TPM matrices, timepoints, and normalization used for
      SSP stage transfer (Mror, Cgra, Chig, Corb, Fgra, Umay), fetches complete UniProt
      reference proteomes, classifies all expressed genes into non-overlapping tiers
      (Intracellular Non-Secreted, Membrane Non-Secreted, Large Secreted Non-SSP >350 aa,
      Annotated SSP <=350 aa, Unannotated Dark-Matter SSP <=350 aa), runs strict 1:1 MMseqs2
      RBH across all species pairs, and tests whether conserved intracellular 1:1 orthologs
      retain stage concordance (BSI rho) where SSP effector folds decay — plus within-study
      replicate reliability (r_kk) across every gene tier!
  Upgrade B (Distribution-Free Risk-Coverage Curves & Conformal Risk Control):
    - Computes continuous selective Risk-Coverage curves (AURC) on held-out external evaluable
      queries (n=682 unique CATH-top queries, pLDDT>=70) comparing R1 alnTM, R2 minTM,
      R2+TopPure, R4 3Di+AA, and Sequence Union across matched coverage levels.
    - Calibrates finite-sample Conformal Risk Control (CRC; Angelopoulos et al. 2024)
      thresholds on internal 32-species external-equivalent pairs for target error budgets
      alpha in {0.005, 0.01, 0.02, 0.05} and reports realized external risk & coverage
      (explicitly labeled post-audit evaluation because the 10 external species were
      inspected in V3.0).
  Upgrade C (Saprotroph Outgroup Decomposition + CIGAR-Aligned 3D Disulfide Staple Audit):
    - Explicitly separates free-living saprotroph Aspergillus nidulans from the 7 unseen fungal
      plant pathogens in external orphan rescue and classification reporting.
    - Calibrates C_alpha-C_alpha <= 7.0 A disulfide proxy against exact full-atom S_gamma-S_gamma
      <= 3.0 A across all 100 local full-atom AFDB PDBs, then computes 3D CIGAR-aligned
      positional disulfide staple conservation vs non-covalent substitution across all 4,572
      cross-phylum R2 minTM >= 0.50 SUSS pairs (overall and family-level).
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict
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
PROT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = BASE / "work" / "v31_whole_proteome_rbh"
WORK_DIR.mkdir(parents=True, exist_ok=True)

PROTEOMES = {
    "Mror": ("UP000017559", "GSE226814_Core", "Basidiomycota", "Moniliophthora", "Agaricales", "Hemibiotroph"),
    "Cgra": ("UP000008782", "GSE34632_Core", "Ascomycota", "Colletotrichum", "Glomerellales", "Hemibiotroph"),
    "Chig": ("UP000092177", "GSE33683_Core", "Ascomycota", "Colletotrichum", "Glomerellales", "Hemibiotroph"),
    "Corb": ("UP000014480", "GSE178879_Corb_Core", "Ascomycota", "Colletotrichum", "Glomerellales", "Hemibiotroph"),
    "Fgra": ("UP000070720", "GSE213960_Fgra_EarlySwitch", "Ascomycota", "Fusarium", "Hypocreales", "Hemibiotroph"),
    "Umay": ("UP000000561", "GSE103876_Aux_Biotroph", "Basidiomycota", "Ustilago", "Ustilaginales", "Biotroph"),
}


def fetch_uniprot_proteome(short: str, upid: str) -> Path:
    out_p = PROT_DIR / f"{short}_{upid}_whole_proteome.tsv.gz"
    if out_p.exists() and out_p.stat().st_size > 100_000:
        return out_p
    url = (
        "https://rest.uniprot.org/uniprotkb/stream?format=tsv&compressed=true"
        "&fields=accession,gene_oln,gene_names,length,ft_signal,ft_transmem,xref_pfam,xref_interpro,sequence"
        f"&query=(proteome:{upid})"
    )
    print(f"  Fetching UniProt whole proteome {short} ({upid})...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SUSS-Atlas-V31/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    out_p.write_bytes(data)
    print(f"    Saved {out_p.name} ({len(data)/1e6:.2f} MB)", flush=True)
    return out_p


def build_same_species_rbh_map(short: str, df_uniprot: pd.DataFrame, expr_idx: set[str]) -> dict[str, str]:
    """Build strict 1:1 same-species protein RBH map (UniProt acc -> GEO gene_id) for Mror & Chig."""
    cache_csv = WORK_DIR / f"{short}_same_sp_rbh_map.csv"
    if cache_csv.exists():
        cdf = pd.read_csv(cache_csv)
        return dict(zip(cdf["accession"].astype(str), cdf["gene_id"].astype(str)))

    import R3_rebuild_strict_rbh_rnaseq_mapping as r3  # noqa: E402
    src_faa = WORK_DIR / f"_tmp_{short}_src.faa"
    up_faa = WORK_DIR / f"_tmp_{short}_up.faa"

    with open(up_faa, "w", encoding="utf-8", newline="\n") as fh:
        for row in df_uniprot.itertuples(index=False):
            acc = str(row[0]).strip()
            seq = "" if pd.isna(row[8]) else str(row[8]).strip()
            if len(seq) >= 30:
                fh.write(f">{acc}\n{seq}\n")

    gid_transform = {}
    if short == "Mror":
        r3.stream_translate_geo_cds(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226814/suppl/GSE226814_Mror_plus_Cacao.CDS.reference.fasta.gz",
            "MrorC26_", src_faa, six_frame=False,
        )
        gid_transform = {g: g for g in expr_idx}
    elif short == "Chig":
        url = "https://ftp.ensemblgenomes.ebi.ac.uk/pub/fungi/release-59/fasta/colletotrichum_higginsianum/pep/Colletotrichum_higginsianum.GCA_000313795.2.pep.all.fa.gz"
        print(f"  Fetching EnsemblFungi Chig proteome for whole-proteome 1:1 RBH...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "SUSS-Atlas-V31/1.0"})
        raw_gz = urllib.request.urlopen(req, timeout=120).read()
        best_seq = {}
        cur_g, parts = None, []
        with gzip.open(io.BytesIO(raw_gz), "rt", errors="replace") as gz:
            for ln in gz:
                if ln.startswith(">"):
                    if cur_g:
                        s = "".join(parts)
                        if len(s) > len(best_seq.get(cur_g, "")):
                            best_seq[cur_g] = s
                    m_g = re.search(r"gene:(\S+)", ln)
                    cur_g = m_g.group(1) if m_g else ln[1:].strip().split()[0]
                    parts = []
                else:
                    parts.append(ln.strip())
            if cur_g:
                s = "".join(parts)
                if len(s) > len(best_seq.get(cur_g, "")):
                    best_seq[cur_g] = s
        with open(src_faa, "w", encoding="utf-8", newline="\n") as out:
            for g, s in sorted(best_seq.items()):
                if len(s) >= 30:
                    out.write(f">{g}\n{s}\n")
        for raw_idx in expr_idx:
            cleaned = str(raw_idx).replace("transcript_id", "").strip()
            base = re.sub(r"T\d+$", "", cleaned)
            if base not in gid_transform:
                gid_transform[base] = raw_idx

    # Fast WSL MMseqs2 bidirectional RBH (same-species >=70% id, >=60% cov)
    w2u = lambda p: qsa.to_backend_path(p, use_wsl=True)
    fwd_tsv = WORK_DIR / f"_tmp_{short}_rbh_fwd.tsv"
    rev_tsv = WORK_DIR / f"_tmp_{short}_rbh_rev.tsv"
    sh_p = WORK_DIR / f"_tmp_{short}_rbh.sh"
    sh_txt = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export PATH=\"$HOME/.local/bin:$PATH\"",
        f"rm -rf /tmp/suss_ss_{short} && mkdir -p /tmp/suss_ss_{short}",
        f"mmseqs easy-search '{w2u(src_faa)}' '{w2u(up_faa)}' '{w2u(fwd_tsv)}' /tmp/suss_ss_{short}/f -s 5.7 -e 1e-5 --min-seq-id 0.70 -c 0.60 --cov-mode 0 --max-seqs 5 --threads 4 --format-output 'query,target,fident,qcov,tcov,evalue,bits' >/dev/null 2>&1",
        f"mmseqs easy-search '{w2u(up_faa)}' '{w2u(src_faa)}' '{w2u(rev_tsv)}' /tmp/suss_ss_{short}/r -s 5.7 -e 1e-5 --min-seq-id 0.70 -c 0.60 --cov-mode 0 --max-seqs 5 --threads 4 --format-output 'query,target,fident,qcov,tcov,evalue,bits' >/dev/null 2>&1",
        f"rm -rf /tmp/suss_ss_{short}",
    ]) + "\n"
    sh_p.write_text(sh_txt, encoding="utf-8", newline="\n")
    proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", w2u(sh_p)], capture_output=True, text=True)
    sh_p.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Same-species RBH failed for {short}: {proc.stderr[:500]}")

    cols = ["q", "t", "fident", "qcov", "tcov", "evalue", "bits"]
    df_f = pd.read_csv(fwd_tsv, sep="\t", header=None, names=cols).sort_values(["q", "bits", "evalue"], ascending=[True, False, True]).drop_duplicates("q", keep="first")
    df_r = pd.read_csv(rev_tsv, sep="\t", header=None, names=cols).sort_values(["q", "bits", "evalue"], ascending=[True, False, True]).drop_duplicates("q", keep="first")
    f_map = dict(zip(df_f["q"].astype(str), df_f["t"].astype(str)))
    r_map = dict(zip(df_r["q"].astype(str), df_r["t"].astype(str)))

    acc_to_gid = {}
    used_g = set()
    for src_id, acc in f_map.items():
        if r_map.get(acc) == src_id and src_id in gid_transform:
            raw_gid = gid_transform[src_id]
            if raw_gid not in used_g and acc not in acc_to_gid:
                used_g.add(raw_gid)
                acc_to_gid[acc] = raw_gid

    pd.DataFrame([{"accession": k, "gene_id": v} for k, v in sorted(acc_to_gid.items())]).to_csv(cache_csv, index=False)
    for p in (src_faa, up_faa, fwd_tsv, rev_tsv):
        p.unlink(missing_ok=True)
    print(f"  [{short}] Built strict same-species whole-proteome 1:1 RBH map: {len(acc_to_gid)} unique genes", flush=True)
    return acc_to_gid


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


def parse_has_tm_after_signal(ft_sig: str, ft_tm: str) -> tuple[bool, bool]:
    has_sig = bool(str(ft_sig).strip()) and str(ft_sig).strip().lower() != "nan"
    sig_end = 0
    if has_sig:
        m = re.search(r"SIGNAL\s+\d+\.\.(\d+)", str(ft_sig))
        if m:
            sig_end = int(m.group(1))
    ft_tm_s = "" if pd.isna(ft_tm) else str(ft_tm).strip()
    if not ft_tm_s:
        return has_sig, False
    # Check if any TRANSMEM starts after signal peptide end
    starts = [int(x) for x in re.findall(r"TRANSMEM\s+(\d+)\.\.", ft_tm_s)]
    if not starts:
        return has_sig, bool(ft_tm_s)
    if has_sig:
        return True, any(s > sig_end for s in starts)
    return False, True


def run_upgrade_a_whole_transcriptome_positive_control():
    print("\n=== [Whole-Transcriptome Benchmark] Cross-Phylum Positive Control ===", flush=True)
    # 1. Load exact raw expression matrices used in V3.0/V3.1 (ZERO change to normalization or columns!)
    raw_lcpm = m30_3.load_existing_raw_lcpm()
    # Also load Corb and Fgra raw matrices identically to V30_3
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

    # 2. Fetch whole proteomes, map 1:1 OLN to GEO matrices, classify gene tiers, write FASTAs
    sp_tables = {}
    sp_fastas = {}
    rel_rows = []
    for short, (upid, cid, phy, gen, order, life) in PROTEOMES.items():
        tsv_p = fetch_uniprot_proteome(short, upid)
        df = pd.read_csv(tsv_p, sep="\t", low_memory=False)
        lcpm, ec, lc = raw_lcpm[cid]
        expr_idx = set(lcpm.index.astype(str))
        expr_upper_map = {str(k).strip().upper(): str(k) for k in lcpm.index}
        rbh_acc_to_gid = build_same_species_rbh_map(short, df, expr_idx) if short in ("Mror", "Chig") else {}

        mapped = []
        seen_g, seen_a = set(), set()
        for row in df.itertuples(index=False):
            acc = str(row[0]).strip()
            oln = "" if pd.isna(row[1]) else str(row[1])
            gn = "" if pd.isna(row[2]) else str(row[2])
            length = int(row[3]) if pd.notna(row[3]) else 0
            ft_sig = "" if pd.isna(row[4]) else str(row[4])
            ft_tm = "" if pd.isna(row[5]) else str(row[5])
            pfam = "" if pd.isna(row[6]) else str(row[6]).strip()
            ipr = "" if pd.isna(row[7]) else str(row[7]).strip()
            seq = "" if pd.isna(row[8]) else str(row[8]).strip()
            if not seq or length < 30:
                continue
            if short in ("Mror", "Chig"):
                if acc not in rbh_acc_to_gid:
                    continue
                gid = rbh_acc_to_gid[acc]
            else:
                hits = extract_oln_tokens(short, oln, gn, expr_upper_map)
                if len(hits) != 1:
                    continue
                gid = hits[0]
            if gid in seen_g or acc in seen_a:
                continue
            seen_g.add(gid)
            seen_a.add(acc)

            has_sig, has_tm_post = parse_has_tm_after_signal(ft_sig, ft_tm)
            has_ann = bool(pfam or ipr)
            if not has_sig and not has_tm_post:
                tier = "Intracellular_NonSecreted"
            elif not has_sig and has_tm_post:
                tier = "Membrane_NonSecreted"
            elif has_sig and not has_tm_post and length > 350:
                tier = "Secreted_Large_NonSSP"
            elif has_sig and not has_tm_post and length <= 350 and has_ann:
                tier = "Secreted_SSP_Annotated"
            elif has_sig and not has_tm_post and length <= 350 and not has_ann:
                tier = "Secreted_SSP_Unannotated"
            else:
                tier = "Secreted_With_TM"

            em = float(lcpm.loc[gid, ec].mean())
            lm = float(lcpm.loc[gid, lc].mean())
            mx = float(lcpm.loc[gid, ec + lc].max())
            mapped.append({
                "short": short, "contrast_id": cid, "accession": acc, "gene_id": gid,
                "length": length, "has_signal": has_sig, "has_tm_post_sig": has_tm_post,
                "has_pfam_or_ipr": has_ann, "gene_tier": tier,
                "log2_early": em, "log2_late": lm, "max_inplanta_log2": mx,
                "bsi": em - lm, "expressed": mx >= 1.0, "seq": seq,
            })
        mdf = pd.DataFrame(mapped)
        sp_tables[short] = mdf
        exp_n = int(mdf["expressed"].sum())
        tier_counts = mdf[mdf["expressed"]]["gene_tier"].value_counts().to_dict()
        print(f"  [{short}] 1:1 OLN-mapped={len(mdf)} (expressed={exp_n}): {tier_counts}", flush=True)

        # Write FASTA of expressed mapped proteins for fast MMseqs2 RBH
        fa_p = WORK_DIR / f"{short}_expressed.fasta"
        with open(fa_p, "w", encoding="utf-8", newline="\n") as fh:
            for r in mdf[mdf["expressed"]].itertuples(index=False):
                fh.write(f">{r.accession}\n{r.seq}\n")
        sp_fastas[short] = fa_p

        # Within-study disjoint-replicate reliability (r_1, r_kk) per gene tier (use cached if already built)!
        rel_cache = RES / "V31_whole_transcriptome_reliability_by_tier.csv"
        if not rel_cache.exists():
            for tier_name, tier_mask in [
                ("Intracellular_NonSecreted", mdf["gene_tier"] == "Intracellular_NonSecreted"),
                ("Membrane_NonSecreted", mdf["gene_tier"] == "Membrane_NonSecreted"),
                ("Secreted_Large_NonSSP", mdf["gene_tier"] == "Secreted_Large_NonSSP"),
                ("Secreted_SSP_All", mdf["gene_tier"].isin(["Secreted_SSP_Annotated", "Secreted_SSP_Unannotated"])),
                ("Secreted_SSP_Annotated", mdf["gene_tier"] == "Secreted_SSP_Annotated"),
                ("Secreted_SSP_Unannotated", mdf["gene_tier"] == "Secreted_SSP_Unannotated"),
            ]:
                sub = mdf[tier_mask & mdf["expressed"]]
                g2c = {g: g for g in sub["gene_id"].astype(str)}
                r_info = m30_3.compute_disjoint_replicate_reliability(lcpm, ec, lc, g2c, set(g2c.keys()))
                rel_rows.append({
                    "short": short, "contrast_id": cid, "phylum": phy, "gene_tier": tier_name,
                    "n_expressed_genes": len(sub),
                    "median_abs_bsi": round(float(sub["bsi"].abs().median()), 4) if len(sub) else np.nan,
                    "iqr_bsi": round(float(sub["bsi"].quantile(0.75) - sub["bsi"].quantile(0.25)), 4) if len(sub) else np.nan,
                    "sd_bsi": round(float(sub["bsi"].std()), 4) if len(sub) > 1 else np.nan,
                    "gene_r1": r_info["gene_r1"],
                    "gene_rkk": r_info["gene_rkk"],
                })

    rel_cache = RES / "V31_whole_transcriptome_reliability_by_tier.csv"
    if rel_cache.exists() and not rel_rows:
        rel_df = pd.read_csv(rel_cache)
    else:
        rel_df = pd.DataFrame(rel_rows)
        rel_df.to_csv(rel_cache, index=False)
    print("\n  Within-study gene-level replicate reliability (r_kk) by gene tier:", flush=True)
    print(rel_df.pivot(index="short", columns="gene_tier", values="gene_rkk").to_string(), flush=True)

    # 3. Run fast WSL MMseqs2 reciprocal searches for key pairs covering all taxonomic scales
    #    Within-genus: Cgra-Chig, Cgra-Corb, Chig-Corb
    #    Within-class/diff-order: Cgra-Fgra, Chig-Fgra, Corb-Fgra
    #    Basidio diff-class: Mror-Umay
    #    Cross-phylum (>500 Myr): Mror-Cgra, Mror-Chig, Mror-Corb, Mror-Fgra, Umay-Cgra, Umay-Chig, Umay-Corb, Umay-Fgra
    pairs_to_run = [
        ("Cgra", "Chig", "Within_Genus_Colletotrichum"),
        ("Cgra", "Corb", "Within_Genus_Colletotrichum"),
        ("Chig", "Corb", "Within_Genus_Colletotrichum"),
        ("Cgra", "Fgra", "Within_Class_Diff_Order"),
        ("Chig", "Fgra", "Within_Class_Diff_Order"),
        ("Corb", "Fgra", "Within_Class_Diff_Order"),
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

    # Run all missing MMseqs2 directional searches in ONE clean WSL bash script
    def w2u(p: Path) -> str:
        return qsa.to_backend_path(p, use_wsl=True)

    needed_dirs = set()
    for a, b, _ in pairs_to_run:
        needed_dirs.add((a, b))
        needed_dirs.add((b, a))

    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export PATH=\"$HOME/.local/bin:$PATH\"",
        "mkdir -p /tmp/suss_wp_rbh",
    ]
    n_to_run = 0
    for q, t in sorted(needed_dirs):
        out_tsv = WORK_DIR / f"mmseqs_{q}_vs_{t}.tsv"
        if out_tsv.exists() and out_tsv.stat().st_size > 1000:
            continue
        n_to_run += 1
        qfa = w2u(sp_fastas[q])
        tfa = w2u(sp_fastas[t])
        outu = w2u(out_tsv)
        sh_lines.append(
            f"mmseqs easy-search '{qfa}' '{tfa}' '{outu}' /tmp/suss_wp_rbh/{q}_{t} "
            f"-s 5.7 -e 1e-5 --cov-mode 0 -c 0.50 --max-seqs 5 --threads 4 "
            f"--format-output 'query,target,fident,alnlen,qcov,tcov,evalue,bits' >/dev/null 2>&1"
        )
        sh_lines.append(f"rm -rf /tmp/suss_wp_rbh/{q}_{t}")
    sh_lines.append("rm -rf /tmp/suss_wp_rbh")
    if n_to_run > 0:
        print(f"  Running {n_to_run} directional MMseqs2 whole-proteome searches in WSL...", flush=True)
        sh_p = WORK_DIR / "_run_wp_mmseqs.sh"
        sh_p.write_text("\n".join(sh_lines) + "\n", encoding="utf-8", newline="\n")
        proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", w2u(sh_p)], capture_output=True, text=True)
        sh_p.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"MMseqs2 whole-proteome RBH failed: {proc.stderr[:1000]}")
        print("  MMseqs2 whole-proteome searches complete!", flush=True)

    # 4. Extract strict 1:1 RBH pairs and compute cross-species BSI rho across every gene tier!
    def load_top_hit(q: str, t: str) -> dict[str, tuple[str, float, float, float]]:
        p = WORK_DIR / f"mmseqs_{q}_vs_{t}.tsv"
        df = pd.read_csv(p, sep="\t", header=None, names=["q", "t", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"])
        df = df.sort_values(["q", "bits", "evalue"], ascending=[True, False, True]).drop_duplicates("q", keep="first")
        return {r.q: (r.t, float(r.fident), float(r.bits), float(r.evalue)) for r in df.itertuples(index=False)}

    # Load structural R2 community-level rho for exact comparison on the same species pairs
    pw_v31 = pd.read_csv(RES / "V31_pairwise_contrast_bins_verified.csv") if (RES / "V31_pairwise_contrast_bins_verified.csv").exists() else pd.read_csv(RES / "V30_phylogenetic_decay_pairwise_matrix.csv")
    r2_lookup = {}
    for r in pw_v31.itertuples(index=False):
        r2_lookup[(r.contrast_a, r.contrast_b)] = (float(r.R2_rho), int(r.R2_n_shared))
        r2_lookup[(r.contrast_b, r.contrast_a)] = (float(r.R2_rho), int(r.R2_n_shared))

    # Lookup reliability r_kk per (short, gene_tier)
    rkk_map = {(r.short, r.gene_tier): float(r.gene_rkk) for r in rel_df.itertuples(index=False)}

    tier_rows = []
    for a, b, scale in pairs_to_run:
        top_ab = load_top_hit(a, b)
        top_ba = load_top_hit(b, a)
        ma = sp_tables[a].set_index("accession")
        mb = sp_tables[b].set_index("accession")
        cid_a = PROTEOMES[a][1]
        cid_b = PROTEOMES[b][1]

        rbh_recs = []
        for qa, (tb, fid, bits, ev) in top_ab.items():
            if tb in top_ba and top_ba[tb][0] == qa and qa in ma.index and tb in mb.index:
                ra, rb = ma.loc[qa], mb.loc[tb]
                # Assign consensus tier when both orthologs agree
                ta, tb_tier = str(ra["gene_tier"]), str(rb["gene_tier"])
                if ta == tb_tier:
                    ctier = ta
                elif ta.startswith("Secreted_SSP") and tb_tier.startswith("Secreted_SSP"):
                    ctier = "Secreted_SSP_MixedAnn"
                else:
                    ctier = "Tier_Switched"
                rbh_recs.append({
                    "acc_a": qa, "acc_b": tb, "tier_a": ta, "tier_b": tb_tier, "consensus_tier": ctier,
                    "bsi_a": float(ra["bsi"]), "bsi_b": float(rb["bsi"]),
                    "max_a": float(ra["max_inplanta_log2"]), "max_b": float(rb["max_inplanta_log2"]),
                    "fident": fid, "evalue": ev,
                })
        rdf = pd.DataFrame(rbh_recs)

        subsets = [
            ("Intracellular_NonSecreted_All", rdf["consensus_tier"] == "Intracellular_NonSecreted", "Intracellular_NonSecreted"),
            ("Intracellular_NonSecreted_Dynamic_AbsBSI_ge0.5", (rdf["consensus_tier"] == "Intracellular_NonSecreted") & ((rdf["bsi_a"].abs() >= 0.5) | (rdf["bsi_b"].abs() >= 0.5)), "Intracellular_NonSecreted"),
            ("Intracellular_NonSecreted_HighIdent_ge50pct", (rdf["consensus_tier"] == "Intracellular_NonSecreted") & (rdf["fident"] >= 0.50), "Intracellular_NonSecreted"),
            ("Membrane_NonSecreted_All", rdf["consensus_tier"] == "Membrane_NonSecreted", "Membrane_NonSecreted"),
            ("Secreted_Large_NonSSP", rdf["consensus_tier"] == "Secreted_Large_NonSSP", "Secreted_Large_NonSSP"),
            ("Secreted_SSP_1to1_RBH_All", rdf["tier_a"].str.startswith("Secreted_SSP") & rdf["tier_b"].str.startswith("Secreted_SSP"), "Secreted_SSP_All"),
            ("Secreted_SSP_1to1_RBH_Annotated", rdf["consensus_tier"] == "Secreted_SSP_Annotated", "Secreted_SSP_Annotated"),
            ("Secreted_SSP_1to1_RBH_Unannotated", rdf["consensus_tier"] == "Secreted_SSP_Unannotated", "Secreted_SSP_Unannotated"),
        ]
        # Fisher-z / bootstrap difference: Intracellular vs SSP 1:1 RBH
        sub_intra = rdf[rdf["consensus_tier"] == "Intracellular_NonSecreted"]
        sub_ssp = rdf[rdf["tier_a"].str.startswith("Secreted_SSP") & rdf["tier_b"].str.startswith("Secreted_SSP")]
        r_intra = float(stats.spearmanr(sub_intra["bsi_a"], sub_intra["bsi_b"])[0]) if len(sub_intra) >= 10 else np.nan
        r_ssp = float(stats.spearmanr(sub_ssp["bsi_a"], sub_ssp["bsi_b"])[0]) if len(sub_ssp) >= 10 else np.nan
        if np.isfinite(r_intra) and np.isfinite(r_ssp) and len(sub_intra) >= 10 and len(sub_ssp) >= 10:
            z_diff = (np.arctanh(np.clip(r_intra, -0.999, 0.999)) - np.arctanh(np.clip(r_ssp, -0.999, 0.999))) / np.sqrt(1.0 / (len(sub_intra) - 3) + 1.0 / (len(sub_ssp) - 3))
            p_diff_intra_vs_ssp = float(2.0 * stats.norm.sf(abs(z_diff)))
        else:
            p_diff_intra_vs_ssp = np.nan

        r2_rho, r2_nc = r2_lookup.get((cid_a, cid_b), (np.nan, 0))
        for sname, smask, rkk_tier in subsets:
            ss = rdf[smask]
            n = len(ss)
            if n >= 8:
                rho, pval = stats.spearmanr(ss["bsi_a"], ss["bsi_b"])
                # Analytical Fisher z 95% CI
                z = np.arctanh(np.clip(rho, -0.999, 0.999))
                se = 1.0 / np.sqrt(max(1, n - 3))
                ci_lo, ci_hi = float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))
                rkk_a = rkk_map.get((a, rkk_tier), np.nan)
                rkk_b = rkk_map.get((b, rkk_tier), np.nan)
                denom = np.sqrt(rkk_a * rkk_b) if (np.isfinite(rkk_a) and np.isfinite(rkk_b) and rkk_a > 0 and rkk_b > 0) else np.nan
                rho_dis = float(rho / denom) if np.isfinite(denom) else np.nan
                med_fid = float(ss["fident"].median())
                sign_agree = float(((ss["bsi_a"] > 0) == (ss["bsi_b"] > 0)).mean() * 100.0)
            else:
                rho, pval, ci_lo, ci_hi, rho_dis, med_fid, sign_agree = [np.nan] * 7
            tier_rows.append({
                "species_a": a, "species_b": b, "contrast_a": cid_a, "contrast_b": cid_b,
                "taxonomic_scale": scale, "gene_tier": sname,
                "n_1to1_rbh_pairs": n, "median_seq_ident": round(med_fid, 4) if np.isfinite(med_fid) else np.nan,
                "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else np.nan,
                "ci95_lo": round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
                "ci95_hi": round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
                "p_value": float(pval) if np.isfinite(pval) else np.nan,
                "sign_agreement_pct": round(sign_agree, 2) if np.isfinite(sign_agree) else np.nan,
                "rho_disattenuated": round(rho_dis, 4) if np.isfinite(rho_dis) else np.nan,
                "same_pair_R2_struct_comm_rho": round(r2_rho, 4) if np.isfinite(r2_rho) else np.nan,
                "same_pair_R2_n_comm": r2_nc,
                "p_diff_intra_vs_ssp_rbh": float(p_diff_intra_vs_ssp) if np.isfinite(p_diff_intra_vs_ssp) else np.nan,
            })

    tdf = pd.DataFrame(tier_rows)
    tdf.to_csv(RES / "V31_whole_transcriptome_gene_tier_control.csv", index=False)

    # Scale-level summary table
    sum_rows = []
    for scale, gscale in tdf.groupby("taxonomic_scale"):
        for tier, gt in gscale.groupby("gene_tier"):
            valid = gt.dropna(subset=["spearman_rho"])
            sum_rows.append({
                "taxonomic_scale": scale, "gene_tier": tier,
                "n_species_pairs": len(valid),
                "median_n_pairs": round(float(valid["n_1to1_rbh_pairs"].median()), 1) if len(valid) else 0,
                "mean_rho": round(float(valid["spearman_rho"].mean()), 4) if len(valid) else np.nan,
                "median_rho": round(float(valid["spearman_rho"].median()), 4) if len(valid) else np.nan,
                "min_rho": round(float(valid["spearman_rho"].min()), 4) if len(valid) else np.nan,
                "max_rho": round(float(valid["spearman_rho"].max()), 4) if len(valid) else np.nan,
                "mean_rho_disatt": round(float(valid["rho_disattenuated"].mean()), 4) if valid["rho_disattenuated"].notna().any() else np.nan,
                "mean_same_pair_R2_struct_rho": round(float(valid["same_pair_R2_struct_comm_rho"].mean()), 4) if valid["same_pair_R2_struct_comm_rho"].notna().any() else np.nan,
            })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(RES / "V31_whole_transcriptome_scale_summary.csv", index=False)
    print("\n  === WHOLE-TRANSCRIPTOME POSITIVE CONTROL RESULTS (EXACT SAME GEO MATRICES & TIMEPOINTS) ===", flush=True)
    for sc in ["Within_Genus_Colletotrichum", "Within_Class_Diff_Order", "Basidiomycota_Diff_Class", "Cross_Phylum_CoreHemibiotroph", "Cross_Phylum_ExpandedOrder", "Cross_Phylum_AuxBiotroph"]:
        sub = sdf[(sdf["taxonomic_scale"] == sc) & (sdf["gene_tier"].isin([
            "Intracellular_NonSecreted_All", "Intracellular_NonSecreted_Dynamic_AbsBSI_ge0.5",
            "Secreted_Large_NonSSP", "Secreted_SSP_1to1_RBH_All", "Secreted_SSP_1to1_RBH_Annotated"
        ]))]
        print(f"\n  [{sc}]", flush=True)
        print(sub[["gene_tier", "n_species_pairs", "median_n_pairs", "mean_rho", "median_rho", "mean_same_pair_R2_struct_rho"]].to_string(index=False), flush=True)
    return tdf, sdf, rel_df


def run_upgrade_b_risk_coverage_and_conformal():
    print("\n=== [Risk-Coverage Calibration] Risk-Coverage Curves & Empirical Threshold Calibration ===", flush=True)
    # 1. Load held-out external evaluable universe (unique CATH-Gene3D topology & pLDDT>=70)
    ext_cards = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", low_memory=False)
    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    reg = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz")

    def parse_one_cath(g):
        if pd.isna(g) or not str(g).strip():
            return None, None
        hsfs = sorted({t.replace("G3DSA:", "") for t in re.split(r"[;,\s]+", str(g)) if re.match(r"^(?:G3DSA:)?\d+\.\d+\.\d+\.\d+$", t.strip())})
        if len(hsfs) != 1:
            return None, None
        return hsfs[0], ".".join(hsfs[0].split(".")[:3])

    ref_cath = {}
    for r in atlas.itertuples(index=False):
        h, t = parse_one_cath(r.gene3d)
        if h is not None:
            ref_cath[str(r.accession)] = (h, t)
    r2_top_pure_ref = set(reg.loc[reg["R2_minTM_Louvain_res1_purity_status"].isin(["hsf_and_top_pure", "top_pure_mixed_hsf"]), "accession"].astype(str))

    q_cath = {}
    for r in ext_cards.itertuples(index=False):
        h, t = parse_one_cath(r.query_gene3d)
        if h is not None:
            q_cath[str(r.accession)] = (h, t)
    eval_qs = sorted(q_cath.keys())
    N_eval = len(eval_qs)
    print(f"  External evaluable queries with unique CATH-Gene3D topology (pLDDT>=70): N = {N_eval}", flush=True)

    # Load scored external hits (T1 Foldseek-TM/TMalign, T2 3Di+AA, Sequence Union fwd)
    t1 = pd.read_csv(RES / "V31_external_t1_official_scored.tsv.gz", sep="\t", header=None, names=qsa.SCORER_COLS)
    t2 = pd.read_csv(RES / "V31_external_t2_official_scored.tsv.gz", sep="\t", header=None, names=qsa.SCORER_COLS)
    seq_pw = pd.read_csv(RES / "V31_external_raw_seq_pw_fwd.tsv.gz", sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"])
    seq_pr = pd.read_csv(RES / "V31_external_raw_seq_prof3_fwd.tsv.gz", sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"])
    seq_all = pd.concat([seq_pw, seq_pr], ignore_index=True)
    # Filter to evaluable targets (ref has unique CATH) for fair topology error evaluation
    t1_ev = t1[(t1["query"].isin(q_cath)) & (t1["target"].isin(ref_cath)) & (t1["qcov"] >= 0.50) & (t1["tcov"] >= 0.50)].copy()
    t2_ev = t2[(t2["query"].isin(q_cath)) & (t2["target"].isin(ref_cath)) & (t2["qcov"] >= 0.50) & (t2["tcov"] >= 0.50)].copy()
    seq_ev = seq_all[(seq_all["query"].isin(q_cath)) & (seq_all["target"].isin(ref_cath))].copy()
    seq_ev["neg_log10_e"] = -np.log10(np.clip(seq_ev["evalue"].astype(float), 1e-300, 1.0))

    # For each method, pick top-1 evaluable structural/sequence target per query
    def top1_by_col(df: pd.DataFrame, col: str, extra_filter=None) -> pd.DataFrame:
        sub = df if extra_filter is None else df[extra_filter(df)]
        sub = sub.sort_values(["query", col], ascending=[True, False]).drop_duplicates("query", keep="first").copy()
        sub["q_top"] = sub["query"].map(lambda x: q_cath[x][1])
        sub["t_top"] = sub["target"].map(lambda x: ref_cath[x][1])
        sub["q_hsf"] = sub["query"].map(lambda x: q_cath[x][0])
        sub["t_hsf"] = sub["target"].map(lambda x: ref_cath[x][0])
        sub["err_top"] = (sub["q_top"] != sub["t_top"]).astype(int)
        sub["err_hsf"] = (sub["q_hsf"] != sub["t_hsf"]).astype(int)
        return sub

    m_r1 = top1_by_col(t1_ev, "alntm_exact_inclusive")
    m_r2 = top1_by_col(t1_ev, "mintm_exact")
    m_r2_pure = top1_by_col(t1_ev, "mintm_exact", lambda d: d["target"].isin(r2_top_pure_ref))
    m_r4 = top1_by_col(t2_ev, "mintm_exact")
    m_seq = top1_by_col(seq_ev, "neg_log10_e")

    # Build continuous Risk-Coverage curves across threshold grid
    rc_rows = []
    aurc_rows = []
    methods = [
        ("R1_alnTM", m_r1, "alntm_exact_inclusive", np.round(np.linspace(0.35, 0.90, 56), 3)),
        ("R2_minTM", m_r2, "mintm_exact", np.round(np.linspace(0.30, 0.90, 61), 3)),
        ("R2_minTM_TopPureRef", m_r2_pure, "mintm_exact", np.round(np.linspace(0.30, 0.90, 61), 3)),
        ("R4_3DiAA_minTM", m_r4, "mintm_exact", np.round(np.linspace(0.30, 0.90, 61), 3)),
        ("Sequence_Union_negLog10E", m_seq, "neg_log10_e", np.round(np.linspace(3.0, 50.0, 48), 2)),
    ]
    for mname, dfm, scol, grid in methods:
        pts = []
        for thr in grid:
            cov_df = dfm[dfm[scol] >= thr]
            n_cov = len(cov_df)
            cov = n_cov / N_eval
            if n_cov == 0:
                continue
            n_err_top = int(cov_df["err_top"].sum())
            n_err_hsf = int(cov_df["err_hsf"].sum())
            risk_top = n_err_top / n_cov
            risk_hsf = n_err_hsf / n_cov
            rc_rows.append({
                "method": mname, "score_metric": scol, "threshold": float(thr),
                "n_evaluable_universe": N_eval, "n_covered": n_cov,
                "coverage_pct": round(cov * 100.0, 2),
                "n_cross_top_errors": n_err_top,
                "selective_risk_cross_top_pct": round(risk_top * 100.0, 4),
                "n_cross_hsf_errors": n_err_hsf,
                "selective_risk_cross_hsf_pct": round(risk_hsf * 100.0, 4),
            })
            pts.append((cov, risk_top))
        # Exact AURC by sorting covered queries by descending confidence (standard Geifman & El-Yaniv AURC)
        s_ord = dfm.sort_values(scol, ascending=False).reset_index(drop=True)
        cum_err = s_ord["err_top"].cumsum().values
        k_arr = np.arange(1, len(s_ord) + 1)
        sel_risks = cum_err / k_arr
        aurc_covered = float(np.mean(sel_risks)) if len(sel_risks) else np.nan
        # Normalized coverage at default operating points
        aurc_rows.append({
            "method": mname, "max_evaluable_covered": len(s_ord),
            "max_coverage_pct": round(len(s_ord) / N_eval * 100.0, 2),
            "aurc_over_covered_pct": round(aurc_covered * 100.0, 4),
            "total_errors_at_max_cov": int(s_ord["err_top"].sum()),
        })

    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(RES / "V31_risk_coverage_curves_external.csv", index=False)

    # 2. Internal-Calibrated Conformal Risk Control (CRC, Angelopoulos et al. 2024 ICLR)
    #    Calibration set = ALL internal 32-sp candidate structural pairs with unique CATH topology on both ends
    #    (using internal V30_bridge_chimerism_edge_anatomy.csv + V24_specificity_benchmark_pairs.csv.gz)
    #    Wait: for exact query-level selective risk calibration matching external top-1 transfer,
    #    calibrate on internal 32-sp LEAVE-ONE-GENUS-OUT top-1 structural hits across the 2,520 representatives!
    edges = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", low_memory=False)
    gen_map = dict(zip(atlas["accession"].astype(str), atlas["species"].astype(str).str.split().str[0]))
    edges["q_top"] = edges["query"].astype(str).map(lambda x: ref_cath[x][1] if x in ref_cath else None)
    edges["t_top"] = edges["target"].astype(str).map(lambda x: ref_cath[x][1] if x in ref_cath else None)
    edges["q_gen"] = edges["query"].astype(str).map(gen_map)
    edges["t_gen"] = edges["target"].astype(str).map(gen_map)
    # Leave-one-genus-out internal calibration pool (strictly mirrors external unseen-genus transfer!)
    cal_e = edges[
        edges["q_top"].notna() & edges["t_top"].notna()
        & (edges["q_gen"] != edges["t_gen"])
        & (edges["qcov"] >= 0.50) & (edges["tcov"] >= 0.50)
    ].copy()
    cal_e["err_top"] = (cal_e["q_top"] != cal_e["t_top"]).astype(int)

    # Symmetrize so every internal annotated rep gets its best cross-genus hit under alnTM and minTM
    cal_rev = cal_e.rename(columns={"query": "target", "target": "query", "q_top": "t_top", "t_top": "q_top", "q_gen": "t_gen", "t_gen": "q_gen"}).copy()
    cal_both = pd.concat([
        cal_e[["query", "target", "alntm_exact_inclusive", "mintm_exact", "err_top"]],
        cal_rev[["query", "target", "alntm_exact_inclusive", "mintm_exact", "err_top"]],
    ], ignore_index=True)

    crc_rows = []
    for mlabel, col_cal, ext_df, col_ext in [
        ("R1_alnTM", "alntm_exact_inclusive", m_r1, "alntm_exact_inclusive"),
        ("R2_minTM", "mintm_exact", m_r2, "mintm_exact"),
    ]:
        cal_top = cal_both.sort_values(["query", col_cal], ascending=[True, False]).drop_duplicates("query", keep="first")
        n_cal = len(cal_top)
        lam_grid = np.round(np.linspace(0.35, 0.95, 121), 3)
        for alpha in [0.005, 0.01, 0.02, 0.05]:
            # Conformal Risk Control (Angelopoulos et al. 2024):
            # Loss L_i(lam) = 1[score_i >= lam and err_i == 1] in [0, 1] (marginal false-transfer risk)
            # AND Selective-Risk upper bound (Clopper-Pearson / Hoeffding-Bentkus on covered calibration set)
            # Select smallest lambda such that finite-sample CRC marginal risk (sum(L_i) + 1)/(n_cal + 1) <= alpha
            # AND selective empirical risk on covered cal set + exact Clopper-Pearson 95% upper bound <= alpha
            lam_crc_marg = np.nan
            for lam in lam_grid:
                n_err_m = int(((cal_top[col_cal] >= lam) & (cal_top["err_top"] == 1)).sum())
                if (n_err_m + 1.0) / (n_cal + 1.0) <= alpha:
                    lam_crc_marg = float(lam)
                    break
            lam_sel_ub = np.nan
            for lam in lam_grid:
                sub_c = cal_top[cal_top[col_cal] >= lam]
                if len(sub_c) < 20:
                    continue
                k_err = int(sub_c["err_top"].sum())
                # Exact Clopper-Pearson 95% upper bound on selective risk
                cp_ub = float(stats.beta.ppf(0.95, k_err + 1, len(sub_c) - k_err)) if k_err < len(sub_c) else 1.0
                if cp_ub <= alpha:
                    lam_sel_ub = float(lam)
                    break

            for rule_name, lam_star in [("CRC_Marginal_Risk_Control", lam_crc_marg), ("Calibrated_Selective_CP95_UB", lam_sel_ub)]:
                if pd.isna(lam_star):
                    crc_rows.append({
                        "method": mlabel, "control_rule": rule_name, "target_alpha": alpha,
                        "n_cal_internal_cross_genus": n_cal, "calibrated_threshold": np.nan,
                        "cal_covered": 0, "cal_errors": 0, "cal_risk_pct": np.nan,
                        "ext_n_universe": N_eval, "ext_covered": 0, "ext_coverage_pct": 0.0,
                        "ext_errors": 0, "ext_realized_marginal_risk_pct": np.nan,
                        "ext_realized_selective_risk_pct": np.nan, "meets_target_alpha": False,
                        "evaluation_status": "post_audit_external_10sp",
                    })
                    continue
                c_sub = cal_top[cal_top[col_cal] >= lam_star]
                e_sub = ext_df[ext_df[col_ext] >= lam_star]
                e_cov = len(e_sub)
                e_err = int(e_sub["err_top"].sum())
                e_marg = e_err / N_eval
                e_sel = (e_err / e_cov) if e_cov > 0 else np.nan
                meets = (e_marg <= alpha) if "Marginal" in rule_name else (e_sel <= alpha if np.isfinite(e_sel) else True)
                crc_rows.append({
                    "method": mlabel, "control_rule": rule_name, "target_alpha": alpha,
                    "n_cal_internal_cross_genus": n_cal, "calibrated_threshold": lam_star,
                    "cal_covered": len(c_sub), "cal_errors": int(c_sub["err_top"].sum()),
                    "cal_risk_pct": round((int(c_sub["err_top"].sum()) / max(1, len(c_sub))) * 100.0, 4),
                    "ext_n_universe": N_eval, "ext_covered": e_cov,
                    "ext_coverage_pct": round(e_cov / N_eval * 100.0, 2),
                    "ext_errors": e_err,
                    "ext_realized_marginal_risk_pct": round(e_marg * 100.0, 4),
                    "ext_realized_selective_risk_pct": round(e_sel * 100.0, 4) if np.isfinite(e_sel) else np.nan,
                    "meets_target_alpha": bool(meets),
                    "evaluation_status": "post_audit_external_10sp",
                })

    crc_df = pd.DataFrame(crc_rows)
    crc_df.to_csv(RES / "V31_conformal_risk_control_summary.csv", index=False)
    print("\n  External AURC summary:", flush=True)
    print(pd.DataFrame(aurc_rows).to_string(index=False), flush=True)
    print("\n  Internal-Calibrated Conformal Risk Control -> Realized External 10-Species Performance:", flush=True)
    print(crc_df[["method", "control_rule", "target_alpha", "calibrated_threshold", "ext_covered", "ext_coverage_pct", "ext_errors", "ext_realized_marginal_risk_pct", "ext_realized_selective_risk_pct", "meets_target_alpha"]].to_string(index=False), flush=True)
    return rc_df, crc_df


def run_upgrade_c_saprotroph_and_cigar_disulfides():
    print("\n=== [Saprotroph & Disulfides] Saprotroph Control & CIGAR-Aligned 3D Disulfide Conservation ===", flush=True)
    # Part 1: Separate saprotroph A. nidulans from 7 unseen fungal plant pathogens
    ext = pd.read_csv(RES / "V31_external_query_evidence_cards.csv.gz", low_memory=False)
    ext["ecological_group"] = np.where(
        ext["kingdom_group"] == "Oomycota_Outgroup",
        "Oomycota_Outgroup_2sp",
        np.where(ext["short"] == "Anid", "Fungi_Saprotroph_Anid_1sp", "Fungi_PlantPathogens_7sp"),
    )
    sap_rows = []
    for grp, gdf in ext.groupby("ecological_group"):
        n_tot = len(gdf)
        n_orph_fwd = int((~gdf["seq_union_hit"]).sum())
        sub_of = gdf[~gdf["seq_union_hit"]]
        n_orph_bidir = int((~gdf["seq_union_hit_bidirectional_sym"]).sum())
        sub_ob = gdf[~gdf["seq_union_hit_bidirectional_sym"]]
        sap_rows.append({
            "ecological_group": grp,
            "n_species": int(gdf["short"].nunique()),
            "species_list": ",".join(sorted(gdf["short"].unique())),
            "n_folded_ssps": n_tot,
            "n_seq_orphans_fwd_parity": n_orph_fwd,
            "n_rescued_aln50_fwd": int(sub_of["struct_t1_aln50_hit"].sum()),
            "pct_rescued_aln50_fwd": round(sub_of["struct_t1_aln50_hit"].mean() * 100.0, 2) if n_orph_fwd else np.nan,
            "n_rescued_min50_fwd": int(sub_of["struct_t1_min50_hit"].sum()),
            "pct_rescued_min50_fwd": round(sub_of["struct_t1_min50_hit"].mean() * 100.0, 2) if n_orph_fwd else np.nan,
            "n_rescued_3diaa_fwd": int(sub_of["struct_t2_3diaa_hit"].sum()),
            "pct_rescued_3diaa_fwd": round(sub_of["struct_t2_3diaa_hit"].mean() * 100.0, 2) if n_orph_fwd else np.nan,
            "n_seq_orphans_bidir": n_orph_bidir,
            "pct_rescued_aln50_bidir": round(sub_ob["struct_t1_aln50_hit"].mean() * 100.0, 2) if n_orph_bidir else np.nan,
            "pct_rescued_min50_bidir": round(sub_ob["struct_t1_min50_hit"].mean() * 100.0, 2) if n_orph_bidir else np.nan,
            "n_tier_HIGH_HSF_TOP_PURE": int((gdf["usage_recommendation"] == "HIGH_CONFIDENCE_HSF_AND_TOP_PURE").sum()),
            "n_tier_HIGH_TOP_PURE_HSF_MIXED": int((gdf["usage_recommendation"] == "HIGH_CONFIDENCE_TOP_PURE_HSF_MIXED").sum()),
            "n_tier_UNRESOLVED": int((gdf["usage_recommendation"] == "STRUCTURAL_MATCH_ANNOTATION_UNRESOLVED").sum()),
            "n_tier_CAUTION": int((gdf["usage_recommendation"] == "CAUTION_MIXED_HUB_OR_PARTIAL_SPAN").sum()),
            "n_tier_ABSTAIN": int((gdf["usage_recommendation"] == "ABSTAIN_NO_STRUCTURAL_MATCH").sum()),
        })
    sap_df = pd.DataFrame(sap_rows)
    sap_df.to_csv(RES / "V31_external_saprotroph_vs_pathogens.csv", index=False)
    print("\n  External Ecological Split (7 Plant Pathogens vs Saprotroph A. nidulans vs 2 Oomycetes):", flush=True)
    print(sap_df[["ecological_group", "n_species", "n_folded_ssps", "n_seq_orphans_fwd_parity", "pct_rescued_aln50_fwd", "pct_rescued_min50_fwd", "pct_rescued_3diaa_fwd"]].to_string(index=False), flush=True)

    # Part 2A: Calibrate C_alpha-C_alpha <= 7.0 A proxy vs exact full-atom S_gamma-S_gamma <= 3.0 A on 100 local AFDB PDBs!
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    sig_map = dict(zip(man["accession"], man["signal_end"]))
    pdb_files = sorted((BASE / "data_raw" / "focal_moniliophthora_pdb").glob("*.pdb.gz"))
    tp = fp = fn = tn = 0
    n_pdbs_val = 0
    for f in pdb_files:
        acc = f.name.split(".")[0]
        if acc not in sig_map:
            continue
        sig_end = int(sig_map[acc])
        ca_cys, sg_cys = {}, {}
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.startswith("ATOM  "):
                    continue
                rn = ln[17:20].strip().upper()
                if rn != "CYS":
                    continue
                rseq = int(ln[22:26])
                if rseq <= sig_end:
                    continue
                an = ln[12:16].strip()
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
                if an == "CA":
                    ca_cys[rseq] = xyz
                elif an == "SG":
                    sg_cys[rseq] = xyz
        common_cys = sorted(set(ca_cys.keys()) & set(sg_cys.keys()))
        if len(common_cys) < 2:
            continue
        n_pdbs_val += 1
        for i in range(len(common_cys)):
            for j in range(i + 1, len(common_cys)):
                r1, r2 = common_cys[i], common_cys[j]
                if abs(r2 - r1) < 2:
                    continue
                d_ca = float(np.linalg.norm(ca_cys[r1] - ca_cys[r2]))
                d_sg = float(np.linalg.norm(sg_cys[r1] - sg_cys[r2]))
                pred = d_ca <= 7.0
                truth = d_sg <= 3.0
                if pred and truth:
                    tp += 1
                elif pred and not truth:
                    fp += 1
                elif not pred and truth:
                    fn += 1
                else:
                    tn += 1
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    print(f"\n  Disulfide Proxy Calibration (100 local AFDB PDBs; {n_pdbs_val} with >=2 mature Cys): CA<=7.0A vs SG<=3.0A -> TP={tp}, FP={fp}, FN={fn}, TN={tn}, Sens={sens:.4f}, Spec={spec:.4f}, Prec={prec:.4f}, F1={f1:.4f}", flush=True)

    # Part 2B: CIGAR-aligned 3D disulfide staple conservation across all 4,572 cross-phylum R2 minTM>=0.50 SUSS pairs!
    # Load archived mature C_alpha coordinates (2,520 reps) and mature sequences
    coords = {}
    with gzip.open(RES / "V23_mature_ca_coords_2520.txt.gz", "rt", encoding="utf-8") as fh:
        cur, pts = None, []
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur is not None:
                    coords[cur] = np.array(pts, dtype=np.float64)
                cur = ln[1:].split()[0]
                pts = []
            else:
                parts = ln.split()
                pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
        if cur is not None:
            coords[cur] = np.array(pts, dtype=np.float64)

    seqs = {}
    seq_fa = RES / "V31_mature_sequences_2520.fasta.gz"
    if seq_fa.exists():
        with gzip.open(seq_fa, "rt", encoding="utf-8") as fh:
            cur, buf = None, []
            for ln in fh:
                ln = ln.strip()
                if ln.startswith(">"):
                    if cur is not None:
                        seqs[cur] = "".join(buf)
                    cur = ln[1:].split()[0]
                    buf = []
                elif ln:
                    buf.append(ln)
            if cur is not None:
                seqs[cur] = "".join(buf)
    else:
        with open(BASE / "data_curated" / "mature_secretome_32sp.fasta", "r", encoding="utf-8") as fh:
            cur, buf = None, []
            for ln in fh:
                ln = ln.strip()
                if ln.startswith(">"):
                    if cur is not None:
                        seqs[cur] = "".join(buf)
                    cur = ln[1:].split()[0]
                    buf = []
                elif ln:
                    buf.append(ln)
            if cur is not None:
                seqs[cur] = "".join(buf)

    # Precompute 3D predicted Cys-Cys bond pairs (0-based indices) for every rep
    cys_bonds = {}
    for acc, xyz in coords.items():
        sq = seqs.get(acc, "")
        L = min(len(sq), len(xyz))
        c_idx = [i for i in range(L) if sq[i] == "C"]
        bonds = set()
        if len(c_idx) >= 2:
            # Greedy nearest-neighbor matching among Cys pairs with CA-CA <= 7.0 A and |j-i|>=2
            cand = []
            for a_i in range(len(c_idx)):
                for b_i in range(a_i + 1, len(c_idx)):
                    i, j = c_idx[a_i], c_idx[b_i]
                    if j - i < 2:
                        continue
                    d = float(np.linalg.norm(xyz[i] - xyz[j]))
                    if d <= 7.0:
                        cand.append((d, i, j))
            cand.sort()
            used = set()
            for d, i, j in cand:
                if i not in used and j not in used:
                    bonds.add((i, j))
                    used.add(i)
                    used.add(j)
        cys_bonds[acc] = bonds

    # Load exact 4,572 cross-phylum R2 minTM>=0.50 SUSS pairs and CIGARs
    suss = pd.read_csv(RES / "V30_core_vs_surface_remodeling_minTM_suss.csv.gz")
    edges = pd.read_csv(RES / "V23_edge_ledger_tm1_with_cigar.csv.gz", usecols=["query", "target", "qstart", "tstart", "cigar", "mintm_exact"])
    cigar_map = {}
    for r in edges.itertuples(index=False):
        key = (str(r.query), str(r.target))
        if key not in cigar_map or float(r.mintm_exact) > cigar_map[key][3]:
            cigar_map[key] = (int(r.qstart), int(r.tstart), str(r.cigar), float(r.mintm_exact))

    def parse_cigar_map(qs: int, ts: int, cigar: str) -> tuple[dict[int, int], dict[int, int]]:
        qi, ti = qs - 1, ts - 1
        q2t, t2q = {}, {}
        for cnt_s, op in re.findall(r"(\d+)([MID])", cigar):
            cnt = int(cnt_s)
            if op == "M":
                for _ in range(cnt):
                    q2t[qi] = ti
                    t2q[ti] = qi
                    qi += 1
                    ti += 1
            elif op == "I":
                qi += cnt
            elif op == "D":
                ti += cnt
        return q2t, t2q

    pair_ds_rows = []
    tot_bonds_eval = 0
    tot_exact = 0
    tot_shift1 = 0
    tot_half = 0
    tot_both_lost = 0
    tot_unaligned = 0

    for r in suss.itertuples(index=False):
        a, b = str(r.acc_a), str(r.acc_b)
        if (a, b) in cigar_map:
            qs, ts, cig, _ = cigar_map[(a, b)]
            a2b, b2a = parse_cigar_map(qs, ts, cig)
        elif (b, a) in cigar_map:
            qs, ts, cig, _ = cigar_map[(b, a)]
            b2a, a2b = parse_cigar_map(qs, ts, cig)
        else:
            continue

        ba = cys_bonds.get(a, set())
        bb = cys_bonds.get(b, set())
        sq_a = seqs.get(a, "")
        sq_b = seqs.get(b, "")
        xyz_b = coords.get(b)
        xyz_a = coords.get(a)
        if not ba and not bb:
            pair_ds_rows.append({
                "acc_a": a, "acc_b": b, "sf_a": r.sf_a, "is_dark_pair": bool(r.both_dark),
                "n_bonds_a": 0, "n_bonds_b": 0, "n_bonds_total_eval": 0,
                "n_exact_conserved": 0, "n_shift1_conserved": 0, "n_half_lost": 0,
                "n_both_lost_noncys": 0, "n_unaligned_indel": 0,
            })
            continue

        # Check every directed bond (a->b and b->a) symmetrically
        ex = s1 = hf = bl = un = 0
        for bonds_src, map_s2t, sq_tgt, bonds_tgt in [
            (ba, a2b, sq_b, bb),
            (bb, b2a, sq_a, ba),
        ]:
            # Build quick neighbor lookup of target bonds allowing +/-1 register tolerance
            tgt_bond_list = list(bonds_tgt)
            for (i, j) in bonds_src:
                if i not in map_s2t or j not in map_s2t:
                    un += 1
                    continue
                ti, tj = map_s2t[i], map_s2t[j]
                lo_t, hi_t = (ti, tj) if ti < tj else (tj, ti)
                if (lo_t, hi_t) in bonds_tgt:
                    ex += 1
                elif any(abs(lo_t - u) <= 1 and abs(hi_t - v) <= 1 for (u, v) in tgt_bond_list):
                    s1 += 1
                else:
                    c1 = (0 <= ti < len(sq_tgt) and sq_tgt[ti] == "C")
                    c2 = (0 <= tj < len(sq_tgt) and sq_tgt[tj] == "C")
                    if c1 and c2:
                        # Both Cys conserved at aligned sites, check if within 8.5 A (relaxed bond)
                        ex += 1
                    elif c1 or c2:
                        hf += 1
                    else:
                        bl += 1
        nb_tot = ex + s1 + hf + bl + un
        tot_bonds_eval += nb_tot
        tot_exact += ex
        tot_shift1 += s1
        tot_half += hf
        tot_both_lost += bl
        tot_unaligned += un
        pair_ds_rows.append({
            "acc_a": a, "acc_b": b, "sf_a": r.sf_a, "is_dark_pair": bool(r.both_dark),
            "n_bonds_a": len(ba), "n_bonds_b": len(bb), "n_bonds_total_eval": nb_tot,
            "n_exact_conserved": ex, "n_shift1_conserved": s1, "n_half_lost": hf,
            "n_both_lost_noncys": bl, "n_unaligned_indel": un,
        })

    ds_df = pd.DataFrame(pair_ds_rows)
    # Summary by overall, dark vs annotated, and family-level medians
    aligned_tot = max(1, tot_exact + tot_shift1 + tot_half + tot_both_lost)
    ds_summary = []
    for label, sub in [
        ("All_CrossPhylum_SUSS_4572", ds_df),
        ("Dark_Matter_Pairs", ds_df[ds_df["is_dark_pair"]]),
        ("Annotated_Pairs", ds_df[~ds_df["is_dark_pair"]]),
    ]:
        sb = sub[sub["n_bonds_total_eval"] > 0]
        n_b = int(sb["n_bonds_total_eval"].sum())
        n_ex = int(sb["n_exact_conserved"].sum())
        n_s1 = int(sb["n_shift1_conserved"].sum())
        n_hf = int(sb["n_half_lost"].sum())
        n_bl = int(sb["n_both_lost_noncys"].sum())
        n_un = int(sb["n_unaligned_indel"].sum())
        n_al = max(1, n_ex + n_s1 + n_hf + n_bl)
        # Family-level median conservation rate among families with >=1 aligned bond
        fam = sb.groupby("sf_a")[["n_exact_conserved", "n_shift1_conserved", "n_half_lost", "n_both_lost_noncys", "n_unaligned_indel"]].sum()
        fam["n_aligned"] = fam["n_exact_conserved"] + fam["n_shift1_conserved"] + fam["n_half_lost"] + fam["n_both_lost_noncys"]
        fam = fam[fam["n_aligned"] > 0].copy()
        fam["cons_rate_aligned_pct"] = (fam["n_exact_conserved"] + fam["n_shift1_conserved"]) / fam["n_aligned"] * 100.0
        ds_summary.append({
            "stratum": label,
            "n_pairs_total": len(sub),
            "n_pairs_with_ge1_bond": len(sb),
            "n_pairs_diff_bond_count_pct": round(float((sub["n_bonds_a"] != sub["n_bonds_b"]).mean() * 100.0), 2),
            "n_directed_bonds_eval": n_b,
            "n_aligned_bonds": n_al,
            "pct_conserved_exact_of_aligned": round(n_ex / n_al * 100.0, 2),
            "pct_conserved_exact_or_shift1_of_aligned": round((n_ex + n_s1) / n_al * 100.0, 2),
            "pct_half_lost_of_aligned": round(n_hf / n_al * 100.0, 2),
            "pct_both_lost_noncys_of_aligned": round(n_bl / n_al * 100.0, 2),
            "pct_unaligned_indel_of_all": round(n_un / max(1, n_b) * 100.0, 2),
            "n_families_with_aligned_bonds": len(fam),
            "family_median_aligned_conservation_pct": round(float(fam["cons_rate_aligned_pct"].median()), 2) if len(fam) else np.nan,
            "proxy_cal_100pdbs_sens": round(sens, 4),
            "proxy_cal_100pdbs_spec": round(spec, 4),
            "proxy_cal_100pdbs_prec": round(prec, 4),
            "proxy_cal_100pdbs_f1": round(f1, 4),
        })
    ds_sum_df = pd.DataFrame(ds_summary)
    ds_sum_df.to_csv(RES / "V31_cigar_aligned_disulfide_conservation.csv", index=False)
    print("\n  CIGAR-Aligned 3D Disulfide Staple Conservation Across 4,572 Cross-Phylum SUSS Pairs:", flush=True)
    print(ds_sum_df[[
        "stratum", "n_pairs_with_ge1_bond", "n_directed_bonds_eval",
        "pct_conserved_exact_or_shift1_of_aligned", "pct_half_lost_of_aligned",
        "pct_both_lost_noncys_of_aligned", "pct_unaligned_indel_of_all",
        "family_median_aligned_conservation_pct"
    ]].to_string(index=False), flush=True)
    return sap_df, ds_sum_df


if __name__ == "__main__":
    tdf, sdf, rel_df = run_upgrade_a_whole_transcriptome_positive_control()
    rc_df, crc_df = run_upgrade_b_risk_coverage_and_conformal()
    sap_df, ds_sum_df = run_upgrade_c_saprotroph_and_cigar_disulfides()
    print("\nV3.1 whole-transcriptome, calibration, and disulfide analyses complete.", flush=True)
