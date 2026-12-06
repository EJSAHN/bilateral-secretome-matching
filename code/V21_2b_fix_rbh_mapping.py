"""
V2.1 Step 2b: Fix RBH Bitscore-Only Tie Exclusion, Full-Source Mper<->Mror Bridge RBH,
and Exact OLN Provenance (No Fabricated Sequence Alignment Identity = 1.0).

Closes V2 Audit Exit Criterion 6 completely:
- Bitscore-only tie rule: if top-2 hits share identical bitscore (bits[0] == bits[1]), exclude as ambiguous
  regardless of fident! Log exact delta vs V2 lexicographic rule.
- Full-source Mper bridge RBH: run forward AND reverse against the ENTIRE 17,726-gene Mper proteome FIRST,
  confirm whole-proteome 1:1 RBH, and THEN remove Mper source genes already directly mapped in Pass A.
  Export retained/dropped/changed delta table (V21_mper_bridge_delta_v2_vs_v21.csv).
- Exact OLN provenance (Cgra, Cinc, Ctof, Umay): set mapping_method='exact_OLN', is_rbh=False,
  fident=NaN, qcov=NaN, tcov=NaN (zero fabricated alignment metrics!).
- Export top forward/reverse margins & dropped/tie audit ledger (V21_rbh_top_hits_and_dropped_audit.csv.gz).
"""
from __future__ import annotations

import gzip
import io
import os
import re
import subprocess
import sys
from pathlib import Path

from Bio.Seq import Seq
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

GEO_DIR = _env.DATA_RAW / "geo_rnaseq"
MAP_DIR = _env.DATA_CURATED / "rnaseq_maps_v21"
MAP_DIR.mkdir(parents=True, exist_ok=True)
RES = _env.RESULTS_DIR

WSL_DISTRO = "Ubuntu-22.04"
MMSEQS_BIN = os.environ.get("MMSEQS_BIN", "mmseqs")


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def stream_translate_geo_cds(url: str, keep_prefix: str, out_faa: Path, six_frame: bool = False) -> tuple[int, str]:
    policy = "six_frame_longest_orf" if six_frame else "frame0_cds_fallback_plus3_longest_orf"
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    n_written = 0
    seen_ids = set()
    with gzip.open(io.BytesIO(r.content), "rt", errors="replace") as gz, open(out_faa, "w", encoding="utf-8", newline="\n") as out:
        hdr, seq_parts = None, []

        def flush_rec(h, parts):
            nonlocal n_written
            if not h or not h.startswith(keep_prefix) or h in seen_ids:
                return
            dna = re.sub(r"[^ACGTN]", "N", "".join(parts).upper().replace("\r", "").replace(" ", ""))
            if len(dna) < 90:
                return
            best_prot = ""
            if not six_frame:
                trim_len = (len(dna) // 3) * 3
                best_prot = str(Seq(dna[:trim_len]).translate()).split("*")[0]
                if len(best_prot) < 35:
                    for fr in range(3):
                        sub = dna[fr:fr + ((len(dna) - fr) // 3) * 3]
                        for frag in str(Seq(sub).translate()).split("*"):
                            if len(frag) > len(best_prot):
                                best_prot = frag
            else:
                s_obj = Seq(dna)
                for strand in (s_obj, s_obj.reverse_complement()):
                    for fr in range(3):
                        sub = strand[fr:fr + ((len(strand) - fr) // 3) * 3]
                        for frag in str(Seq(sub).translate()).split("*"):
                            if len(frag) > len(best_prot):
                                best_prot = frag
            if len(best_prot) >= 35:
                seen_ids.add(h)
                out.write(f">{h}\n{best_prot}\n")
                n_written += 1

        for ln in gz:
            if ln.startswith(">"):
                flush_rec(hdr, seq_parts)
                hdr = ln[1:].strip().split()[0]
                seq_parts = []
            else:
                seq_parts.append(ln.strip())
        flush_rec(hdr, seq_parts)
    print(f"    -> translated {n_written:,} unique fungal proteins -> {out_faa.name}", flush=True)
    return n_written, policy


def _run_mmseqs_dir(q_faa: Path, t_faa: Path, out_tsv: Path, min_seq_id: float, min_cov: float, evalue: float = 1e-10) -> pd.DataFrame:
    wq, wt, wo = win_to_wsl(q_faa), win_to_wsl(t_faa), win_to_wsl(out_tsv)
    cmd = (
        f"{MMSEQS_BIN} easy-search '{wq}' '{wt}' '{wo}' '/tmp/mm_rbh_v21_tmp' "
        f"--min-seq-id {min_seq_id} -c {min_cov} --cov-mode 0 -e {evalue} --max-seqs 10 --threads 4 -v 1 "
        f"--format-output 'query,target,fident,alnlen,qcov,tcov,evalue,bits' && rm -rf /tmp/mm_rbh_v21_tmp"
    )
    proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"MMseqs2 RBH failed: {proc.stderr[-800:]}")
    cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    if not out_tsv.exists() or out_tsv.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(out_tsv, sep="\t", names=cols)


def strict_bitscore_only_rbh(
    q_faa: Path, t_faa: Path, prefix: str, dataset: str, min_seq_id: float, min_cov: float, evalue: float = 1e-10
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """TRUE bitscore-only tie-excluded bidirectional RBH!
    If top-2 hits have equal bitscore (bits[0] == bits[1]), exclude as ambiguous REGARDLESS of fident!
    Also returns per-query top-hit margin & dropped/tie audit rows!
    """
    fwd = _run_mmseqs_dir(q_faa, t_faa, MAP_DIR / f"{prefix}_fwd.tsv", min_seq_id, min_cov, evalue)
    rev = _run_mmseqs_dir(t_faa, q_faa, MAP_DIR / f"{prefix}_rev.tsv", min_seq_id, min_cov, evalue)

    def unique_best_bitscore(df: pd.DataFrame):
        best = {}
        ties = {}
        margins = {}
        for q, g in df.groupby("query"):
            g = g.sort_values(["bits", "fident", "alnlen"], ascending=[False, False, False])
            top = g.iloc[0]
            if len(g) >= 2:
                b0, b1 = float(top["bits"]), float(g.iloc[1]["bits"])
                margin = b0 - b1
                if b0 == b1:
                    ties[q] = (top, g.iloc[1])
                    continue  # BITSCORE-ONLY TIE EXCLUDED!
            else:
                margin = np.nan
            best[q] = top
            margins[q] = margin
        return best, ties, margins

    fwd_best, fwd_ties, fwd_margins = unique_best_bitscore(fwd)
    rev_best, rev_ties, rev_margins = unique_best_bitscore(rev)

    rbh_rows = []
    audit_detail = []
    n_one_way = 0
    for q, (t0, t1) in fwd_ties.items():
        audit_detail.append({
            "dataset": dataset, "pass_name": prefix, "source_gene_id": q,
            "top_target": str(t0["target"]), "second_target": str(t1["target"]),
            "bits_top": float(t0["bits"]), "bits_second": float(t1["bits"]),
            "fident_top": round(float(t0["fident"]), 4), "fident_second": round(float(t1["fident"]), 4),
            "decision": "dropped_fwd_bitscore_tie",
        })

    for q, frow in fwd_best.items():
        t = str(frow["target"])
        rrow = rev_best.get(t)
        if t in rev_ties:
            n_one_way += 1
            audit_detail.append({
                "dataset": dataset, "pass_name": prefix, "source_gene_id": q,
                "top_target": t, "second_target": "",
                "bits_top": float(frow["bits"]), "bits_second": np.nan,
                "fident_top": round(float(frow["fident"]), 4), "fident_second": np.nan,
                "decision": "dropped_rev_bitscore_tie",
            })
        elif rrow is not None and str(rrow["target"]) == q:
            rbh_rows.append({
                "source_gene_id": q,
                "structural_template_accession": t,
                "fident": round(float(frow["fident"]), 4),
                "qcov": round(float(frow["qcov"]), 4),
                "tcov": round(float(frow["tcov"]), 4),
                "bits_fwd": float(frow["bits"]),
                "bits_rev": float(rrow["bits"]),
                "bitscore_margin_fwd": fwd_margins.get(q, np.nan),
                "bitscore_margin_rev": rev_margins.get(t, np.nan),
                "is_rbh": True,
            })
            audit_detail.append({
                "dataset": dataset, "pass_name": prefix, "source_gene_id": q,
                "top_target": t, "second_target": "",
                "bits_top": float(frow["bits"]),
                "bits_second": float(frow["bits"]) - fwd_margins[q] if np.isfinite(fwd_margins.get(q, np.nan)) else np.nan,
                "fident_top": round(float(frow["fident"]), 4), "fident_second": np.nan,
                "decision": "accepted_strict_1to1_rbh",
            })
        else:
            n_one_way += 1
            audit_detail.append({
                "dataset": dataset, "pass_name": prefix, "source_gene_id": q,
                "top_target": t, "second_target": str(rrow["target"]) if rrow is not None else "",
                "bits_top": float(frow["bits"]), "bits_second": np.nan,
                "fident_top": round(float(frow["fident"]), 4), "fident_second": np.nan,
                "decision": "dropped_one_way_non_rbh",
            })

    rbh_df = pd.DataFrame(rbh_rows)
    if len(rbh_df):
        assert not rbh_df["source_gene_id"].duplicated().any()
        assert not rbh_df["structural_template_accession"].duplicated().any()

    audit = {
        "n_fwd_raw_hits": len(fwd),
        "n_fwd_unique_queries": len(fwd_best),
        "n_fwd_bitscore_ties_excluded": len(fwd_ties),
        "n_rev_bitscore_ties_excluded": len(rev_ties),
        "n_one_way_non_rbh_excluded": n_one_way,
        "n_strict_1to1_rbh": len(rbh_df),
    }
    return rbh_df, audit, audit_detail


def main():
    atlas = pd.read_csv(_env.DATA_CURATED / "secretome_32sp_suss_atlas_v21.csv.gz", low_memory=False)
    clean = atlas[atlas["pass_mature_filter"] == True].copy()

    def write_sp_fasta(shorts: list[str], out_p: Path):
        sub = clean[clean["short"].isin(shorts)]
        with open(out_p, "w", encoding="utf-8", newline="\n") as fh:
            for acc, seq in zip(sub["accession"], sub["sequence"]):
                fh.write(f">{acc}\n{seq}\n")
        return len(sub)

    all_rows = []
    audit_rows = []
    all_detail = []

    # 1. Exact OLN matches (Cgra, Cinc, Ctof, Umay) — NO fabricated fident=1.0 or is_rbh=True!
    print("=== 1. Exact OLN Matches (fident/qcov/tcov = NA, is_rbh = False) ===", flush=True)
    direct_specs = [
        ("Cgra", "GSE34632", GEO_DIR / "C_graminicola_GSE34632_GSE34632_tophatcounts_raw_normalize_ratios.txt.gz", 1),
        ("Cinc", "GSE70094_Ci", GEO_DIR / "C_incanum_GSE70094_GSE70094_CountTable_HTSeq_Ci_raw.txt.gz", 0),
        ("Ctof", "GSE70094_Ct", GEO_DIR / "C_tofieldiae_GSE70094_GSE70094_CountTable_HTSeq_Ct_raw.txt.gz", 0),
        ("Umay", "GSE103876", GEO_DIR / "U_maydis_GSE103876_GSE103876_Counts_Um.txt.gz", 0),
    ]
    for sc, ds, path, skipr in direct_specs:
        if skipr == 0:
            gdf = pd.read_csv(path, sep="\t", index_col=0)
            gid_map = {str(x).strip().upper(): str(x).strip() for x in gdf.index}
        else:
            gdf = pd.read_csv(path, sep="\t", skiprows=skipr)
            gid_map = {str(x).strip().upper(): str(x).strip() for x in gdf.iloc[:, 0]}
        sub = clean[clean["short"] == sc]
        used_genes, used_accs = set(), set()
        for _, r in sub.iterrows():
            cands = []
            for col in ("gene_oln", "gene_names"):
                val = str(r.get(col, "") or "")
                cands.extend(re.split(r"[\s;,]+", val.strip()))
            hit = None
            for c in cands:
                cu = c.strip().upper()
                if cu in gid_map:
                    hit = gid_map[cu]
                    break
            if hit and hit not in used_genes and r["accession"] not in used_accs:
                used_genes.add(hit); used_accs.add(r["accession"])
                all_rows.append({
                    "dataset": ds, "source_species": sc, "source_gene_id": hit,
                    "structural_template_species": sc, "structural_template_accession": r["accession"],
                    "mapping_method": "exact_OLN", "mapping_tier": "exact_OLN",
                    "is_cross_species_bridge": False, "translation_policy": "none_direct_oln",
                    "fident": np.nan, "qcov": np.nan, "tcov": np.nan, "is_rbh": False,
                })
        audit_rows.append({
            "dataset": ds, "source_species": sc, "pass_name": "exact_OLN",
            "n_strict_1to1_rbh": len(used_genes), "n_fwd_bitscore_ties_excluded": 0,
            "n_rev_bitscore_ties_excluded": 0, "n_one_way_non_rbh_excluded": 0,
        })
        print(f"  {ds:12s} ({sc}): {len(used_genes)} unique exact_OLN matches (fident=NA, is_rbh=False)", flush=True)

    # 2. M. roreri (GSE226814) strict bitscore-only RBH
    print("\n=== 2. M. roreri (GSE226814) Bitscore-Only Tie-Excluded RBH ===", flush=True)
    mror_faa, mror_tgt = MAP_DIR / "tmp_mror_cds.faa", MAP_DIR / "tmp_mror_up.faa"
    write_sp_fasta(["Mror"], mror_tgt)
    _, pol_mr = stream_translate_geo_cds(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226814/suppl/GSE226814_Mror_plus_Cacao.CDS.reference.fasta.gz",
        "MrorC26_", mror_faa, six_frame=False,
    )
    rbh_mr, aud_mr, det_mr = strict_bitscore_only_rbh(mror_faa, mror_tgt, "mror", "GSE226814", 0.70, 0.60)
    all_detail.extend(det_mr)
    for _, r in rbh_mr.iterrows():
        all_rows.append({
            "dataset": "GSE226814", "source_species": "Mror", "source_gene_id": r["source_gene_id"],
            "structural_template_species": "Mror", "structural_template_accession": r["structural_template_accession"],
            "mapping_method": "strict_bitscore_RBH", "mapping_tier": "same_species_CDS_RBH",
            "is_cross_species_bridge": False, "translation_policy": pol_mr,
            "fident": r["fident"], "qcov": r["qcov"], "tcov": r["tcov"], "is_rbh": True,
        })
    aud_mr.update({"dataset": "GSE226814", "source_species": "Mror", "pass_name": "same_species_CDS_RBH"})
    audit_rows.append(aud_mr)
    print(f"  GSE226814: {len(rbh_mr)} RBH (fwd ties={aud_mr['n_fwd_bitscore_ties_excluded']}, rev ties={aud_mr['n_rev_bitscore_ties_excluded']}, one-way={aud_mr['n_one_way_non_rbh_excluded']})", flush=True)
    mror_faa.unlink(missing_ok=True); mror_tgt.unlink(missing_ok=True)

    # 3. M. perniciosa (GSE226813): Pass A (Direct Mper) + Pass B (FULL-SOURCE Mper<->Mror RBH FIRST, then exclude Pass A overlap!)
    print("\n=== 3. M. perniciosa (GSE226813) Direct + FULL-SOURCE Sister Mror RBH (Exit Criterion 6!) ===", flush=True)
    mper_faa = MAP_DIR / "tmp_mper_cds.faa"
    mper_dir_tgt = MAP_DIR / "tmp_mper_dir_up.faa"
    mper_mr_tgt = MAP_DIR / "tmp_mror_br_up.faa"
    write_sp_fasta(["Mper"], mper_dir_tgt)
    write_sp_fasta(["Mror"], mper_mr_tgt)
    _, pol_mp = stream_translate_geo_cds(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226813/suppl/GSE226813_Mper_plus_Cacao.CDS.reference.fasta.gz",
        "Mper.", mper_faa, six_frame=False,
    )
    rbh_mp_dir, aud_mp_dir, det_mp_dir = strict_bitscore_only_rbh(mper_faa, mper_dir_tgt, "mper_dir", "GSE226813", 0.70, 0.60)
    all_detail.extend(det_mp_dir)
    mapped_direct_genes = set(rbh_mp_dir["source_gene_id"]) if len(rbh_mp_dir) else set()
    for _, r in rbh_mp_dir.iterrows():
        all_rows.append({
            "dataset": "GSE226813", "source_species": "Mper", "source_gene_id": r["source_gene_id"],
            "structural_template_species": "Mper", "structural_template_accession": r["structural_template_accession"],
            "mapping_method": "strict_bitscore_RBH", "mapping_tier": "direct_Mper_RBH",
            "is_cross_species_bridge": False, "translation_policy": pol_mp,
            "fident": r["fident"], "qcov": r["qcov"], "tcov": r["tcov"], "is_rbh": True,
        })
    aud_mp_dir.update({"dataset": "GSE226813", "source_species": "Mper", "pass_name": "direct_Mper_RBH"})
    audit_rows.append(aud_mp_dir)

    # Pass B on FULL 17,726-gene mper_faa FIRST, THEN filter out genes already mapped directly in Pass A!
    rbh_mp_full_br, aud_mp_br, det_mp_br = strict_bitscore_only_rbh(mper_faa, mper_mr_tgt, "mper_mror_full_br", "GSE226813", 0.50, 0.60)
    all_detail.extend(det_mp_br)
    rbh_mp_br = rbh_mp_full_br[~rbh_mp_full_br["source_gene_id"].isin(mapped_direct_genes)].copy()
    n_passA_overlap = len(rbh_mp_full_br) - len(rbh_mp_br)
    for _, r in rbh_mp_br.iterrows():
        all_rows.append({
            "dataset": "GSE226813", "source_species": "Mper", "source_gene_id": r["source_gene_id"],
            "structural_template_species": "Mror", "structural_template_accession": r["structural_template_accession"],
            "mapping_method": "strict_bitscore_RBH", "mapping_tier": "full_source_sister_Mror_RBH_bridge",
            "is_cross_species_bridge": True, "translation_policy": pol_mp,
            "fident": r["fident"], "qcov": r["qcov"], "tcov": r["tcov"], "is_rbh": True,
        })
    aud_mp_br.update({"dataset": "GSE226813", "source_species": "Mper", "pass_name": "full_source_sister_Mror_RBH_bridge", "n_overlap_with_passA_removed": n_passA_overlap, "n_final_bridge": len(rbh_mp_br)})
    audit_rows.append(aud_mp_br)

    # Compare V2 subset-RBH bridge vs V2.1 full-source RBH bridge (retained / dropped / changed delta!)
    v2_map = pd.read_csv(ROOT / "archive_v2" / "results" / "R3_rnaseq_strict_rbh_mapping_ledger.csv.gz")
    v2_mp = v2_map[v2_map["dataset"] == "GSE226813"].set_index("source_gene_id")
    v21_mp_df = pd.DataFrame([r for r in all_rows if r["dataset"] == "GSE226813"]).set_index("source_gene_id")
    all_mp_g = sorted(set(v2_mp.index) | set(v21_mp_df.index))
    delta_rows = []
    for g in all_mp_g:
        in2, in21 = g in v2_mp.index, g in v21_mp_df.index
        t2 = str(v2_mp.loc[g, "structural_template_accession"]) if in2 else ""
        t21 = str(v21_mp_df.loc[g, "structural_template_accession"]) if in21 else ""
        st = "retained_identical" if (in2 and in21 and t2 == t21) else (
            "changed_template" if (in2 and in21) else ("dropped_in_v21" if in2 else "added_in_v21")
        )
        delta_rows.append({"source_gene_id": g, "v2_template": t2, "v21_template": t21, "status": st})
    ddf = pd.DataFrame(delta_rows)
    ddf.to_csv(RES / "V21_mper_bridge_delta_v2_vs_v21.csv", index=False)
    print(f"  GSE226813 V2.1: {len(rbh_mp_dir)} direct + {len(rbh_mp_br)} full-source bridge (overlap w/ Pass A={n_passA_overlap}) = {len(v21_mp_df)} unique genes", flush=True)
    print(f"  Delta vs V2: {ddf['status'].value_counts().to_dict()}", flush=True)
    for p in (mper_faa, mper_dir_tgt, mper_mr_tgt):
        p.unlink(missing_ok=True)

    # 4. C. higginsianum (GSE33683) strict bitscore-only RBH
    print("\n=== 4. C. higginsianum (GSE33683) Bitscore-Only RBH ===", flush=True)
    chig_old, chig_tgt = MAP_DIR / "tmp_chig_old.faa", MAP_DIR / "tmp_chig_up.faa"
    write_sp_fasta(["Chig"], chig_tgt)
    r_ef = requests.get(
        "https://ftp.ensemblgenomes.ebi.ac.uk/pub/fungi/release-59/fasta/colletotrichum_higginsianum/pep/Colletotrichum_higginsianum.GCA_000313795.2.pep.all.fa.gz",
        timeout=120,
    )
    r_ef.raise_for_status()
    gene_best_seq, cur_g, parts = {}, None, []
    with gzip.open(io.BytesIO(r_ef.content), "rt", errors="replace") as gz:
        for ln in gz:
            if ln.startswith(">"):
                if cur_g:
                    s = "".join(parts)
                    if len(s) > len(gene_best_seq.get(cur_g, "")):
                        gene_best_seq[cur_g] = s
                m_g = re.search(r"gene:(\S+)", ln)
                cur_g = m_g.group(1) if m_g else ln[1:].strip().split()[0]
                parts = []
            else:
                parts.append(ln.strip())
        if cur_g:
            s = "".join(parts)
            if len(s) > len(gene_best_seq.get(cur_g, "")):
                gene_best_seq[cur_g] = s
    with open(chig_old, "w", encoding="utf-8", newline="\n") as out:
        for g, s in sorted(gene_best_seq.items()):
            out.write(f">{g}\n{s}\n")

    chig_geo = pd.read_csv(GEO_DIR / "C_higginsianum_GSE33683_GSE33683_tophat_expression_sum_mat_geo.txt.gz", sep="\t", index_col=0)
    chig_base_to_raw = {}
    for raw_idx in chig_geo.index:
        cleaned = str(raw_idx).replace("transcript_id", "").strip()
        base = re.sub(r"T\d+$", "", cleaned)
        chig_base_to_raw[base.upper()] = str(raw_idx)
        chig_base_to_raw[cleaned.upper()] = str(raw_idx)

    rbh_ch, aud_ch, det_ch = strict_bitscore_only_rbh(chig_old, chig_tgt, "chig", "GSE33683", 0.85, 0.65)
    all_detail.extend(det_ch)
    used_raw_ch = set()
    n_ch_ok = 0
    for _, r in rbh_ch.iterrows():
        qu = str(r["source_gene_id"]).upper()
        qb = re.sub(r"T\d+$", "", qu)
        raw_id = chig_base_to_raw.get(qu) or chig_base_to_raw.get(qb)
        if raw_id and raw_id not in used_raw_ch:
            used_raw_ch.add(raw_id)
            all_rows.append({
                "dataset": "GSE33683", "source_species": "Chig", "source_gene_id": raw_id,
                "structural_template_species": "Chig", "structural_template_accession": r["structural_template_accession"],
                "mapping_method": "strict_bitscore_RBH", "mapping_tier": "EnsemblFungi_longest_isoform_RBH",
                "is_cross_species_bridge": False, "translation_policy": "ensemblfungi_annotated_pep_longest_isoform",
                "fident": r["fident"], "qcov": r["qcov"], "tcov": r["tcov"], "is_rbh": True,
            })
            n_ch_ok += 1
    aud_ch.update({"dataset": "GSE33683", "source_species": "Chig", "pass_name": "EnsemblFungi_longest_isoform_RBH", "n_geo_matched": n_ch_ok})
    audit_rows.append(aud_ch)
    print(f"  GSE33683: {n_ch_ok} unique GEO genes (fwd ties={aud_ch['n_fwd_bitscore_ties_excluded']}, rev ties={aud_ch['n_rev_bitscore_ties_excluded']})", flush=True)
    chig_old.unlink(missing_ok=True); chig_tgt.unlink(missing_ok=True)

    # 5. C. fructicola (GSE103878, Auxiliary only) strict bitscore-only RBH
    print("\n=== 5. C. fructicola (GSE103878, Auxiliary) Bitscore-Only RBH ===", flush=True)
    cfru_faa, cfru_tgt = MAP_DIR / "tmp_cfru_tx.faa", MAP_DIR / "tmp_cfru_up.faa"
    write_sp_fasta(["Cfru"], cfru_tgt)
    _, pol_cf = stream_translate_geo_cds(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE103nnn/GSE103878/suppl/GSE103878_1104.transcripts.fasta.gz",
        "1104|", cfru_faa, six_frame=True,
    )
    rbh_cf, aud_cf, det_cf = strict_bitscore_only_rbh(cfru_faa, cfru_tgt, "cfru", "GSE103878", 0.75, 0.60)
    all_detail.extend(det_cf)
    for _, r in rbh_cf.iterrows():
        all_rows.append({
            "dataset": "GSE103878", "source_species": "Cfru", "source_gene_id": r["source_gene_id"],
            "structural_template_species": "Cfru", "structural_template_accession": r["structural_template_accession"],
            "mapping_method": "strict_bitscore_RBH", "mapping_tier": "transcript_6frame_RBH_auxiliary",
            "is_cross_species_bridge": False, "translation_policy": pol_cf,
            "fident": r["fident"], "qcov": r["qcov"], "tcov": r["tcov"], "is_rbh": True,
        })
    aud_cf.update({"dataset": "GSE103878", "source_species": "Cfru", "pass_name": "transcript_6frame_RBH_auxiliary"})
    audit_rows.append(aud_cf)
    print(f"  GSE103878: {len(rbh_cf)} unique transcripts (fwd ties={aud_cf['n_fwd_bitscore_ties_excluded']}, rev ties={aud_cf['n_rev_bitscore_ties_excluded']})", flush=True)
    cfru_faa.unlink(missing_ok=True); cfru_tgt.unlink(missing_ok=True)

    for p in list(MAP_DIR.glob("*_fwd.tsv")) + list(MAP_DIR.glob("*_rev.tsv")):
        p.unlink(missing_ok=True)

    mdf = pd.DataFrame(all_rows)
    assert not mdf.duplicated(["dataset", "source_gene_id"]).any()
    assert not mdf.duplicated(["dataset", "structural_template_accession"]).any()
    # Assert exact_OLN rows have NaN alignment metrics and is_rbh=False!
    oln_sub = mdf[mdf["mapping_method"] == "exact_OLN"]
    assert oln_sub["fident"].isna().all() and (~oln_sub["is_rbh"]).all()

    mdf.to_csv(_env.DATA_CURATED / "rnaseq_strict_rbh_map_v21.csv.gz", index=False, compression="gzip")
    mdf.to_csv(RES / "V21_rbh_mapping_ledger.csv.gz", index=False, compression="gzip")
    pd.DataFrame(audit_rows).to_csv(RES / "V21_rbh_mapping_ambiguity_and_audit.csv", index=False)
    pd.DataFrame(all_detail).to_csv(RES / "V21_rbh_top_hits_and_dropped_audit.csv.gz", index=False, compression="gzip")
    print(f"\nV2.1 STEP 2b RBH MAPPING COMPLETE! ({len(mdf):,} unique genes, 0 duplicates, exact OLN provenance fixed)", flush=True)


if __name__ == "__main__":
    main()
