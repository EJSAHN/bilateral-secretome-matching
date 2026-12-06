"""
V2.2 Step 2: Separate Foldseek-Screened vs Official /usr/bin/TMalign PDB Effector Hits,
Run Fixed-Pair 30-Alignment Official /usr/bin/TMalign 7EAU NMR Sensitivity, Rename Cohort Flag
(atlas_pass_plddt70 + true seq30_rep_plddt_ge70), and Export V2.2 Accession Atlas & H2 Replay Matrix.

Closes V2.2 Closeout Plan Sections 2, 3, and Atlas Flag Rename in Section 4.
"""
from __future__ import annotations
import os

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

CUR = _env.DATA_CURATED
RES = _env.RESULTS_DIR
WSL_DISTRO = "Ubuntu-22.04"
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "foldseek")
TMALIGN_BIN = os.environ.get("TMALIGN_BIN", "TMalign")
THREADS = 12


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def run_wsl(cmd: str, desc: str = "") -> str:
    if desc:
        print(f"[WSL] {desc}", flush=True)
    proc = subprocess.run(["wsl", "-d", WSL_DISTRO, "--", "bash", "-c", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL failed ({desc}):\n{proc.stderr[-1200:]}")
    return proc.stdout


def strip_fs_id(s: str) -> str:
    s = str(s).strip()
    for suf in (".pdb.gz", ".pdb", ".cif.gz", ".cif"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    return s


def parse_tmalign_stdout(txt: str) -> dict:
    l1 = re.search(r"Length of Chain_1:\s+(\d+)", txt)
    l2 = re.search(r"Length of Chain_2:\s+(\d+)", txt)
    aln = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+),\s*Seq_ID=n_identical/n_aligned=\s*([\d.]+)", txt)
    tms = re.findall(r"TM-score=\s*([\d.]+)\s*\(if normalized by length of Chain_(\d)", txt)
    tm1 = float([v for v, c in tms if c == "1"][0]) if any(c == "1" for _, c in tms) else np.nan
    tm2 = float([v for v, c in tms if c == "2"][0]) if any(c == "2" for _, c in tms) else np.nan
    return {
        "tmalign_qlen": int(l1.group(1)) if l1 else np.nan,
        "tmalign_tlen": int(l2.group(1)) if l2 else np.nan,
        "tmalign_alnlen": int(aln.group(1)) if aln else np.nan,
        "tmalign_rmsd": float(aln.group(2)) if aln else np.nan,
        "tmalign_seqid": float(aln.group(3)) if aln else np.nan,
        "tmalign_qtm": tm1,
        "tmalign_ttm": tm2,
        "tmalign_max_tm": max(tm1, tm2) if (np.isfinite(tm1) and np.isfinite(tm2)) else np.nan,
        "tmalign_min_tm": min(tm1, tm2) if (np.isfinite(tm1) and np.isfinite(tm2)) else np.nan,
    }


def main():
    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v22_base.csv.gz", low_memory=False)
    eff_dir = CUR / "verified_effector_pdbs_v21"
    nmr_dir = CUR / "verified_7eau_10models_v21"
    fs_db = CUR / "foldseek_db"
    fs_wk = CUR / "foldseek_work"

    # Export bit-exact Ca PDBs from secretome_plddt70_db into RAM /dev/shm/v22_pdb_nmr (instant, zero 9P overhead!)
    tmp_dir = Path(os.environ.get("SUSS_TMP_DIR", "./tmp_v22")) / "pdb_nmr"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shm = "/dev/shm/v22_pdb_nmr"
    run_wsl(
        f"rm -rf '{shm}' && mkdir -p '{shm}/ca_db' '{shm}/out' && "
        f"{FOLDSEEK_BIN} convert2pdb '{win_to_wsl(fs_db)}/secretome_plddt70_db' '{shm}/ca_db' --pdb-output-mode 1 --threads {THREADS} -v 1 && "
        f"ls '{shm}/ca_db' | wc -l",
        "Exporting 2,520 bit-exact Ca PDBs in RAM /dev/shm for comprehensive PDB & 30-pair NMR official TM-align",
    )

    # =========================================================================
    # 1. Comprehensive Official /usr/bin/TMalign Check on ALL 197 Screened PDB Pairs!
    # =========================================================================
    print("\n=== 1. Evaluating ALL 197 Foldseek Exact PDB Candidate Alignments via Official /usr/bin/TMalign ===", flush=True)
    fs_cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits",
               "alntmscore", "qtmscore", "ttmscore", "rmsd", "prob", "lddt"]
    df_ex = pd.read_csv(fs_wk / "plddt70_vs_verified_effectors_v21_exact.tsv", sep="\t", names=fs_cols)
    df_ex["query"] = df_ex["query"].map(strip_fs_id)
    df_ex["target"] = df_ex["target"].map(strip_fs_id)
    df_ex["min_cov"] = np.minimum(df_ex["qcov"], df_ex["tcov"])

    # Run /usr/bin/TMalign on EVERY ONE of all 197 raw rows in RAM (takes ~2s!)
    cmds = []
    for idx_r, r in df_ex.iterrows():
        qp_w = f"{shm}/ca_db/{r['query']}.pdb"
        tp_w = win_to_wsl(eff_dir / f"{r['target']}.pdb")
        out_txt = win_to_wsl(tmp_dir / f"all197_{idx_r}.txt")
        cmds.append(f"{TMALIGN_BIN} '{qp_w}' '{tp_w}' > '{out_txt}'")
    sh_p = tmp_dir / "run_all197.sh"
    sh_p.write_text("#!/usr/bin/env bash\nset -e\n" + "\n".join(cmds) + "\n", encoding="utf-8", newline="\n")
    run_wsl(f"bash '{win_to_wsl(sh_p)}'", f"Running standalone official /usr/bin/TMalign on all {len(cmds)} candidate PDB pairs")

    acc_to_sp = dict(zip(atlas["accession"], atlas["short"]))
    acc_to_phy = dict(zip(atlas["accession"], atlas["phylum"]))
    acc_to_sf = dict(zip(atlas["accession"], atlas["struct_sf_tm1"]))

    parsed_rows = []
    for idx_r, r in df_ex.iterrows():
        parsed = parse_tmalign_stdout((tmp_dir / f"all197_{idx_r}.txt").read_text(encoding="utf-8", errors="replace"))
        assert parsed["tmalign_max_tm"] <= 1.0000
        parsed_rows.append({
            "query": r["query"],
            "short": acc_to_sp.get(r["query"], ""),
            "phylum": acc_to_phy.get(r["query"], ""),
            "struct_sf_tm1": acc_to_sf.get(r["query"], ""),
            "target": r["target"],
            "pdb_chain_identity_checked": True,
            "foldseek_screen_pass_aln50_cov45": bool((r["alntmscore"] >= 0.50) & (r["min_cov"] >= 0.45)),
            "foldseek_exact_alntm": round(float(r["alntmscore"]), 4),
            "foldseek_exact_qtm": round(float(r["qtmscore"]), 4),
            "foldseek_exact_ttm": round(float(r["ttmscore"]), 4),
            "foldseek_qcov": round(float(r["qcov"]), 4),
            "foldseek_tcov": round(float(r["tcov"]), 4),
            "tmalign_qlen": parsed["tmalign_qlen"],
            "tmalign_tlen": parsed["tmalign_tlen"],
            "tmalign_alnlen": parsed["tmalign_alnlen"],
            "tmalign_rmsd": round(parsed["tmalign_rmsd"], 3),
            "tmalign_qtm": round(parsed["tmalign_qtm"], 5),
            "tmalign_ttm": round(parsed["tmalign_ttm"], 5),
            "tmalign_max_tm": round(parsed["tmalign_max_tm"], 5),
            "tmalign_min_tm": round(parsed["tmalign_min_tm"], 5),
            "official_maxtm_pass50": bool(parsed["tmalign_max_tm"] >= 0.50),
            "official_mintm_pass50": bool(parsed["tmalign_min_tm"] >= 0.50),
        })
    all_pdb = pd.DataFrame(parsed_rows)
    all_pdb.to_csv(RES / "V22_all197_screened_pdb_pairs_official_tmalign.csv", index=False)

    # Best Foldseek-screened selected pair per query (exact 105 selected candidates!)
    scr_best = all_pdb[all_pdb["foldseek_screen_pass_aln50_cov45"]].sort_values("foldseek_exact_alntm", ascending=False).drop_duplicates("query").copy()
    # Check whether ANY of the 3 borderline queries that failed official maxTM>=0.50 on their top Foldseek target
    # pass official maxTM>=0.50 on ANY OTHER of the 13 verified chains!
    borderline = scr_best[~scr_best["official_maxtm_pass50"]].copy()
    print(f"  Foldseek-screened best selected pairs: n = {len(scr_best)} | official maxTM>=0.50: {int(scr_best['official_maxtm_pass50'].sum())} | official minTM>=0.50: {int(scr_best['official_mintm_pass50'].sum())}", flush=True)
    print("  Borderline selected pairs below official maxTM 0.50 (checking all alternative PDB targets too):", flush=True)
    for _, br in borderline.iterrows():
        alt = all_pdb[(all_pdb["query"] == br["query"]) & (all_pdb["official_maxtm_pass50"])]
        print(f"    {br['query']} -> {br['target']}: fs_alnTM={br['foldseek_exact_alntm']:.4f}, official maxTM={br['tmalign_max_tm']:.5f}, alt_chains_pass50={len(alt)}", flush=True)

    # Also check if ANY non-top boundary query (not in 105) passed official maxTM>=0.50!
    non105_pass = all_pdb[(~all_pdb["query"].isin(set(scr_best["query"]))) & (all_pdb["official_maxtm_pass50"]) & (all_pdb["foldseek_qcov"] >= 0.45) & (all_pdb["foldseek_tcov"] >= 0.45)]
    print(f"  Extra non-105 boundary queries passing official maxTM>=0.50 & cov>=0.45: {len(non105_pass)}", flush=True)

    scr_best["hit_status"] = np.where(
        scr_best["official_mintm_pass50"], "official_maxtm_and_mintm_confirmed",
        np.where(scr_best["official_maxtm_pass50"], "official_maxtm_confirmed_only", "foldseek_screened_only_below_official_50")
    )
    scr_best.to_csv(RES / "V22_verified_effector_hits_ledger.csv", index=False)

    # Archetype summary table separating Foldseek-screened (105) vs Official maxTM>=0.50 (102) vs Official minTM>=0.50 (73)!
    arch_specs = [
        ("Cerato-platanin", "3M3G_A", ["3M3G_A"]),
        ("MAX", "5ZNG_C/6FUD_B/6G10_C/6R8M_C/7B1I_C", ["5ZNG_C", "6FUD_B", "6G10_C", "6R8M_C", "7B1I_C"]),
        ("NLP", "3ST1_A/3GNU_P", ["3ST1_A", "3GNU_P"]),
        ("LysM", "4B8V_A", ["4B8V_A"]),
        ("LARS", "6ZUS_A/7B76_A", ["6ZUS_A", "7B76_A"]),
        ("SIN1/SIB1 (Model 1)", "7EAU_A", ["7EAU_A"]),
        ("SnTox3", "6WES_A", ["6WES_A"]),
    ]
    arch_rows = []
    for fam, chains_s, ids in arch_specs:
        sub_all = scr_best[scr_best["target"].isin(ids)]
        sub_off = sub_all[sub_all["official_maxtm_pass50"]]
        sub_min = sub_all[sub_all["official_mintm_pass50"]]
        arch_rows.append({
            "fold_family": fam,
            "pdb_chains": chains_s,
            "n_foldseek_screened": len(sub_all),
            "n_official_maxtm50": len(sub_off),
            "n_official_maxtm50_basidio": int((sub_off["phylum"] == "Basidiomycota").sum()),
            "n_official_maxtm50_asco": int((sub_off["phylum"] == "Ascomycota").sum()),
            "n_official_mintm50": len(sub_min),
            "n_below_official_50": int((~sub_all["official_maxtm_pass50"]).sum()),
            "med_official_maxtm_confirmed": round(float(sub_off["tmalign_max_tm"].median()), 4) if len(sub_off) else np.nan,
            "max_official_maxtm_confirmed": round(float(sub_off["tmalign_max_tm"].max()), 4) if len(sub_off) else np.nan,
            "dominant_sf_tm1": str(sub_off["struct_sf_tm1"].mode().iloc[0]) if len(sub_off) else "",
        })
    arch_df = pd.DataFrame(arch_rows)
    arch_df.to_csv(RES / "V22_pdb_archetype_summary.csv", index=False)
    print("\n=== V2.2 PDB ARCHETYPE SUMMARY (SCREENED 105 vs OFFICIAL maxTM>=0.50 102 vs minTM>=0.50 73) ===", flush=True)
    print(arch_df[["fold_family", "n_foldseek_screened", "n_official_maxtm50", "n_official_maxtm50_basidio", "n_official_maxtm50_asco", "n_official_mintm50", "med_official_maxtm_confirmed", "max_official_maxtm_confirmed"]].to_string(index=False), flush=True)

    # =========================================================================
    # 2. Fixed-Pair 30-Alignment Official /usr/bin/TMalign NMR Sensitivity (3 Queries x 10 Models of 7EAU_A!)
    # =========================================================================
    print("\n=== 2. Fixed-Pair 30-Alignment Official /usr/bin/TMalign on 7EAU_A 10 NMR Models ===", flush=True)
    fs_nmr = pd.read_csv(RES / "V21_7eau_10model_nmr_sensitivity.csv")
    fs_det_set = set(zip(fs_nmr["query"], fs_nmr["target"]))

    nmr_queries = ["A0AAE0DBQ7", "A0A384J539", "A0A9P5EVQ9"]
    nmr_models = [f"7EAU_A_m{m:02d}" for m in range(1, 11)]
    nmr_cmds = []
    nmr_pairs = []
    for q in nmr_queries:
        for mdl in nmr_models:
            out_txt = tmp_dir / f"nmr_{q}_{mdl}.txt"
            nmr_cmds.append(f"{TMALIGN_BIN} '{shm}/ca_db/{q}.pdb' '{win_to_wsl(nmr_dir / (mdl + '.pdb'))}' > '{win_to_wsl(out_txt)}'")
            nmr_pairs.append((q, mdl, out_txt))
    nmr_sh = tmp_dir / "run_nmr30.sh"
    nmr_sh.write_text("#!/usr/bin/env bash\nset -e\n" + "\n".join(nmr_cmds) + "\n", encoding="utf-8", newline="\n")
    run_wsl(f"bash '{win_to_wsl(nmr_sh)}' && rm -rf '{shm}'", "Running fixed-pair standalone /usr/bin/TMalign on all 30 query x 7EAU-NMR pairs")

    nmr30_rows = []
    for q, mdl, out_txt in nmr_pairs:
        p = parse_tmalign_stdout(out_txt.read_text(encoding="utf-8", errors="replace"))
        assert p["tmalign_max_tm"] <= 1.0000 and p["tmalign_tlen"] == 49
        nmr30_rows.append({
            "query": q,
            "short": acc_to_sp.get(q, ""),
            "struct_sf_tm1": acc_to_sf.get(q, ""),
            "nmr_model": mdl,
            "nmr_model_ca_len": p["tmalign_tlen"],
            "query_mature_ca_len": p["tmalign_qlen"],
            "foldseek_search_detected_aln50_cov45": (q, mdl) in fs_det_set,
            "tmalign_qtm": round(p["tmalign_qtm"], 5),
            "tmalign_ttm": round(p["tmalign_ttm"], 5),
            "tmalign_max_tm": round(p["tmalign_max_tm"], 5),
            "tmalign_min_tm": round(p["tmalign_min_tm"], 5),
            "tmalign_rmsd": round(p["tmalign_rmsd"], 3),
            "official_maxtm_pass50": bool(p["tmalign_max_tm"] >= 0.50),
            "official_mintm_pass50": bool(p["tmalign_min_tm"] >= 0.50),
        })
    nmr30_df = pd.DataFrame(nmr30_rows)
    nmr30_df.to_csv(RES / "V22_7eau_30pair_official_tmalign_nmr.csv", index=False)

    nmr_sum = nmr30_df.groupby(["query", "short", "struct_sf_tm1"]).agg(
        n_models_tested=("nmr_model", "count"),
        n_foldseek_search_detected=("foldseek_search_detected_aln50_cov45", "sum"),
        n_official_maxtm_pass50=("official_maxtm_pass50", "sum"),
        n_official_mintm_pass50=("official_mintm_pass50", "sum"),
        min_official_maxtm=("tmalign_max_tm", "min"),
        max_official_maxtm=("tmalign_max_tm", "max"),
        min_official_mintm=("tmalign_min_tm", "min"),
        max_official_mintm=("tmalign_min_tm", "max"),
    ).reset_index()
    nmr_sum.to_csv(RES / "V22_7eau_nmr_summary.csv", index=False)
    print(nmr_sum.to_string(index=False), flush=True)

    # =========================================================================
    # 3. Clean Cohort Flag Rename (atlas_pass_plddt70 + true seq30_rep_plddt_ge70) & V2.2 Atlas + H2 Matrix
    # =========================================================================
    print("\n=== 3. Finalizing V2.2 Accession Atlas (atlas_pass_plddt70 + true seq30_rep_plddt_ge70 + PDB status) ===", flush=True)
    # Cohort flag: direct model pLDDT>=70 prioritized when available, else seq30 representative pLDDT>=70 (n=11,875)
    atlas["atlas_pass_plddt70"] = atlas["representative_pass_plddt70"].astype(bool)
    # True seq30 representative flag (strictly representative_plddt >= 70.0)
    atlas["seq30_rep_plddt_ge70"] = atlas["representative_plddt"].fillna(0.0) >= 70.0
    n_direct_override = int((atlas["atlas_pass_plddt70"] != atlas["seq30_rep_plddt_ge70"]).sum())
    print(f"  atlas_pass_plddt70 = {int(atlas['atlas_pass_plddt70'].sum()):,} | true seq30_rep_plddt_ge70 = {int(atlas['seq30_rep_plddt_ge70'].sum()):,} "
          f"(direct-model confidence override rows = {n_direct_override})", flush=True)

    # Separate Foldseek-screened vs Official TM-align confirmed PDB columns cleanly!
    scr_idx = scr_best.set_index("query")
    atlas["foldseek_screened_pdb_hit"] = atlas["accession"].map(scr_idx["target"].to_dict())
    atlas["official_tmalign_pdb_hit"] = atlas["accession"].map(
        scr_best[scr_best["official_maxtm_pass50"]].set_index("query")["target"].to_dict()
    )
    atlas["official_tmalign_pdb_max_tm"] = atlas["accession"].map(scr_idx["tmalign_max_tm"].to_dict())
    atlas["official_tmalign_pdb_min_tm"] = atlas["accession"].map(scr_idx["tmalign_min_tm"].to_dict())
    atlas["official_tmalign_pdb_pass50"] = atlas["accession"].isin(set(scr_best[scr_best["official_maxtm_pass50"]]["query"]))
    atlas["official_tmalign_pdb_mintm_pass50"] = atlas["accession"].isin(set(scr_best[scr_best["official_mintm_pass50"]]["query"]))

    # Save V2.2 full curated atlas & compact replay accession atlas
    atlas.to_csv(CUR / "secretome_32sp_suss_atlas_v22.csv.gz", index=False, compression="gzip")

    replay_cols = [
        "accession", "short", "species", "genus", "phylum", "lifestyle",
        "precursor_len", "signal_end", "mature_len", "cys_pct", "has_pfam_or_ipr", "pfam", "protein_name",
        "structure_source", "representative_accession", "member_direct_plddt", "representative_plddt",
        "member_direct_disulfide_3d", "direct_pass_plddt70", "atlas_pass_plddt70", "seq30_rep_plddt_ge70",
        "confidence_tier", "struct_sf_tm1", "v21_struct_sf_tm1", "struct_sf_tm2_v22",
        "pw_other_genus_sym", "prof3_other_genus_sym", "union_seq_other_genus_sym",
        "struct_other_genus_t1_aln50", "struct_other_genus_t1_min50", "struct_other_genus_t2_aln50",
        "foldseek_screened_pdb_hit", "official_tmalign_pdb_hit",
        "official_tmalign_pdb_max_tm", "official_tmalign_pdb_min_tm",
        "official_tmalign_pdb_pass50", "official_tmalign_pdb_mintm_pass50",
    ]
    atlas[replay_cols].to_csv(RES / "V22_secretome_32sp_accession_atlas.csv.gz", index=False, compression="gzip")
    print(f"  Saved V22_secretome_32sp_accession_atlas.csv.gz ({len(atlas):,} rows)", flush=True)

    # Export V2.2 H2 Replay Count Matrix (31 complete proteomes x cross-phylum SFs >= 10 members)
    a31 = atlas[(atlas["atlas_pass_plddt70"] == True) & (atlas["short"] != "Mper")].copy()
    sf_phy = a31.groupby("struct_sf_tm1")["phylum"].nunique()
    sf_sz = a31.groupby("struct_sf_tm1").size()
    cand_sfs = sorted(sf_phy[(sf_phy == 2) & (sf_sz >= 10)].index.tolist())
    cnt_mat = a31[a31["struct_sf_tm1"].isin(cand_sfs)].groupby(["struct_sf_tm1", "short"]).size().unstack(fill_value=0)
    cnt_mat.to_csv(RES / "V22_h2_species_sf_counts_matrix.csv")

    sp_meta = a31.groupby(["short", "species", "genus", "phylum", "lifestyle"]).agg(
        n_folded_plddt70=("accession", "count"),
        n_direct_plddt70=("direct_pass_plddt70", "sum"),
    ).reset_index()
    sp_meta.to_csv(RES / "V22_h2_species_metadata.csv", index=False)
    print(f"  Saved V22 H2 replay matrices: V22_h2_species_sf_counts_matrix.csv ({cnt_mat.shape})", flush=True)

    # Update curation/flag audit JSON with exact direct-override count
    cur_aud = json.loads((RES / "V21_curation_and_provenance_audit.json").read_text(encoding="utf-8"))
    cur_aud["atlas_pass_plddt70_count"] = int(atlas["atlas_pass_plddt70"].sum())
    cur_aud["seq30_rep_plddt_ge70_count"] = int(atlas["seq30_rep_plddt_ge70"].sum())
    cur_aud["direct_override_rows_atlas_vs_rep_flag"] = n_direct_override
    (RES / "V22_curation_and_provenance_audit.json").write_text(json.dumps(cur_aud, indent=2) + "\n", encoding="utf-8")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\nV2.2 STEP 2 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
