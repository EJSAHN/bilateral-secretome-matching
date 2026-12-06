"""
V2.4 Step 1: Non-Circular, TM-Independent Covariate-Matched Structural Specificity
and Family/Genus-Holdout Benchmark (Strictly Following Frozen Protocol v2.4).

Zero TM-score filtering in ground-truth construction; zero post-hoc threshold tuning;
zero seq30 cluster or same-genus overlap. Preserves ALL V2.3 artifacts untouched.

Outputs (results/V24_*):
  - V24_covariate_balance_audit.csv
  - V24_specificity_benchmark_pairs.csv.gz            (CATH_HSF positives + 1:1 matched negatives)
  - V24_specificity_summary_by_method_and_stratum.csv
  - V24_specificity_family_and_genus_holdout.csv    (per-genus LOGO + per-family summary)
  - V24_scope_and_cathtop_orthogonal_validation.csv (CATH_Top C.A.T & SCOPe SSF)
  - V24_false_positive_pair_audit.csv               (every distinct-topology FP pair inspected)
  - V24_exhaustive_tmalign_continuous_panel.csv     (official TMalign.cpp continuous scores)
  - V24_specificity_summary.json                    (complete machine-readable SSOT ledger)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

BASE = Path(_env.PROJECT_ROOT)
RES = Path(_env.RESULTS_DIR)
CUR = Path(_env.DATA_CURATED)
PRO = BASE / "protocol"

SEED = 20261203
BOOT_B = 5000
EXPECTED_TMALIGN_SHA256 = "c68bb4ddc4f6162b2aa53fafb53ed8007eb3f24c21e62ced18a93604742fb013"

COVAR_COLS = [
    "mean_mature_len",
    "len_ratio",
    "mean_pair_plddt",
    "mean_pair_cys_pct",
    "abs_diff_cys_pct",
]

METHOD_COLS = [
    ("V23_Type1_alnTM_exact", "call_tm1_aln50"),
    ("V23_Type1_minTM_exact", "call_tm1_min50"),
    ("V23_Type2_3DiAA_alnTM_exact", "call_tm2_aln50"),
    ("Sequence_Union", "call_seq_union"),
]


def verify_frozen_protocol() -> dict:
    pj = PRO / "protocol_v2_4_specificity_upgrade.json"
    ps = PRO / "protocol_v2_4_specificity_upgrade_sha256.txt"
    raw = pj.read_bytes()
    assert b"\r\n" not in raw, "protocol_v2_4_specificity_upgrade.json has CRLF!"
    actual = hashlib.sha256(raw).hexdigest()
    expected = ps.read_text(encoding="utf-8").strip().split()[0]
    assert actual == expected, f"Protocol v2.4 SHA-256 mismatch: {actual} != {expected}"
    print(f"[V24] Verified frozen protocol_v2_4_specificity_upgrade.json (SHA-256: {actual})", flush=True)
    return json.loads(raw.decode("utf-8"))


def parse_tokens(val) -> list[str]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [t.strip() for t in re.split(r"[;,\s]+", s) if t.strip()]


def cath_topologies(g3d_val) -> list[str]:
    out = []
    for tok in parse_tokens(g3d_val):
        m = re.match(r"^(?:G3DSA:)?(\d+\.\d+\.\d+)\.\d+$", tok)
        if m:
            out.append(m.group(1))
    return sorted(set(out))


def cath_hsfs(g3d_val) -> list[str]:
    out = []
    for tok in parse_tokens(g3d_val):
        m = re.match(r"^(?:G3DSA:)?(\d+\.\d+\.\d+\.\d+)$", tok)
        if m:
            out.append(m.group(1))
    return sorted(set(out))


def canon_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def load_decision_edge_sets(direct_accs: set[str]) -> dict[str, set[tuple[str, str]]]:
    print("[V24] Loading frozen V2.3 exact edge sets and MMseqs2 Sequence Union...", flush=True)
    tm1 = pd.read_csv(
        RES / "V23_edge_ledger_tm1_with_cigar.csv.gz",
        usecols=["query", "target", "min_cov", "alntm_exact_inclusive", "mintm_exact", "pass_v23_aln50", "pass_v23_min50"],
    )
    tm1 = tm1[tm1["query"].isin(direct_accs) & tm1["target"].isin(direct_accs) & (tm1["query"] != tm1["target"])]
    # Double-check frozen rule consistency
    assert ((tm1["alntm_exact_inclusive"] >= 0.50) & (tm1["min_cov"] >= 0.50)).equals(tm1["pass_v23_aln50"].astype(bool))
    assert ((tm1["mintm_exact"] >= 0.50) & (tm1["min_cov"] >= 0.50)).equals(tm1["pass_v23_min50"].astype(bool))

    tm1_aln = {canon_pair(q, t) for q, t in zip(tm1.loc[tm1["pass_v23_aln50"], "query"], tm1.loc[tm1["pass_v23_aln50"], "target"])}
    tm1_min = {canon_pair(q, t) for q, t in zip(tm1.loc[tm1["pass_v23_min50"], "query"], tm1.loc[tm1["pass_v23_min50"], "target"])}

    tm2 = pd.read_csv(
        RES / "V23_edge_ledger_tm2_with_cigar.csv.gz",
        usecols=["query", "target", "min_cov", "evalue", "alntm_exact_inclusive", "pass_v23_aln50"],
    )
    tm2 = tm2[
        tm2["query"].isin(direct_accs)
        & tm2["target"].isin(direct_accs)
        & (tm2["query"] != tm2["target"])
        & (tm2["evalue"] <= 1e-3)
        & (tm2["min_cov"] >= 0.50)
        & (tm2["alntm_exact_inclusive"] >= 0.50)
    ]
    tm2_aln = {canon_pair(q, t) for q, t in zip(tm2["query"], tm2["target"])}

    pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv"
    if not pw_path.exists():
        pw_path = CUR / "mmseqs_work" / "all_vs_all_seq.tsv.gz"
    pw = pd.read_csv(pw_path, sep="\t", usecols=[0, 1, 4, 5, 6], names=["q", "t", "qcov", "tcov", "evalue"])
    pw = pw[
        pw["q"].isin(direct_accs)
        & pw["t"].isin(direct_accs)
        & (pw["q"] != pw["t"])
        & (pw["evalue"] <= 1e-3)
        & (np.minimum(pw["qcov"], pw["tcov"]) >= 0.50)
    ]
    seq_pw = {canon_pair(q, t) for q, t in zip(pw["q"], pw["t"])}

    pr = pd.read_csv(
        CUR / "mmseqs_work" / "all_vs_all_seq_profile3.tsv.gz",
        sep="\t",
        usecols=[0, 1, 4, 5, 6],
        names=["q", "t", "qcov", "tcov", "evalue"],
    )
    pr = pr[
        pr["q"].isin(direct_accs)
        & pr["t"].isin(direct_accs)
        & (pr["q"] != pr["t"])
        & (pr["evalue"] <= 1e-3)
        & (np.minimum(pr["qcov"], pr["tcov"]) >= 0.50)
    ]
    seq_pr = {canon_pair(q, t) for q, t in zip(pr["q"], pr["t"])}
    seq_union = seq_pw | seq_pr

    # Also build fast lookup for max exact alnTM / minTM in V2.3 ledgers for FP diagnostics
    tm1_best = {}
    for q, t, a_tm, m_tm, mc in zip(
        tm1["query"], tm1["target"], tm1["alntm_exact_inclusive"], tm1["mintm_exact"], tm1["min_cov"]
    ):
        if mc < 0.50:
            continue
        cp = canon_pair(q, t)
        prev = tm1_best.get(cp)
        if prev is None or a_tm > prev[0]:
            tm1_best[cp] = (float(a_tm), float(m_tm), float(mc))

    print(
        f"  Undirected direct-2520 edges: TM1_aln={len(tm1_aln):,}, TM1_min={len(tm1_min):,}, "
        f"TM2_aln={len(tm2_aln):,}, SeqUnion={len(seq_union):,}",
        flush=True,
    )
    return {
        "call_tm1_aln50": tm1_aln,
        "call_tm1_min50": tm1_min,
        "call_tm2_aln50": tm2_aln,
        "call_seq_union": seq_union,
        "tm1_best": tm1_best,
    }


def pair_record(a: dict, b: dict, label: int, family_label: str, edge_sets: dict) -> dict:
    if a["accession"] > b["accession"]:
        a, b = b, a
    cp = (a["accession"], b["accession"])
    la, lb = float(a["mature_len"]), float(b["mature_len"])
    pa, pb = float(a["mean_plddt"]), float(b["mean_plddt"])
    ca, cb = float(a["cys_pct"]), float(b["cys_pct"])
    is_cp = int(a["phylum"] != b["phylum"])
    is_sc = int((max(la, lb) <= 160.0) and (min(ca, cb) >= 2.0))
    return {
        "acc_a": a["accession"],
        "acc_b": b["accession"],
        "label": label,
        "family": family_label,
        "seq30_a": a["seq30_rep"],
        "seq30_b": b["seq30_rep"],
        "genus_a": a["genus"],
        "genus_b": b["genus"],
        "phylum_a": a["phylum"],
        "phylum_b": b["phylum"],
        "cath_top_a": a["cath_top_str"],
        "cath_top_b": b["cath_top_str"],
        "cath_class_a": a["cath_class_str"],
        "cath_class_b": b["cath_class_str"],
        "diff_cath_class": int(a["cath_class_str"] != b["cath_class_str"]),
        "len_a": la,
        "len_b": lb,
        "plddt_a": pa,
        "plddt_b": pb,
        "cys_pct_a": ca,
        "cys_pct_b": cb,
        "mean_mature_len": 0.5 * (la + lb),
        "len_ratio": min(la, lb) / max(la, lb),
        "mean_pair_plddt": 0.5 * (pa + pb),
        "mean_pair_cys_pct": 0.5 * (ca + cb),
        "abs_diff_cys_pct": abs(ca - cb),
        "is_cross_phylum": is_cp,
        "is_short_cys_rich": is_sc,
        "call_tm1_aln50": int(cp in edge_sets["call_tm1_aln50"]),
        "call_tm1_min50": int(cp in edge_sets["call_tm1_min50"]),
        "call_tm2_aln50": int(cp in edge_sets["call_tm2_aln50"]),
        "call_seq_union": int(cp in edge_sets["call_seq_union"]),
    }


def build_ontology_pairs(
    d2520: pd.DataFrame,
    ontology: str,
    edge_sets: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build strictly non-circular, zero-seq30-overlap, strictly cross-genus positives,
    full negative universe, and 1:1 covariate-matched negatives (without replacement).
    """
    if ontology == "CATH_HSF":
        sub = d2520[(d2520["n_cath_hsfs"] == 1) & (d2520["n_cath_tops"] == 1)].copy()
        sub["fam_lbl"] = sub["cath_hsfs"].map(lambda x: x[0])
        sub["cath_top_str"] = sub["cath_tops"].map(lambda x: x[0])
        sub["cath_class_str"] = sub["cath_top_str"].map(lambda x: x.split(".")[0])
    elif ontology == "CATH_Top":
        sub = d2520[d2520["n_cath_tops"] == 1].copy()
        sub["fam_lbl"] = sub["cath_tops"].map(lambda x: x[0])
        sub["cath_top_str"] = sub["fam_lbl"]
        sub["cath_class_str"] = sub["cath_top_str"].map(lambda x: x.split(".")[0])
    elif ontology == "SCOPe_SSF":
        sub = d2520[d2520["n_supfam"] == 1].copy()
        sub["fam_lbl"] = sub["supfam_set"].map(lambda x: x[0])
        sub["cath_top_str"] = sub["cath_tops"].map(lambda x: x[0] if len(x) == 1 else ("MULTI" if len(x) > 1 else "NONE"))
        sub["cath_class_str"] = sub["cath_top_str"].map(lambda x: x.split(".")[0] if "." in x else x)
    else:
        raise ValueError(ontology)

    # Deduplicate to <= 1 protein per seq30 cluster (highest mean_plddt, deterministic tie-break)
    pool = (
        sub.sort_values(["mean_plddt", "accession"], ascending=[False, True])
        .drop_duplicates("seq30_rep")
        .sort_values("accession")
        .reset_index(drop=True)
    )
    recs = pool.to_dict(orient="records")
    n = len(recs)

    # Precompute frozen annotation sets for zero-overlap negative check
    cath_sets = [set(r["cath_tops"]) for r in recs]
    ssf_sets = [set(r["supfam_set"]) for r in recs]
    pfam_sets = [set(r["pfam_set"]) for r in recs]
    ipr_sets = [set(r["ipr_set"]) for r in recs]

    pos_rows, neg_rows = [], []
    for i in range(n):
        a = recs[i]
        for j in range(i + 1, n):
            b = recs[j]
            if a["genus"] == b["genus"]:
                continue
            assert a["seq30_rep"] != b["seq30_rep"]
            if a["fam_lbl"] == b["fam_lbl"]:
                pos_rows.append(pair_record(a, b, 1, a["fam_lbl"], edge_sets))
            else:
                # Strict negative rule: distinct CATH topology (for CATH ontologies) or distinct SSF + zero shared CATH/SSF/Pfam/InterPro
                if (cath_sets[i] & cath_sets[j]) or (ssf_sets[i] & ssf_sets[j]) or (pfam_sets[i] & pfam_sets[j]) or (ipr_sets[i] & ipr_sets[j]):
                    continue
                neg_rows.append(pair_record(a, b, 0, f"{a['cath_top_str']}_vs_{b['cath_top_str']}", edge_sets))

    pos_df = pd.DataFrame(pos_rows).sort_values(["is_short_cys_rich", "is_cross_phylum", "acc_a", "acc_b"], ascending=[False, False, True, True]).reset_index(drop=True)
    neg_all_df = pd.DataFrame(neg_rows).sort_values(["acc_a", "acc_b"]).reset_index(drop=True)

    # Strict invariants
    assert (pos_df["seq30_a"] != pos_df["seq30_b"]).all()
    assert (pos_df["genus_a"] != pos_df["genus_b"]).all()
    assert (neg_all_df["seq30_a"] != neg_all_df["seq30_b"]).all()
    assert (neg_all_df["genus_a"] != neg_all_df["genus_b"]).all()

    # Exact 1:1 covariate matching without replacement blocked by (is_cross_phylum, is_short_cys_rich)
    pos_stds = pos_df[COVAR_COLS].std(ddof=0).replace(0.0, 1.0).values
    pos_means = pos_df[COVAR_COLS].mean().values

    matched_neg_indices = []
    matched_pos_link = []
    for (cp_val, sc_val), p_blk in pos_df.groupby(["is_cross_phylum", "is_short_cys_rich"], sort=False):
        n_blk = neg_all_df[(neg_all_df["is_cross_phylum"] == cp_val) & (neg_all_df["is_short_cys_rich"] == sc_val)]
        assert len(n_blk) >= len(p_blk), f"{ontology} block (cp={cp_val}, sc={sc_val}): negs {len(n_blk)} < pos {len(p_blk)}"
        n_orig_idx = n_blk.index.to_numpy()
        Z_neg = (n_blk[COVAR_COLS].to_numpy(dtype=float) - pos_means) / pos_stds
        Z_pos = (p_blk[COVAR_COLS].to_numpy(dtype=float) - pos_means) / pos_stds
        tree = cKDTree(Z_neg)
        used = np.zeros(len(n_blk), dtype=bool)
        # Query in batches with adaptive k so greedy 1:1 matching without replacement is exact & fast
        k_init = min(64, len(n_blk))
        dists, idxs = tree.query(Z_pos, k=k_init)
        if k_init == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        for row_i in range(len(p_blk)):
            chosen_local = -1
            for cand in idxs[row_i]:
                if not used[cand]:
                    chosen_local = int(cand)
                    break
            if chosen_local < 0:
                # Fallback exact scan among unused
                rem_mask = ~used
                rem_idx = np.flatnonzero(rem_mask)
                d2 = np.sum((Z_neg[rem_idx] - Z_pos[row_i]) ** 2, axis=1)
                chosen_local = int(rem_idx[int(np.argmin(d2))])
            used[chosen_local] = True
            matched_neg_indices.append(int(n_orig_idx[chosen_local]))
            matched_pos_link.append(int(p_blk.index[row_i]))

    neg_matched_df = neg_all_df.loc[matched_neg_indices].copy().reset_index(drop=True)
    neg_matched_df["matched_pos_idx"] = matched_pos_link
    neg_matched_df["matched_pos_family"] = pos_df.loc[matched_pos_link, "family"].values
    pos_df["matched_pos_idx"] = pos_df.index.values
    pos_df["matched_pos_family"] = pos_df["family"].values

    assert len(neg_matched_df) == len(pos_df)
    assert len(set(matched_neg_indices)) == len(matched_neg_indices), "Duplicate matched negative!"
    return pos_df, neg_matched_df, neg_all_df


def compute_smd_table(ontology: str, pos_df: pd.DataFrame, neg_matched_df: pd.DataFrame, neg_all_df: pd.DataFrame) -> list[dict]:
    rows = []
    for subset_name, p_sub, nm_sub, na_sub in [
        ("All_Pairs", pos_df, neg_matched_df, neg_all_df),
        (
            "Short_CysRich_SSPs",
            pos_df[pos_df["is_short_cys_rich"] == 1],
            neg_matched_df[neg_matched_df["is_short_cys_rich"] == 1],
            neg_all_df[neg_all_df["is_short_cys_rich"] == 1],
        ),
    ]:
        for col in COVAR_COLS:
            pm, ps = float(p_sub[col].mean()), float(p_sub[col].std(ddof=1))
            am, asd = float(na_sub[col].mean()), float(na_sub[col].std(ddof=1))
            mm, msd = float(nm_sub[col].mean()), float(nm_sub[col].std(ddof=1))
            pooled_pre = np.sqrt(0.5 * (ps * ps + asd * asd))
            pooled_post = np.sqrt(0.5 * (ps * ps + msd * msd))
            smd_pre = (pm - am) / pooled_pre if pooled_pre > 0 else 0.0
            smd_post = (pm - mm) / pooled_post if pooled_post > 0 else 0.0
            rows.append({
                "ontology": ontology,
                "stratum": subset_name,
                "covariate": col,
                "n_pos": len(p_sub),
                "pos_mean": pm,
                "pos_sd": ps,
                "unmatched_neg_mean": am,
                "unmatched_neg_sd": asd,
                "smd_pre_match": smd_pre,
                "matched_neg_mean": mm,
                "matched_neg_sd": msd,
                "smd_post_match": smd_post,
            })
    return rows


def family_cluster_bootstrap_tpr(pos_df: pd.DataFrame, call_col: str, rng: np.random.Generator, B: int = BOOT_B) -> dict:
    if len(pos_df) == 0:
        return {"tpr_micro": np.nan, "tpr_micro_ci_lo": np.nan, "tpr_micro_ci_hi": np.nan,
                "tpr_macro": np.nan, "tpr_macro_ci_lo": np.nan, "tpr_macro_ci_hi": np.nan, "n_fams": 0}
    g = pos_df.groupby("family")[call_col].agg(["sum", "count"])
    hits = g["sum"].to_numpy(dtype=float)
    cnts = g["count"].to_numpy(dtype=float)
    rates = hits / cnts
    n_fams = len(hits)
    tpr_micro = float(hits.sum() / cnts.sum())
    tpr_macro = float(rates.mean())

    idx = rng.integers(0, n_fams, size=(B, n_fams))
    b_hits = hits[idx].sum(axis=1)
    b_cnts = cnts[idx].sum(axis=1)
    b_micro = b_hits / b_cnts
    b_macro = rates[idx].mean(axis=1)
    return {
        "n_fams": int(n_fams),
        "tpr_micro": tpr_micro,
        "tpr_micro_ci_lo": float(np.percentile(b_micro, 2.5)),
        "tpr_micro_ci_hi": float(np.percentile(b_micro, 97.5)),
        "tpr_macro": tpr_macro,
        "tpr_macro_ci_lo": float(np.percentile(b_macro, 2.5)),
        "tpr_macro_ci_hi": float(np.percentile(b_macro, 97.5)),
    }


def cluster_bootstrap_fpr(neg_df: pd.DataFrame, call_col: str, cluster_cols: tuple[str, str], rng: np.random.Generator, B: int = BOOT_B) -> tuple[float, float, float]:
    """
    Two-way cluster bootstrap over independent units (e.g. CATH topologies or fungal genera):
    resample unit multiplicities w ~ Multinomial(K, 1/K), weight each negative pair (u, v) by w[u] * w[v]
    so reused proteins/topologies/genera fully propagate correlation into the 95% CI!
    """
    if len(neg_df) == 0:
        return np.nan, np.nan, np.nan
    y = neg_df[call_col].to_numpy(dtype=float)
    fpr = float(y.mean())
    c1, c2 = cluster_cols
    units = sorted(set(neg_df[c1].unique()) | set(neg_df[c2].unique()))
    u2i = {u: i for i, u in enumerate(units)}
    ia = neg_df[c1].map(u2i).to_numpy(dtype=np.int32)
    ib = neg_df[c2].map(u2i).to_numpy(dtype=np.int32)
    K = len(units)
    # Vectorized in chunks of 500 to keep RAM tiny
    boot = np.empty(B, dtype=float)
    chunk = 500
    for start in range(0, B, chunk):
        sz = min(chunk, B - start)
        W = rng.multinomial(K, np.full(K, 1.0 / K), size=sz)  # (sz, K)
        pw = W[:, ia] * W[:, ib]  # (sz, N_pairs)
        denom = pw.sum(axis=1)
        num = (pw * y[None, :]).sum(axis=1)
        boot[start : start + sz] = np.divide(num, denom, out=np.full_like(num, fpr), where=denom > 0)
    return fpr, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def evaluate_strata(
    ontology: str,
    pos_df: pd.DataFrame,
    neg_matched_df: pd.DataFrame,
    neg_all_df: pd.DataFrame,
    rng: np.random.Generator,
) -> list[dict]:
    strata_defs = [
        ("All_Pairs", lambda d: np.ones(len(d), dtype=bool), lambda d: np.ones(len(d), dtype=bool)),
        ("Remote_SeqUnion_Missed", lambda d: d["call_seq_union"].to_numpy() == 0, lambda d: np.ones(len(d), dtype=bool)),
        ("Cross_Phylum", lambda d: d["is_cross_phylum"].to_numpy() == 1, lambda d: d["is_cross_phylum"].to_numpy() == 1),
        ("Short_CysRich_SSPs", lambda d: d["is_short_cys_rich"].to_numpy() == 1, lambda d: d["is_short_cys_rich"].to_numpy() == 1),
        ("Longer_or_LowCys_SSPs", lambda d: d["is_short_cys_rich"].to_numpy() == 0, lambda d: d["is_short_cys_rich"].to_numpy() == 0),
    ]
    rows = []
    for s_name, p_fn, n_fn in strata_defs:
        p_sub = pos_df[p_fn(pos_df)]
        if s_name == "Remote_SeqUnion_Missed":
            # Use exact 1:1 matched negatives paired to those remote positive pairs!
            rem_idx = set(p_sub["matched_pos_idx"].values)
            nm_sub = neg_matched_df[neg_matched_df["matched_pos_idx"].isin(rem_idx)]
            na_sub = neg_all_df
        else:
            nm_sub = neg_matched_df[n_fn(neg_matched_df)]
            na_sub = neg_all_df[n_fn(neg_all_df)]
        na_cls = na_sub[na_sub["diff_cath_class"] == 1]

        for m_name, col in METHOD_COLS:
            st = family_cluster_bootstrap_tpr(p_sub, col, rng)
            fpr_m, fpr_top_lo, fpr_top_hi = cluster_bootstrap_fpr(nm_sub, col, ("cath_top_a", "cath_top_b"), rng)
            _, fpr_gen_lo, fpr_gen_hi = cluster_bootstrap_fpr(nm_sub, col, ("genus_a", "genus_b"), rng)
            fpr_full = float(na_sub[col].mean()) if len(na_sub) else np.nan
            fpr_cls = float(na_cls[col].mean()) if len(na_cls) else np.nan
            tp = int(p_sub[col].sum())
            fp_m = int(nm_sub[col].sum())
            prec_m = float(tp / (tp + fp_m)) if (tp + fp_m) > 0 else np.nan
            lr_plus = float(st["tpr_micro"] / fpr_m) if (fpr_m and fpr_m > 0) else np.inf
            rows.append({
                "ontology": ontology,
                "stratum": s_name,
                "method": m_name,
                "n_pos_pairs": len(p_sub),
                "n_pos_families": st["n_fams"],
                "tp_count": tp,
                "tpr_micro": st["tpr_micro"],
                "tpr_micro_ci_lo": st["tpr_micro_ci_lo"],
                "tpr_micro_ci_hi": st["tpr_micro_ci_hi"],
                "tpr_macro_family_balanced": st["tpr_macro"],
                "tpr_macro_ci_lo": st["tpr_macro_ci_lo"],
                "tpr_macro_ci_hi": st["tpr_macro_ci_hi"],
                "n_matched_neg_pairs": len(nm_sub),
                "fp_matched_count": fp_m,
                "fpr_matched": fpr_m,
                "fpr_matched_top_ci_lo": fpr_top_lo,
                "fpr_matched_top_ci_hi": fpr_top_hi,
                "fpr_matched_genus_ci_lo": fpr_gen_lo,
                "fpr_matched_genus_ci_hi": fpr_gen_hi,
                "specificity_matched": 1.0 - fpr_m if not np.isnan(fpr_m) else np.nan,
                "precision_matched_1to1": prec_m,
                "positive_likelihood_ratio": lr_plus,
                "n_full_neg_diff_top": len(na_sub),
                "fp_full_diff_top": int(na_sub[col].sum()),
                "fpr_full_diff_top": fpr_full,
                "n_full_neg_diff_class": len(na_cls),
                "fp_full_diff_class": int(na_cls[col].sum()),
                "fpr_full_diff_class": fpr_cls,
            })
    return rows


def run_leave_one_genus_out(pos_df: pd.DataFrame, neg_matched_df: pd.DataFrame) -> pd.DataFrame:
    genera = sorted(set(pos_df["genus_a"]) | set(pos_df["genus_b"]))
    rows = []
    for g in genera:
        p_g = pos_df[(pos_df["genus_a"] == g) | (pos_df["genus_b"] == g)]
        p_rem = p_g[p_g["call_seq_union"] == 0]
        n_g = neg_matched_df[(neg_matched_df["genus_a"] == g) | (neg_matched_df["genus_b"] == g)]
        for m_name, col in METHOD_COLS:
            tpr_all = float(p_g[col].mean()) if len(p_g) else np.nan
            tpr_fam = float(p_g.groupby("family")[col].mean().mean()) if len(p_g) else np.nan
            tpr_rem = float(p_rem[col].mean()) if len(p_rem) else np.nan
            fpr_g = float(n_g[col].mean()) if len(n_g) else np.nan
            rows.append({
                "heldout_genus": g,
                "method": m_name,
                "n_pos_pairs": len(p_g),
                "n_pos_families": int(p_g["family"].nunique()),
                "n_remote_pos_pairs": len(p_rem),
                "n_matched_neg_pairs": len(n_g),
                "tpr_micro": tpr_all,
                "tpr_macro_family": tpr_fam,
                "tpr_remote_seq_missed": tpr_rem,
                "fpr_matched": fpr_g,
                "fp_matched_count": int(n_g[col].sum()),
            })
    return pd.DataFrame(rows)


def run_exhaustive_tmalign_panel(pos_df: pd.DataFrame, neg_matched_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Run unmodified official TMalign.cpp (20220412) exhaustively (prefilter-free) on:
      - 100% of Short_CysRich_SSPs CATH_HSF positive pairs
      - Up to 8 deterministically sampled (seed=20261203) non-short positive pairs per CATH_HSF family
      - Plus their exact 1:1 covariate-matched distinct-topology negative pairs!
    """
    print("[V24] Preparing exhaustive official TMalign.cpp continuous panel...", flush=True)
    tm_cpp = BASE / "code" / "third_party" / "TMalign.cpp"
    actual_sha = hashlib.sha256(tm_cpp.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_TMALIGN_SHA256, f"TMalign.cpp SHA-256 mismatch: {actual_sha}"

    rng = np.random.default_rng(SEED)
    selected_pos_idx = []
    # 100% of short Cys-rich positives
    sc_idx = pos_df.index[pos_df["is_short_cys_rich"] == 1].tolist()
    selected_pos_idx.extend(sc_idx)
    sc_set = set(sc_idx)

    # Up to 8 non-short positives per CATH_HSF family
    non_sc = pos_df[pos_df["is_short_cys_rich"] == 0]
    for fam in sorted(non_sc["family"].unique()):
        f_idx = non_sc.index[non_sc["family"] == fam].to_numpy()
        if len(f_idx) <= 8:
            chosen = f_idx.tolist()
        else:
            chosen = sorted(rng.choice(f_idx, size=8, replace=False).tolist())
        selected_pos_idx.extend(chosen)

    selected_pos_idx = sorted(set(selected_pos_idx))
    p_panel = pos_df.loc[selected_pos_idx].copy()
    nm_map = neg_matched_df.set_index("matched_pos_idx")
    n_panel = nm_map.loc[selected_pos_idx].reset_index().copy()
    panel_df = pd.concat([p_panel, n_panel], ignore_index=True)

    uniq_accs = sorted(set(panel_df["acc_a"]) | set(panel_df["acc_b"]))
    print(
        f"  Panel size: {len(p_panel)} positives ({p_panel['family'].nunique()} HSF families; "
        f"{int((p_panel['is_short_cys_rich']==1).sum())} short Cys-rich) + {len(n_panel)} 1:1 matched negatives "
        f"= {len(panel_df)} total pairs across {len(uniq_accs)} unique SSPs.",
        flush=True,
    )

    # Read mature C-alpha coordinates for uniq_accs
    acc_set = set(uniq_accs)
    coords = {}
    cur = None
    buf = []
    with gzip.open(RES / "V23_mature_ca_coords_2520.txt.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur is not None and cur in acc_set:
                    coords[cur] = buf
                cur = s[1:].strip()
                buf = []
            elif cur in acc_set:
                buf.append(s.split())
        if cur is not None and cur in acc_set:
            coords[cur] = buf
    assert len(coords) == len(acc_set), f"Missing coords: {len(coords)} vs {len(acc_set)}"

    # Stage C-alpha PDB files & pair list into WSL /dev/shm (RAM tmpfs, zero disk bloat!)
    pid = os.getpid()
    wsl_dir = f"/dev/shm/v24_tmalign_{pid}"
    win_stage = BASE / "results" / f"_tmp_v24_stage_{pid}"
    win_stage.mkdir(parents=True, exist_ok=True)
    pairs_tsv = win_stage / "pairs.tsv"
    pdb_bundle = win_stage / "ca_pdbs.txt"
    out_tsv = win_stage / "tmalign_out.tsv"

    with open(pdb_bundle, "w", encoding="utf-8", newline="\n") as pf:
        for acc in uniq_accs:
            pf.write(f"=== {acc}\n")
            for idx_r, xyz in enumerate(coords[acc], start=1):
                x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
                pf.write(
                    f"ATOM  {idx_r:5d}  CA  ALA A{idx_r:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C\n"
                )
            pf.write("END\n")

    with open(pairs_tsv, "w", encoding="utf-8", newline="\n") as f:
        for idx_row, r in panel_df.iterrows():
            f.write(f"{idx_row}\t{r['acc_a']}\t{r['acc_b']}\n")

    def to_wsl(p: Path) -> str:
        s = str(p.resolve()).replace("\\", "/")
        return "/mnt/" + s[0].lower() + s[2:]

    w_cpp = to_wsl(tm_cpp)
    w_bundle = to_wsl(pdb_bundle)
    w_pairs = to_wsl(pairs_tsv)
    w_out = to_wsl(out_tsv)
    sh_file = win_stage / "run_tmalign.sh"
    w_sh = to_wsl(sh_file)
    sh_file.write_bytes((
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"mkdir -p '{wsl_dir}/pdbs'\n"
        f"g++ -O3 -ffast-math -lm '{w_cpp}' -o '{wsl_dir}/tmalign'\n"
        f"awk '/^=== /{{if(f)close(f); f=\"{wsl_dir}/pdbs/\"$2\".pdb\"; next}} {{print > f}}' '{w_bundle}'\n"
        f"cat '{w_pairs}' | xargs -P 16 -n 3 bash -c '\n"
        f"  res=$(\"{wsl_dir}/tmalign\" \"{wsl_dir}/pdbs/$2.pdb\" \"{wsl_dir}/pdbs/$3.pdb\" -outfmt 2 | awk \"NR==2\")\n"
        "  printf \"%s\\t%s\\n\" \"$1\" \"$res\"\n"
        f"' _ > '{w_out}'\n"
        f"rm -rf '{wsl_dir}'\n"
    ).encode("utf-8"))

    t0 = time.time()
    proc = subprocess.run(["wsl", "bash", w_sh], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL TMalign batch failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
    elapsed = time.time() - t0
    print(f"  Official TMalign.cpp completed {len(panel_df)} exhaustive pairs in {elapsed:.1f}s!", flush=True)

    # Parse TMalign -outfmt 2 results: idx \t PDB1 PDB2 TM1 TM2 RMSD ID1 ID2 IDali L1 L2 Lali
    res_map = {}
    with open(out_tsv, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 12:
                continue
            ridx = int(parts[0])
            tm1 = float(parts[3])
            tm2 = float(parts[4])
            rmsd = float(parts[5])
            l1 = int(parts[9])
            l2 = int(parts[10])
            lali = int(parts[11])
            res_map[ridx] = (tm1, tm2, min(tm1, tm2), max(tm1, tm2), rmsd, l1, l2, lali)

    # Clean temporary staging directory
    for fp in win_stage.iterdir():
        fp.unlink()
    win_stage.rmdir()

    assert len(res_map) == len(panel_df), f"Parsed {len(res_map)} vs {len(panel_df)} panel rows!"

    panel_df["tmalign_tm1"] = [res_map[i][0] for i in range(len(panel_df))]
    panel_df["tmalign_tm2"] = [res_map[i][1] for i in range(len(panel_df))]
    panel_df["tmalign_mintm"] = [res_map[i][2] for i in range(len(panel_df))]
    panel_df["tmalign_maxtm"] = [res_map[i][3] for i in range(len(panel_df))]
    panel_df["tmalign_rmsd"] = [res_map[i][4] for i in range(len(panel_df))]
    panel_df["tmalign_l1"] = [res_map[i][5] for i in range(len(panel_df))]
    panel_df["tmalign_l2"] = [res_map[i][6] for i in range(len(panel_df))]
    panel_df["tmalign_lali"] = [res_map[i][7] for i in range(len(panel_df))]
    assert (panel_df["tmalign_l1"] == panel_df["len_a"].astype(int)).all(), "TMalign L1 mismatch!"
    assert (panel_df["tmalign_l2"] == panel_df["len_b"].astype(int)).all(), "TMalign L2 mismatch!"
    panel_df["tmalign_min_cov"] = panel_df["tmalign_lali"] / np.maximum(panel_df["len_a"], panel_df["len_b"])

    # Compute continuous AUROC, AUPRC, and prefilter-free TM>=0.50 metrics with matched-family cluster bootstrap!
    boot_rng = np.random.default_rng(SEED + 77)
    cont_summary = {}
    for s_name, mask_fn in [
        ("All_Panel", lambda d: np.ones(len(d), dtype=bool)),
        ("Remote_SeqUnion_Missed", lambda d: (d["label"] == 0) | (d["call_seq_union"] == 0)),
        ("Short_CysRich_SSPs", lambda d: d["is_short_cys_rich"] == 1),
        ("Longer_or_LowCys_SSPs", lambda d: d["is_short_cys_rich"] == 0),
    ]:
        sub = panel_df[mask_fn(panel_df)].copy()
        if s_name == "Remote_SeqUnion_Missed":
            rem_pos_ids = set(sub.loc[sub["label"] == 1, "matched_pos_idx"])
            sub = sub[sub["matched_pos_idx"].isin(rem_pos_ids)]
        pos_s = sub[sub["label"] == 1]
        neg_s = sub[sub["label"] == 0]
        fams = sorted(pos_s["matched_pos_family"].unique())
        fam_to_pos = {f: pos_s[pos_s["matched_pos_family"] == f] for f in fams}
        fam_to_neg = {f: neg_s[neg_s["matched_pos_family"] == f] for f in fams}

        s_dict = {
            "n_pos": int(len(pos_s)),
            "n_neg": int(len(neg_s)),
            "n_families": int(len(fams)),
        }
        for score_col in ["tmalign_mintm", "tmalign_maxtm"]:
            y_true = sub["label"].to_numpy()
            y_score = sub[score_col].to_numpy()
            auroc = float(roc_auc_score(y_true, y_score))
            auprc = float(average_precision_score(y_true, y_score))
            tpr50 = float((pos_s[score_col] >= 0.50).mean())
            fpr50 = float((neg_s[score_col] >= 0.50).mean())
            tpr50_cov = float(((pos_s[score_col] >= 0.50) & (pos_s["tmalign_min_cov"] >= 0.50)).mean())
            fpr50_cov = float(((neg_s[score_col] >= 0.50) & (neg_s["tmalign_min_cov"] >= 0.50)).mean())

            # Matched-family cluster bootstrap (B = 5,000) for AUROC, AUPRC, TPR@0.50, FPR@0.50
            b_auc, b_prc, b_tpr, b_fpr = [], [], [], []
            p_arrs = [fam_to_pos[f][score_col].to_numpy() for f in fams]
            n_arrs = [fam_to_neg[f][score_col].to_numpy() for f in fams]
            nf = len(fams)
            for _ in range(BOOT_B):
                pick = boot_rng.integers(0, nf, size=nf)
                ps = np.concatenate([p_arrs[k] for k in pick])
                ns = np.concatenate([n_arrs[k] for k in pick])
                yt = np.concatenate([np.ones(len(ps), dtype=int), np.zeros(len(ns), dtype=int)])
                ys = np.concatenate([ps, ns])
                b_auc.append(roc_auc_score(yt, ys))
                b_prc.append(average_precision_score(yt, ys))
                b_tpr.append((ps >= 0.50).mean())
                b_fpr.append((ns >= 0.50).mean())

            s_dict[score_col] = {
                "auroc": auroc,
                "auroc_ci_lo": float(np.percentile(b_auc, 2.5)),
                "auroc_ci_hi": float(np.percentile(b_auc, 97.5)),
                "auprc": auprc,
                "auprc_ci_lo": float(np.percentile(b_prc, 2.5)),
                "auprc_ci_hi": float(np.percentile(b_prc, 97.5)),
                "pos_median": float(pos_s[score_col].median()),
                "pos_iqr": [float(pos_s[score_col].quantile(0.25)), float(pos_s[score_col].quantile(0.75))],
                "neg_median": float(neg_s[score_col].median()),
                "neg_iqr": [float(neg_s[score_col].quantile(0.25)), float(neg_s[score_col].quantile(0.75))],
                "tpr_at_050": tpr50,
                "tpr_at_050_ci": [float(np.percentile(b_tpr, 2.5)), float(np.percentile(b_tpr, 97.5))],
                "fpr_at_050": fpr50,
                "fpr_at_050_ci": [float(np.percentile(b_fpr, 2.5)), float(np.percentile(b_fpr, 97.5))],
                "tpr_at_050_cov50": tpr50_cov,
                "fpr_at_050_cov50": fpr50_cov,
            }
        # Also atlas-pipeline rates on exact same balanced panel for apples-to-apples comparison!
        for m_name, col in METHOD_COLS:
            s_dict[f"atlas_{m_name}"] = {
                "tpr": float(pos_s[col].mean()),
                "fpr": float(neg_s[col].mean()),
            }
        cont_summary[s_name] = s_dict

    return panel_df, cont_summary


def main():
    t_start = time.time()
    proto = verify_frozen_protocol()

    atlas = pd.read_csv(CUR / "secretome_32sp_suss_atlas_v23.csv.gz", low_memory=False)
    d2520 = atlas[atlas["direct_pass_plddt70"] == True].copy().reset_index(drop=True)
    assert len(d2520) == 2520

    d2520["cath_tops"] = d2520["gene3d"].map(cath_topologies)
    d2520["cath_hsfs"] = d2520["gene3d"].map(cath_hsfs)
    d2520["n_cath_tops"] = d2520["cath_tops"].map(len)
    d2520["n_cath_hsfs"] = d2520["cath_hsfs"].map(len)
    d2520["supfam_set"] = d2520["supfam"].map(lambda x: sorted(set(parse_tokens(x))))
    d2520["n_supfam"] = d2520["supfam_set"].map(len)
    d2520["pfam_set"] = d2520["pfam"].map(lambda x: sorted(set(parse_tokens(x))))
    d2520["ipr_set"] = d2520["interpro"].map(lambda x: sorted(set(parse_tokens(x))))

    edge_sets = load_decision_edge_sets(set(d2520["accession"]))
    rng = np.random.default_rng(SEED)

    # 1. Primary CATH_HSF (C.A.T.H), plus secondary CATH_Top (C.A.T) & orthogonal SCOPe_SSF
    all_smd_rows = []
    primary_summary_rows = []
    ortho_summary_rows = []

    print("[V24] Building & evaluating PRIMARY CATH_HSF (C.A.T.H) benchmark...", flush=True)
    hsf_pos, hsf_neg_m, hsf_neg_all = build_ontology_pairs(d2520, "CATH_HSF", edge_sets)
    all_smd_rows.extend(compute_smd_table("CATH_HSF", hsf_pos, hsf_neg_m, hsf_neg_all))
    primary_summary_rows.extend(evaluate_strata("CATH_HSF", hsf_pos, hsf_neg_m, hsf_neg_all, rng))

    print("[V24] Building & evaluating SECONDARY CATH_Top (C.A.T) fold-topology benchmark...", flush=True)
    top_pos, top_neg_m, top_neg_all = build_ontology_pairs(d2520, "CATH_Top", edge_sets)
    all_smd_rows.extend(compute_smd_table("CATH_Top", top_pos, top_neg_m, top_neg_all))
    ortho_summary_rows.extend(evaluate_strata("CATH_Top", top_pos, top_neg_m, top_neg_all, rng))

    print("[V24] Building & evaluating ORTHOGONAL SCOPe SUPERFAMILY (SSF) benchmark...", flush=True)
    ssf_pos, ssf_neg_m, ssf_neg_all = build_ontology_pairs(d2520, "SCOPe_SSF", edge_sets)
    all_smd_rows.extend(compute_smd_table("SCOPe_SSF", ssf_pos, ssf_neg_m, ssf_neg_all))
    ortho_summary_rows.extend(evaluate_strata("SCOPe_SSF", ssf_pos, ssf_neg_m, ssf_neg_all, rng))

    # 2. Leave-One-Genus-Out (18 genera) on primary CATH_HSF benchmark
    print("[V24] Computing 18-genus Leave-One-Genus-Out (LOGO) holdout evaluation...", flush=True)
    logo_df = run_leave_one_genus_out(hsf_pos, hsf_neg_m)

    # 3. Audit EVERY false-positive negative pair in CATH_HSF (matched & full universe!)
    fp_full = hsf_neg_all[
        (hsf_neg_all["call_tm1_aln50"] == 1)
        | (hsf_neg_all["call_tm1_min50"] == 1)
        | (hsf_neg_all["call_tm2_aln50"] == 1)
        | (hsf_neg_all["call_seq_union"] == 1)
    ].copy()
    matched_set = set(zip(hsf_neg_m["acc_a"], hsf_neg_m["acc_b"]))
    fp_full["in_1to1_matched_set"] = [int((a, b) in matched_set) for a, b in zip(fp_full["acc_a"], fp_full["acc_b"])]
    best_lookup = edge_sets["tm1_best"]
    fp_full["tm1_best_alntm"] = [best_lookup.get((a, b), (np.nan, np.nan, np.nan))[0] for a, b in zip(fp_full["acc_a"], fp_full["acc_b"])]
    fp_full["tm1_best_mintm"] = [best_lookup.get((a, b), (np.nan, np.nan, np.nan))[1] for a, b in zip(fp_full["acc_a"], fp_full["acc_b"])]
    fp_full["tm1_best_mincov"] = [best_lookup.get((a, b), (np.nan, np.nan, np.nan))[2] for a, b in zip(fp_full["acc_a"], fp_full["acc_b"])]

    # 4. Exhaustive continuous official TMalign.cpp panel
    panel_df, cont_summary = run_exhaustive_tmalign_panel(hsf_pos, hsf_neg_m)

    # 5. Save ALL clean ledgers
    smd_df = pd.DataFrame(all_smd_rows)
    prim_df = pd.DataFrame(primary_summary_rows)
    ortho_df = pd.DataFrame(ortho_summary_rows)
    hsf_pairs_out = pd.concat([hsf_pos, hsf_neg_m], ignore_index=True)

    smd_df.to_csv(RES / "V24_covariate_balance_audit.csv", index=False)
    hsf_pairs_out.to_csv(RES / "V24_specificity_benchmark_pairs.csv.gz", index=False, compression="gzip")
    prim_df.to_csv(RES / "V24_specificity_summary_by_method_and_stratum.csv", index=False)
    ortho_df.to_csv(RES / "V24_scope_and_cathtop_orthogonal_validation.csv", index=False)
    logo_df.to_csv(RES / "V24_specificity_family_and_genus_holdout.csv", index=False)
    fp_full.to_csv(RES / "V24_false_positive_pair_audit.csv", index=False)
    panel_df.to_csv(RES / "V24_exhaustive_tmalign_continuous_panel.csv", index=False)

    # Build concise machine-readable SSOT summary JSON
    logo_agg = {}
    for m_name, _ in METHOD_COLS:
        sub_l = logo_df[logo_df["method"] == m_name]
        logo_agg[m_name] = {
            "n_genera": int(len(sub_l)),
            "tpr_micro_mean": float(sub_l["tpr_micro"].mean()),
            "tpr_micro_median": float(sub_l["tpr_micro"].median()),
            "tpr_micro_iqr": [float(sub_l["tpr_micro"].quantile(0.25)), float(sub_l["tpr_micro"].quantile(0.75))],
            "tpr_micro_minmax": [float(sub_l["tpr_micro"].min()), float(sub_l["tpr_micro"].max())],
            "tpr_remote_mean": float(sub_l["tpr_remote_seq_missed"].mean()),
            "tpr_remote_median": float(sub_l["tpr_remote_seq_missed"].median()),
            "fpr_matched_mean": float(sub_l["fpr_matched"].mean()),
            "fpr_matched_median": float(sub_l["fpr_matched"].median()),
            "fpr_matched_minmax": [float(sub_l["fpr_matched"].min()), float(sub_l["fpr_matched"].max())],
            "total_fp_across_genera_touches": int(sub_l["fp_matched_count"].sum()),
        }

    summary = {
        "protocol_version": "2.4",
        "seed": SEED,
        "boot_B": BOOT_B,
        "dataset_sizes": {
            "cath_hsf": {
                "n_nonredundant_proteins": int(len(set(hsf_pos["acc_a"]) | set(hsf_pos["acc_b"]) | set(hsf_neg_all["acc_a"]) | set(hsf_neg_all["acc_b"]))),
                "n_pos_pairs": int(len(hsf_pos)),
                "n_pos_families": int(hsf_pos["family"].nunique()),
                "n_remote_pos_pairs": int((hsf_pos["call_seq_union"] == 0).sum()),
                "n_short_cys_pos_pairs": int((hsf_pos["is_short_cys_rich"] == 1).sum()),
                "n_short_cys_pos_families": int(hsf_pos.loc[hsf_pos["is_short_cys_rich"] == 1, "family"].nunique()),
                "n_matched_neg_pairs": int(len(hsf_neg_m)),
                "n_full_neg_diff_top": int(len(hsf_neg_all)),
                "n_full_neg_diff_class": int((hsf_neg_all["diff_cath_class"] == 1).sum()),
            },
            "cath_top": {
                "n_pos_pairs": int(len(top_pos)),
                "n_pos_families": int(top_pos["family"].nunique()),
                "n_full_neg_diff_top": int(len(top_neg_all)),
            },
            "scope_ssf": {
                "n_pos_pairs": int(len(ssf_pos)),
                "n_pos_families": int(ssf_pos["family"].nunique()),
                "n_full_neg_diff_ssf": int(len(ssf_neg_all)),
            },
        },
        "max_abs_smd_post_match_cath_hsf_all": float(smd_df[(smd_df["ontology"] == "CATH_HSF") & (smd_df["stratum"] == "All_Pairs")]["smd_post_match"].abs().max()),
        "max_abs_smd_post_match_cath_hsf_short_cys": float(smd_df[(smd_df["ontology"] == "CATH_HSF") & (smd_df["stratum"] == "Short_CysRich_SSPs")]["smd_post_match"].abs().max()),
        "primary_cath_hsf_summary": primary_summary_rows,
        "orthogonal_cath_top_and_scope_summary": ortho_summary_rows,
        "leave_one_genus_out_summary": logo_agg,
        "exhaustive_tmalign_continuous_panel": cont_summary,
        "af2_training_independence_caveat": proto["uncertainty_and_holdout"]["af2_training_independence_caveat"],
    }
    (RES / "V24_specificity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print crisp terminal report
    print("\n" + "=" * 92, flush=True)
    print(f"V2.4 NON-CIRCULAR SPECIFICITY & HOLDOUT BENCHMARK COMPLETE ({time.time() - t_start:.1f}s)", flush=True)
    print("=" * 92, flush=True)
    print("\n--- 1. COVARIATE BALANCE AUDIT (CATH_HSF: Pre-Match vs 1:1 Post-Match SMD) ---", flush=True)
    print(smd_df[smd_df["ontology"] == "CATH_HSF"][["stratum", "covariate", "pos_mean", "unmatched_neg_mean", "smd_pre_match", "matched_neg_mean", "smd_post_match"]].to_string(index=False), flush=True)

    print("\n--- 2. PRIMARY CATH_HSF (C.A.T.H) FIXED-THRESHOLD BENCHMARK (NO POST-HOC TUNING) ---", flush=True)
    cols_show = ["stratum", "method", "n_pos_pairs", "n_pos_families", "tpr_micro", "tpr_macro_family_balanced", "fpr_matched", "fp_matched_count", "fpr_full_diff_top", "fpr_full_diff_class"]
    print(prim_df[cols_show].to_string(index=False), flush=True)

    print("\n--- 3. ORTHOGONAL SCOPe SUPERFAMILY (SSF) & CATH TOPOLOGY (C.A.T) ---", flush=True)
    print(ortho_df[ortho_df["stratum"].isin(["All_Pairs", "Remote_SeqUnion_Missed", "Short_CysRich_SSPs"])][["ontology"] + cols_show].to_string(index=False), flush=True)

    print("\n--- 4. LEAVE-ONE-GENUS-OUT (18 GENERA) SUMMARY (CATH_HSF) ---", flush=True)
    for m, d in logo_agg.items():
        print(f"  {m:28s}: TPR_mean={d['tpr_micro_mean']:.4f} (med {d['tpr_micro_median']:.4f}, IQR {d['tpr_micro_iqr'][0]:.4f}-{d['tpr_micro_iqr'][1]:.4f}) | Remote_TPR_mean={d['tpr_remote_mean']:.4f} | FPR_mean={d['fpr_matched_mean']:.5f} (max {d['fpr_matched_minmax'][1]:.5f})", flush=True)

    print("\n--- 5. EXHAUSTIVE OFFICIAL TMalign.cpp CONTINUOUS PANEL (PREFILTER-FREE) ---", flush=True)
    for s_name, sd in cont_summary.items():
        mt = sd["tmalign_mintm"]
        xt = sd["tmalign_maxtm"]
        print(
            f"  {s_name:24s} (n={sd['n_pos']} pos/{sd['n_neg']} neg, {sd['n_families']} fams): "
            f"minTM AUROC={mt['auroc']:.4f} [{mt['auroc_ci_lo']:.4f},{mt['auroc_ci_hi']:.4f}] AUPRC={mt['auprc']:.4f} "
            f"TPR@0.5={mt['tpr_at_050']:.4f} FPR@0.5={mt['fpr_at_050']:.4f} (cov>=0.5 FPR={mt['fpr_at_050_cov50']:.4f}) | "
            f"maxTM AUROC={xt['auroc']:.4f} TPR@0.5={xt['tpr_at_050']:.4f} FPR@0.5={xt['fpr_at_050']:.4f}",
            flush=True,
        )
    print(f"\n--- 6. FULL-UNIVERSE FALSE-POSITIVE NEGATIVE PAIRS (CATH_HSF): n = {len(fp_full)} ---", flush=True)
    if len(fp_full) > 0:
        print(fp_full[["acc_a", "acc_b", "cath_top_a", "cath_top_b", "diff_cath_class", "len_a", "len_b", "cys_pct_a", "cys_pct_b", "is_short_cys_rich", "in_1to1_matched_set", "call_tm1_aln50", "call_tm1_min50", "call_tm2_aln50", "tm1_best_alntm", "tm1_best_mintm"]].head(25).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
