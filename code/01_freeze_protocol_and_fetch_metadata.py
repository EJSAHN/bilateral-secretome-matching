"""Step 01: Freeze pre-analysis protocol (LF JSON + SHA-256) and stream full UniProt
secretome metadata (32 fungal species, 2 phyla, 5 lifestyles) with AlphaFold DB coverage.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

SPECIES_COHORT = [
    # Basidiomycota (12)
    {"species": "Moniliophthora roreri", "short": "Mror", "query": "proteome:UP000017559", "proteome_id": "UP000017559", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Hemibiotroph", "host": "Theobroma cacao", "focal": True},
    {"species": "Moniliophthora perniciosa", "short": "Mper", "query": "taxonomy_id:153609", "proteome_id": "TAX153609_CURATED", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Hemibiotroph", "host": "Theobroma cacao", "focal": True},
    {"species": "Armillaria ostoyae", "short": "Aost", "query": "proteome:UP000219338", "proteome_id": "UP000219338", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Hemibiotroph", "host": "Woody perennials", "focal": False},
    {"species": "Armillaria solidipes", "short": "Asol", "query": "proteome:UP000218334", "proteome_id": "UP000218334", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Hemibiotroph", "host": "Woody perennials", "focal": False},
    {"species": "Ustilago maydis", "short": "Umay", "query": "proteome:UP000000561", "proteome_id": "UP000000561", "phylum": "Basidiomycota", "order": "Ustilaginales", "lifestyle": "Biotroph", "host": "Zea mays", "focal": False},
    {"species": "Sporisorium reilianum", "short": "Srei", "query": "proteome:UP000008867", "proteome_id": "UP000008867", "phylum": "Basidiomycota", "order": "Ustilaginales", "lifestyle": "Biotroph", "host": "Sorghum bicolor", "focal": False},
    {"species": "Melampsora larici-populina", "short": "Mlar", "query": "proteome:UP000001072", "proteome_id": "UP000001072", "phylum": "Basidiomycota", "order": "Pucciniales", "lifestyle": "Biotroph", "host": "Populus", "focal": False},
    {"species": "Puccinia graminis", "short": "Pgra", "query": "proteome:UP000008783", "proteome_id": "UP000008783", "phylum": "Basidiomycota", "order": "Pucciniales", "lifestyle": "Biotroph", "host": "Triticum aestivum", "focal": False},
    {"species": "Rhizoctonia solani", "short": "Rsol", "query": "proteome:UP000027456", "proteome_id": "UP000027456", "phylum": "Basidiomycota", "order": "Cantharellales", "lifestyle": "Necrotroph", "host": "Broad", "focal": False},
    {"species": "Coprinopsis cinerea", "short": "Ccin", "query": "proteome:UP000001861", "proteome_id": "UP000001861", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Saprotroph", "host": "None", "focal": False},
    {"species": "Agaricus bisporus", "short": "Abis", "query": "proteome:UP000008493", "proteome_id": "UP000008493", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Saprotroph", "host": "None", "focal": False},
    {"species": "Laccaria bicolor", "short": "Lbic", "query": "proteome:UP000001194", "proteome_id": "UP000001194", "phylum": "Basidiomycota", "order": "Agaricales", "lifestyle": "Symbiont", "host": "Populus/Trees", "focal": False},
    # Ascomycota — Colletotrichum (12)
    {"species": "Colletotrichum sublineola", "short": "Csub", "query": "proteome:UP000027238", "proteome_id": "UP000027238", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Sorghum bicolor", "focal": True},
    {"species": "Colletotrichum kahawae", "short": "Ckah", "query": "proteome:UP001281614", "proteome_id": "UP001281614", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Coffea arabica", "focal": True},
    {"species": "Colletotrichum graminicola", "short": "Cgra", "query": "proteome:UP000008782", "proteome_id": "UP000008782", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Zea mays", "focal": True},
    {"species": "Colletotrichum higginsianum", "short": "Chig", "query": "proteome:UP000092177", "proteome_id": "UP000092177", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Brassicaceae", "focal": True},
    {"species": "Colletotrichum orbiculare", "short": "Corb", "query": "proteome:UP000014480", "proteome_id": "UP000014480", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Cucurbitaceae", "focal": False},
    {"species": "Colletotrichum fructicola", "short": "Cfru", "query": "proteome:UP000011096", "proteome_id": "UP000011096", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Broad fruit", "focal": False},
    {"species": "Colletotrichum gloeosporioides", "short": "Cglo", "query": "proteome:UP000613401", "proteome_id": "UP000613401", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Broad tropical", "focal": False},
    {"species": "Colletotrichum siamense", "short": "Csia", "query": "proteome:UP000711996", "proteome_id": "UP000711996", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Coffea/Fruit", "focal": False},
    {"species": "Colletotrichum incanum", "short": "Cinc", "query": "proteome:UP000076584", "proteome_id": "UP000076584", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Brassicaceae/Root", "focal": False},
    {"species": "Colletotrichum tofieldiae", "short": "Ctof", "query": "proteome:UP000076552", "proteome_id": "UP000076552", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Symbiont", "host": "Arabidopsis/Root", "focal": False},
    {"species": "Colletotrichum fioriniae", "short": "Cfio", "query": "proteome:UP000020467", "proteome_id": "UP000020467", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Broad fruit", "focal": False},
    {"species": "Colletotrichum nymphaeae", "short": "Cnym", "query": "proteome:UP000070054", "proteome_id": "UP000070054", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Fragaria", "focal": False},
    # Ascomycota — Benchmarks & Controls (8)
    {"species": "Pyricularia oryzae", "short": "Pory", "query": "proteome:UP000009058", "proteome_id": "UP000009058", "phylum": "Ascomycota", "order": "Magnaporthales", "lifestyle": "Hemibiotroph", "host": "Oryza sativa", "focal": False},
    {"species": "Zymoseptoria tritici", "short": "Ztri", "query": "proteome:UP000008062", "proteome_id": "UP000008062", "phylum": "Ascomycota", "order": "Mycosphaerellales", "lifestyle": "Hemibiotroph", "host": "Triticum aestivum", "focal": False},
    {"species": "Fusarium oxysporum", "short": "Foxy", "query": "proteome:UP000030663", "proteome_id": "UP000030663", "phylum": "Ascomycota", "order": "Hypocreales", "lifestyle": "Hemibiotroph", "host": "Broad", "focal": False},
    {"species": "Fusarium graminearum", "short": "Fgra", "query": "proteome:UP000070720", "proteome_id": "UP000070720", "phylum": "Ascomycota", "order": "Hypocreales", "lifestyle": "Hemibiotroph", "host": "Triticum/Hordeum", "focal": False},
    {"species": "Verticillium dahliae", "short": "Vdah", "query": "proteome:UP000001610", "proteome_id": "UP000001610", "phylum": "Ascomycota", "order": "Glomerellales", "lifestyle": "Hemibiotroph", "host": "Broad vascular", "focal": False},
    {"species": "Botrytis cinerea", "short": "Bcin", "query": "proteome:UP000001798", "proteome_id": "UP000001798", "phylum": "Ascomycota", "order": "Helotiales", "lifestyle": "Necrotroph", "host": "Broad", "focal": False},
    {"species": "Sclerotinia sclerotiorum", "short": "Sscl", "query": "proteome:UP000001312", "proteome_id": "UP000001312", "phylum": "Ascomycota", "order": "Helotiales", "lifestyle": "Necrotroph", "host": "Broad", "focal": False},
    {"species": "Neurospora crassa", "short": "Ncra", "query": "proteome:UP000001805", "proteome_id": "UP000001805", "phylum": "Ascomycota", "order": "Sordariales", "lifestyle": "Saprotroph", "host": "None", "focal": False},
]

PROTOCOL = {
    "protocol_id": "P23-2026-V1-PRE-ANALYSIS",
    "created_utc": "2026-12-04T05:05:00Z",
    "status": "Pre-analysis locked protocol (versioned before executing clustering, permutation, or docking tests; not externally OSF-registered)",
    "seed": 20261203,
    "n_species": len(SPECIES_COHORT),
    "species_cohort": SPECIES_COHORT,
    "secretome_filters": {
        "signal_peptide_required": True,
        "precursor_length_min": 30,
        "precursor_length_max": 350,
        "exclude_mature_transmembrane": True,
        "trim_signal_peptide_before_clustering": True,
        "mature_length_min": 40,
        "primary_plddt_min": 70.0,
        "sensitivity_plddt_min": 50.0,
    },
    "clustering_thresholds": {
        "mmseqs_seq_evalue": 1e-3,
        "mmseqs_cov_min": 0.50,
        "mmseqs_cluster_seqid": 0.30,
        "foldseek_evalue": 1e-3,
        "foldseek_tmscore_primary": 0.50,
        "foldseek_tmscore_sensitivity": [0.45, 0.50, 0.55, 0.60],
        "foldseek_cov_min": 0.50,
        "suss_max_seq_identity": 0.25,
    },
    "hypotheses": {
        "H1_orphan_rescue": "3D structural clustering (Foldseek, TM>=0.50) rescues a substantial fraction of sequence-based genus-specific orphans and cross-phylum orphans in Moniliophthora and Colletotrichum into shared fungal structural superfamilies, far exceeding MMseqs2 sequence homology at E<=1e-3.",
        "H2_lifestyle_expansion": "Across 32 species spanning 2 phyla, hemibiotrophic and biotrophic plant pathogens show convergent copy-number expansion in specific cross-phylum SUSS effector superfamilies relative to closely related saprotrophs and beneficial symbionts/endophytes.",
        "H3_biphasic_switch": "Across independent stage-resolved infection RNA-seq datasets in Basidiomycota (M. perniciosa, M. roreri, U. maydis) and Ascomycota (C. graminicola, C. higginsianum, C. orbiculare, C. gloeosporioides, C. incanum, Z. tritici; plus C. tofieldiae endophyte negative control), conserved cross-phylum 3D structural superfamilies exhibit correlated Biotrophic-to-Necrotrophic Switch Indices (BSI) tested by B=10,000 stratified label permutations.",
        "H4_host_target_docking": "Top conserved early-biotrophic cross-phylum SUSS effectors show significantly higher structural shape-electrostatic docking complementarity and PDB-template interface compatibility with cacao, coffee, and sorghum immune targets (PR1, chitinase, MAPK, NLR-HMA, PLCP) than length- and pLDDT-matched non-effector secreted negative-control proteins.",
    },
    "permutation_B": 10000,
    "multiple_testing": "Benjamini-Hochberg FDR (q<0.05) and Holm-Bonferroni where appropriate",
}


def write_protocol():
    _env.PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
    p_path = _env.PROTOCOL_DIR / "protocol_v1.json"
    raw = (json.dumps(PROTOCOL, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    p_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    (_env.PROTOCOL_DIR / "protocol_sha256.txt").write_bytes(f"{sha}  protocol_v1.json\n".encode("utf-8"))
    print(f"[Protocol] Frozen {p_path.name} | LF SHA-256 = {sha}", flush=True)


def parse_signal_end(ft_sig: str) -> int:
    if not ft_sig:
        return 0
    # UniProt TSV format: SIGNAL 1..21; /evidence=...
    m = re.search(r"SIGNAL\s+\d+\.\.(\d+)", str(ft_sig))
    if m:
        return int(m.group(1))
    m2 = re.search(r"SIGNAL\s+(\d+)", str(ft_sig))
    return int(m2.group(1)) if m2 else 0


def has_mature_tm(ft_tm: str, sig_end: int) -> bool:
    if not ft_tm:
        return False
    # Check if any TRANSMEM region starts beyond sig_end - 2 (allowing overlap with signal peptide)
    for m in re.finditer(r"TRANSMEM\s+(\d+)\.\.(\d+)", str(ft_tm)):
        s, e = int(m.group(1)), int(m.group(2))
        if e > sig_end + 5:
            return True
    return False


def fetch_species_secretome(sp_info: dict) -> list[dict]:
    q = f"{sp_info['query']} AND database:alphafolddb AND ft_signal:* AND length:[30 TO 350]"
    fields = ",".join([
        "accession", "id", "protein_name", "gene_oln", "gene_names", "length",
        "sequence", "ft_signal", "ft_transmem", "ft_disulfid",
        "xref_pfam", "xref_interpro", "xref_gene3d", "xref_supfam", "xref_pdb",
        "reviewed",
    ])
    url = (
        f"https://rest.uniprot.org/uniprotkb/stream?"
        f"query={urllib.parse.quote(q)}&format=tsv&fields={fields}"
    )
    for attempt in range(4):
        try:
            r = requests.get(url, headers={"User-Agent": "USDA-ARS-SPCL-SUSS/1.0"}, timeout=90)
            if r.status_code == 200:
                lines = r.text.splitlines()
                if len(lines) <= 1:
                    return []
                hdr = lines[0].split("\t")
                rows = []
                for ln in lines[1:]:
                    parts = ln.split("\t")
                    if len(parts) < len(hdr):
                        parts += [""] * (len(hdr) - len(parts))
                    rec = dict(zip(hdr, parts))
                    seq = rec.get("Sequence", "").strip().upper()
                    sig_end = parse_signal_end(rec.get("Signal peptide", ""))
                    mature_tm = has_mature_tm(rec.get("Transmembrane", ""), sig_end)
                    mature_seq = seq[sig_end:] if 0 < sig_end < len(seq) else seq
                    m_len = len(mature_seq)
                    cys_n = mature_seq.count("C")
                    cys_pct = (100.0 * cys_n / m_len) if m_len > 0 else 0.0
                    pos_ch = mature_seq.count("K") + mature_seq.count("R")
                    neg_ch = mature_seq.count("D") + mature_seq.count("E")
                    net_ch = pos_ch - neg_ch
                    pfam = rec.get("Pfam", "").strip("; ")
                    ipr = rec.get("InterPro", "").strip("; ")
                    g3d = rec.get("Gene3D", "").strip("; ")
                    ssf = rec.get("SUPFAM", "").strip("; ")
                    rows.append({
                        "accession": rec.get("Entry", "").strip(),
                        "entry_name": rec.get("Entry Name", "").strip(),
                        "species": sp_info["species"],
                        "short": sp_info["short"],
                        "proteome_id": sp_info["proteome_id"],
                        "phylum": sp_info["phylum"],
                        "order": sp_info["order"],
                        "lifestyle": sp_info["lifestyle"],
                        "host": sp_info["host"],
                        "focal": sp_info["focal"],
                        "reviewed": rec.get("Reviewed", ""),
                        "gene_oln": rec.get("Gene Names (ordered locus)", "").strip(),
                        "gene_names": rec.get("Gene Names", "").strip(),
                        "protein_name": rec.get("Protein names", "").strip(),
                        "precursor_len": int(rec.get("Length", len(seq)) or len(seq)),
                        "signal_end": sig_end,
                        "mature_len": m_len,
                        "has_mature_tm": mature_tm,
                        "cys_count": cys_n,
                        "cys_pct": round(cys_pct, 3),
                        "net_charge": net_ch,
                        "pfam": pfam,
                        "interpro": ipr,
                        "gene3d": g3d,
                        "supfam": ssf,
                        "pdb": rec.get("PDB", "").strip("; "),
                        "has_pfam_or_ipr": bool(pfam or ipr),
                        "has_any_domain_annot": bool(pfam or ipr or g3d or ssf),
                        "sequence": seq,
                        "mature_sequence": mature_seq,
                    })
                return rows
        except Exception as e:
            print(f"  [retry {attempt+1}] {sp_info['short']}: {e}", flush=True)
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed streaming {sp_info['species']}")


def main():
    write_protocol()
    _env.DATA_CURATED.mkdir(parents=True, exist_ok=True)
    _env.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_species_secretome, sp): sp for sp in SPECIES_COHORT}
        for fut in as_completed(futs):
            sp = futs[fut]
            rows = fut.result()
            n_tot = len(rows)
            n_clean = sum(1 for r in rows if (not r["has_mature_tm"]) and r["mature_len"] >= 40)
            n_dark = sum(1 for r in rows if (not r["has_mature_tm"]) and r["mature_len"] >= 40 and (not r["has_pfam_or_ipr"]))
            print(
                f"  {sp['short']:5s} | {sp['species']:30s} | raw={n_tot:4d} | mature_clean={n_clean:4d} | dark_matter={n_dark:4d} ({100*n_dark/max(n_clean,1):4.1f}%)",
                flush=True,
            )
            all_rows.extend(rows)

    order_map = {sp["short"]: i for i, sp in enumerate(SPECIES_COHORT)}
    df = pd.DataFrame(all_rows).drop_duplicates(subset=["accession"]).copy()
    df["sp_order"] = df["short"].map(order_map)
    df = df.sort_values(["sp_order", "accession"]).drop(columns=["sp_order"]).reset_index(drop=True)

    # Flag primary clean secretome (no mature TM, mature_len >= 40)
    df["pass_mature_filter"] = (~df["has_mature_tm"]) & (df["mature_len"] >= 40)

    out_csv = _env.DATA_CURATED / "secretome_metadata_32species.csv.gz"
    df.to_csv(out_csv, index=False, compression="gzip")

    # Summary table by species
    sp_sum = (
        df.groupby(["phylum", "order", "lifestyle", "short", "species", "proteome_id", "host", "focal"], as_index=False)
        .agg(
            n_afdb_sig_ssp=("accession", "count"),
            n_mature_clean=("pass_mature_filter", "sum"),
            n_dark_matter=("has_pfam_or_ipr", lambda s: int((~s[df.loc[s.index, "pass_mature_filter"]]).sum())),
            median_mature_len=("mature_len", "median"),
            median_cys_pct=("cys_pct", "median"),
        )
    )
    sp_sum["dark_matter_pct"] = (100.0 * sp_sum["n_dark_matter"] / sp_sum["n_mature_clean"].clip(lower=1)).round(2)
    sp_sum.to_csv(_env.RESULTS_DIR / "01_species_secretome_summary.csv", index=False)

    print("\n=== STEP 01 SUMMARY ===", flush=True)
    print(f"Total unique AFDB SSPs fetched: {len(df):,}", flush=True)
    print(f"Pass mature filter (no TM, len>=40): {int(df['pass_mature_filter'].sum()):,}", flush=True)
    clean_df = df[df["pass_mature_filter"]]
    print(f"  Basidiomycota clean: {int((clean_df['phylum']=='Basidiomycota').sum()):,}", flush=True)
    print(f"  Ascomycota clean:    {int((clean_df['phylum']=='Ascomycota').sum()):,}", flush=True)
    print(f"  Unannotated dark matter (no Pfam/InterPro): {int((~clean_df['has_pfam_or_ipr']).sum()):,} ({100*(~clean_df['has_pfam_or_ipr']).mean():.1f}%)", flush=True)
    print(f"Saved -> {out_csv} ({out_csv.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
