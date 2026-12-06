# Bilateral Structural Matching Reduces Chimeric Fold Communities in Pathogen Secretomes

Reproducible analysis code, validated cross-platform PDB/mmCIF secretome query CLI (`code/query_suss_atlas.py`) with bundled reference databases (`atlas_ref/`), canonical frozen graph builder (`code/suss_graph_builder.py`), unmodified official `TMalign.cpp` (20220412) scorer, archived mature C-alpha coordinates and sequences, complete 6-species full-replicate expression tables (`479,472` rows across `45` samples), strict RBH pair ledgers, accession-first cross-phylum structural counterpart witness ledgers (`53.2%` R1 / `37.3%` R2), empirical threshold calibration diagnostics, and 42 automated unit/regression tests.

## Dependencies: Python vs Native Binaries

### 1. Offline Ledger & Coordinate Replay (Fresh Minimal Python Environment)
- **Python packages (`requirements_replay.txt`):** `networkx>=3.1`, `numpy>=1.24`, `pandas>=2.0`, `scikit-learn>=1.3`, `scipy>=1.10`.
- **Optional native C++ compiler:** `g++` (tested `g++ 11.4.0` on Ubuntu 22.04) is required only when passing `--verify-coords` to compile and execute `code/third_party/TMalign.cpp` on the 9-pair fixture.

```bash
python -m venv .venv_replay
# Activate venv, then:
pip install -r requirements_replay.txt
python -B run_all.py --mode offline-replay --verify-coords --raw-expression --full-stats
```

### 2. Full Test & Figure Suite (`requirements_full.txt`)
```bash
pip install -r requirements_full.txt
python -B run_all.py --mode tests
python -B run_all.py --mode figures
```

### 3. Standalone Secretome Query CLI (`code/query_suss_atlas.py`)
Runs natively on Linux/macOS or via Windows WSL against bundled `atlas_ref/`. Requires native binaries on `PATH` (or via `MMSEQS_BIN`, `FOLDSEEK_BIN`, `CXX_BIN`):
- `mmseqs` (tested commit `9cb844daadc42d3d260e4dbdc38bd83fb671af4a`, SHA-256 `0d3c8f0fd3e38cf656aa0be5f3db6394ef239e5cf2da8dbc28fcfc0eba35c1e2`)
- `foldseek` (tested commit `5b7d26ed081f3ddd7c269331c08dc2e0ab29cb82`, SHA-256 `5c71e5451cf119fd095e646e311176cd4ea81eced3c7c994bd7b0d0e989b36dd`)
- `g++` (tested `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`)

```bash
python -B code/query_suss_atlas.py \
  --backend native \
  --atlas-dir . \
  --query-fasta your_mature_ssps.fasta \
  --query-pdb-dir your_pdb_or_mmcif_dir/ \
  --out-dir ./query_out \
  --out-cards ./query_out/evidence_cards.csv.gz
```
By default, `query_suss_atlas.py` enforces strict residue-by-residue FASTA-to-structure validation (fail-fast exit `1` on length, sequence, precursor-vs-mature, non-standard `X`, duplicate, or missing-ID mismatches). Pass `--quarantine-invalid-inputs` for batch runs to isolate failing inputs into `invalid_inputs_audit.csv` without contaminating valid Evidence Cards or rescue denominators.

## Explicit Verification & Upstream Scope

- **Raw-input recomputation (offline):**
  - Recomputes all `5,712` replicate-level SSP expression rows (`BSI` and 55 pairwise contrast correlations).
  - Recomputes all `69,781` mapped genes' `BSI` (including all `6,754` *U. maydis* genes across 9 early and 6 late samples labeled `24hpi/2dpi/4dpi/8dpi/12dpi`, `rep1..3_within_timepoint`) and all `12/12` primary tier reliability ceilings (`r_kk`) directly from `results/V321_whole_transcriptome_6sp_full_replicates_long.csv.gz` (`479,472` rows, `45` samples).
  - Recomputes all 8 rows of Supplementary Table S25 (`results/V321_cross_phylum_rbh_absent_structural_match_audit.csv`, accession-first direct/propagated mixed cohort: median `53.2%` R1, `37.3%` R2; any-RBH sensitivity `52.8%` / `36.3%`) from scratch from frozen atlas, 2,520-node manifest, edge, gene, and RBH ledgers alongside 4,349 per-query witnesses (`results/V322_cross_phylum_rbh_absent_structural_witnesses.csv.gz`).
  - *Upstream boundary:* Re-running upstream all-vs-all MMseqs2 searches across raw UniProt whole proteomes (`data_raw/`) requires downloading the original UniProt proteomes and running `code/V32_2_whole_transcriptome_matched_audit.py` with native `mmseqs`; offline replay begins from the archived gene, replicate, and strict RBH pair ledgers.
- **Coordinate & function regression:** Compiles and runs unmodified `TMalign.cpp` on the 9-pair fixture, verifies exact PDB vs. mmCIF coordinate/sequence equivalence (`338` and `237` C-alpha atoms), exercises strict FASTA-to-structure validation on genuine unseen-genus mmCIFs (`N1J564`, `A0A7U2ES10`) plus 7 invalid counterexamples, verifies unified frozen graph builder parity (`R1/R2/R3/R4`, `ARI = 1.0`), and checks 27 proximal non-greedy Cys–Cys witnesses.
- **Statistical recomputation (`--full-stats`):** Recomputes H2 (`B = 5,000`), all 21 H3 comparisons (`B = 10,000`), IUT, cohesion, all 6 paired common-community bootstraps (`B = 10,000`), all 16 empirical marginal-loss calibration rows, and 5-fold protein-grouped SASA cross-validation (`16,837` residues).
- **Ledger consistency:** Verifies all 12 frozen LF+SHA-256 protocols, zero duplicate DOIs, and archived summary integrity.

## Frozen Protocol Checksums (LF + SHA-256)

- `protocol_v1.json`: `82ac3b29b8ac48e130949119895c52ec7d45afd71e3be92eba8aabe384ff922e`
- `protocol_v2_amendment.json`: `a9395d333a19ed2ea80079fbd00ae1ae91faf49960df07b44793f64bc9160d41`
- `protocol_v2_1_amendment.json`: `019809e149c2ca1a0f9582b3352d6acfec0c8f7869fdb96e8f9d859f09fa0c36`
- `protocol_v2_2_amendment.json`: `3b947513cec1cbecd4e1e44d3214b41c45726b4fa5a66b9105ac4af0cecc6b6c`
- `protocol_v2_3_amendment.json`: `456b74aabbfccce07c56c999a059eb45a6427e058778cd84243c7ee9b3ad7c4f`
- `protocol_v2_4_specificity_upgrade.json`: `8953db39126d6bde51267985eb8a93bb2ff856cd77e99b4667002347101b4504`
- `protocol_v2_4_1_closeout.json`: `a4c9901bee56db43aa595f8775955e342fde63ee84ee0f81b99a1dc24cda4de7`
- `protocol_v3_0_transferability_upgrade.json`: `d4631b771679f63c1eab4e3eef309d6c9372315d9ad9e275a2b8944c51a26d91`
- `protocol_v3_1_audit_closeout.json`: `98a1a9291da33755b1ae6690fa35629f21e6b38a965d5a0f078e574755bdcf45`
- `protocol_v3_2_targeted_closeout.json`: `b6c76d8234658bb8673d71c5ef27a04d0dfa6cd1e1231d35205dcedf83f9dcd6`
- `protocol_v3_2_1_final_closeout.json`: `62d66b5a101918803eccebe1626625beba324e902a33a8fb8fc835156f4b1348`
- `protocol_v3_2_2_submission_lock.json`: `483584a6bef93c218258781a98ccd69b31b02804af1879fa568e573a6eaca180`

## Current Entry Points, Script Provenance, and Historical Protocols

Use `run_all.py` for all documented offline replay, regression-test, and figure-generation workflows, and `code/query_suss_atlas.py` for querying new secretomes. Version-prefixed script names (`V21_`–`V322_`) denote the sequential analysis rounds in which each module was added, and the frozen protocol JSON chain above records that chronology verbatim—including historical planning labels—so every published SHA-256 checksum remains verifiable. Some upstream reconstruction scripts require original raw inputs and a Windows/WSL environment rather than the self-contained offline replay bundle.

## Public Resource Attributions

Built upon open data and software maintained by UniProtKB, AlphaFold Protein Structure Database (release v6), Foldseek, TM-align, InterPro, CATH-Gene3D, SCOPe SUPERFAMILY, RCSB PDB, and NCBI GEO.

## License

Project code is released under the MIT License (Copyright (c) 2026 Ezekiel Ahn). Upstream `code/third_party/TMalign.cpp` (20220412; Zhang & Skolnick, *Nucleic Acids Res* 33:2302–2309, 2005) retains its verbatim Zhang Lab notice and redistribution permission.
