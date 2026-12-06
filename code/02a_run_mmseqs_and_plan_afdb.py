"""Write mature FASTA for all 19,560 clean SSPs across 32 species and measure exact
70%-identity / 85%-coverage non-redundant counts with local WSL MMseqs2.
"""
import subprocess
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import _env  # noqa: E402,F401

df = pd.read_csv(_env.DATA_CURATED / "secretome_metadata_32species.csv.gz")
clean = df[df["pass_mature_filter"]].copy().reset_index(drop=True)

fasta_p = _env.DATA_CURATED / "mature_secretome_32sp.fasta"
with open(fasta_p, "w", encoding="utf-8", newline="\n") as fh:
    for acc, seq in zip(clean["accession"], clean["mature_sequence"]):
        fh.write(f">{acc}\n{seq}\n")

mm_dir = _env.DATA_CURATED / "mmseqs_work"
mm_dir.mkdir(parents=True, exist_ok=True)
wsl_fa = "./data_curated/mature_secretome_32sp.fasta"
wsl_out = "./data_curated/mmseqs_work"

cmd = (
    f"mmseqs easy-cluster '{wsl_fa}' '{wsl_out}/nr70' '/tmp/mm_tmp70' "
    f"--min-seq-id 0.70 -c 0.85 --cov-mode 0 --threads 6 -v 1 && "
    f"mmseqs easy-cluster '{wsl_fa}' '{wsl_out}/seq30' '/tmp/mm_tmp30' "
    f"--min-seq-id 0.30 -c 0.50 --cov-mode 0 --threads 6 -v 1 && "
    f"mmseqs easy-search '{wsl_fa}' '{wsl_fa}' '{wsl_out}/all_vs_all_seq.tsv' '/tmp/mm_tmps' "
    f"-s 7.5 -e 1e-3 -c 0.50 --cov-mode 0 --max-seqs 500 --threads 6 -v 1 "
    f"--format-output 'query,target,fident,alnlen,qcov,tcov,evalue,bits' && "
    f"rm -rf /tmp/mm_tmp70 /tmp/mm_tmp30 /tmp/mm_tmps"
)
print("Running local WSL MMseqs2 (nr70, seq30 cluster, AND ultra-sensitive all-vs-all -s 7.5)...", flush=True)
proc = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", cmd], capture_output=True, text=True)
if proc.returncode != 0:
    print("STDERR:", proc.stderr[-1500:], flush=True)
    sys.exit(1)

nr70 = pd.read_csv(mm_dir / "nr70_cluster.tsv", sep="\t", names=["rep", "member"])
seq30 = pd.read_csv(mm_dir / "seq30_cluster.tsv", sep="\t", names=["rep", "member"])
print(f"Total clean SSPs:       {len(clean):,}", flush=True)
print(f"NR70 clusters (70%/85%): {nr70['rep'].nunique():,}", flush=True)
print(f"SEQ30 clusters (30%/50%): {seq30['rep'].nunique():,}", flush=True)

# Count union of: ALL focal/RNA-seq core species + ALL nr70 reps
core12 = {"Mror", "Mper", "Csub", "Ckah", "Cgra", "Chig", "Corb", "Cinc", "Ctof", "Umay", "Abis", "Ncra"}
core_accs = set(clean[clean["short"].isin(core12)]["accession"])
nr70_reps = set(nr70["rep"])
union_accs = core_accs | nr70_reps
print(f"Core 12-species ALL SSPs: {len(core_accs):,}", flush=True)
print(f"Union (Core 12 + ALL 32-sp NR70 reps): {len(union_accs):,}", flush=True)

# Check how many nr70 reps in focal species
for sc in ["Mror", "Mper", "Csub", "Ckah", "Cgra", "Chig", "Ctof", "Umay", "Pory"]:
    sub = set(clean[clean["short"] == sc]["accession"])
    print(f"  {sc:5s}: total={len(sub):4d} | in_nr70_reps={len(sub & nr70_reps):4d}", flush=True)
