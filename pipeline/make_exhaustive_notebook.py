"""Build one Kaggle notebook per shard for the exhaustive evaluation of a scaffold library (protocol v1)."""
import json, os, sys
SCAF, LIB, OUTDIR, NSH = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
lib = open(LIB).read(); core = open(f"{here}/hedf_core.py").read(); exh = open(f"{here}/10_exhaustive.py").read()
proto = open(f"{root}/protocol/protocol_v1.json").read()
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}
for k in range(NSH):
    cells = [
md(f"""# Paper 2, decalin: full evaluation of the library, shard {k} of {NSH} (Kaggle GPU)

**Settings:** Accelerator = **GPU T4 x2** · Internet = **On** · then **Save Version → Save & Run All (Commit)**.

This notebook computes shard {k} (about 1,190 molecules, roughly 85 GPU-hours) with the frozen protocol v1.0. Each commit runs at most `MAX_HOURS` and stops cleanly (about 150 molecules per 11 h).

**To continue after a commit finishes:** Add Input → Your Work → **this notebook** (its latest version) → commit again. The resume cell copies the earlier results back, and the run carries on where it stopped. Output each time: `DEC_shard{k}_results.zip`."""),
code("!pip -q install pyscf geometric rdkit pyscf-dispersion tblite gpu4pyscf-cuda12x scikit-image\n"
     "import subprocess; g=subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader',shell=True,capture_output=True,text=True).stdout.strip()\n"
     "assert g, 'NO GPU: set Accelerator = GPU T4 x2 in Session options, then commit again.'\nprint('GPU:', g)"),
code(f"%%writefile /kaggle/working/library_{SCAF}.csv\n" + lib),
code(f"""import os, glob, shutil, pandas as pd
os.makedirs('/kaggle/working/protocol', exist_ok=True)
os.makedirs('/kaggle/working/runs/{SCAF}/dft', exist_ok=True)
# Resume: copy back every result from attached earlier versions (any shard); keep the longest copy of each file.
n = 0
for f in glob.glob('/kaggle/input/**/runs/{SCAF}/**/*', recursive=True):
    if os.path.isdir(f): continue
    dst = os.path.join('/kaggle/working/runs/{SCAF}', f.split('/runs/{SCAF}/')[1])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getsize(f) > os.path.getsize(dst):
        shutil.copy(f, dst); n += 1
print('restored', n, 'files from earlier sessions' if n else 'files: this is a fresh start')
for g in sorted(glob.glob('/kaggle/working/runs/{SCAF}/exhaustive_*.csv')): print(os.path.basename(g), ':', len(pd.read_csv(g)), 'molecules so far')"""),
code("%%writefile /kaggle/working/protocol/protocol_v1.json\n" + proto),
code("%%writefile /kaggle/working/hedf_core.py\n" + core),
code("%%writefile /kaggle/working/10_exhaustive.py\n" + exh),
code(f"SHARD = {k}          # do not change: each notebook owns one shard\nNSHARDS = {NSH}\nMAX_HOURS = 11      # set BELOW your remaining weekly GPU quota (leave about 1 h spare)\n%cd /kaggle/working\n"
     f"!python 10_exhaustive.py --library library_{SCAF}.csv --out runs/{SCAF} --shard $SHARD --nshards $NSHARDS --max-hours $MAX_HOURS 2>&1 | grep -v -E '^ *#|geometric|Step|converged'"),
code(f"p=f'/kaggle/working/runs/{SCAF}/exhaustive_{SCAF}_shard{k}of{NSH}.csv'\nif os.path.exists(p):\n    d=pd.read_csv(p); print(len(d),'molecules in this shard so far |', d.status.astype(str).str[:12].value_counts().to_dict())\n"
     f"    ok=d[d.status.astype(str).str.startswith('ok')]\n    if len(ok): display(ok.sort_values('NHOC_v_MJL',ascending=False).head(8)[['mol_id','scaffold','smiles','NHOC_v_MJL','NHOC_m_MJkg','strain_per_C_kJmol']])\n"
     f"!cd /kaggle/working && zip -qr DEC_shard{k}_results.zip runs && ls -lh DEC_shard{k}_results.zip"),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(f"{OUTDIR}/{SCAF}_shard{k}_kaggle.ipynb", "w"), indent=1)
print("written", NSH, "notebooks to", OUTDIR)
