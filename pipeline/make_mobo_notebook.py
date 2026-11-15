import json, sys
lib=open('jp10/library_JP10.csv').read(); core=open('hedf_core.py').read(); mobo=open('05_mobo.py').read(); proto=open('protocol/protocol_v1.json').read()
def md(t): return {"cell_type":"markdown","metadata":{},"source":t}
def code(t): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":t}
cells=[
md("""# Paper 1, JP-10: QC-guided MOBO run (Step 6), Kaggle GPU

**Settings:** Accelerator = **GPU T4 x2** · Internet = **On** · then **Save Version → Save & Run All (Commit)**.

Each commit runs at most 11 h (about 150 molecules) and then stops cleanly. **To continue:** Add Input → Your Work → this notebook (latest version) → commit again. Cell 3 copies the earlier results back in, and the loop picks up where it stopped.

Change `STRATEGY` / `SEED` / `BUDGET` in cell 4 for repeats and baselines. All runs reuse the same `props_JP10.csv`, so a molecule computed once is never computed again."""),
code("!pip -q install pyscf geometric rdkit pyscf-dispersion tblite gpu4pyscf-cuda12x botorch scikit-image\nimport torch, botorch, gpu4pyscf; print('torch', torch.__version__, '| botorch', botorch.__version__, '| CUDA', torch.cuda.is_available())"),
{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":"%%writefile /kaggle/working/library_JP10.csv\n"+lib},
code("""import os, glob, shutil, pandas as pd
os.makedirs('/kaggle/working/protocol', exist_ok=True)
os.makedirs('/kaggle/working/runs/JP10/dft', exist_ok=True)
# Resume from ALL attached previous outputs: raw results are pooled, property tables are merged,
# and for each optimisation log the longest copy is kept.
n = 0; tables = {}
for f in glob.glob('/kaggle/input/**/runs/JP10/**/*', recursive=True):
    if os.path.isdir(f): continue
    rel = f.split('/runs/JP10/')[1]; dst = os.path.join('/kaggle/working/runs/JP10', rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.basename(f).startswith('props_'):
        tables.setdefault(rel, []).append(f); continue
    if not os.path.exists(dst) or os.path.getsize(f) > os.path.getsize(dst):
        shutil.copy(f, dst); n += 1
for rel, fs in tables.items():
    fs = sorted(fs, key=os.path.getsize, reverse=True)
    d = pd.concat([pd.read_csv(x) for x in fs]).drop_duplicates('mol_id')
    d.to_csv(os.path.join('/kaggle/working/runs/JP10', rel), index=False)
    print(rel, ':', len(d), 'molecules merged from', len(fs), 'earlier run(s)')
logs = glob.glob('/kaggle/working/runs/JP10/mobo_*.csv')
for g in logs: print(os.path.basename(g), ':', len(pd.read_csv(g)), 'evaluations so far')
print('restored', n, 'files')
REQUIRE_RESUME = True   # set False only for a brand-new run
assert logs or not REQUIRE_RESUME, 'No earlier results found. Add Input -> Your Work -> previous notebook(s), then commit again.'"""),
{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":"%%writefile /kaggle/working/protocol/protocol_v1.json\n"+proto},
{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":"%%writefile /kaggle/working/hedf_core.py\n"+core},
{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":"%%writefile /kaggle/working/05_mobo.py\n"+mobo},
code("# Self-test of the BoTorch code path (~2 min, fake objectives, separate folder). If this cell fails, the commit stops here and no GPU time is wasted.\n%cd /kaggle/working\n!python 05_mobo.py --library library_JP10.csv --out selftest --mock --n-init 24 --q 5 --budget 35 2>&1 | tail -4\nimport shutil; assert os.path.exists('selftest/mobo_JP10_mobo_seed0_MOCK.csv'), 'SELF-TEST FAILED'\nshutil.rmtree('selftest'); print('SELF-TEST PASSED')"),
code("STRATEGY = 'mobo'   # 'mobo' | 'random' | 'scalarized'\nSEED = 0\nBUDGET = 300        # total DFT evaluations for this run (parent + 24 seeds + batches)\nMAX_HOURS = 6       # set BELOW your remaining weekly GPU quota (leave ~1 h spare)\n%cd /kaggle/working\n!python 05_mobo.py --library library_JP10.csv --out runs/JP10 --strategy $STRATEGY --seed $SEED --n-init 24 --q 5 --budget $BUDGET --max-hours $MAX_HOURS 2>&1 | grep -v -E '^ *#|geometric|Step|converged' "),
code("import pandas as pd\np='/kaggle/working/runs/JP10/props_JP10.csv'\nif os.path.exists(p):\n    d=pd.read_csv(p); print(len(d),'molecules |', d.status.value_counts().to_dict())\n    display(d.sort_values('NHOC_v_MJL', ascending=False).head(10)[['mol_id','smiles','NHOC_v_MJL','NHOC_m_MJkg','density_gcm3','strain_per_C_kJmol','wall_s']])\n!cd /kaggle/working && zip -qr JP10_mobo_results.zip runs && ls -lh JP10_mobo_results.zip"),
]
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
json.dump(nb,open('jp10/JP10_mobo_kaggle.ipynb','w'),indent=1); print('ok')
