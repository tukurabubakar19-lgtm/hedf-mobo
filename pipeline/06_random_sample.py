"""06_random_sample.py - independent uniform random sample of the library, evaluated with protocol v1.

Draws N library members uniformly at random (fixed seed, parent excluded) and evaluates them in the
drawn order with hedf_core.evaluate. Molecules already computed (dft/<mol_id>.json present) are reused,
which does not bias the sample because the draw is made before looking at any result.
Output: <out>/random_sample_<scaffold>.csv (one row per molecule, in draw order). Resumable.
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hedf_core

ap = argparse.ArgumentParser()
ap.add_argument("--library", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=150); ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--max-hours", dest="max_hours", type=float, default=0)
a = ap.parse_args()
lib = list(csv.DictReader(open(a.library)))
scaf = os.path.basename(a.library).replace("library_", "").replace(".csv", "")
rng = np.random.default_rng(a.seed)
draw = [int(i) for i in rng.choice(np.arange(1, len(lib)), size=a.n, replace=False)]
path = os.path.join(a.out, f"random_sample_{scaf}.csv"); dft = os.path.join(a.out, "dft")
os.makedirs(dft, exist_ok=True)
done = [r["mol_id"] for r in csv.DictReader(open(path))] if os.path.exists(path) else []
t0 = time.time(); keys = None
if done:
    with open(path) as f: keys = next(csv.reader(f))
for k, i in enumerate(draw):
    mid, smi = lib[i]["mol_id"], lib[i]["smiles"]
    if mid in done: continue
    if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
        print("time guard reached; re-run to continue"); break
    cached = os.path.exists(os.path.join(dft, f"{mid}.json"))
    row = hedf_core.evaluate(mid, smi, dft); row = {"draw_order": k, **{kk: ("" if v is None else v) for kk, v in row.items()}}
    new = keys is None
    if new: keys = list(row.keys())
    if str(row.get("status", "")).startswith("ok") and not set(row) <= set(keys):
        keys = keys + [x for x in row if x not in keys]      # widen header if the first row was a failure
        rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        new = False
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new: w.writeheader()
        w.writerow(row)
    done.append(mid)
    print(f"[random] {len(done):3d}/{a.n} {mid} {row.get('status')}{' (cached)' if cached else ''}", flush=True)
print(f"done: {len(done)} of {a.n} sampled molecules -> {path}")
