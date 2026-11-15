"""10_exhaustive.py - evaluate a whole library with protocol v1, split into shards for parallel accounts.

The library is put in one fixed random order (seed 2026); molecule j of that order goes to shard j mod N.
Each shard is therefore itself a uniform random sample of the library, and so is any completed prefix of
a shard: partial results are unbiased and usable before the campaign ends. Both parent scaffolds (and any
--first ids) are placed at the head of shard 0.

Molecules already computed (dft/<mol_id>.json, from any earlier session or shard) are reused.
Output: <out>/exhaustive_<scaffold>_shard<k>of<N>.csv, one row per molecule in evaluation order. Resumable.
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hedf_core

ap = argparse.ArgumentParser()
ap.add_argument("--library", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshards", type=int, default=4)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--max-hours", dest="max_hours", type=float, default=0)
ap.add_argument("--list", action="store_true", help="print shard sizes and exit")
a = ap.parse_args()

lib = list(csv.DictReader(open(a.library)))
scaf = os.path.basename(a.library).replace("library_", "").replace(".csv", "")
parents = [i for i, r in enumerate(lib) if r.get("substituents") == "parent"]
rest = [i for i in range(len(lib)) if i not in parents]
order = parents + [rest[i] for i in np.random.default_rng(a.seed).permutation(len(rest))]
# parents go to shard 0; the permuted remainder is dealt round-robin
shards = {k: [] for k in range(a.nshards)}
shards[0] += parents
for j, i in enumerate(order[len(parents):]): shards[j % a.nshards].append(i)
if a.list:
    for k, v in shards.items(): print(f"shard {k}: {len(v)} molecules")
    sys.exit()

mine = shards[a.shard]
path = os.path.join(a.out, f"exhaustive_{scaf}_shard{a.shard}of{a.nshards}.csv"); dft = os.path.join(a.out, "dft")
os.makedirs(dft, exist_ok=True)
done = [r["mol_id"] for r in csv.DictReader(open(path))] if os.path.exists(path) else []
keys = next(csv.reader(open(path))) if done else None
t0 = time.time()
for k, i in enumerate(mine):
    mid, smi = lib[i]["mol_id"], lib[i]["smiles"]
    if mid in done: continue
    if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
        print("time guard reached; commit again with this notebook's output attached to continue"); break
    cached = os.path.exists(os.path.join(dft, f"{mid}.json"))
    row = hedf_core.evaluate(mid, smi, dft)
    row = {"shard": a.shard, "shard_order": k, "scaffold": lib[i]["scaffold"],
           **{kk: ("" if v is None else v) for kk, v in row.items()}}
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
    el = (time.time() - t0) / 3600
    print(f"[shard {a.shard}] {len(done):4d}/{len(mine)} {mid} {row.get('status')}{' (cached)' if cached else ''}"
          f"  {el:.2f} h", flush=True)
print(f"shard {a.shard}: {len(done)} of {len(mine)} molecules done -> {path}")
