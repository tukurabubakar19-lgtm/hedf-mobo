"""02_xtb_screen.py — conformer search + GFN2-xTB optimisation for a whole library (CPU, parallel).

For each molecule: ETKDG (n_conf) -> MMFF -> the n_xtb lowest MMFF conformers are optimised with
GFN2-xTB (tblite energy+gradient, L-BFGS) -> lowest-energy structure kept. Stereo is re-checked
from the final 3D structure; molecules whose stereo changes or that cannot be embedded are flagged.

Outputs in --out (resumable; finished mol_ids are skipped):
  part_XXXX.csv  mol_id, smiles, status, E_xtb_Eh, gap_eV, n_conf_embedded, stereo_ok, t_s
  part_XXXX.xyz  multi-XYZ of the final geometries (comment line = mol_id)
  xtb_<scaffold>.csv  merged table (written at the end)

Usage:  python 02_xtb_screen.py --library library_JP10.csv --out xtb_JP10 --workers 4
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, csv, glob, time
from multiprocessing import Pool
import numpy as np

BOHR = 0.529177210903
EV = 27.211386

def xtb_opt(nums, xyz_ang, maxiter=400, gtol=5e-4):
    from tblite.interface import Calculator
    from scipy.optimize import minimize
    x0 = (np.asarray(xyz_ang) / BOHR).ravel()
    calc = Calculator("GFN2-xTB", nums, x0.reshape(-1, 3)); calc.set("verbosity", 0)
    def fg(x):
        calc.update(x.reshape(-1, 3)); r = calc.singlepoint()
        return r.get("energy"), r.get("gradient").ravel()
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": gtol})
    calc.update(res.x.reshape(-1, 3)); r = calc.singlepoint()
    eps, occ = r.get("orbital-energies"), r.get("orbital-occupations")
    homo = eps[occ > 1e-3].max(); lumo = eps[occ <= 1e-3].min()
    return float(r.get("energy")), float((lumo - homo) * EV), res.x.reshape(-1, 3) * BOHR, bool(res.success)

def run_one(args):
    mol_id, smiles, n_conf, n_xtb = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    rec = {"mol_id": mol_id, "smiles": smiles, "status": "ok", "E_xtb_Eh": None, "gap_eV": None,
           "n_conf_embedded": 0, "stereo_ok": None, "t_s": None}
    try:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        p = AllChem.ETKDGv3(); p.randomSeed = 0xF00D; p.maxIterations = 500
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=p))
        if not cids:
            p.useRandomCoords = True
            cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(2, n_conf // 2), params=p))
        rec["n_conf_embedded"] = len(cids)
        if not cids:
            rec["status"] = "embed_failed"; return rec, None
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
        order = sorted(range(len(cids)), key=lambda k: res[k][1])[:n_xtb]
        nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
        best = None
        for k in order:
            e, gap, xyz, conv = xtb_opt(nums, mol.GetConformer(cids[k]).GetPositions())
            if best is None or e < best[0]:
                best = (e, gap, xyz, conv)
        e, gap, xyz, conv = best
        rec.update(E_xtb_Eh=e, gap_eV=round(gap, 3))
        if not conv:
            rec["status"] = "xtb_not_converged"
        # stereo check from final geometry
        m2 = Chem.Mol(mol); m2.RemoveAllConformers()
        conf = Chem.Conformer(m2.GetNumAtoms())
        for i, c in enumerate(xyz):
            conf.SetAtomPosition(i, c.tolist())
        m2.AddConformer(conf, assignId=True)
        Chem.AssignStereochemistryFrom3D(m2)
        rec["stereo_ok"] = Chem.MolToSmiles(Chem.RemoveHs(m2)) == Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
        if not rec["stereo_ok"]:
            rec["status"] = "stereo_changed"
        sym = [a.GetSymbol() for a in mol.GetAtoms()]
        xyz_block = f"{len(sym)}\n{mol_id} E_xtb={e:.8f}\n" + "".join(
            f"{s} {x:.6f} {y:.6f} {z:.6f}\n" for s, (x, y, z) in zip(sym, xyz))
        return rec, xyz_block
    except Exception as ex:
        rec["status"] = f"error: {type(ex).__name__}: {str(ex)[:80]}"
        return rec, None
    finally:
        rec["t_s"] = round(time.time() - t0, 2)

COLS = ["mol_id", "smiles", "status", "E_xtb_Eh", "gap_eV", "n_conf_embedded", "stereo_ok", "t_s"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-conf", type=int, default=10)
    ap.add_argument("--n-xtb", type=int, default=2, help="lowest MMFF conformers optimised with xTB")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0, help="only the first N molecules (testing)")
    ap.add_argument("--max-hours", type=float, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lib = list(csv.DictReader(open(args.library)))
    if args.limit:
        lib = lib[:args.limit]
    done = set()
    for f in glob.glob(os.path.join(args.out, "part_*.csv")):
        done |= {r["mol_id"] for r in csv.DictReader(open(f))}
    todo = [r for r in lib if r["mol_id"] not in done]
    print(f"{len(lib)} in library, {len(done)} done, {len(todo)} to run on {args.workers} workers", flush=True)
    part = len(glob.glob(os.path.join(args.out, "part_*.csv")))
    t_start = time.time()
    with Pool(args.workers) as pool:
        for s in range(0, len(todo), args.chunk):
            if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
                print("time guard reached; re-run to continue"); break
            batch = todo[s:s + args.chunk]
            out = pool.map(run_one, [(r["mol_id"], r["smiles"], args.n_conf, args.n_xtb) for r in batch], chunksize=4)
            stem = os.path.join(args.out, f"part_{part:04d}")
            with open(stem + ".xyz", "w") as fx:
                fx.write("".join(x for _, x in out if x))
            with open(stem + ".csv", "w", newline="") as fc:   # csv last = chunk complete
                w = csv.DictWriter(fc, fieldnames=COLS); w.writeheader(); w.writerows(r for r, _ in out)
            part += 1
            n_ok = sum(r["status"] == "ok" for r, _ in out)
            el = time.time() - t_start; rate = (s + len(batch)) / el
            print(f"  chunk {part}: {n_ok}/{len(batch)} ok | {s + len(batch)}/{len(todo)} | "
                  f"{rate * 3600:.0f} mol/h | ETA {(len(todo) - s - len(batch)) / rate / 3600:.1f} h", flush=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.out, "part_*.csv"))):
        rows += list(csv.DictReader(open(f)))
    scaf = os.path.basename(args.library).replace("library_", "").replace(".csv", "")
    with open(os.path.join(args.out, f"xtb_{scaf}.csv"), "w", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print("status counts:", dict(Counter(r["status"].split(":")[0] for r in rows)))

if __name__ == "__main__":
    main()
