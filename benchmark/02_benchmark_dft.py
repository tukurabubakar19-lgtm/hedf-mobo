"""02_benchmark_dft.py — DFT protocol for the benchmark set (Step 4).

Runs on Google Colab (T4 GPU via gpu4pyscf) or CPU (pyscf). Resumable: each molecule
writes results/<id>.json when finished; finished molecules are skipped on restart.

Per molecule:
  1. RDKit ETKDG conformers (n_conf) -> MMFF minimise -> GFN2-xTB (tblite) single points;
     the lowest-xTB conformer is kept.
  2. B3LYP-D3(BJ)/6-31G(d), density fitting: geometry optimisation (geomeTRIC).
  3. DFT Hessian at the same level -> frequencies, ZPE, H(298.15 K) correction.
     Analytic Hessian first; if it fails (GPU out of memory, missing feature) the GPU
     memory pool is freed and a central finite-difference Hessian is built from
     analytic gradients (6N gradient calls).
  4. Single point at SP_XC/SP_BASIS (default M06-2X/def2-TZVP); its density matrix is
     saved (results/<id>_dm_sp.npy) for the later 0.001 au surface / ESP analysis,
     so the SCF never has to be repeated.

Usage (Colab):
  !pip -q install pyscf geometric rdkit pyscf-dispersion tblite gpu4pyscf-cuda12x
  !python 02_benchmark_dft.py --csv benchmark_hydrocarbons.csv --out /content/drive/MyDrive/hedf/bench
Options: --only F05,C01   --force-fd   --sp-xc wb97x-d3bj   --no-sp   --cpu
"""
import argparse, csv, json, os, sys, time, traceback
import numpy as np

HARTREE2KJ = 2625.499639

# ---------------------------------------------------------------- backend
def detect_gpu(force_cpu=False):
    if force_cpu:
        return False
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        import gpu4pyscf  # noqa: F401
        return True
    except Exception:
        return False

def free_gpu_memory():
    try:
        import cupy, gc
        gc.collect()
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass

def to_numpy(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)

# ---------------------------------------------------------------- step 1: conformers
def best_conformer(smiles, n_conf=20, seed=42):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3(); params.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params))
    if not cids:
        raise RuntimeError("ETKDG embedding failed")
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    best, e_best = None, np.inf
    try:
        from tblite.interface import Calculator
        for cid in cids:
            xyz = mol.GetConformer(cid).GetPositions() / 0.529177210903  # Å -> Bohr
            calc = Calculator("GFN2-xTB", nums, xyz); calc.set("verbosity", 0)
            e = calc.singlepoint().get("energy")
            if e < e_best:
                best, e_best = cid, e
        ranker = "GFN2-xTB"
    except ImportError:
        props = AllChem.MMFFGetMoleculeProperties(mol)
        for cid in cids:
            e = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid).CalcEnergy()
            if e < e_best:
                best, e_best = cid, e
        ranker = "MMFF"
    xyz = mol.GetConformer(best).GetPositions()
    return symbols, xyz, ranker, len(cids)

# ---------------------------------------------------------------- DFT helpers
def build_mol(symbols, xyz_ang, basis):
    from pyscf import gto
    atom = [(s, tuple(c)) for s, c in zip(symbols, xyz_ang)]
    return gto.M(atom=atom, basis=basis, unit="Angstrom", verbose=0, max_memory=12000)

def make_mf(mol, xc, disp, use_gpu, grids=3):
    from pyscf import dft
    mf = dft.RKS(mol).density_fit()
    mf.xc = xc
    if disp:
        mf.disp = disp
    mf.grids.level = grids
    mf.conv_tol = 1e-10
    if use_gpu:
        mf = mf.to_gpu()
    return mf

def fd_hessian(mf_template_fn, mol, step=5e-3):
    """Central finite-difference Hessian (Hartree/Bohr^2) from analytic gradients."""
    coords = mol.atom_coords(unit="Bohr").copy()
    n = mol.natm
    H = np.zeros((3 * n, 3 * n))
    dm_guess = None
    for i in range(n):
        for k in range(3):
            g = []
            for sgn in (+1, -1):
                c = coords.copy(); c[i, k] += sgn * step
                m = mol.set_geom_(c, unit="Bohr", inplace=False)
                mf = mf_template_fn(m)
                mf.kernel(dm0=dm_guess)
                if not mf.converged:
                    raise RuntimeError(f"SCF not converged in FD displacement {i},{k}")
                dm_guess = mf.make_rdm1()
                g.append(to_numpy(mf.nuc_grad_method().kernel()).ravel())
                del mf; free_gpu_memory()
            H[3 * i + k] = (g[0] - g[1]) / (2 * step)
    H = 0.5 * (H + H.T)
    return H.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)  # pyscf layout (natm, natm, 3, 3)

def thermo_from_hessian(mf, hess, T=298.15, P=101325.0):
    from pyscf.hessian import thermo
    freq = thermo.harmonic_analysis(mf.mol, hess)
    t = thermo.thermo(mf, freq["freq_au"], T, P)
    wn = np.asarray(freq["freq_wavenumber"])
    n_imag = int(np.sum(np.iscomplex(wn) & (np.abs(np.imag(wn)) > 1e-6))) if np.iscomplexobj(wn) else int(np.sum(wn < 0))
    real = np.real(wn)
    return {
        "zpe_Eh": float(t["ZPE"][0]),
        "H_corr_Eh": float(t["H_tot"][0] - t["E0"][0]),   # thermal correction to enthalpy incl. ZPE
        "G_corr_Eh": float(t["G_tot"][0] - t["E0"][0]),
        "n_imag": n_imag,
        "lowest_freq_cm1": float(np.min(real)),
        "freqs_cm1": [round(float(x), 2) for x in real],
    }

# ---------------------------------------------------------------- one molecule
def run_one(row, args, use_gpu):
    rec = {"id": row["id"], "name": row["name"], "smiles": row["smiles"],
           "backend": "gpu4pyscf" if use_gpu else "pyscf-cpu",
           "opt_level": f"{args.xc}-{args.disp}/{args.basis}/DF",
           "sp_level": None if args.no_sp else f"{args.sp_xc}/{args.sp_basis}/DF",
           "timings_s": {}}
    t0 = time.time()
    symbols, xyz, ranker, nconf = best_conformer(row["smiles"], args.n_conf)
    rec.update(conformer_ranker=ranker, n_conformers=nconf)
    rec["timings_s"]["conformers"] = round(time.time() - t0, 1)

    # --- optimisation
    from pyscf.geomopt.geometric_solver import optimize
    t0 = time.time()
    mol = build_mol(symbols, xyz, args.basis)
    mf = make_mf(mol, args.xc, args.disp, use_gpu)
    mf.kernel()
    mol_eq = optimize(mf, maxsteps=args.maxsteps)
    rec["timings_s"]["opt"] = round(time.time() - t0, 1)
    xyz_eq = mol_eq.atom_coords(unit="Angstrom")
    rec["xyz_ang"] = [[s] + [round(float(v), 6) for v in c] for s, c in zip(symbols, xyz_eq)]

    mf = make_mf(mol_eq, args.xc, args.disp, use_gpu); mf.kernel()
    rec["E_opt_Eh"] = float(mf.e_tot)
    gnorm = float(np.linalg.norm(to_numpy(mf.nuc_grad_method().kernel())))
    rec["grad_norm_final"] = gnorm

    # --- Hessian with fallback
    t0 = time.time(); method = None
    if not args.force_fd:
        try:
            free_gpu_memory()
            hess = to_numpy(mf.Hessian().kernel())
            method = "analytic"
        except Exception as e:  # cupy OutOfMemoryError, MemoryError, NotImplementedError ...
            rec["hessian_analytic_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            free_gpu_memory()
    if method is None:
        hess = fd_hessian(lambda m: make_mf(m, args.xc, args.disp, use_gpu), mol_eq, step=args.fd_step)
        method = f"finite-difference (central, {args.fd_step} Bohr)"
    rec["hessian_method"] = method
    rec["timings_s"]["hessian"] = round(time.time() - t0, 1)
    rec.update(thermo_from_hessian(mf, hess))
    np.save(os.path.join(args.out, f"{row['id']}_hess.npy"), hess)
    del mf; free_gpu_memory()

    # --- single point
    if not args.no_sp:
        t0 = time.time()
        mol_sp = build_mol(symbols, xyz_eq, args.sp_basis)
        mf_sp = make_mf(mol_sp, args.sp_xc, None, use_gpu)
        mf_sp.kernel()
        rec["E_sp_Eh"] = float(mf_sp.e_tot); rec["sp_converged"] = bool(mf_sp.converged)
        np.save(os.path.join(args.out, f"{row['id']}_dm_sp.npy"), to_numpy(mf_sp.make_rdm1()))
        rec["timings_s"]["sp"] = round(time.time() - t0, 1)
        del mf_sp; free_gpu_memory()

    # H(298) = E_elec + H_corr  (E_elec from SP if available, thermal terms from opt level)
    e_el = rec.get("E_sp_Eh", rec["E_opt_Eh"])
    rec["H298_Eh"] = e_el + rec["H_corr_Eh"]
    return rec

# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmark_hydrocarbons.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="")
    ap.add_argument("--xc", default="b3lyp"); ap.add_argument("--disp", default="d3bj")
    ap.add_argument("--basis", default="6-31g*")
    ap.add_argument("--sp-xc", dest="sp_xc", default="m062x")
    ap.add_argument("--sp-basis", dest="sp_basis", default="def2-tzvp")
    ap.add_argument("--no-sp", dest="no_sp", action="store_true")
    ap.add_argument("--force-fd", dest="force_fd", action="store_true")
    ap.add_argument("--fd-step", dest="fd_step", type=float, default=5e-3)
    ap.add_argument("--n-conf", dest="n_conf", type=int, default=20)
    ap.add_argument("--maxsteps", type=int, default=100)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-hours", dest="max_hours", type=float, default=0, help="stop starting new molecules after this many hours (0 = no limit)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    use_gpu = detect_gpu(args.cpu)
    print(f"backend: {'GPU (gpu4pyscf)' if use_gpu else 'CPU (pyscf)'}", flush=True)

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if args.only:
        keep = set(args.only.split(",")); rows = [r for r in rows if r["id"] in keep]
    rows.sort(key=lambda r: len(r["smiles"]))  # small molecules first

    t_start = time.time()
    for row in rows:
        if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
            print(f"time guard: {args.max_hours} h reached, stopping cleanly (re-run to continue)"); break
        path = os.path.join(args.out, f"{row['id']}.json")
        if os.path.exists(path):
            print(f"skip {row['id']} (done)"); continue
        print(f"run  {row['id']} {row['name']} ...", flush=True)
        t0 = time.time()
        try:
            rec = run_one(row, args, use_gpu)
            rec["wall_s"] = round(time.time() - t0, 1)
            json.dump(rec, open(path, "w"), indent=1)
            print(f"     done in {rec['wall_s']} s | Hessian: {rec['hessian_method']} | n_imag={rec['n_imag']}", flush=True)
        except Exception:
            err = traceback.format_exc()
            open(os.path.join(args.out, f"{row['id']}.error.txt"), "w").write(err)
            print(f"     FAILED: {err.splitlines()[-1]}", flush=True)
            free_gpu_memory()

    # summary table
    recs = [json.load(open(os.path.join(args.out, f))) for f in sorted(os.listdir(args.out))
            if f.endswith(".json")]
    keys = ["id", "name", "E_opt_Eh", "E_sp_Eh", "zpe_Eh", "H_corr_Eh", "H298_Eh", "n_imag",
            "lowest_freq_cm1", "hessian_method", "wall_s"]
    with open(os.path.join(args.out, "benchmark_dft_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in recs: w.writerow(r)
    print(f"summary: {len(recs)} molecules -> benchmark_dft_summary.csv")

if __name__ == "__main__":
    main()
