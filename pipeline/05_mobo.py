"""05_mobo.py — QC-guided multi-objective Bayesian optimisation over a scaffold library.

Objectives (all maximised):
  f1  NHOC_v (MJ/L)           volumetric net heat of combustion
  f2  NHOC_m (MJ/kg)          gravimetric net heat of combustion
  f3  -strain per carbon      (kJ/mol per C; higher = less strained = more stable)
Surrogate : one GP per objective, Tanimoto kernel on Morgan fingerprints (r=2, 2048 bits, chirality on).
Acquisition: qLogNEHVI (BoTorch), exhaustive over the remaining library (discrete pool), batch q.
Reference point: computed values of the parent scaffold (JP-10 for Paper 1), shifted down by
  ref_margin × (objective std of the seed set) so the acquisition is informative early on.
  Hypervolume is ALSO logged with the exact parent reference (the number reported in the paper).
Strategies: --strategy mobo | random | scalarized (equal-weight, normalised, single-objective EI).

State lives in --out and is fully resumable:
  props_<scaffold>.csv        one row per evaluated molecule (hedf_core.evaluate)
  mobo_<scaffold>_<strategy>_seed<k>.csv   iteration log (Paper figure F3)
  dft/<mol_id>.json           raw results per molecule

Usage (Kaggle GPU):
  python 05_mobo.py --library library_JP10.csv --out runs/JP10 --strategy mobo --seed 0 \
                    --n-init 24 --q 5 --budget 300 --max-hours 11
  --mock : replaces DFT by a fast analytic stand-in (testing the loop only; never for results).
"""
import argparse, csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OBJ = ["NHOC_v_MJL", "NHOC_m_MJkg", "neg_strain_per_C"]

# ------------------------------------------------------------------ fingerprints
def fingerprints(smiles, nbits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits, includeChirality=True)
    X = np.zeros((len(smiles), nbits), dtype=np.float32)
    for i, s in enumerate(smiles):
        X[i] = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))
    return X

def maxmin_indices(X, n, seed, first=0, start=None):
    """MaxMin diversity pick on Tanimoto distance, starting from index `first` (the parent).
    `start`: indices already chosen (used by the stratified seed set)."""
    rng = np.random.default_rng(seed)
    chosen = [first] + [int(i) for i in (start or []) if int(i) != first]
    if n > 1 and len(chosen) == 1:
        chosen.append(int(rng.integers(1, len(X))))
    def tanimoto_to(i):
        inter = X @ X[i]; return inter / (X.sum(1) + X[i].sum() - inter + 1e-9)
    sim = np.max(np.stack([tanimoto_to(i) for i in chosen]), 0)
    while len(chosen) < n:
        sim[chosen] = 2.0
        j = int(np.argmin(sim)); chosen.append(j); sim = np.maximum(sim, tanimoto_to(j))
    return chosen

def stratified_indices(substituents, X, n, seed):
    """Seed set that contains every modification type at least once (one random library member per
    type), filled up to n by MaxMin diversity. Index 0 (the parent) is always first."""
    rng = np.random.default_rng(seed)
    toks = [set(t.split("@")[0] for t in s.split(";")) for s in substituents]
    types = sorted(set().union(*toks[1:]))
    picked = []
    for t in types:
        cand = [i for i in range(1, len(toks)) if t in toks[i] and i not in picked]
        picked.append(int(rng.choice(cand)))
    return maxmin_indices(X, max(n, len(picked) + 1), seed, first=0, start=picked)[:max(n, len(picked) + 1)]

# ------------------------------------------------------------------ surrogate
def make_models(Xtr, Ytr):
    import torch
    from gpytorch.kernels import Kernel, ScaleKernel
    from botorch.models import SingleTaskGP, ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import SumMarginalLogLikelihood

    class Tanimoto(Kernel):
        has_lengthscale = False
        def forward(self, x1, x2, diag=False, **kw):
            if diag:
                return torch.ones(x1.shape[:-1], dtype=x1.dtype, device=x1.device)
            inter = x1 @ x2.transpose(-2, -1)
            n1 = (x1 * x1).sum(-1, keepdim=True); n2 = (x2 * x2).sum(-1, keepdim=True)
            return inter / (n1 + n2.transpose(-2, -1) - inter).clamp_min(1e-8)

    models = []
    for k in range(Ytr.shape[1]):
        gp = SingleTaskGP(Xtr, Ytr[:, k:k + 1], covar_module=ScaleKernel(Tanimoto()),
                          outcome_transform=Standardize(m=1))
        models.append(gp)
    model = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    return model

def hypervolume(Y, ref):
    import torch
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    from botorch.utils.multi_objective.pareto import is_non_dominated
    Y = torch.as_tensor(Y, dtype=torch.double); ref = torch.as_tensor(ref, dtype=torch.double)
    Y = Y[(Y > ref).all(-1)]
    if len(Y) == 0:
        return 0.0
    return float(Hypervolume(ref).compute(Y[is_non_dominated(Y)]))

def select_batch(strategy, Xtr, Ytr, Xpool, q, ref, seed):
    import torch
    torch.manual_seed(seed)
    if strategy == "random":
        return list(np.random.default_rng(seed).choice(len(Xpool), size=min(q, len(Xpool)), replace=False)), [None] * q
    model = make_models(Xtr, Ytr)
    from botorch.optim import optimize_acqf_discrete
    if strategy == "mobo":
        from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
        acq = qLogNoisyExpectedHypervolumeImprovement(model=model, ref_point=ref.tolist(), X_baseline=Xtr,
                                                      prune_baseline=True)
    else:  # scalarized: equal weights on standardised objectives, qLogNEI
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        mu, sd = Ytr.mean(0), Ytr.std(0).clamp_min(1e-9)
        obj = GenericMCObjective(lambda Z, X=None: ((Z - mu) / sd).mean(-1))
        acq = qLogNoisyExpectedImprovement(model=model, X_baseline=Xtr, objective=obj)
    cand, vals = optimize_acqf_discrete(acq, q=q, choices=Xpool, max_batch_size=512, unique=True)
    # map candidates back to pool indices
    idx = []
    for c in cand:
        hit = torch.nonzero((Xpool == c).all(-1)).flatten()
        idx.append(int(next(h for h in hit.tolist() if h not in idx)))
    return idx, [float(v) for v in vals]

# ------------------------------------------------------------------ objective evaluation
def mock_evaluate(mol_id, smiles, outdir):
    """Analytic stand-in for testing the loop (NOT physical)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    m = Chem.MolFromSmiles(smiles)
    nC = m.GetNumAtoms(); r = rdMolDescriptors.CalcNumRings(m); n3 = sum(len(x) == 3 for x in m.GetRingInfo().AtomRings())
    M = Descriptors.MolWt(m); rho = 0.80 + 0.035 * r - 0.004 * (nC - 10)
    nm = 42.2 + 0.45 * n3 - 0.05 * (nC - 10); s = 3 + 6 * r / nC * 3 + 9 * n3 / nC * 3
    return {"mol_id": mol_id, "smiles": smiles, "status": "ok", "NHOC_m_MJkg": nm, "density_gcm3": rho,
            "NHOC_v_MJL": nm * rho, "strain_per_C_kJmol": s, "n_carbons": nC, "M_gmol": M, "method": "MOCK"}

def objectives(row):
    return [float(row["NHOC_v_MJL"]), float(row["NHOC_m_MJkg"]), -float(row["strain_per_C_kJmol"])]

# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strategy", choices=["mobo", "random", "scalarized"], default="mobo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-init", type=int, default=24)
    ap.add_argument("--q", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300, help="total objective evaluations incl. seeds")
    ap.add_argument("--ref-margin", type=float, default=0.25)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--seed-mode", dest="seed_mode", choices=["maxmin", "stratified"], default="maxmin",
                    help="stratified: every modification type appears at least once in the seed set")
    args = ap.parse_args()
    import torch
    torch.set_default_dtype(torch.double)
    os.makedirs(args.out, exist_ok=True)
    scaf = os.path.basename(args.library).replace("library_", "").replace(".csv", "")
    lib = list(csv.DictReader(open(args.library)))
    ids = [r["mol_id"] for r in lib]; smi = [r["smiles"] for r in lib]
    Xnp = fingerprints(smi)
    X = torch.as_tensor(Xnp, dtype=torch.double)
    if args.mock:
        evaluate = mock_evaluate; dft_dir = os.path.join(args.out, "mock")
    else:
        import hedf_core
        evaluate = hedf_core.evaluate; dft_dir = os.path.join(args.out, "dft")
    tag = f"{scaf}_{args.strategy}_seed{args.seed}" + ("_MOCK" if args.mock else "")
    props_path = os.path.join(args.out, f"props_{scaf}{'_MOCK' if args.mock else ''}.csv")
    log_path = os.path.join(args.out, f"mobo_{tag}.csv")
    props = {r["mol_id"]: r for r in csv.DictReader(open(props_path))} if os.path.exists(props_path) else {}
    log = list(csv.DictReader(open(log_path))) if os.path.exists(log_path) else []
    idset = set(ids)
    run_ids = [r["mol_id"] for r in log]                 # molecules belonging to THIS run (order matters)
    retired = [x for x in run_ids if x not in idset]     # e.g. mirror-image duplicates removed in library v2
    if retired:
        print(f"{len(retired)} logged molecules are not in this library version (kept in the log, not used for training)")
    t_start = time.time()

    def record(mid, it, acq_val, ref_exact, ref_acq):
        row = props.get(mid)
        if row is None:
            k = ids.index(mid); row = evaluate(mid, smi[k], dft_dir)
            row = {kk: ("" if vv is None else vv) for kk, vv in row.items()}
            props[mid] = row
            write = not os.path.exists(props_path)
            keys = list(row.keys())
            if not write:
                with open(props_path) as f:
                    keys = next(csv.reader(f))
            with open(props_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                if write: w.writeheader()
                w.writerow(row)
        ok = str(row.get("status", "")).startswith("ok")
        run_ids.append(mid)
        good = [props[m] for m in run_ids if str(props[m].get("status", "")).startswith("ok")]
        Y = np.array([objectives(r) for r in good]) if good else np.zeros((0, 3))
        entry = {"iteration": it, "mol_id": mid, "smiles": row["smiles"], "status": row.get("status"),
                 "NHOC_v_MJL": row.get("NHOC_v_MJL") if ok else "", "NHOC_m_MJkg": row.get("NHOC_m_MJkg") if ok else "",
                 "f3": -float(row["strain_per_C_kJmol"]) if ok else "",
                 "hypervolume": hypervolume(Y, ref_exact) if ref_exact is not None and len(Y) else 0.0,
                 "hypervolume_acqref": hypervolume(Y, ref_acq) if ref_acq is not None and len(Y) else 0.0,
                 "acq_value": acq_val, "n_dft_total": len(run_ids), "wall_h": round((time.time() - t_start) / 3600, 3)}
        log.append(entry)
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(entry.keys()))
            if new: w.writeheader()
            w.writerow(entry)
        print(f"[{tag}] it {it:3d} {mid} {row.get('status')}  n={len(run_ids)}  HV={entry['hypervolume']:.4g}", flush=True)

    # ---- seeds: parent first (defines the reference point), then MaxMin-diverse molecules
    if not run_ids:
        if args.seed_mode == "stratified":
            seeds = stratified_indices([r["substituents"] for r in lib], Xnp, args.n_init + 1, args.seed)
        else:
            seeds = maxmin_indices(Xnp, args.n_init + 1, args.seed, first=0)
        json.dump({"seed_mode": args.seed_mode, "seed": args.seed, "seed_ids": [ids[k] for k in seeds]},
                  open(os.path.join(args.out, f"seeds_{tag}.json"), "w"), indent=1)
        for k in seeds:
            if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
                print("time guard during seeding; re-run to continue"); return
            record(ids[k], 0, None, None, None)
    elif len(run_ids) < args.n_init + 1:
        sf = os.path.join(args.out, f"seeds_{tag}.json")
        if os.path.exists(sf):
            for mid in json.load(open(sf))["seed_ids"]:
                if mid not in run_ids and mid in idset:
                    if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
                        print("time guard during seeding; re-run to continue"); return
                    record(mid, 0, None, None, None)

    parent = props[ids[0]]
    if not str(parent.get("status", "")).startswith("ok"):
        raise SystemExit("parent scaffold failed; fix before optimisation")
    ref_exact = np.array(objectives(parent))
    it = max(int(r["iteration"]) for r in log) + 1
    while len(run_ids) < args.budget:
        if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
            print("time guard reached; re-run with the same arguments to continue"); break
        good = [m for m in run_ids if m in idset and str(props[m].get("status", "")).startswith("ok")]
        Ynp = np.array([objectives(props[m]) for m in good])
        Ytr = torch.as_tensor(Ynp, dtype=torch.double)
        Xtr = X[[ids.index(m) for m in good]]
        ref_acq = ref_exact - args.ref_margin * Ynp.std(0, ddof=1)
        done = set(run_ids)
        pool = [k for k in range(len(ids)) if ids[k] not in done]
        if not pool:
            break
        q = min(args.q, args.budget - len(run_ids), len(pool))
        sel, vals = select_batch(args.strategy, Xtr, Ytr, X[pool], q, torch.as_tensor(ref_acq, dtype=torch.double), args.seed * 1000 + it)
        for j, v in zip(sel, vals):
            record(ids[pool[j]], it, v, ref_exact, ref_acq)
        it += 1
    print(f"done: {len(run_ids)} evaluations; log -> {log_path}")

if __name__ == "__main__":
    main()
