"""benchmark_replay.py - retrospective search benchmark on the computed decalin library.

Every molecule's properties are already known (exhaustive DFT campaign), so a search can be replayed
without new calculations: at each round the search "computes" a batch by looking its values up.

Strategies
  random   : exact expectation from the hypergeometric distribution (no simulation needed), plus
             simulated random runs for the metrics that have no closed form (hypervolume, coverage).
  mobo     : three independent GPs with a Tanimoto kernel on chirality-aware Morgan fingerprints
             (plus a cis/trans bit), batch acquisition by qLogNEHVI over the discrete pool, q = 5, with
             JP-10 as the hypervolume reference point (the search is rewarded only for beating JP-10).
             Hypervolume reported as a metric uses the nadir of the pool instead, so it measures the whole front.
Initial designs (all start with both parents added): random, maxmin (Tanimoto diversity), stratified
(every one of the twelve modifications at least once, cis and trans alternating).

Targets
  winners  : molecules that beat JP-10 in all three objectives (NHOC_v, NHOC_m up; strain per C down)
  front    : the true Pareto front of the pool

Run from the repository root:
  python scaffolds/decalin/analysis/benchmark_replay.py --reps 20 --budget 500
  python scaffolds/decalin/analysis/benchmark_replay.py --reps 1 --budget 150 --tag test   (quick check)
Outputs: scaffolds/decalin/analysis/out/replay_<tag>.csv (one row per run x evaluation count)
         scaffolds/decalin/analysis/out/summary_<tag>.csv
"""
import argparse, glob, os, time, warnings
import numpy as np, pandas as pd, torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, DataStructs

RDLogger.DisableLog('rdApp.*'); warnings.filterwarnings('ignore')
torch.set_default_dtype(torch.float64)

ROOT = 'scaffolds/decalin/'          # overridden by --root
JP10 = (39.91, 42.24, 9.62)          # NHOC_v (MJ/L), NHOC_m (MJ/kg), strain per C (kJ/mol)
OBJ = ['NHOC_v_MJL', 'NHOC_m_MJkg', 'strain_per_C_kJmol']
SIGN = np.array([1.0, 1.0, -1.0])     # all objectives as maximisation


def cls(s):
    if s == 'parent': return 'parent'
    if any(k in s for k in ['cyclopropyl', 'spiro-cyclopropane', 'fused-cyclopropane']): return '3'
    if any(k in s for k in ['cyclobutyl', 'spiro-cyclobutane']): return '4'
    if 'cyclopentyl' in s: return 'cp'
    return 'ac'


def load():
    lib = pd.read_csv(ROOT + 'library/library_DEC.csv').set_index('mol_id')
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(ROOT + 'runs/exhaustive_DEC_shard*of4.csv'))])
    x = x[x.status == 'ok'].drop_duplicates('mol_id').reset_index(drop=True)
    x['sub'] = x.mol_id.map(lib.substituents)
    x['cls'] = x['sub'].apply(cls)
    x['mods'] = x['sub'].apply(lambda s: set() if s == 'parent' else {t.split('@')[0] for t in s.split(';')})
    Y = x[OBJ].values * SIGN
    ref = np.array(JP10) * SIGN
    x['winner'] = (Y > ref).all(1)
    return x, Y


def fingerprints(smiles, scaffold):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    X = np.zeros((len(fps), 2049))
    for i, f in enumerate(fps):
        a = np.zeros(2048); DataStructs.ConvertToNumpyArray(f, a); X[i, :2048] = a
    X[:, 2048] = (np.asarray(scaffold) == 'DECC').astype(float)
    return X, fps


def pareto_mask(Y):
    m = np.ones(len(Y), bool)
    for i in range(len(Y)):
        if m[i]:
            dom = (Y >= Y[i]).all(1) & (Y > Y[i]).any(1)
            if dom.any(): m[i] = False
    return m


def hypervolume(Y, ref):
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    P = Y[pareto_mask(Y)]
    P = P[(P > ref).all(1)]
    return 0.0 if len(P) == 0 else Hypervolume(torch.tensor(ref)).compute(torch.tensor(P))


# ---------------- initial designs
def init_random(rng, pool, n):
    return list(rng.choice(pool, n, replace=False))


def init_maxmin(rng, pool, n, fps):
    sel = [int(rng.choice(pool))]
    dmin = np.ones(len(fps))
    while len(sel) < n:
        s = DataStructs.BulkTanimotoSimilarity(fps[sel[-1]], [fps[i] for i in pool])
        dmin[pool] = np.minimum(dmin[pool], 1 - np.array(s))
        dmin[sel] = -1
        sel.append(int(pool[np.argmax(dmin[pool])]))
    return sel


def init_stratified(rng, pool, n, df):
    """Every one of the twelve modifications at least once, cis and trans alternating; the rest random
    with cis/trans in proportion to the pool."""
    sel, scaf = [], ['DECC', 'DECT']
    mods = sorted(set().union(*df.mods.iloc[pool])); rng.shuffle(mods)
    for i, m in enumerate(mods):
        cand = [j for j in pool if m in df.mods.iat[j] and j not in sel and df.scaffold.iat[j] == scaf[i % 2]]
        if not cand: cand = [j for j in pool if m in df.mods.iat[j] and j not in sel]
        sel.append(int(rng.choice(cand)))
    rest = np.setdiff1d(pool, sel)
    sel += [int(i) for i in rng.choice(rest, n - len(sel), replace=False)]
    return sel


# ---------------- surrogate + acquisition
from gpytorch.kernels import Kernel


class TanimotoKernel(Kernel):
    """k(x, y) = <x, y> / (|x|^2 + |y|^2 - <x, y>) for binary fingerprints (no lengthscale)."""
    has_lengthscale = False

    def forward(self, x1, x2, diag=False, **params):
        if diag:
            return torch.ones(x1.shape[:-1], dtype=x1.dtype, device=x1.device)
        xy = x1 @ x2.transpose(-2, -1)
        n1 = (x1 * x1).sum(-1, keepdim=True); n2 = (x2 * x2).sum(-1, keepdim=True)
        return xy / (n1 + n2.transpose(-2, -1) - xy).clamp_min(1e-9)


def fit_models(Xtr, Ytr):
    from botorch.models import SingleTaskGP, ModelListGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import SumMarginalLogLikelihood
    from gpytorch.kernels import ScaleKernel
    ms = [SingleTaskGP(Xtr, Ytr[:, j:j + 1], covar_module=ScaleKernel(TanimotoKernel()),
                       outcome_transform=Standardize(1)) for j in range(Ytr.shape[1])]
    model = ModelListGP(*ms)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    return model


def select_batch(model, Xtr, Xcand, ref, q, prefilter=256, mc=64):
    """Batch selection by qLogNEHVI. To keep a 2,500-molecule pool affordable on CPU, every candidate is
    first scored on its own (q = 1); the q-batch is then built greedily from the best `prefilter` of them."""
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.sampling import SobolQMCNormalSampler
    from botorch.optim import optimize_acqf_discrete
    acq = qLogNoisyExpectedHypervolumeImprovement(model=model, ref_point=torch.tensor(ref).tolist(),
                                                   X_baseline=Xtr, prune_baseline=True,
                                                   sampler=SobolQMCNormalSampler(torch.Size([mc])))
    if len(Xcand) > prefilter:
        with torch.no_grad():
            v = torch.cat([acq(Xcand[i:i + 256].unsqueeze(1)) for i in range(0, len(Xcand), 256)])
        Xcand = Xcand[torch.topk(v, prefilter).indices]
    cand, _ = optimize_acqf_discrete(acq, q=q, choices=Xcand, max_batch_size=256, unique=True)
    return cand


def run_mobo(df, X, Y, fps, design, seed, n_init, q, budget, ref, parents):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)   # reproducible GP fits and MC samples
    pool = np.setdiff1d(np.arange(len(df)), parents)
    f = {'random': lambda: init_random(rng, pool, n_init),
         'maxmin': lambda: init_maxmin(rng, pool, n_init, fps),
         'stratified': lambda: init_stratified(rng, pool, n_init, df)}[design]
    chosen = list(parents) + [int(i) for i in f()]
    Xt = torch.tensor(X); Yt = torch.tensor(Y)
    mu, sd = Y.mean(0), Y.std(0)
    Yn = torch.tensor((Y - mu) / sd)
    refn = (np.array(JP10) * SIGN - mu) / sd     # acquisition targets the region that beats JP-10
    while len(chosen) < budget:
        rest = np.setdiff1d(np.arange(len(df)), chosen)
        model = fit_models(Xt[chosen], Yn[chosen])
        k = min(q, budget - len(chosen))
        cand = select_batch(model, Xt[chosen], Xt[rest], refn, k)
        for c in cand:
            j = int(rest[torch.where((Xt[rest] == c).all(1))[0][0]])
            chosen.append(j)
    return chosen


def run_random(df, seed, n_init, budget, parents):
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(len(df)), parents)
    return list(parents) + [int(i) for i in rng.permutation(pool)[:budget - len(parents)]]


# ---------------- metrics along a trajectory
def trajectory(order, df, Y, front, ref, hv_true, all_mods, step):
    w = df.winner.values; rows = []
    for n in list(range(step, len(order) + 1, step)) + ([len(order)] if len(order) % step else []):
        s = order[:n]
        seen = set().union(*df.mods.iloc[s])
        rows.append(dict(n=n, winners_found=int(w[s].sum()), front_found=int(front[s].sum()),
                         hv_ratio=hypervolume(Y[s], ref) / hv_true,
                         coverage=len(seen & all_mods) / len(all_mods),
                         best_nhocv=float(df.NHOC_v_MJL.values[s].max())))
    return rows


def hypergeom_expect(N, K, n):
    """Expected number of the K targets found after n random draws from N (no replacement), and P(all K found)."""
    from scipy.stats import hypergeom
    return K * n / N, hypergeom(N, K, n).pmf(K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--budget', type=int, default=500)
    ap.add_argument('--n-init', type=int, default=24)
    ap.add_argument('--q', type=int, default=5)
    ap.add_argument('--step', type=int, default=5)
    ap.add_argument('--designs', default='random,maxmin,stratified')
    ap.add_argument('--tag', default='full')
    ap.add_argument('--root', default='scaffolds/decalin/', help='folder holding library/ and runs/')
    ap.add_argument('--max-hours', type=float, default=11.0, help='do not start a new replicate after this')
    a = ap.parse_args()
    global ROOT; ROOT = a.root if a.root.endswith('/') else a.root + '/'
    t0 = time.time()

    df, Y = load(); X, fps = fingerprints(df.smiles, df.scaffold)
    parents = list(np.where(df.cls.values == 'parent')[0])
    ref = Y.min(0) - 1e-6                                     # nadir of the pool as HV reference
    front = pareto_mask(Y); hv_true = hypervolume(Y, ref)
    all_mods = set().union(*df.mods)
    N, K = len(df), int(df.winner.sum())
    print(f'pool {N} molecules | winners {K} | Pareto front {front.sum()} | modifications {len(all_mods)}')
    out = ROOT + 'analysis/out/'; os.makedirs(out, exist_ok=True)

    rows = []
    for rep in range(a.reps):
        if (time.time() - t0) / 3600 > a.max_hours:
            print(f'stopping before replicate {rep}: time limit reached'); break
        seed = 1000 + rep
        o = run_random(df, seed, a.n_init, a.budget, parents)
        for r in trajectory(o, df, Y, front, ref, hv_true, all_mods, a.step): rows.append(dict(strategy='random', design='-', rep=rep, **r))
        for d in a.designs.split(','):
            t = time.time()
            o = run_mobo(df, X, Y, fps, d, seed, a.n_init, a.q, a.budget, ref, parents)
            tr = trajectory(o, df, Y, front, ref, hv_true, all_mods, a.step)
            for r in tr: rows.append(dict(strategy='mobo', design=d, rep=rep, **r))
            first_all = next((r['n'] for r in tr if r['winners_found'] == K), None)
            print(f'rep {rep} {d:10s} winners {tr[-1]["winners_found"]}/{K} (all by n={first_all}) '
                  f'front {tr[-1]["front_found"]}/{front.sum()} HV {tr[-1]["hv_ratio"]:.3f} [{time.time()-t:.0f} s]', flush=True)
        pd.DataFrame(rows).to_csv(out + f'replay_{a.tag}.csv', index=False)

    R = pd.DataFrame(rows)
    # exact random expectation for winners, for reference
    ns = sorted(R.n.unique())
    ex = pd.DataFrame([dict(n=n, exp_winners=hypergeom_expect(N - len(parents), K, n - len(parents))[0],
                            p_all=hypergeom_expect(N - len(parents), K, n - len(parents))[1]) for n in ns])
    S = R.groupby(['strategy', 'design', 'n']).agg(winners_med=('winners_found', 'median'),
                                                   front_med=('front_found', 'median'),
                                                   hv_med=('hv_ratio', 'median'),
                                                   cov_med=('coverage', 'median')).reset_index()
    S = S.merge(ex, on='n')
    S['EF_winners'] = S.winners_med / S.exp_winners.replace(0, np.nan)
    S.to_csv(out + f'summary_{a.tag}.csv', index=False)
    # acceleration factor: random draws needed (in expectation) to match the median winners found by MOBO
    for d in a.designs.split(','):
        s = S[(S.strategy == 'mobo') & (S.design == d)]
        hit = s[s.winners_med >= K]
        if len(hit):
            n_bo = int(hit.n.iloc[0]); n_rand = len(parents) + (N - len(parents)) * K / (K + 1)
            print(f'{d}: all {K} winners by n = {n_bo} (median); random expects n ~ {n_rand:.0f} for all {K} '
                  f'-> acceleration ~ {n_rand / n_bo:.1f}x')
        else:
            print(f'{d}: median run did not find all winners within {a.budget}')


if __name__ == '__main__':
    main()
