"""Pre-optimization validation of the surrogate (as in Agarwal et al. 2021): learning curves and 70/30 parity.
Uses the exact surrogate of 05_mobo.py (one SingleTaskGP per objective, scaled Tanimoto kernel, Morgan r=2/2048/chiral)."""
import sys, json, time, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "pipeline")
import importlib.util
spec = importlib.util.spec_from_file_location("mobo", "pipeline/05_mobo.py"); mobo = importlib.util.module_from_spec(spec); spec.loader.exec_module(mobo)
d = pd.read_csv("scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv")
X = torch.tensor(np.asarray(mobo.fingerprints(d.smiles.tolist())), dtype=torch.double)
Y = torch.tensor(np.c_[d.NHOC_v_MJL, d.NHOC_m_MJkg, -d.strain_per_C_kJmol], dtype=torch.double)
names = ["NHOC_v", "NHOC_m", "strain_per_C"]
def fit_predict(tr, te):
    m = mobo.make_models(X[tr], Y[tr])
    out = []
    with torch.no_grad():
        for k, gp in enumerate(m.models):
            p = gp.posterior(X[te]); out.append((p.mean.squeeze(-1).numpy(), p.variance.squeeze(-1).clamp_min(0).sqrt().numpy()))
    return out
def metrics(y, mu):
    e = mu - y; return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e**2).mean())), R2=float(1 - (e**2).sum() / ((y - y.mean())**2).sum()))
n = len(d); rows = []; t0 = time.time()
fracs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
for f in fracs:
    for r in range(R):
        idx = np.random.default_rng(1000 * r + int(f * 100)).permutation(n); ntr = int(round(f * n)); tr, te = idx[:ntr], idx[ntr:]
        pr = fit_predict(tr, te)
        for k in range(3):
            y = Y[te, k].numpy(); mu, sd = pr[k]
            if k == 2: y, mu = -y, -mu
            rows.append(dict(frac=f, rep=r, obj=names[k], **metrics(y, mu)))
    print(f"frac {f} done {time.time()-t0:.0f}s", flush=True)
lc = pd.DataFrame(rows); lc.to_csv("learning_curves.csv", index=False)
# representative 70/30 split (seed 0) for parity, with uncertainties
idx = np.random.default_rng(70).permutation(n); ntr = int(round(0.7 * n)); tr, te = idx[:ntr], idx[ntr:]
pr = fit_predict(tr, te); par = {"mol_id": d.mol_id.values[te]}
for k in range(3):
    y = Y[te, k].numpy(); mu, sd = pr[k]
    if k == 2: y, mu = -y, -mu
    par[names[k] + "_dft"] = y; par[names[k] + "_gp"] = mu; par[names[k] + "_sd"] = sd
pd.DataFrame(par).to_csv("parity_70_30.csv", index=False)
print(lc.groupby(["obj", "frac"])[["MAE", "RMSE", "R2"]].agg(["mean", "std"]).round(3).to_string())
