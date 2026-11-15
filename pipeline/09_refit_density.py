"""09_refit_density.py — refit the liquid-density model and propagate it to evaluated molecules.

Model (Politzer form, refitted to liquids):  rho = alpha*(M/V) + beta*(nu*sig2tot) + gamma
  M g/mol, V A^3 (0.001 a.u. surface), nu*sig2tot (kcal/mol)^2.

--desc   CSV with id, smiles, density_g_cm3, in_fit, grade, V_A3, nu_sig2tot (from 08_density_descriptors.py)
--props  optional: CSV of evaluated library molecules (M_gmol, V_A3, nu_sig2tot, NHOC_m_MJkg, NHOC_v_MJL,
         strain_per_C_kJmol); NHOC_v is recomputed with the new coefficients and changes in ranking are reported.
Writes <out>/density_refit.json and <out>/density_refit_points.csv
"""
import argparse, json, os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


def design(d):
    return np.c_[d.M_gmol / d.V_A3, d.nu_sig2tot, np.ones(len(d))]


def fit(d):
    X, y = design(d), d.density_g_cm3.values
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ c
    loo = np.empty(len(d))
    for i in range(len(d)):
        m = np.arange(len(d)) != i
        ci, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        loo[i] = X[i] @ ci
    return c, pred, loo


def summary(name, d, c, pred, loo):
    e, el = pred - d.density_g_cm3.values, loo - d.density_g_cm3.values
    return {"variant": name, "n": int(len(d)), "alpha": c[0], "beta": c[1], "gamma": c[2],
            "MAE_fit": float(np.abs(e).mean()), "MAE_LOO": float(np.abs(el).mean()),
            "max_abs_LOO": float(np.abs(el).max()), "worst_LOO": d.name.values[int(np.abs(el).argmax())]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", required=True)
    ap.add_argument("--props")
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", nargs=3, type=float, default=[2.091667863715371, -0.009013698117343228, -0.45800731836270403])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.desc)
    d = d[d.status.eq("ok")] if "status" in d else d
    d["M_gmol"] = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in d.smiles]
    use = d[d.in_fit.astype(bool)].reset_index(drop=True)
    variants = {"all in_fit": use,
                "grade A only": use[use.grade.eq("A")],
                "without flexible chains (>=5 C chain)": use[~use.name.str.contains("pentyl|hexyl|heptyl|octyl|heptamethylnonane")]}
    res = []
    for k, v in variants.items():
        v = v.reset_index(drop=True); c, p, l = fit(v); res.append(summary(k, v, c, p, l))
    c, p, l = fit(use)
    old = design(use) @ np.array(a.old)
    pts = use.assign(rho_fit=p, rho_LOO=l, rho_old_model=old, err_LOO=l - use.density_g_cm3)
    pts.to_csv(os.path.join(a.out, "density_refit_points.csv"), index=False)
    r = pd.DataFrame(res); pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))
    print(f"old six-compound model on the full set: MAE {np.abs(old - use.density_g_cm3).mean():.4f} g/cm3")
    print(pts[["id", "name", "density_g_cm3", "rho_fit", "rho_LOO", "err_LOO", "rho_old_model"]].round(4).to_string(index=False))
    out = {"form": "alpha*(M/V)+beta*nu*sig2tot+gamma", "chosen": res[0], "variants": res,
           "old_coef": a.old, "old_MAE_on_set": float(np.abs(old - use.density_g_cm3).mean())}
    if a.props:
        P = pd.read_csv(a.props); P = P[P.status.eq("ok")].copy() if "status" in P else P
        rho_new = c[0] * P.M_gmol / P.V_A3 + c[1] * P.nu_sig2tot + c[2]
        P["NHOC_v_new"] = P.NHOC_m_MJkg * rho_new
        base = P[P.mol_id.eq("JP10-00000")].iloc[0]
        dom = lambda v: (P[v] > base[v]) & (P.NHOC_m_MJkg > base.NHOC_m_MJkg) & (P.strain_per_C_kJmol < base.strain_per_C_kJmol)
        d_old, d_new = dom("NHOC_v_MJL"), dom("NHOC_v_new")
        sp = P[["NHOC_v_MJL", "NHOC_v_new"]].rank().corr(method="pearson").iloc[0, 1]
        top_old = set(P.nlargest(20, "NHOC_v_MJL").mol_id); top_new = set(P.nlargest(20, "NHOC_v_new").mol_id)
        prop = {"n": int(len(P)), "JP10_NHOC_v_old": float(base.NHOC_v_MJL), "JP10_NHOC_v_new": float(base.NHOC_v_new),
                "mean_shift_NHOC_v": float((P.NHOC_v_new - P.NHOC_v_MJL).mean()),
                "spearman_rank_corr": float(sp), "dominating_old": int(d_old.sum()), "dominating_new": int(d_new.sum()),
                "dominating_both": int((d_old & d_new).sum()), "top20_overlap": len(top_old & top_new)}
        out["propagation"] = prop; print(json.dumps(prop, indent=1))
        P[["mol_id", "NHOC_v_MJL", "NHOC_v_new"]].to_csv(os.path.join(a.out, "NHOC_v_recomputed.csv"), index=False)
    json.dump(out, open(os.path.join(a.out, "density_refit.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
