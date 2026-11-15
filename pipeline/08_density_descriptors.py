"""08_density_descriptors.py — surface descriptors for the density calibration set (protocol v1.0 geometry and surface).

For each compound in --set (CSV with columns id, smiles): conformer search as in production, B3LYP-D3(BJ)/6-31G(d)
optimisation, M06-2X/def2-TZVP single point, 0.001 a.u. surface. Thermochemistry is not computed, so unsaturated
calibration compounds (alpha-pinene) are handled too. One JSON per compound in <out>; resumable.
Output: <out>/density_descriptors.csv
"""
import argparse, json, os, time, traceback
import pandas as pd
import hedf_core as hc


def descriptors(mid, smiles, out, gpu, S):
    path = os.path.join(out, f"{mid}.json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time(); r = {"id": mid, "smiles": smiles}
    try:
        mol, sym, nums, xyz = hc.best_conformer(smiles, S["n_conf"])
        xyz_eq, e_opt, e_sp, ok, gap, mol_sp, dm = hc.dft_opt_sp(sym, xyz, gpu, S)
        surf = hc.surface(mol_sp, dm); del mol_sp, dm; hc.free_gpu()
        r.update(status="ok" if ok else "sp_not_converged", E_dft_Ha=float(e_sp),
                 **{k: float(v) for k, v in surf.items()},
                 xyz_ang=[[s] + [round(float(v), 6) for v in c] for s, c in zip(sym, xyz_eq)])
    except Exception as ex:
        r.update(status=f"failed: {type(ex).__name__}: {str(ex)[:150]}", traceback=traceback.format_exc()); hc.free_gpu()
    r["wall_s"] = round(time.time() - t0, 1)
    json.dump(r, open(path, "w"), indent=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="minimal basis sets, CPU smoke test")
    a = ap.parse_args()
    S = dict(hc.SETTINGS)
    if a.test:
        S.update(opt_basis="sto-3g", sp_basis="sto-3g", grids=1)
    gpu = hc.gpu_available(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.set); rows = []
    print(f"backend: {'gpu4pyscf' if gpu else 'pyscf-cpu'} | {len(d)} compounds", flush=True)
    for x in d.itertuples():
        r = descriptors(x.id, x.smiles, a.out, gpu, S)
        rows.append({k: v for k, v in r.items() if k not in ("xyz_ang", "traceback")})
        print(f"[D] {x.id} {x.name[:30]:30s} {r['status'][:40]:12s} V {r.get('V_A3', float('nan')):7.1f} A3 | "
              f"nu*sig2 {r.get('nu_sig2tot', float('nan')):6.3f} | {r['wall_s']:.0f} s", flush=True)
    out = pd.DataFrame(rows).merge(d, on=["id", "smiles"], how="left")
    out.to_csv(os.path.join(a.out, "density_descriptors.csv"), index=False)
    n_ok = (out.status == "ok").sum()
    print(f"summary: {n_ok}/{len(d)} ok -> {os.path.join(a.out, 'density_descriptors.csv')}", flush=True)
    if n_ok == len(d):
        print("done: all descriptors computed", flush=True)


if __name__ == "__main__":
    main()
