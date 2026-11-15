"""Single points with alternative functionals at the stored B3LYP-D3(BJ)/6-31G* geometries.
Writes sp_test/<id>_<xc>.json with E (Eh). CPU, resumable."""
import json, os, sys, time
from pyscf import gto, dft
ids = sys.argv[1].split(","); xcs = sys.argv[2].split(",")
os.makedirs("sp_test", exist_ok=True)
for xc in xcs:
    for i in ids:
        out = f"sp_test/{i}_{xc}.json"
        if os.path.exists(out):
            continue
        r = json.load(open(f"bench_results/{i}.json")); t0 = time.time()
        mol = gto.M(atom=[(a[0], a[1:]) for a in r["xyz_ang"]], basis="def2-tzvp", unit="Angstrom", verbose=0)
        if xc == "mp2":
            from pyscf import scf, mp
            hf = scf.RHF(mol).density_fit(); hf.conv_tol = 1e-9; hf.kernel()
            pt = mp.dfmp2.DFMP2(hf); pt.kernel(); e = hf.e_tot + pt.e_corr
            json.dump({"id": i, "xc": xc, "E": e, "conv": bool(hf.converged), "t": time.time() - t0}, open(out, "w"))
            print(i, xc, round(time.time() - t0, 1), flush=True); continue
        mf = dft.RKS(mol).density_fit(); mf.xc = xc; mf.grids.level = 3; mf.conv_tol = 1e-9
        if hasattr(mf, "nlcgrids"):
            mf.nlcgrids.level = 1
        e = mf.kernel()
        json.dump({"id": i, "xc": xc, "E": e, "conv": bool(mf.converged), "t": time.time() - t0}, open(out, "w"))
        print(i, xc, round(time.time() - t0, 1), flush=True)
