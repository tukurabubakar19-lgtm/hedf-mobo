"""hedf_core.py — production property engine (protocol v1.0, frozen after the Step 4 benchmark).

evaluate(mol_id, smiles, outdir) runs, for one saturated hydrocarbon:
  1. RDKit ETKDG conformers -> MMFF -> GFN2-xTB ranking (lowest kept)
  2. B3LYP-D3(BJ)/6-31G(d) DF geometry optimisation (gpu4pyscf if a GPU is present)
  3. M06-2X/def2-TZVP DF single point (density matrix kept for the surface)
  4. GFN2-xTB thermal correction H(298.15 K) at the xTB minimum (finite-difference Hessian)
  5. 0.001 au surface: V, SA, sigma^2_tot, nu
  6. Properties:
       ΔfH(gas)   HD homodesmotic scheme + cyclopropane ring reference (HD-3MR)
       ΔHvap      Politzer surface model;  ΔfH(liq) = ΔfH(gas) - ΔHvap
       density    hydrocarbon refit of the Politzer density model (provisional)
       NHOC_m     -[x ΔfH(CO2,g) + y/2 ΔfH(H2O,g) - ΔfH(liq)] / M      (MJ/kg; lower heating value)
       NHOC_v     NHOC_m × density                                      (MJ/L)
       strain     -ΔrH(HD) + n3MR·delta3 (kJ/mol), and per carbon
Benchmark (Step 4): ΔfH(gas) MAE 4.9 kJ/mol (n=18); JP-10 NHOC_v 39.9 vs exp. 39.6 MJ/L.
Writes <outdir>/<mol_id>.json (all raw data) and returns a flat dict (props_<scaffold>.csv row).
"""
import json, os, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = json.load(open(os.path.join(HERE, "protocol", "protocol_v1.json")))
EH2KJ = 2625.499639
EH2KCAL = 627.509474
BOHR = 0.529177210903
SETTINGS = {"opt_xc": "b3lyp", "opt_disp": "d3bj", "opt_basis": "6-31g*",
            "sp_xc": "m062x", "sp_basis": "def2-tzvp", "grids": 3, "n_conf": 20, "maxsteps": 100}

# ------------------------------------------------------------------ backend
def gpu_available():
    try:
        import cupy, gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False

def free_gpu():
    try:
        import cupy, gc
        gc.collect(); cupy.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass

def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)

# ------------------------------------------------------------------ xTB helpers
def _xtb_calc(nums, xyz_bohr):
    from tblite.interface import Calculator
    c = Calculator("GFN2-xTB", np.asarray(nums), np.asarray(xyz_bohr)); c.set("verbosity", 0); return c

def xtb_opt(nums, xyz_ang, gtol=1e-5, maxiter=3000):
    from scipy.optimize import minimize
    x0 = np.asarray(xyz_ang) / BOHR
    calc = _xtb_calc(nums, x0)
    def fg(x):
        calc.update(x.reshape(-1, 3)); r = calc.singlepoint(); return r.get("energy"), r.get("gradient").ravel()
    r = minimize(fg, x0.ravel(), jac=True, method="L-BFGS-B", options={"gtol": gtol, "maxiter": maxiter})
    return r.x.reshape(-1, 3) * BOHR, float(r.fun)

def xtb_thermal(symbols, nums, xyz_ang, T=298.15, step=5e-3):
    """H(T) - E0 from a GFN2-xTB RRHO treatment at the xTB minimum (Eh), plus diagnostics."""
    from pyscf import gto
    from pyscf.hessian import thermo
    xyz, _ = xtb_opt(nums, xyz_ang)
    X = xyz / BOHR; n = len(nums)
    calc = _xtb_calc(nums, X); H = np.zeros((3 * n, 3 * n))
    for i in range(n):
        for k in range(3):
            g = []
            for s in (1, -1):
                x = X.copy(); x[i, k] += s * step; calc.update(x); g.append(calc.singlepoint().get("gradient").ravel())
            H[3 * i + k] = (g[0] - g[1]) / (2 * step)
    H = 0.5 * (H + H.T)
    mol = gto.M(atom=[(s, tuple(c)) for s, c in zip(symbols, xyz)], basis="sto-3g", unit="Angstrom", verbose=0)
    fr = thermo.harmonic_analysis(mol, H.reshape(n, 3, n, 3).transpose(0, 2, 1, 3))
    class _M:  # minimal model object for pyscf.thermo
        pass
    m = _M(); m.mol = mol; m.e_tot = 0.0
    t = thermo.thermo(m, fr["freq_au"], T, 101325)
    w = np.asarray(fr["freq_wavenumber"])
    imag = np.abs(np.imag(w)) if np.iscomplexobj(w) else np.zeros(1)
    return float(t["H_tot"][0] - t["E0"][0]), int(np.sum(imag > 1e-6)), float(imag.max())

# ------------------------------------------------------------------ geometry + DFT
def best_conformer(smiles, n_conf, seed=42):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3(); p.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=p))
    if not cids:
        p.useRandomCoords = True; cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=p))
    if not cids:
        raise RuntimeError("embedding failed")
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    best, eb = None, np.inf
    for cid in cids:
        x = mol.GetConformer(cid).GetPositions() / BOHR
        e = _xtb_calc(nums, x).singlepoint().get("energy")
        if e < eb:
            best, eb = cid, e
    return mol, [a.GetSymbol() for a in mol.GetAtoms()], nums, mol.GetConformer(best).GetPositions()

def _mf(mol, xc, disp, gpu, grids):
    from pyscf import dft
    mf = dft.RKS(mol).density_fit(); mf.xc = xc; mf.grids.level = grids; mf.conv_tol = 1e-10
    if disp:
        mf.disp = disp
    return mf.to_gpu() if gpu else mf

def _mol(symbols, xyz, basis):
    from pyscf import gto
    return gto.M(atom=[(s, tuple(c)) for s, c in zip(symbols, xyz)], basis=basis, unit="Angstrom",
                 verbose=0, max_memory=12000)

def dft_opt_sp(symbols, xyz, gpu, S=SETTINGS):
    from pyscf.geomopt.geometric_solver import optimize
    mf = _mf(_mol(symbols, xyz, S["opt_basis"]), S["opt_xc"], S["opt_disp"], gpu, S["grids"]); mf.kernel()
    mol_eq = optimize(mf, maxsteps=S["maxsteps"])
    xyz_eq = mol_eq.atom_coords(unit="Angstrom")
    e_opt = float(mf.e_tot); del mf; free_gpu()
    mol_sp = _mol(symbols, xyz_eq, S["sp_basis"])
    mf = _mf(mol_sp, S["sp_xc"], None, gpu, S["grids"]); mf.kernel()
    e_sp, ok = float(mf.e_tot), bool(mf.converged)
    mo_e, mo_occ = _np(mf.mo_energy), _np(mf.mo_occ)
    gap = float((mo_e[mo_occ == 0].min() - mo_e[mo_occ > 0].max()) * 27.211386)
    dm = _np(mf.make_rdm1()); del mf; free_gpu()
    return xyz_eq, e_opt, e_sp, ok, gap, mol_sp, dm

# ------------------------------------------------------------------ surface
def surface(mol, dm, iso=0.001, h=0.25, pad=4.5, chunk=400, max_esp=3000):
    """0.001 au surface. v1.1: grid points farther than `pad` from every atom are skipped and the ESP
    is sampled on <= max_esp random vertices. V and SA are identical to v1.0; nu*sigma2 within 0.5%."""
    from pyscf import gto, df
    from pyscf.dft import numint
    from skimage.measure import marching_cubes
    xyz = mol.atom_coords(); lo, hi = xyz.min(0) - pad, xyz.max(0) + pad
    axes = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    near = np.zeros(len(G), bool)
    for i in range(0, len(G), 200000):
        near[i:i + 200000] = ((G[i:i + 200000, None, :] - xyz[None]) ** 2).sum(-1).min(1) < pad ** 2
    rho = np.zeros(len(G)); idx = np.nonzero(near)[0]
    for i in range(0, len(idx), 20000):
        j = idx[i:i + 20000]; rho[j] = numint.eval_rho(mol, numint.eval_ao(mol, G[j]), dm)
    verts, faces, _, _ = marching_cubes(rho.reshape([len(a) for a in axes]), level=iso, spacing=(h, h, h))
    verts += lo; tri = verts[faces]
    area_t = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    vol = abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0
    w = np.zeros(len(verts)); np.add.at(w, faces.ravel(), np.repeat(area_t / 3, 3))
    sel = np.arange(len(verts))
    if len(verts) > max_esp:
        sel = np.random.default_rng(0).choice(len(verts), max_esp, replace=False)
    P, w = verts[sel], w[sel]
    Z = mol.atom_charges()
    vnuc = (Z[None] / np.linalg.norm(P[:, None] - xyz[None], axis=2)).sum(1); vel = np.empty(len(P))
    for i in range(0, len(P), chunk):
        vel[i:i + chunk] = np.einsum("ijp,ij->p", df.incore.aux_e2(mol, gto.fakemol_for_charges(P[i:i + chunk])), dm)
    V = (vnuc - vel) * EH2KCAL; pos, neg = V > 0, V < 0
    def wv(x, ww):
        m = np.average(x, weights=ww); return float(np.average((x - m) ** 2, weights=ww))
    s2p = wv(V[pos], w[pos]) if pos.any() else 0.0
    s2n = wv(V[neg], w[neg]) if neg.any() else 0.0
    s2t = s2p + s2n; nu = s2p * s2n / s2t ** 2 if s2t > 0 else 0.0
    return {"V_A3": vol * BOHR ** 3, "SA_A2": area_t.sum() * BOHR ** 2, "sig2_tot": s2t, "nu": nu, "nu_sig2tot": nu * s2t}

# ------------------------------------------------------------------ properties
def census(smiles):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    deg = [a.GetDegree() for a in m.GetAtoms()]
    return {"nC": m.GetNumAtoms(), "n1": deg.count(1), "n2": deg.count(2), "n3": deg.count(3), "n4": deg.count(4),
            "n3MR": sum(1 for r in m.GetRingInfo().AtomRings() if len(r) == 3),
            "saturated": all(b.GetBondTypeAsDouble() == 1.0 for b in m.GetBonds())}

def properties(smiles, H298_Eh, surf, P=PROTOCOL):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    c = census(smiles)
    if not c["saturated"]:
        raise ValueError("protocol v1 covers saturated hydrocarbons only")
    Hr, Fr, d3 = P["H298_ref_Eh"], P["dHf_gas_ref_kJmol"], P["delta3_kJmol"]
    y = (2 * c["n2"] + 3 * c["n3"] + 4 * c["n4"] - c["n1"]) / 2
    dHr = (c["n2"] * Hr["CCC"] + c["n3"] * Hr["CC(C)C"] + c["n4"] * Hr["CC(C)(C)C"] - H298_Eh - y * Hr["CC"]) * EH2KJ
    dHf_gas = (c["n2"] * Fr["CCC"] + c["n3"] * Fr["CC(C)C"] + c["n4"] * Fr["CC(C)(C)C"] - y * Fr["CC"]) - dHr + c["n3MR"] * d3
    strain = -dHr + c["n3MR"] * d3
    a = P["dHvap_politzer_kcal"]
    dHvap = 4.184 * (a["a"] * np.sqrt(surf["SA_A2"]) + a["b"] * np.sqrt(surf["nu_sig2tot"]) + a["c"])
    mol = Chem.MolFromSmiles(smiles); M = Descriptors.MolWt(mol)
    nH = sum(at.GetTotalNumHs() for at in mol.GetAtoms())
    dk = P["density_refit"]
    rho = dk["alpha"] * M / surf["V_A3"] + dk["beta"] * surf["nu_sig2tot"] + dk["gamma"]
    dHf_liq = dHf_gas - dHvap
    cp = P["combustion_products_dHf_kJmol"]
    dHc = c["nC"] * cp["CO2_g"] + nH / 2 * cp["H2O_g"] - dHf_liq           # kJ/mol, H2O(g): net (lower) value
    nhoc_m = -dHc / M                                                        # kJ/g = MJ/kg
    return {"formula": CalcMolFormula(mol), "M_gmol": M, "n_carbons": c["nC"], "n3MR": c["n3MR"],
            "dHf_gas_kJmol": dHf_gas, "dHvap_kJmol": dHvap, "dHf_liq_kJmol": dHf_liq, "density_gcm3": rho,
            "NHOC_m_MJkg": nhoc_m, "NHOC_v_MJL": nhoc_m * rho,
            "strain_kJmol": strain, "strain_per_C_kJmol": strain / c["nC"]}

# ------------------------------------------------------------------ driver
def evaluate(mol_id, smiles, outdir, gpu=None, S=SETTINGS):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{mol_id}.json")
    if os.path.exists(path):
        return json.load(open(path))["row"]
    gpu = gpu_available() if gpu is None else gpu
    t = {}; t0 = time.time()
    row = {"mol_id": mol_id, "smiles": smiles, "status": "ok",
           "method": f"{PROTOCOL['version']} | {'gpu4pyscf' if gpu else 'pyscf-cpu'}"}
    raw = {}
    try:
        mol, sym, nums, xyz = best_conformer(smiles, S["n_conf"]); t["conf"] = time.time() - t0
        xyz_eq, e_opt, e_sp, ok, gap, mol_sp, dm = dft_opt_sp(sym, xyz, gpu, S); t["dft"] = time.time() - t0 - t["conf"]
        if not ok:
            row["status"] = "sp_not_converged"
        hcorr, nimag, imax = xtb_thermal(sym, nums, xyz_eq); t["xtb_thermal"] = time.time() - t0 - sum(t.values())
        surf = surface(mol_sp, dm); t["surface"] = time.time() - t0 - sum(t.values())
        H298 = e_sp + hcorr
        row.update(properties(smiles, H298, surf))
        row.update(E_opt_Ha=e_opt, E_dft_Ha=e_sp, H_corr_xtb_Ha=hcorr, H298_Ha=H298, homo_lumo_eV=gap,
                   xtb_n_imag=nimag, **{k: surf[k] for k in ("V_A3", "SA_A2", "nu_sig2tot")})
        if nimag and imax > 50:
            row["status"] = f"xtb_imag_{imax:.0f}i"
        raw = {"xyz_ang": [[s] + [round(float(v), 6) for v in c] for s, c in zip(sym, xyz_eq)], "surface": surf}
    except Exception as ex:
        row["status"] = f"failed: {type(ex).__name__}: {str(ex)[:120]}"
        raw["traceback"] = traceback.format_exc()
        free_gpu()
    row["wall_s"] = round(time.time() - t0, 1)
    raw["timings_s"] = {k: round(v, 1) for k, v in t.items()}
    json.dump({"row": row, **raw}, open(path, "w"), indent=1)
    return row
