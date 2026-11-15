"""07_final_checks.py — checks on the final candidates of a campaign (protocol v1.0 unchanged).

For each candidate in --candidates (JSON written by the notebook: production row + production geometry):

  A. Extended conformer search
       ETKDGv3 (n_embed, RMS-pruned) -> MMFF94 -> GFN2-xTB optimisation of the n_xtb lowest
       -> full protocol (B3LYP-D3(BJ)/6-31G(d) optimisation, M06-2X/def2-TZVP single point, xTB thermal
       correction, surface) on the n_dft lowest distinct xTB minima.
       The lowest-H298 structure among {production, new conformers} is kept as the checked structure.
  B. DFT harmonic frequencies at B3LYP-D3(BJ)/6-31G(d) for the checked structure
       -> number of imaginary modes, DFT RRHO thermal correction, and properties recomputed with DFT
       thermal corrections for the molecule AND for the homodesmotic reference molecules (stage R).

Stages run in the order R (references), A (all candidates), B (all candidates). Every unit of work is cached
as a JSON file in <out>/checks, so the script is resumable; --max-hours stops it cleanly.
Output: <out>/final_checks_<scaffold>.csv and <out>/checks/*.json
"""
import argparse, copy, json, os, time, traceback
import numpy as np
import pandas as pd
import hedf_core as hc

REFS = ["CC", "CCC", "CC(C)C", "CC(C)(C)C", "C1CC1"]
T0 = time.time()


def hours():
    return (time.time() - T0) / 3600.0


def cache(path, fn):
    if os.path.exists(path):
        return json.load(open(path))
    r = fn()
    json.dump(r, open(path, "w"), indent=1)
    return r


# ------------------------------------------------------------------ DFT frequencies
def fd_hessian(symbols, xyz_ang, gpu, S, step=5e-3):
    """Central finite-difference Hessian (Eh/Bohr^2) from analytic gradients."""
    mol = hc._mol(symbols, xyz_ang, S["opt_basis"])
    X = mol.atom_coords(unit="Bohr").copy(); n = mol.natm
    H = np.zeros((3 * n, 3 * n)); dm = None
    for i in range(n):
        for k in range(3):
            g = []
            for sgn in (1, -1):
                c = X.copy(); c[i, k] += sgn * step
                m = mol.set_geom_(c, unit="Bohr", inplace=False)
                mf = hc._mf(m, S["opt_xc"], S["opt_disp"], gpu, S["grids"]); mf.kernel(dm0=dm)
                if not mf.converged:
                    raise RuntimeError(f"SCF not converged in displacement {i},{k}")
                dm = mf.make_rdm1()
                g.append(hc._np(mf.nuc_grad_method().kernel()).ravel())
                del mf; hc.free_gpu()
            H[3 * i + k] = (g[0] - g[1]) / (2 * step)
    H = 0.5 * (H + H.T)
    return H.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)


def dft_freq(symbols, xyz_ang, gpu, S, max_analytic=30, T=298.15):
    """Harmonic analysis at the optimisation level. Returns thermal correction H(T)-E_el (Eh) and diagnostics."""
    from pyscf.hessian import thermo
    t0 = time.time()
    mol = hc._mol(symbols, xyz_ang, S["opt_basis"])
    method, err, hess = "analytic", None, None
    if mol.natm <= max_analytic:
        try:
            mf = hc._mf(mol, S["opt_xc"], S["opt_disp"], gpu, S["grids"]); mf.kernel()
            hess = hc._np(mf.Hessian().kernel()); del mf; hc.free_gpu()
        except Exception as e:  # GPU out of memory, missing feature
            err = f"{type(e).__name__}: {str(e)[:160]}"; hess = None; hc.free_gpu()
    if hess is None:
        method = "finite-difference (central, 0.005 Bohr)"
        hess = fd_hessian(symbols, xyz_ang, gpu, S)
    fr = thermo.harmonic_analysis(mol, hess)

    class _M:
        pass
    m = _M(); m.mol = mol; m.e_tot = 0.0
    t = thermo.thermo(m, fr["freq_au"], T, 101325)
    w = np.asarray(fr["freq_wavenumber"])
    if np.iscomplexobj(w):
        imag = np.abs(np.imag(w)); n_imag = int(np.sum(imag > 1e-6)); imax = float(imag.max())
    else:
        n_imag = int(np.sum(w < 0)); imax = float(-w.min()) if n_imag else 0.0
    real = np.sort(np.real(w))
    return {"H_corr_dft_Ha": float(t["H_tot"][0] - t["E0"][0]), "zpe_Ha": float(t["ZPE"][0]),
            "n_imag_dft": n_imag, "max_imag_cm1": imax,
            "lowest_real_freq_cm1": float(real[real > 1e-6].min()) if (real > 1e-6).any() else 0.0,
            "hessian_method": method, "analytic_error": err, "wall_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ stage R: reference molecules
def reference(smiles, gpu, S):
    mol, sym, nums, xyz = hc.best_conformer(smiles, 5)
    xyz_eq, e_opt, e_sp, ok, gap, mol_sp, dm = hc.dft_opt_sp(sym, xyz, gpu, S)
    del mol_sp, dm; hc.free_gpu()
    hx, _, _ = hc.xtb_thermal(sym, nums, xyz_eq)
    f = dft_freq(sym, xyz_eq, gpu, S)
    return {"smiles": smiles, "E_sp_Ha": e_sp, "H298_xtbthermal_Ha": e_sp + hx,
            "H298_dftthermal_Ha": e_sp + f["H_corr_dft_Ha"], **f}


def delta3(Hr, Fr):
    """Cyclopropane ring correction (kJ/mol per three-membered ring) for a given set of reference enthalpies."""
    dHr = (3 * Hr["CCC"] - Hr["C1CC1"] - 3 * Hr["CC"]) * hc.EH2KJ
    return Fr["C1CC1"] - (3 * Fr["CCC"] - 3 * Fr["CC"] - dHr)


# ------------------------------------------------------------------ stage A: conformers
def xtb_conformers(smiles, n_embed, n_xtb, seed=7):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3(); p.randomSeed = seed; p.pruneRmsThresh = 0.3
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_embed, params=p))
    if not cids:
        raise RuntimeError("embedding failed")
    res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    order = sorted(range(len(cids)), key=lambda i: res[i][1])
    keep, seen = [], []
    for i in order:                                   # MMFF minima that differ by > 0.01 kcal/mol
        if all(abs(res[i][1] - e) > 0.01 for e in seen):
            keep.append(i); seen.append(res[i][1])
    sym = [a.GetSymbol() for a in mol.GetAtoms()]; nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    out = []
    for i in keep[:n_xtb]:
        xyz, e = hc.xtb_opt(nums, mol.GetConformer(cids[i]).GetPositions(), gtol=1e-4, maxiter=800)
        if all(abs(e - o[0]) > 4e-6 for o in out):    # distinct xTB minima (> 0.01 kJ/mol)
            out.append((e, xyz))
    out.sort(key=lambda o: o[0])
    return sym, nums, out, len(cids), len(keep)


def protocol_from_xyz(smiles, sym, nums, xyz, gpu, S):
    xyz_eq, e_opt, e_sp, ok, gap, mol_sp, dm = hc.dft_opt_sp(sym, xyz, gpu, S)
    hx, nimag, imax = hc.xtb_thermal(sym, nums, xyz_eq)
    surf = hc.surface(mol_sp, dm); del mol_sp, dm; hc.free_gpu()
    props = hc.properties(smiles, e_sp + hx, surf)
    return {"E_dft_Ha": e_sp, "H_corr_xtb_Ha": hx, "H298_Ha": e_sp + hx, "sp_converged": ok, "xtb_n_imag": nimag,
            "surface": {k: surf[k] for k in ("V_A3", "SA_A2", "nu_sig2tot")}, "props": props,
            "symbols": sym, "xyz_ang": [[round(float(v), 6) for v in c] for c in xyz_eq]}


def conformer_check(cand, gpu, S, a):
    smiles, prod = cand["row"]["smiles"], cand["row"]
    t0 = time.time()
    sym, nums, confs, n_emb, n_mmff = xtb_conformers(smiles, a.n_embed, a.n_xtb)
    e0 = confs[0][0]
    rel = [round((e - e0) * hc.EH2KJ, 2) for e, _ in confs]
    new = [protocol_from_xyz(smiles, sym, nums, xyz, gpu, S) for _, xyz in confs[:a.n_dft]]
    best_new = min(new, key=lambda r: r["H298_Ha"])
    dH = (best_new["H298_Ha"] - prod["H298_Ha"]) * hc.EH2KJ      # < 0: a lower conformer was found
    changed = dH < -a.tol_kj
    if changed:
        chk = best_new
    else:                                                         # production structure stands
        chk = {"E_dft_Ha": prod["E_dft_Ha"], "H_corr_xtb_Ha": prod["H_corr_xtb_Ha"], "H298_Ha": prod["H298_Ha"],
               "surface": {k: prod[k] for k in ("V_A3", "SA_A2", "nu_sig2tot")},
               "props": hc.properties(smiles, prod["H298_Ha"], {k: prod[k] for k in ("V_A3", "SA_A2", "nu_sig2tot")}),
               "symbols": [r[0] for r in cand["xyz_ang"]], "xyz_ang": [r[1:] for r in cand["xyz_ang"]]}
    return {"mol_id": prod["mol_id"], "n_embedded": n_emb, "n_mmff_minima": n_mmff, "n_xtb_minima": len(confs),
            "xtb_rel_kJmol": rel, "n_xtb_within_10kJ": int(sum(r <= 10 for r in rel)),
            "dH298_best_new_minus_production_kJmol": dH,
            "dH298_new_conformers_kJmol": [(r["H298_Ha"] - prod["H298_Ha"]) * hc.EH2KJ for r in new],
            "NHOC_v_new_conformers": [r["props"]["NHOC_v_MJL"] for r in new],
            "conformer_changed": bool(changed), "checked": chk, "wall_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scaffold", default="JP10")
    ap.add_argument("--n-embed", dest="n_embed", type=int, default=300)
    ap.add_argument("--n-xtb", dest="n_xtb", type=int, default=10)
    ap.add_argument("--n-dft", dest="n_dft", type=int, default=2)
    ap.add_argument("--tol-kj", dest="tol_kj", type=float, default=0.5)
    ap.add_argument("--max-analytic", dest="max_analytic", type=int, default=30,
                    help="largest molecule (atoms) for which the analytic GPU Hessian is attempted")
    ap.add_argument("--max-hours", dest="max_hours", type=float, default=0)
    ap.add_argument("--skip-freq", action="store_true")
    ap.add_argument("--test", action="store_true", help="small basis sets, CPU-friendly smoke test")
    a = ap.parse_args()
    S = dict(hc.SETTINGS)
    if a.test:
        S.update(opt_basis="sto-3g", sp_basis="sto-3g", grids=1)
    gpu = hc.gpu_available()
    cands = json.load(open(a.candidates))
    ck = os.path.join(a.out, "checks"); os.makedirs(ck, exist_ok=True)
    stop = lambda margin: a.max_hours and hours() > a.max_hours - margin
    print(f"backend: {'gpu4pyscf' if gpu else 'pyscf-cpu'} | {len(cands)} candidates", flush=True)

    # ---- R: reference molecules with DFT thermal corrections
    refs = {}
    for i, s in enumerate(REFS):
        refs[s] = cache(os.path.join(ck, f"ref_{i}.json"), lambda: reference(s, gpu, S))
        print(f"[R] {s:10s} H298(xTB thermal) {refs[s]['H298_xtbthermal_Ha']:.6f}  H298(DFT thermal) "
              f"{refs[s]['H298_dftthermal_Ha']:.6f}  n_imag {refs[s]['n_imag_dft']}", flush=True)
    P = hc.PROTOCOL
    P_dft = copy.deepcopy(P)
    P_dft["H298_ref_Eh"] = {s: refs[s]["H298_dftthermal_Ha"] for s in REFS}
    P_dft["delta3_kJmol"] = delta3(P_dft["H298_ref_Eh"], P["dHf_gas_ref_kJmol"])
    if not a.test:
        d = max(abs(refs[s]["H298_xtbthermal_Ha"] - P["H298_ref_Eh"][s]) for s in REFS) * hc.EH2KJ
        print(f"[R] largest difference from the frozen protocol reference enthalpies: {d:.3f} kJ/mol "
              f"(should be < 0.5)", flush=True)
    print(f"[R] delta3: protocol {P['delta3_kJmol']:.2f} | with DFT thermal corrections "
          f"{P_dft['delta3_kJmol']:.2f} kJ/mol per three-membered ring", flush=True)

    # ---- A: conformers
    conf = {}
    for c in cands:
        mid = c["row"]["mol_id"]; path = os.path.join(ck, f"conf_{mid}.json")
        if not os.path.exists(path) and stop(0.4):
            print("[A] time limit reached; commit again to continue", flush=True); break
        try:
            conf[mid] = cache(path, lambda: conformer_check(c, gpu, S, a))
            r = conf[mid]
            print(f"[A] {mid} xTB minima {r['n_xtb_minima']:2d} (within 10 kJ/mol: {r['n_xtb_within_10kJ']}) | "
                  f"best new conformer vs production {r['dH298_best_new_minus_production_kJmol']:+.2f} kJ/mol | "
                  f"{'LOWER CONFORMER FOUND' if r['conformer_changed'] else 'production conformer confirmed'} "
                  f"| {hours():.2f} h", flush=True)
        except Exception as ex:
            print(f"[A] {mid} FAILED {type(ex).__name__}: {str(ex)[:150]}", flush=True); traceback.print_exc(); hc.free_gpu()

    # ---- B: DFT frequencies of the checked structures
    freq = {}
    if not a.skip_freq:
        for c in cands:
            mid = c["row"]["mol_id"]; path = os.path.join(ck, f"freq_{mid}.json")
            if mid not in conf:
                continue
            if not os.path.exists(path) and stop(0.8):
                print("[B] time limit reached; commit again to continue", flush=True); break
            try:
                ch = conf[mid]["checked"]
                freq[mid] = cache(path, lambda: dft_freq(ch["symbols"], ch["xyz_ang"], gpu, S, a.max_analytic))
                f = freq[mid]
                print(f"[B] {mid} n_imag {f['n_imag_dft']} | lowest mode {f['lowest_real_freq_cm1']:.0f} cm-1 | "
                      f"{f['hessian_method'].split()[0]} | {f['wall_s']:.0f} s | {hours():.2f} h", flush=True)
            except Exception as ex:
                print(f"[B] {mid} FAILED {type(ex).__name__}: {str(ex)[:150]}", flush=True); traceback.print_exc(); hc.free_gpu()

    # ---- summary table
    rows = []
    for c in cands:
        p = c["row"]; mid = p["mol_id"]
        r = {"mol_id": mid, "smiles": p["smiles"], "label": c.get("label", ""),
             "NHOC_v_production": p["NHOC_v_MJL"], "NHOC_m_production": p["NHOC_m_MJkg"],
             "strain_per_C_production": p["strain_per_C_kJmol"], "dHf_gas_production": p["dHf_gas_kJmol"]}
        if mid in conf:
            k = conf[mid]; q = k["checked"]["props"]
            r.update(n_xtb_minima=k["n_xtb_minima"], n_xtb_within_10kJ=k["n_xtb_within_10kJ"],
                     dH298_best_new_conformer_kJmol=k["dH298_best_new_minus_production_kJmol"],
                     conformer_changed=k["conformer_changed"],
                     NHOC_v_checked=q["NHOC_v_MJL"], NHOC_m_checked=q["NHOC_m_MJkg"],
                     strain_per_C_checked=q["strain_per_C_kJmol"], dHf_gas_checked=q["dHf_gas_kJmol"],
                     density_checked=q["density_gcm3"])
        if mid in freq and mid in conf:
            f = freq[mid]; ch = conf[mid]["checked"]
            q = hc.properties(p["smiles"], ch["E_dft_Ha"] + f["H_corr_dft_Ha"], ch["surface"], P_dft)
            r.update(n_imag_dft=f["n_imag_dft"], max_imag_cm1=f["max_imag_cm1"],
                     lowest_real_freq_cm1=f["lowest_real_freq_cm1"], hessian_method=f["hessian_method"],
                     dHcorr_dft_minus_xtb_kJmol=(f["H_corr_dft_Ha"] - ch["H_corr_xtb_Ha"]) * hc.EH2KJ,
                     NHOC_v_dftthermal=q["NHOC_v_MJL"], NHOC_m_dftthermal=q["NHOC_m_MJkg"],
                     strain_per_C_dftthermal=q["strain_per_C_kJmol"], dHf_gas_dftthermal=q["dHf_gas_kJmol"])
        rows.append(r)
    d = pd.DataFrame(rows)
    par = d[d.label == "parent"]
    if len(par):
        j = par.iloc[0]
        for tag in ("production", "checked", "dftthermal"):
            cols = [f"NHOC_v_{tag}", f"NHOC_m_{tag}", f"strain_per_C_{tag}"]
            if all(x in d.columns for x in cols) and pd.notna(j[cols[0]]):
                d[f"dominates_parent_{tag}"] = ((d[cols[0]] > j[cols[0]]) & (d[cols[1]] > j[cols[1]])
                                                & (d[cols[2]] < j[cols[2]]))
    out = os.path.join(a.out, f"final_checks_{a.scaffold}.csv"); d.to_csv(out, index=False)
    n_a, n_b = len(conf), len(freq)
    print(f"summary -> {out} | conformer checks {n_a}/{len(cands)} | frequency checks {n_b}/{len(cands)}", flush=True)
    if n_a == len(cands) and (a.skip_freq or n_b == len(cands)):
        print("done: all checks complete", flush=True)


if __name__ == "__main__":
    main()
