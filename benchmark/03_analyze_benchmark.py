"""03_analyze_benchmark.py — turn benchmark DFT results into validated property models (Step 4).

Inputs : benchmark_hydrocarbons.csv (experimental data) and the results folder written by
         02_benchmark_dft.py (<id>.json, <id>_dm_sp.npy).
Outputs: (in --out)
  thermo_dHf_gas.csv          computed ΔfH(gas) by two reaction schemes vs experiment
  surface_descriptors.csv     0.001 au surface: volume, area, ESP statistics (σ²+, σ²−, σ²tot, ν)
  fit_density.csv / fit_dHvap.csv / fit_dHsub.csv   literature vs refitted models
  fit_coefficients.json       refitted coefficients (to freeze into the production pipeline)
  parity_*.png (600 dpi)      parity plots
  benchmark_report.md         summary tables (MAE / RMSE / max error)

Reaction schemes for ΔfH(gas) (all enthalpies H298 = E_el + H_corr from 02):
  BSR  isodesmic bond separation: every C–C → ethane, every C=C → ethylene, balanced with methane.
  HD   homodesmotic (Wheeler HD level): conserves CH3/CH2/CH/C counts; products propane,
       isobutane, neopentane; balanced with ethane. Saturated compounds only.
       ΔrH(HD) is also reported as the strain enthalpy (used for objective f3).

Literature model coefficients are used only as a starting baseline, checked against experiment where
they were taken from memory and must be checked against the original papers.
"""
import argparse, csv, json, os, glob
import numpy as np

EH2KJ = 2625.499639
EH2KCAL = 627.509474
BOHR2ANG = 0.529177210903
KCAL2KJ = 4.184
IMAG_TOL = 50.0   # cm-1

# Gas-phase ΔfH of reference species (kJ/mol). Taken from the benchmark CSV when present;
# ethylene is not in the CSV, value from Chickos teaching table (replace with ATcT).
REF_FALLBACK = {"C=C": 52.3}

# Literature baselines (kcal/mol, Å², (kcal/mol)²; g/cm³ for density)
LIT = {
    "dHvap": {"a": 2.130, "b": 0.930, "c": -17.844,
              "form": "a*sqrt(SA)+b*sqrt(nu*sig2tot)+c", "ref": "Politzer, Ma, Lane and Concha, Int. J. Quantum Chem. 2005, 105, 341"},
    "dHsub": {"a": 2.670e-4, "b": 1.650087, "c": 2.966078,
              "form": "a*SA^2+b*sqrt(nu*sig2tot)+c", "ref": "Byrd and Rice, J. Phys. Chem. A 2006 (sublimation model; not used in production)"},
    "density": {"alpha": 0.9183, "beta": 0.0028, "gamma": 0.0443,
                "form": "alpha*(M/V)+beta*nu*sig2tot+gamma", "ref": "Politzer, Martinez, Murray, Concha and Toro-Labbe, Mol. Phys. 2009, 107, 2095 (crystal densities)"},
}

# ------------------------------------------------------------------ helpers
def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

def stats(err):
    e = np.array([x for x in err if x is not None], float)
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "MSE": float(e.mean()), "MAE": float(np.abs(e).mean()),
            "RMSE": float(np.sqrt((e ** 2).mean())), "MaxAE": float(np.abs(e).max())}

def carbon_census(smiles):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    n = {1: 0, 2: 0, 3: 0, 4: 0, 0: 0}
    for a in m.GetAtoms():
        n[a.GetDegree()] += 1
    single = sum(1 for b in m.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE)
    double = sum(1 for b in m.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
    sat = double == 0 and not any(b.GetIsAromatic() for b in m.GetBonds())
    n3 = sum(1 for r in m.GetRingInfo().AtomRings() if len(r) == 3)
    return {"n3MR": n3, "nC": m.GetNumAtoms(), "n1": n[1], "n2": n[2], "n3": n[3], "n4": n[4],
            "single": single, "double": double, "saturated": sat}

# ------------------------------------------------------------------ thermochemistry
def reaction_dHf(target, H, Hf_ref, delta3=None):
    """Return dict with BSR and HD ΔfH(gas) for one target. H: smiles->H298 (Eh)."""
    c = carbon_census(target["smiles"]); out = {}
    Ht = H[target["smiles"]]
    # BSR: target + x CH4 -> s C2H6 + d C2H4 ; x = 2(s+d) - nC
    if c["nC"] >= 2 and all(k in H for k in ("C", "CC")) and (c["double"] == 0 or "C=C" in H):
        s, d = c["single"], c["double"]; x = 2 * (s + d) - c["nC"]
        dH = (s * H["CC"] + d * H.get("C=C", 0) - Ht - x * H["C"]) * EH2KJ
        out["dHf_BSR"] = s * Hf_ref["CC"] + d * Hf_ref.get("C=C", 0) - x * Hf_ref["C"] - dH
        out["dHr_BSR"] = dH
    # HD: target + y C2H6 -> n2 C3H8 + n3 iC4H10 + n4 neoC5H12 ; y = (2n2+3n3+4n4-n1)/2
    need = ("CC", "CCC", "CC(C)C", "CC(C)(C)C")
    if c["saturated"] and c["nC"] >= 3 and all(k in H for k in need):
        y = (2 * c["n2"] + 3 * c["n3"] + 4 * c["n4"] - c["n1"]) / 2
        prod = c["n2"] * H["CCC"] + c["n3"] * H["CC(C)C"] + c["n4"] * H["CC(C)(C)C"]
        prod_f = c["n2"] * Hf_ref["CCC"] + c["n3"] * Hf_ref["CC(C)C"] + c["n4"] * Hf_ref["CC(C)(C)C"]
        dH = (prod - Ht - y * H["CC"]) * EH2KJ
        out["dHf_HD"] = prod_f - y * Hf_ref["CC"] - dH
        out["strain_HD"] = -dH          # positive = strained (reaction releases strain)
        out["strain_per_C"] = -dH / c["nC"]
        if c["n3MR"] and delta3 is not None:
            out["dHf_HD3"] = out["dHf_HD"] + c["n3MR"] * delta3
        elif delta3 is not None:
            out["dHf_HD3"] = out["dHf_HD"]
    return out

# ------------------------------------------------------------------ surface analysis
def surface_descriptors(rec, dm_path, iso=0.001, h=0.25, pad=6.0, chunk=400):
    """Volume/area of the rho=iso surface and area-weighted ESP statistics on it."""
    from pyscf import gto, df
    from pyscf.dft import numint
    from skimage.measure import marching_cubes
    basis = rec["sp_level"].split("/")[1]
    atom = [(r[0], tuple(r[1:])) for r in rec["xyz_ang"]]
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", verbose=0)
    dm = np.load(dm_path)
    xyz = mol.atom_coords()  # Bohr
    lo, hi = xyz.min(0) - pad, xyz.max(0) + pad
    axes = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    rho = np.empty(len(G))
    for i in range(0, len(G), 20000):
        ao = numint.eval_ao(mol, G[i:i + 20000])
        rho[i:i + 20000] = numint.eval_rho(mol, ao, dm)
    rho = rho.reshape([len(a) for a in axes])
    verts, faces, _, _ = marching_cubes(rho, level=iso, spacing=(h, h, h))
    verts += lo
    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area_t = 0.5 * np.linalg.norm(cross, axis=1)
    vol = abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0
    w = np.zeros(len(verts)); np.add.at(w, faces.ravel(), np.repeat(area_t / 3, 3))
    # ESP at vertices
    Z = mol.atom_charges()
    vnuc = (Z[None, :] / np.linalg.norm(verts[:, None, :] - xyz[None], axis=2)).sum(1)
    vel = np.empty(len(verts))
    for i in range(0, len(verts), chunk):
        fm = gto.fakemol_for_charges(verts[i:i + chunk])
        vel[i:i + chunk] = np.einsum("ijp,ij->p", df.incore.aux_e2(mol, fm), dm)
    V = (vnuc - vel) * EH2KCAL                      # kcal/mol
    pos, neg = V > 0, V < 0
    def wvar(x, ww):
        m = np.average(x, weights=ww); return float(np.average((x - m) ** 2, weights=ww)), float(m)
    s2p, mp = wvar(V[pos], w[pos]) if pos.any() else (0.0, 0.0)
    s2n, mn = wvar(V[neg], w[neg]) if neg.any() else (0.0, 0.0)
    s2t = s2p + s2n
    nu = s2p * s2n / s2t ** 2 if s2t > 0 else 0.0
    return {"V_A3": vol * BOHR2ANG ** 3, "SA_A2": area_t.sum() * BOHR2ANG ** 2,
            "Vs_max": float(V.max()), "Vs_min": float(V.min()), "Vs_pos_mean": mp, "Vs_neg_mean": mn,
            "sig2_pos": s2p, "sig2_neg": s2n, "sig2_tot": s2t, "nu": nu, "nu_sig2tot": nu * s2t,
            "n_vertices": int(len(verts)), "iso_au": iso, "grid_bohr": h}

# ------------------------------------------------------------------ fitting
def lstsq_fit(X, y):
    A = np.column_stack([X, np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    loo = []
    if len(y) > A.shape[1] + 1:
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            ci, *_ = np.linalg.lstsq(A[m], y[m], rcond=None); loo.append(float(A[i] @ ci - y[i]))
    return coef, pred, loo

def parity(x, y, labels, title, unit, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.scatter(x, y, s=18, color="#1f5aa6", edgecolor="white", linewidth=0.5, zorder=3)
    lo, hi = min(min(x), min(y)), max(max(x), max(y)); pad = 0.05 * (hi - lo or 1)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.5", lw=0.8, zorder=1)
    for xi, yi, l in zip(x, y, labels):
        ax.annotate(l, (xi, yi), fontsize=5, xytext=(2, 2), textcoords="offset points", color="0.3")
    ax.set_xlabel(f"Experimental ({unit})", fontsize=8); ax.set_ylabel(f"Computed ({unit})", fontsize=8)
    ax.set_title(title, fontsize=8); ax.tick_params(labelsize=7); ax.set_aspect("equal", "box")
    fig.tight_layout(); fig.savefig(path, dpi=600); plt.close(fig)

def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmark_hydrocarbons.csv")
    ap.add_argument("--results", default="bench_results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--no-surface", action="store_true")
    ap.add_argument("--grid", type=float, default=0.25, help="surface grid spacing (Bohr)")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)

    exp = {r["id"]: r for r in csv.DictReader(open(args.csv, encoding="utf-8"))}
    recs = {}
    for f in glob.glob(os.path.join(args.results, "*.json")):
        r = json.load(open(f))
        if r.get("n_imag", 1) == 0:
            recs[r["id"]] = r; continue
        # small imaginary modes (< IMAG_TOL cm-1, soft torsions / grid noise) are tolerated and flagged
        hp = f.replace(".json", "_hess.npy"); imax = None
        if os.path.exists(hp):
            from pyscf import gto
            from pyscf.hessian import thermo
            m = gto.M(atom=[(a[0], a[1:]) for a in r["xyz_ang"]], basis="sto-3g", unit="Angstrom", verbose=0)
            w = np.asarray(thermo.harmonic_analysis(m, np.load(hp))["freq_wavenumber"])
            imax = float(np.abs(np.imag(w)).max())
        if imax is not None and imax < IMAG_TOL:
            r["imag_note"] = f"{r['n_imag']} imaginary mode(s), max {imax:.0f}i cm-1 (tolerated)"
            recs[r["id"]] = r; print(f"kept {r['id']}: {r['imag_note']}")
        else:
            print(f"excluded {r['id']}: {r.get('n_imag')} imaginary frequencies (max {imax}i) - re-optimise")
    print(f"{len(recs)} valid DFT results")
    H = {r["smiles"]: r["H298_Eh"] for r in recs.values()}
    Hf_ref = dict(REF_FALLBACK)
    for r in exp.values():
        if r["smiles"] in ("C", "CC", "CCC", "CC(C)C", "CC(C)(C)C", "C=C") and fnum(r["dHf_gas_kJmol"]) is not None:
            Hf_ref[r["smiles"]] = fnum(r["dHf_gas_kJmol"])
    report = ["# Benchmark analysis report", "",
              f"DFT results used: {len(recs)}. Reference ΔfH(gas): " +
              ", ".join(f"{k} {v}" for k, v in Hf_ref.items()), ""]

    # ---- thermochemistry
    # HD-3MR: cyclopropane used as an additional reference species. Equivalent to adding, per
    # three-membered ring, delta3 = ΔfH_exp(cyclopropane) - ΔfH_HD(cyclopropane). No fitting beyond that.
    delta3 = None
    cpr = next((r for r in recs.values() if r["smiles"] == "C1CC1"), None)
    cpr_exp = next((fnum(e["dHf_gas_kJmol"]) for e in exp.values() if e["smiles"] == "C1CC1"), None)
    if cpr is not None and cpr_exp is not None:
        delta3 = cpr_exp - reaction_dHf(cpr, H, Hf_ref)["dHf_HD"]
        report += [f"HD-3MR ring correction (cyclopropane-anchored): delta3 = {delta3:+.2f} kJ/mol per 3-membered ring", ""]
    thermo_rows = []
    refs = {"C", "CC", "CCC", "CC(C)C", "CC(C)(C)C", "C=C"}
    for iid, r in sorted(recs.items()):
        e = exp.get(iid, {}); row = {"id": iid, "name": r["name"], "dHf_gas_exp": fnum(e.get("dHf_gas_kJmol"))}
        if r["smiles"] not in refs:
            row.update({k: round(v, 2) for k, v in reaction_dHf(r, H, Hf_ref, delta3).items()})
        if r["smiles"] == "C1CC1":
            row.pop("dHf_HD3", None)   # anchor, not a test
        for s in ("BSR", "HD", "HD3"):
            if row.get(f"dHf_{s}") is not None and row["dHf_gas_exp"] is not None:
                row[f"err_{s}"] = round(row[f"dHf_{s}"] - row["dHf_gas_exp"], 2)
        row["flags"] = e.get("flags", "")
        thermo_rows.append(row)
    write_csv(os.path.join(args.out, "thermo_dHf_gas.csv"), thermo_rows)
    report += ["## ΔfH(gas) vs experiment (kJ/mol)", "", "| Scheme | n | MSE | MAE | RMSE | MaxAE |", "|---|---|---|---|---|---|"]
    for s in ("BSR", "HD", "HD3"):
        st = stats([r.get(f"err_{s}") for r in thermo_rows])
        if st["n"]:
            report.append(f"| {s} | {st['n']} | {st['MSE']:.1f} | {st['MAE']:.1f} | {st['RMSE']:.1f} | {st['MaxAE']:.1f} |")
            pts = [(r["dHf_gas_exp"], r[f"dHf_{s}"], r["id"]) for r in thermo_rows if r.get(f"err_{s}") is not None]
            parity(*zip(*pts), f"ΔfH(gas), {s}", "kJ/mol", os.path.join(args.out, f"parity_dHf_{s}.png"))
    report += ["", "Entries flagged as literature conflicts are included above; see thermo_dHf_gas.csv `flags`.", ""]

    # ---- surface descriptors
    if args.no_surface:
        write_report(args.out, report); return
    surf = []
    for iid, r in sorted(recs.items()):
        p = os.path.join(args.results, f"{iid}_dm_sp.npy")
        if not os.path.exists(p) or not r.get("sp_level"):
            continue
        d = surface_descriptors(r, p, h=args.grid)
        e = exp.get(iid, {})
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        d.update({"id": iid, "name": r["name"], "M": Descriptors.MolWt(Chem.MolFromSmiles(r["smiles"])),
                  "phase": e.get("phase_298K"), "rho_exp": fnum(e.get("density_g_cm3")),
                  "dHphase_exp": fnum(e.get("dH_vap_or_sub_kJmol"))})
        surf.append(d); print(f"surface {iid}: V={d['V_A3']:.1f} Å3, nu*sig2={d['nu_sig2tot']:.2f}")
    write_csv(os.path.join(args.out, "surface_descriptors.csv"),
              [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()} for d in surf])

    coeffs = {}
    def fit_block(name, rows, X_fn, y_fn, lit_fn, unit):
        nonlocal report
        rows = [d for d in rows if y_fn(d) is not None]
        report += [f"## {name} model", ""]
        if not rows:
            report += ["No experimental data with matching DFT results.", ""]; return
        y = np.array([y_fn(d) for d in rows]); lit = np.array([lit_fn(d) for d in rows])
        out = [{"id": d["id"], "name": d["name"], "exp": round(y_fn(d), 4), "lit_model": round(l, 4)} for d, l in zip(rows, lit)]
        st_l = stats(lit - y)
        report.append(f"Literature model ({LIT[name]['ref']}): n={st_l['n']}, MAE={st_l['MAE']:.3g} {unit}, RMSE={st_l['RMSE']:.3g}")
        X = np.array([X_fn(d) for d in rows])
        if len(rows) >= X.shape[1] + 2:
            coef, pred, loo = lstsq_fit(X, y); st_f = stats(pred - y)
            coeffs[name] = {"coef": [float(c) for c in coef], "form": LIT[name]["form"], "n": len(rows),
                            "MAE_fit": st_f["MAE"], "MAE_LOO": stats(loo)["MAE"] if loo else None}
            report.append(f"Refitted: coef={['%.4g' % c for c in coef]}, n={len(rows)}, MAE={st_f['MAE']:.3g} {unit}" +
                          (f", leave-one-out MAE={stats(loo)['MAE']:.3g}" if loo else ""))
            for o, p_ in zip(out, pred): o["refit"] = round(float(p_), 4)
            parity(y, pred, [d["id"] for d in rows], f"{name} (refit)", unit, os.path.join(args.out, f"parity_{name}.png"))
        else:
            report.append(f"Too few points to refit ({len(rows)} < {X.shape[1] + 2}); collect more experimental data.")
        write_csv(os.path.join(args.out, f"fit_{name}.csv"), out); report.append("")

    L = LIT
    fit_block("density", surf, lambda d: [d["M"] / d["V_A3"], d["nu_sig2tot"]], lambda d: d["rho_exp"],
              lambda d: L["density"]["alpha"] * d["M"] / d["V_A3"] + L["density"]["beta"] * d["nu_sig2tot"] + L["density"]["gamma"], "g/cm³")
    fit_block("dHvap", [d for d in surf if d["phase"] == "liquid"],
              lambda d: [np.sqrt(d["SA_A2"]), np.sqrt(d["nu_sig2tot"])], lambda d: d["dHphase_exp"],
              lambda d: KCAL2KJ * (L["dHvap"]["a"] * np.sqrt(d["SA_A2"]) + L["dHvap"]["b"] * np.sqrt(d["nu_sig2tot"]) + L["dHvap"]["c"]), "kJ/mol")
    fit_block("dHsub", [d for d in surf if d["phase"] == "solid"],
              lambda d: [d["SA_A2"] ** 2, np.sqrt(d["nu_sig2tot"])], lambda d: d["dHphase_exp"],
              lambda d: KCAL2KJ * (L["dHsub"]["a"] * d["SA_A2"] ** 2 + L["dHsub"]["b"] * np.sqrt(d["nu_sig2tot"]) + L["dHsub"]["c"]), "kJ/mol")
    json.dump(coeffs, open(os.path.join(args.out, "fit_coefficients.json"), "w"), indent=1)
    write_report(args.out, report)

def write_report(out, lines):
    open(os.path.join(out, "benchmark_report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
