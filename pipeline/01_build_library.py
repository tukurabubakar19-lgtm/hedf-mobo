"""01_build_library.py — enumerate mono- and disubstituted hydrocarbon derivatives of a scaffold.

Output: library_<scaffold>.csv with columns
  mol_id, smiles, scaffold, n_substituents, substituents, n_carbons, sa_score, formula, n_new_stereocentres
and library_<scaffold>_log.json (counts at each stage, settings).

Rules (frozen for Paper 1; change only with a version bump):
  * C/H only. 15 substituent types:
      12 point groups on a C–H:  methyl, ethyl, n-propyl, isopropyl, tert-butyl, vinyl, ethynyl,
                                 cyclopropyl, cyclobutyl, cyclopentyl, cyclopropylmethyl, allyl
       2 gem (spiro) rings on a CH2:  spiro-cyclopropane, spiro-cyclobutane
       1 fused cyclopropane on a C–C bond whose two carbons both carry H
  * Depth: all single modifications and all ordered-free pairs of modifications (mono + di).
  * Built on a 3D scaffold by replacing explicit H atoms: the scaffold stereochemistry is fixed and
    every new stereocentre is defined by the H it replaces (exo/endo faces are distinct entries,
    because density and ΔHf differ between them). Fused cyclopropanes only from syn H pairs.
  * Filters: n_carbons <= MAX_C; SA score <= SA(parent) + SA_DELTA (default 1.5); RDKit sanitisable.
    An absolute SA cutoff is not used: Ertl–Schuffenhauer SA penalises bridged rings and
    stereocentres, so JP-10 itself scores 4.12 and the commercial fuel RJ-4 4.79 (> 4.5).
    The relative rule keeps RJ-4-like molecules (parent + 0.67). SA is still reported per molecule
    and can be used as a soft constraint/objective in MOBO.

Usage:  python 01_build_library.py --scaffold JP10 [--max-c 16] [--max-sa 4.5]
"""
import argparse, csv, itertools, json, os, sys
import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms
from rdkit.Geometry import Point3D
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402
RDLogger.DisableLog("rdApp.*")

# scaffold SMILES (stereo fixed) and atom-index -> von Baeyer locant maps
SCAFFOLDS = {
    "JP10": {"name": "exo-tetrahydrodicyclopentadiene (exo-tricyclo[5.2.1.0^2,6]decane)",
             "smiles": "C1C[C@@H]2[C@H]3CC[C@H](C3)[C@@H]2C1",
             "locants": {3: "C1", 2: "C2", 1: "C3", 0: "C4", 9: "C5", 8: "C6", 6: "C7", 5: "C8", 4: "C9", 7: "C10"}},
    # decalin (bicyclo[4.4.0]decane); SMILES atom order 0..9 = C2, C3, C4, C4a, C5, C6, C7, C8, C8a, C1
    "DECT": {"name": "trans-decalin", "smiles": "C1CC[C@H]2CCCC[C@@H]2C1",
             "locants": {9: "C1", 0: "C2", 1: "C3", 2: "C4", 3: "C4a", 4: "C5", 5: "C6", 6: "C7", 7: "C8", 8: "C8a"}},
    "DECC": {"name": "cis-decalin", "smiles": "C1CC[C@H]2CCCC[C@H]2C1",
             "locants": {9: "C1", 0: "C2", 1: "C3", 2: "C4", 3: "C4a", 4: "C5", 5: "C6", 6: "C7", 7: "C8", 8: "C8a"}},
}

POINT = {  # fragment SMILES, attachment atom = first atom
    "methyl": "C", "ethyl": "CC", "n-propyl": "CCC", "isopropyl": "C(C)C", "tert-butyl": "C(C)(C)C",
    "vinyl": "C=C", "ethynyl": "C#C", "cyclopropyl": "C1CC1", "cyclobutyl": "C1CCC1",
    "cyclopentyl": "C1CCCC1", "cyclopropylmethyl": "CC1CC1", "allyl": "CC=C",
}
UNSATURATED = {"vinyl", "ethynyl", "allyl"}   # excluded with --saturated (Paper 1 decision, 2026-11-08)
SPIRO = {"spiro-cyclopropane": 2, "spiro-cyclobutane": 3}   # number of added ring carbons
FUSED = {"fused-cyclopropane": 1}

# ---------------------------------------------------------------- 3D-anchored construction
# Every modification replaces specific explicit H atoms of a 3D scaffold, so the stereochemistry
# of each new attachment is defined by the position of the H it replaces (no stereo guessing).
def scaffold_3d(smiles, seed=7):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3(); p.randomSeed = seed
    AllChem.EmbedMolecule(m, p); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    return m

def modifications(scafH):
    """Single modifications defined on explicit H atoms: (name, kind, H-atom indices, payload)."""
    mods = []
    conf = scafH.GetConformer()
    for a in scafH.GetAtoms():
        if a.GetSymbol() != "C":
            continue
        hs = [n.GetIdx() for n in a.GetNeighbors() if n.GetSymbol() == "H"]
        for h in hs:
            for name, frag in POINT.items():
                mods.append((name, "point", (h,), frag))
        if len(hs) == 2:
            for name, k in SPIRO.items():
                mods.append((name, "spiro", tuple(hs), k))
    for b in scafH.GetBonds():
        i, j = b.GetBeginAtom(), b.GetEndAtom()
        if i.GetSymbol() != "C" or j.GetSymbol() != "C":
            continue
        for hi in [n.GetIdx() for n in i.GetNeighbors() if n.GetSymbol() == "H"]:
            for hj in [n.GetIdx() for n in j.GetNeighbors() if n.GetSymbol() == "H"]:
                d = rdMolTransforms.GetDihedralDeg(conf, hi, i.GetIdx(), j.GetIdx(), hj)
                if abs(d) < 50:   # only syn (cis, eclipsed-ish) H pairs can close a cyclopropane; trans pairs in rings reach ~80°
                    mods.append(("fused-cyclopropane", "fused", (hi, hj), None))
    return mods

def apply(scafH, mods):
    """Apply modifications on a copy of the 3D scaffold; return heavy-atom mol with 3D stereo or None."""
    used = [h for _, _, hs, _ in mods for h in hs]
    if len(used) != len(set(used)):
        return None
    rw = Chem.RWMol(scafH)
    conf = rw.GetConformer()
    pos = lambda i: np.array(conf.GetAtomPosition(i))
    def new_atom(xyz, z=6):
        idx = rw.AddAtom(Chem.Atom(z)); conf.SetAtomPosition(idx, Point3D(*xyz)); return idx
    def to_carbon(h):
        heavy = rw.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()
        v = pos(h) - pos(heavy); xyz = pos(heavy) + 1.53 * v / np.linalg.norm(v)
        rw.GetAtomWithIdx(h).SetAtomicNum(6); conf.SetAtomPosition(h, Point3D(*xyz))
        return h, xyz, v / np.linalg.norm(v)
    for name, kind, hs, payload in mods:
        if kind == "point":
            c0, xyz, u = to_carbon(hs[0])
            frag = Chem.MolFromSmiles(payload)
            idx = {0: c0}
            for a in frag.GetAtoms():
                if a.GetIdx() == 0:
                    continue
                idx[a.GetIdx()] = new_atom(xyz + u * 1.5 * a.GetIdx() + np.array([0.3, -0.2, 0.1]) * a.GetIdx())
            for b in frag.GetBonds():
                rw.AddBond(idx[b.GetBeginAtomIdx()], idx[b.GetEndAtomIdx()], b.GetBondType())
        elif kind == "spiro":
            c1, x1, u1 = to_carbon(hs[0]); c2, x2, u2 = to_carbon(hs[1])
            if payload == 2:
                rw.AddBond(c1, c2, Chem.BondType.SINGLE)
            else:
                c3 = new_atom((x1 + x2) / 2 + 0.8 * (u1 + u2))
                rw.AddBond(c1, c3, Chem.BondType.SINGLE); rw.AddBond(c3, c2, Chem.BondType.SINGLE)
        else:  # fused cyclopropane: first H -> CH2 bridging carbon, second H removed, bond to its carbon
            hi, hj = hs
            cj = rw.GetAtomWithIdx(hj).GetNeighbors()[0].GetIdx()
            mid = (pos(hi) + pos(hj)) / 2
            c, _, _ = to_carbon(hi); conf.SetAtomPosition(c, Point3D(*mid))
            rw.GetAtomWithIdx(hj).SetAtomicNum(0)       # mark for deletion
            rw.AddBond(c, cj, Chem.BondType.SINGLE)
    for i in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        rw.RemoveAtom(i)
    m = rw.GetMol()
    try:
        m = Chem.RemoveHs(m, sanitize=False)
        for a in m.GetAtoms():
            a.SetNoImplicit(False); a.SetNumExplicitHs(0)
        Chem.SanitizeMol(m)
        Chem.AssignStereochemistryFrom3D(m)
    except Exception:
        return None
    return m

def label(mods, locants, scafH):
    def loc(h):
        c = scafH.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx(); return locants.get(c, str(c))
    out = []
    for name, kind, hs, _ in mods:
        sites = [loc(hs[0])] if kind == "spiro" else [loc(h) for h in hs]
        out.append(f"{name}@{'-'.join(sites)}")
    return ";".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffold", default="JP10")
    ap.add_argument("--max-c", type=int, default=16)
    ap.add_argument("--sa-delta", type=float, default=1.5, help="keep SA <= SA(parent) + delta")
    ap.add_argument("--out", default=".")
    ap.add_argument("--saturated", action="store_true", help="drop vinyl/ethynyl/allyl (HD scheme needs sp3 C)")
    args = ap.parse_args()
    S = SCAFFOLDS[args.scaffold]
    scaf = Chem.MolFromSmiles(S["smiles"])
    scafH = scaffold_3d(S["smiles"])
    assert Chem.MolToSmiles(Chem.RemoveHs(scafH)) == Chem.MolToSmiles(scaf), "3D scaffold lost stereo"
    if args.saturated:
        for k in UNSATURATED:
            POINT.pop(k)
    mods = modifications(scafH)
    combos = [(m,) for m in mods] + list(itertools.combinations(mods, 2))
    log = {"scaffold": args.scaffold, "scaffold_smiles": S["smiles"], "n_single_modifications": len(mods),
           "n_combinations_raw": len(combos), "max_c": args.max_c, "sa_delta": args.sa_delta, "saturated_only": args.saturated,
           "substituents": {**POINT, **{k: f"spiro ring +{v}C" for k, v in SPIRO.items()}, "fused-cyclopropane": "+1C bridge"}}

    seen = {}   # canonical isomeric SMILES -> record
    n_scaf_stereo = len(Chem.FindMolChiralCenters(scaf, includeUnassigned=True, useLegacyImplementation=False))
    rejected = {"h_budget_or_sanitise": 0, "max_c": 0, "sa": 0}
    for combo in combos:
        m = apply(scafH, combo)
        if m is None:
            rejected["h_budget_or_sanitise"] += 1; continue
        nC = m.GetNumAtoms()
        if nC > args.max_c:
            rejected["max_c"] += 1; continue
        smi = Chem.MolToSmiles(m)
        if smi in seen:
            continue
        iso = Chem.MolFromSmiles(smi)
        unassigned = [c for c in Chem.FindMolChiralCenters(iso, includeUnassigned=True, useLegacyImplementation=False) if c[1] == "?"]
        if unassigned:
            rejected["unassigned_stereo"] = rejected.get("unassigned_stereo", 0) + 1; continue
        seen[smi] = {"smiles": smi, "n_substituents": len(combo), "substituents": label(combo, S["locants"], scafH),
                     "n_carbons": nC, "formula": CalcMolFormula(iso),
                     "n_new_stereocentres": len(Chem.FindMolChiralCenters(iso, useLegacyImplementation=False)) - n_scaf_stereo}
    log["n_unique_before_sa"] = len(seen)
    sa_parent = sascorer.calculateScore(scaf); max_sa = sa_parent + args.sa_delta
    log.update(sa_parent=round(sa_parent, 3), sa_cutoff=round(max_sa, 3))
    n_abs45 = 0
    rows = []
    for rec in seen.values():
        sa = sascorer.calculateScore(Chem.MolFromSmiles(rec["smiles"]))
        n_abs45 += sa <= 4.5
        if sa > max_sa:
            rejected["sa"] += 1; continue
        rec["sa_score"] = round(sa, 3); rows.append(rec)
    log["n_passing_absolute_SA_4.5"] = n_abs45
    rows.sort(key=lambda r: (r["n_substituents"], r["n_carbons"], r["substituents"], r["smiles"]))
    # include the parent scaffold as entry 0 (reference point for the hypervolume)
    parent = {"smiles": Chem.MolToSmiles(scaf), "n_substituents": 0, "substituents": "parent",
              "n_carbons": scaf.GetNumAtoms(), "formula": CalcMolFormula(scaf), "n_new_stereocentres": 0,
              "sa_score": round(sascorer.calculateScore(scaf), 3)}
    rows = [parent] + rows
    for k, r in enumerate(rows):
        r["mol_id"] = f"{args.scaffold}-{k:05d}"; r["scaffold"] = args.scaffold
    log.update(rejected=rejected, n_final=len(rows),
               n_mono=sum(r["n_substituents"] == 1 for r in rows), n_di=sum(r["n_substituents"] == 2 for r in rows))
    cols = ["mol_id", "smiles", "scaffold", "n_substituents", "substituents", "n_carbons", "sa_score",
            "formula", "n_new_stereocentres"]
    path = os.path.join(args.out, f"library_{args.scaffold}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({c: r[c] for c in cols})
    json.dump(log, open(os.path.join(args.out, f"library_{args.scaffold}_log.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "substituents"}, indent=1))

if __name__ == "__main__":
    main()
