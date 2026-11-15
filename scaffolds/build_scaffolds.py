"""Build 50 hydrocarbon fuel scaffolds from von Baeyer names / SMILES, validate,
and count symmetry-unique substitution sites and disubstitution patterns."""
import itertools, csv
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def von_baeyer(main, secondary=()):
    """main=(a,b,c); secondary=[(x,i,j),...] -> RDKit Mol (saturated hydrocarbon)."""
    a, b, c = main
    n = a + b + c + 2
    bonds = []
    ring = list(range(1, a + b + 3))           # 1 .. a+b+2 around the main ring
    for k in range(len(ring)):
        bonds.append((ring[k], ring[(k + 1) % len(ring)]))
    bh2 = a + 2
    if c == 0:
        bonds.append((1, bh2))
    else:
        mb = list(range(a + b + 3, a + b + c + 3))
        chain = [1] + mb + [bh2]
        bonds += list(zip(chain, chain[1:]))
    nxt = n + 1
    for x, i, j in secondary:
        if x == 0:
            bonds.append((i, j))
        else:
            new = list(range(nxt, nxt + x)); nxt += x
            chain = [i] + new + [j]
            bonds += list(zip(chain, chain[1:]))
    natoms = nxt - 1
    rw = Chem.RWMol()
    for _ in range(natoms):
        rw.AddAtom(Chem.Atom(6))
    for i, j in bonds:
        rw.AddBond(i - 1, j - 1, Chem.BondType.SINGLE)
    m = rw.GetMol(); Chem.SanitizeMol(m)
    return m


def from_bonds(natoms, bonds):
    rw = Chem.RWMol()
    for _ in range(natoms):
        rw.AddAtom(Chem.Atom(6))
    for i, j in bonds:
        rw.AddBond(i, j, Chem.BondType.SINGLE)
    m = rw.GetMol(); Chem.SanitizeMol(m)
    return m


S = Chem.MolFromSmiles
VB = von_baeyer
# THTCPD: cyclopentane-norbornane-norbornane linearly fused (hydrogenated tricyclopentadiene)
thtcpd = from_bonds(15, [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(5,6),(6,2),
                         (3,7),(7,8),(8,9),(9,4),
                         (1,10),(0,11),(10,12),(12,13),(13,11),(10,14),(14,11)])

# (family, name, mol, expected formula, note)
SCAFFOLDS = [
 # A. Strained cages & small rings
 ("A","Cubane", VB((4,2,0),[(0,2,5),(0,3,8),(0,4,7)]), "C8H8", "Benchmark strained cage; highest density CH cage"),
 ("A","Cuneane", VB((3,3,0),[(0,2,4),(0,3,7),(0,6,8)]), "C8H8", "Cubane valence isomer (Ag+ rearrangement)"),
 ("A","Prismane", VB((2,2,0),[(0,2,6),(0,3,5)]), "C6H6", "Theoretical upper limit of strain"),
 ("A","Homocubane", VB((4,3,0),[(0,2,5),(0,3,8),(0,4,7)]), "C9H10", "CH2-inserted cubane"),
 ("A","1,3-Bishomocubane", VB((5,3,0),[(0,2,5),(0,3,9),(0,4,8)]), "C10H12", "Studied HEDM/fuel cage (nitromethylene derivatives)"),
 ("A","Basketane", VB((4,4,0),[(0,2,5),(0,3,8),(0,4,7)]), "C10H12", "1,1'-Bishomocubane"),
 ("A","PCU (pentacycloundecane)", VB((5,4,0),[(0,2,6),(0,3,10),(0,5,9)]), "C11H14", "From Cookson's dione; proposed HED fuel"),
 ("A","Pentaprismane", VB((5,3,0),[(0,2,6),(0,3,10),(0,4,9),(0,5,8)]), "C10H10", "Eaton cage; synthesis-limited upper bound"),
 ("A","Quadricyclane", VB((3,2,0),[(0,2,7),(0,4,6)]), "C7H8", "Known HED fuel additive / MOST isomer"),
 ("A","Bicyclo[1.1.1]pentane", VB((1,1,1)), "C5H8", "Accessible via [1.1.1]propellane"),
 ("A","Bicyclo[1.1.0]butane", VB((1,1,0)), "C4H6", "Highest heat of combustion motif"),
 ("A","Bicyclo[2.1.0]pentane (housane)", VB((2,1,0)), "C5H8", "Fused cyclopropane-cyclobutane"),
 ("A","Bicyclo[2.2.0]hexane", VB((2,2,0)), "C6H10", "Fused cyclobutanes (Dewar-type)"),
 ("A","[2]-Ladderane (tricyclo[4.2.0.0(2,5)]octane)", VB((4,2,0),[(0,2,5)]), "C8H12", "Ladderane cyclobutane chain"),
 ("A","Spiropentane", S("C1CC12CC2"), "C5H8", "Smallest spiro hydrocarbon"),
 ("A","[3]-Triangulane", S("C1CC12CC23CC3"), "C7H10", "Spiro-linked cyclopropanes"),
 # B. Diamondoids & bridged polycyclics
 ("B","Adamantane", VB((3,3,1),[(1,3,7)]), "C10H16", "Diamondoid fuel base; high density, high m.p."),
 ("B","Diamantane", VB((7,3,1),[(1,4,12),(0,2,7),(0,6,11)]), "C14H20", "Higher diamondoid"),
 ("B","Twistane", VB((4,4,0),[(0,3,8)]), "C10H16", "Adamantane isomer, D2 twist-boat"),
 ("B","Noradamantane", VB((3,3,1),[(0,3,7)]), "C9H14", "Contracted adamantane, more strain"),
 ("B","Protoadamantane", VB((4,3,1),[(0,3,8)]), "C10H16", "Adamantane isomer"),
 ("B","Homoadamantane", VB((4,3,1),[(1,3,8)]), "C11H18", "Expanded adamantane"),
 ("B","Iceane", VB((5,3,1),[(1,2,6),(0,4,9)]), "C12H18", "Wurtzite-like cage"),
 ("B","Bicyclo[2.2.2]octane", VB((2,2,2)), "C8H14", "Rigid bridged bicycle"),
 ("B","Bicyclo[3.3.1]nonane", VB((3,3,1)), "C9H16", "Adamantane precursor bicycle"),
 ("B","Bicyclo[3.2.1]octane", VB((3,2,1)), "C8H14", "Bridged bicycle"),
 ("B","Norbornane", VB((2,2,1)), "C7H12", "Core of JP-10 / RJ-series fuels"),
 ("B","Norbornadiene", S("C1=CC2C=CC1C2"), "C7H8", "Unsaturated HED fuel; QC precursor"),
 # C. Fused polycyclics / existing fuels
 ("C","exo-THDCPD (JP-10)", VB((5,2,1),[(0,2,6)]), "C10H16", "Military benchmark fuel (exo isomer)"),
 ("C","THTCPD (tetrahydrotricyclopentadiene)", thtcpd, "C15H22", "High-density CPD trimer fuel"),
 ("C","TCD (tetracyclo[6.2.1.1(3,6).0(2,7)]dodecane)", VB((6,2,1),[(1,3,6),(0,2,7)]), "C12H18", "Perhydrodimethanonaphthalene, HD fuels"),
 ("C","Decalin", VB((4,4,0)), "C10H18", "Coal/naphthalene-derived HED base"),
 ("C","Hydrindane", VB((4,3,0)), "C9H16", "Fused 6-5 bicycle"),
 ("C","Tricyclo[6.2.1.0(2,7)]undecane", VB((6,2,1),[(0,2,7)]), "C11H18", "Norbornane-fused cyclohexane (CPD+diene)"),
 ("C","Perhydrofluorene", VB((7,4,0),[(0,2,7)]), "C13H22", "Fused 6-5-6 tricycle"),
 ("C","Perhydrophenanthrene", VB((8,4,0),[(0,2,7)]), "C14H24", "Fused 6-6-6 angular tricycle"),
 ("C","Perhydroanthracene", VB((8,4,0),[(0,3,8)]), "C14H24", "Fused 6-6-6 linear tricycle"),
 ("C","Bicyclohexyl", S("C1CCC(CC1)C1CCCCC1"), "C12H22", "Linked rings; jet-range cycloalkane"),
 ("C","Dicyclohexylmethane", S("C1CCC(CC1)CC1CCCCC1"), "C13H24", "Linked rings; SAF/LOHC relevant"),
 # D. Spiro & cyclopropane-fused
 ("D","Spiro[2.5]octane", S("C1CC12CCCCC2"), "C8H14", "Cyclopropanated cyclohexane"),
 ("D","Spiro[3.3]heptane", S("C1CC2(C1)CCC2"), "C7H12", "Spiro cyclobutanes"),
 ("D","Spiro[4.4]nonane", S("C1CCC2(C1)CCCC2"), "C9H16", "Spiro cyclopentanes"),
 ("D","Spiro[4.5]decane", S("C1CCC2(C1)CCCCC2"), "C10H18", "Spiro 5-6"),
 ("D","Spiro[3.5]nonane", S("C1CC2(C1)CCCCC2"), "C9H16", "Spiro 4-6 (cf. best decalin S-Cycle4 motif)"),
 ("D","Norcarane (bicyclo[4.1.0]heptane)", VB((4,1,0)), "C7H12", "Cyclopropane-fused cyclohexane"),
 # E. Bio-derived terpane skeletons (SAF)
 ("E","Pinane", S("CC1CCC2CC1C2(C)C"), "C10H18", "From alpha/beta-pinene (turpentine)"),
 ("E","Carane", S("CC1CCC2C(C1)C2(C)C"), "C10H18", "From 3-carene; cyclopropane built in"),
 ("E","Bornane (camphane)", S("CC1(C)C2CCC1(C)CC2"), "C10H18", "From camphene/camphor"),
 ("E","Thujane", S("CC1CCC2(CC12)C(C)C"), "C10H18", "From sabinene/thujene"),
 ("E","p-Menthane", S("CC1CCC(CC1)C(C)C"), "C10H20", "From limonene; monocyclic SAF reference"),
]

assert len(SCAFFOLDS) == 50, len(SCAFFOLDS)


def site_stats(mol):
    """Symmetry-unique H-bearing carbons; unique gem/vic/remote disubstitution patterns (same group)."""
    mh = Chem.AddHs(mol)
    ranks = list(Chem.CanonicalRankAtoms(mh, breakTies=False))
    hpos = [a.GetIdx() for a in mh.GetAtoms() if a.GetSymbol() == "H"]
    mono = {ranks[h] for h in hpos}
    di = set()
    for h1, h2 in itertools.combinations(hpos, 2):
        rw = Chem.RWMol(mh)
        rw.GetAtomWithIdx(h1).SetAtomicNum(0); rw.GetAtomWithIdx(h2).SetAtomicNum(0)
        m = rw.GetMol()
        di.add(Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=False), isomericSmiles=False))
    return len(mono), len(di)


rows = []
SUBST = 15
for fam, name, mol, exp, note in SCAFFOLDS:
    f = CalcMolFormula(mol)
    smi = Chem.MolToSmiles(mol)
    ri = mol.GetRingInfo()
    rings = sorted(len(r) for r in ri.AtomRings())
    nmono, ndi = site_stats(mol)
    # library size with 15 substituents, up to disubstitution (no stereo):
    lib = nmono * SUBST + ndi * SUBST * SUBST
    rows.append(dict(family=fam, name=name, formula=f, ok=(f == exp), smiles=smi,
                     rings="-".join(map(str, rings)), mono_sites=nmono, di_patterns=ndi,
                     est_library_mono_di=lib, note=note))
    print(f"{'OK ' if f==exp else 'BAD'} {name:45s} {f:8s} rings={rings} mono={nmono} di={ndi} lib~{lib}  {smi}")

with open("scaffolds/scaffolds_50.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("bad:", [r["name"] for r in rows if not r["ok"]])
