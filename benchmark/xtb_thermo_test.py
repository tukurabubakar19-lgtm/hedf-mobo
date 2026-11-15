import json, glob, numpy as np, csv
from pyscf import gto
from pyscf.hessian import thermo
from tblite.interface import Calculator
import importlib.util
spec=importlib.util.spec_from_file_location('a','03_analyze_benchmark.py'); a=importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
B=0.529177210903
class Dummy:  # minimal object for pyscf thermo
    def __init__(s, mol): s.mol=mol; s.e_tot=0.0
def xtb_hess(nums, xyz_bohr, step=5e-3):
    calc=Calculator("GFN2-xTB", nums, xyz_bohr); calc.set("verbosity",0)
    n=len(nums); H=np.zeros((3*n,3*n))
    for i in range(n):
        for k in range(3):
            g=[]
            for s in (1,-1):
                x=xyz_bohr.copy(); x[i,k]+=s*step; calc.update(x); g.append(calc.singlepoint().get("gradient").ravel())
            H[3*i+k]=(g[0]-g[1])/(2*step)
    H=0.5*(H+H.T); return H.reshape(n,3,n,3).transpose(0,2,1,3)
def xtb_opt(nums, x0):
    from scipy.optimize import minimize
    calc=Calculator("GFN2-xTB", nums, x0); calc.set("verbosity",0)
    def fg(x):
        calc.update(x.reshape(-1,3)); r=calc.singlepoint(); return r.get("energy"), r.get("gradient").ravel()
    r=minimize(fg, x0.ravel(), jac=True, method="L-BFGS-B", options={"gtol":1e-5,"maxiter":2000}); return r.x.reshape(-1,3)
out={}
for f in sorted(glob.glob('bench_results/*.json')):
    r=json.load(open(f))
    mol=gto.M(atom=[(x[0],x[1:]) for x in r['xyz_ang']],basis='sto-3g',unit='Angstrom',verbose=0)
    nums=mol.atom_charges(); X=mol.atom_coords()
    Xo=xtb_opt(nums,X)                 # xTB needs its own minimum for a clean Hessian
    mol_o=mol.set_geom_(Xo,unit='Bohr',inplace=False)
    h=xtb_hess(nums,Xo); fr=thermo.harmonic_analysis(mol_o,h)
    w=np.asarray(fr['freq_wavenumber']); nimag=int(np.sum(np.abs(np.imag(w))>1e-6))
    t=thermo.thermo(Dummy(mol_o), fr['freq_au'], 298.15, 101325)
    hx=float(t['H_tot'][0]-t['E0'][0])
    out[r['id']]={'H_corr_dft':r['H_corr_Eh'],'H_corr_xtb':hx,'nimag_xtb':nimag,'smiles':r['smiles'],'name':r['name'],'E_sp':r['E_sp_Eh']}
    print(r['id'], round((hx-r['H_corr_Eh'])*2625.5,2), 'kJ/mol', nimag, flush=True)
json.dump(out,open('xtb_thermo.json','w'),indent=1)
