import sys, numpy as np, pandas as pd, torch, warnings, importlib.util; warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("mobo","pipeline/05_mobo.py"); mobo=importlib.util.module_from_spec(spec); spec.loader.exec_module(mobo)
d=pd.read_csv("scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv")
X=torch.tensor(np.asarray(mobo.fingerprints(d.smiles.tolist())),dtype=torch.double)
Y=torch.tensor(np.c_[d.NHOC_v_MJL,d.NHOC_m_MJkg,-d.strain_per_C_kJmol],dtype=torch.double)
names=["NHOC_v","NHOC_m","strain_per_C"]; n=len(d); rows=[]
for r in range(20):
    idx=np.random.default_rng(1000*r+70).permutation(n); ntr=int(round(0.7*n)); tr,te=idx[:ntr],idx[ntr:]
    m=mobo.make_models(X[tr],Y[tr])
    with torch.no_grad():
        for k,gp in enumerate(m.models):
            p=gp.posterior(X[te]); mu=p.mean.squeeze(-1).numpy(); sd=p.variance.squeeze(-1).clamp_min(0).sqrt().numpy(); y=Y[te,k].numpy()
            z=np.abs(mu-y)/sd
            for i in range(len(te)): rows.append(dict(rep=r,obj=names[k],z=z[i]))
pd.DataFrame(rows).to_csv("calibration_z_70_30.csv",index=False); print("ok")
