import numpy as np, pandas as pd, torch, warnings, importlib.util; warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("mobo","pipeline/05_mobo.py"); mobo=importlib.util.module_from_spec(spec); spec.loader.exec_module(mobo)
out=[]
for s in (0,1,2):
    d=pd.read_csv(f'scaffolds/JP10/runs/mobo_JP10_mobo_seed{s}.csv'); d=d[d.status=='ok'].reset_index(drop=True)
    X=torch.tensor(np.asarray(mobo.fingerprints(d.smiles.tolist())),dtype=torch.double)
    Y=torch.tensor(d[['NHOC_v_MJL','NHOC_m_MJkg','f3']].values,dtype=torch.double)
    for it in sorted(d.iteration.unique()):
        if it==0: continue
        tr=np.where(d.iteration<it)[0]; te=np.where(d.iteration==it)[0]
        m=mobo.make_models(X[tr],Y[tr])
        with torch.no_grad():
            for k,gp in enumerate(m.models):
                mu=gp.posterior(X[te]).mean.squeeze(-1).numpy(); y=Y[te,k].numpy(); base=Y[tr,k].numpy().mean()
                for i in range(len(te)): out.append(dict(seed=s,it=it,obj=k,err=abs(mu[i]-y[i]),err0=abs(base-y[i])))
    print('seed',s,'done',flush=True)
o=pd.DataFrame(out); o.to_csv('lookahead_errors.csv',index=False)
for s,g in o.groupby('seed'):
    print(s,[round(g[g.obj==k].err.mean(),3) for k in range(3)],[round(g[g.obj==k].err.mean()/g[g.obj==k].err0.mean(),3) for k in range(3)])
g=o[(o.seed==0)&(o.obj==0)]; g=g.assign(b=pd.cut(g.it,[0,11,22,33,44,55],labels=False))
print((g.groupby('b').err.mean()/g.groupby('b').err0.mean()).round(3).tolist())
