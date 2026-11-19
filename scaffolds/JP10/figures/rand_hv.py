import numpy as np, pandas as pd, importlib.util, warnings; warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("mobo","pipeline/05_mobo.py"); mobo=importlib.util.module_from_spec(spec); spec.loader.exec_module(mobo)
r=pd.read_csv('scaffolds/JP10/runs/random_sample_JP10.csv'); r=r[r.status=='ok']
Y=np.c_[r.NHOC_v_MJL,r.NHOC_m_MJkg,-r.strain_per_C_kJmol]; ref=np.array([39.90835243841741,42.24055557498309,-9.620431119886735])
rng=np.random.default_rng(0); H=np.zeros((200,len(Y)))
for k in range(200):
    p=rng.permutation(len(Y)); Yp=Y[p]; best=0.0
    dom=np.where((Yp>ref).all(1))[0]
    for n in range(len(Y)):
        H[k,n]=mobo.hypervolume(Yp[:n+1],ref) if (n in dom) else (H[k,n-1] if n else 0.0)
np.save('rand_hv.npy',H); m=H.mean(0); print(len(Y),m[49].round(4),m[99].round(4),m[-1].round(4),m[min(149,len(m)-1)].round(4))
