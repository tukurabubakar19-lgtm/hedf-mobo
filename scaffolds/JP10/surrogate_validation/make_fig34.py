import numpy as np, pandas as pd, matplotlib, importlib.util, warnings; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import norm
warnings.filterwarnings("ignore")
spec=importlib.util.spec_from_file_location("mobo","pipeline/05_mobo.py"); mobo=importlib.util.module_from_spec(spec); spec.loader.exec_module(mobo)
ink='#1a1a1a'; C={'NHOC_v':'#1f5a96','NHOC_m':'#d55e00','strain_per_C':'#3a923a'}
LAB={'NHOC_v':'NHOC$_\\mathrm{v}$','NHOC_m':'NHOC$_\\mathrm{m}$','strain_per_C':'$\\varepsilon_\\mathrm{C}$'}
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':ink,
  'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.linewidth':0.8,'xtick.major.width':0.8,'ytick.major.width':0.8,
  'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False})
W=17.1/2.54
def letters(fig,axs):
    fig.canvas.draw(); r=fig.canvas.get_renderer()
    for a,l in zip(axs,'abcdef'):
        bb=a.get_tightbbox(r).transformed(fig.transFigure.inverted()); top=max(b.get_position().y1 for b in axs)
        fig.text(bb.x0,top+0.04,f'({l})',fontsize=9,fontweight='bold',color=ink,ha='left',va='bottom')
def save(fig,out):
    for ext in ('pdf','svg'): fig.savefig(f'{out}.{ext}',bbox_inches='tight')
    fig.savefig(out+'.png',dpi=600,bbox_inches='tight'); fig.savefig(out+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
# ---------- data
lib=pd.read_csv('scaffolds/JP10/library/library_JP10.csv')
X=np.asarray(mobo.fingerprints(lib.smiles.tolist())).astype(np.float32); on=X.sum(1)
inter=X@X.T; T=inter/(on[:,None]+on[None,:]-inter); iu=np.triu_indices(len(X),1); pair=T[iu]; np.fill_diagonal(T,-1); nn=T.max(1)
d=pd.read_csv('scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv'); sd={'NHOC_v':d.NHOC_v_MJL.std(),'NHOC_m':d.NHOC_m_MJkg.std(),'strain_per_C':d.strain_per_C_kJmol.std()}
lc=pd.read_csv('learning_curves.csv'); z=pd.read_csv('calibration_z_70_30.csv'); p=pd.read_csv('parity_70_30.csv')
# ---------- Fig 3
fig,ax=plt.subplots(1,3,figsize=(W,W*0.33),gridspec_kw={'wspace':0.45})
a=ax[0]; bins=np.linspace(0,1,41)
a.hist(pair,bins=bins,density=True,color='#9db3c8',label='all pairs'); a.hist(nn,bins=bins,density=True,histtype='step',lw=1.4,color='#1f5a96',label='nearest neighbour')
a.set_xlabel('Tanimoto similarity'); a.set_ylabel('Density'); a.set_xlim(0,1)
a.text(0.27,8.9,f'all pairs\nmedian {np.median(pair):.2f}',fontsize=7,color='#5a7894',va='center')
a.text(0.63,4.6,f'nearest\nneighbour\nmedian {np.median(nn):.2f}',fontsize=7,color='#1f5a96',ha='right',va='center')
a=ax[1]
for o in ['NHOC_v','NHOC_m','strain_per_C']:
    g=lc[lc.obj==o].groupby('frac').RMSE; m=g.mean()/sd[o]; s=g.std()/sd[o]
    a.plot(m.index*100,m.values,'o-',ms=3,lw=1.2,color=C[o],label=LAB[o]); a.fill_between(m.index*100,m-s,m+s,color=C[o],alpha=0.15,lw=0)
a.set_xlabel('Training fraction (%)'); a.set_ylabel('Test RMSE / $\\sigma_\\mathrm{DFT}$'); a.set_ylim(0.3,0.85)
a.axvline(70,ls=':',c='0.5',lw=0.8); a.legend(frameon=False,fontsize=7,loc='upper right',handlelength=1.4); a.set_xlim(5,95)
a=ax[2]; k=np.linspace(0,3,61); a.plot(2*norm.cdf(k)-1,2*norm.cdf(k)-1,'--',c='0.45',lw=0.8)
for o in ['NHOC_v','NHOC_m','strain_per_C']:
    zz=z[z.obj==o].z.values; a.plot(2*norm.cdf(k)-1,[(zz<=kk).mean() for kk in k],lw=1.4,color=C[o],label=LAB[o])
a.set_xlabel('Expected coverage'); a.set_ylabel('Observed coverage'); a.set_xlim(0,1); a.set_ylim(0,1); a.set_aspect('equal')
a.legend(frameon=False,fontsize=7,loc='lower right',handlelength=1.4)
a.text(0.05,0.93,'well calibrated\non the diagonal',fontsize=6.5,color='0.4',va='top')
letters(fig,ax); save(fig,'scaffolds/JP10/figures/Fig3_GPR_features_learning_calibration')
# ---------- Fig 4 parity
U={'NHOC_v':'NHOC$_\\mathrm{v}$ (MJ L$^{-1}$)','NHOC_m':'NHOC$_\\mathrm{m}$ (MJ kg$^{-1}$)','strain_per_C':'$\\varepsilon_\\mathrm{C}$ (kJ mol$^{-1}$)'}
fig,ax=plt.subplots(1,3,figsize=(W,W*0.36),gridspec_kw={'wspace':0.5})
for a,o in zip(ax,['NHOC_v','NHOC_m','strain_per_C']):
    y,mu,s=p[o+'_dft'],p[o+'_gp'],p[o+'_sd']
    lo,hi=min(y.min(),mu.min()),max(y.max(),mu.max()); pad=0.06*(hi-lo)
    a.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',c='0.45',lw=0.8,zorder=0)
    a.errorbar(y,mu,yerr=s,fmt='none',ecolor='0.75',elinewidth=0.6,zorder=1)
    a.scatter(y,mu,s=12,color=C[o],edgecolors='white',linewidths=0.3,zorder=2)
    a.set_xlim(lo-pad,hi+pad); a.set_ylim(lo-pad,hi+pad); a.set_aspect('equal')
    e=mu-y; mae=np.abs(e).mean(); rmse=np.sqrt((e**2).mean()); r2=1-(e**2).sum()/((y-y.mean())**2).sum()
    a.text(0.05,0.95,f'MAE = {mae:.2f}\nRMSE = {rmse:.2f}\nR$^2$ = {r2:.2f}',transform=a.transAxes,va='top',fontsize=7)
    a.set_xlabel('DFT '+U[o]); a.set_ylabel('GPR '+U[o])
letters(fig,ax); save(fig,'scaffolds/JP10/figures/Fig4_GPR_parity')
print('pair median',np.median(pair),'nn median',np.median(nn))
