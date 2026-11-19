import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ink='#1a1a1a'
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':ink,
  'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.linewidth':0.8,'xtick.major.width':0.8,'ytick.major.width':0.8,
  'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False})
W=17.1/2.54; fig,ax=plt.subplots(1,2,figsize=(W,W*0.40),gridspec_kw={'width_ratios':[1.45,1],'wspace':0.32})
a=ax[0]; a.axvspan(0,25,color='#f0f0f0',lw=0,zorder=0); a.text(12.5,0.188,'initial\nset',ha='center',va='top',fontsize=6.5,color='0.4')
H=np.load('rand_hv.npy'); n=np.arange(1,H.shape[1]+1)
a.fill_between(n,np.percentile(H,10,0),np.percentile(H,90,0),color='0.82',lw=0); a.plot(n,H.mean(0),color='0.45',lw=1.2)
a.text(152,H.mean(0)[-1]+0.004,'random',fontsize=7,color='0.35',va='bottom')
sty={0:('#1f5a96','-','seed 0 (diversity)'),2:('#7fb0dc','--','seed 2 (diversity)'),1:('#d55e00','-','seed 1 (stratified)')}
first={0:201,2:287}
lib=pd.read_csv('scaffolds/JP10/library/library_JP10.csv').set_index('mol_id').substituents
for s in (0,2,1):
    d=pd.read_csv(f'scaffolds/JP10/runs/mobo_JP10_mobo_seed{s}.csv'); hv=d.hypervolume.ffill().values; x=np.arange(1,len(d)+1)
    c,ls,lab=sty[s]; a.plot(x,hv,color=c,ls=ls,lw=1.4,label=lab)
    if s in first:
        i=first[s]-1; a.plot([x[i]],[hv[i]],'o',ms=5,mfc='white',mec=c,mew=1.2,zorder=5)
lbl={0:(201,0.150,'first cyclopentyl\n(seed 0, eval. 201)','right'),2:(287,0.124,'first cyclopentyl\n(seed 2, eval. 287)','right')}
for s,(xx,yy,t,ha) in lbl.items():
    d=pd.read_csv(f'scaffolds/JP10/runs/mobo_JP10_mobo_seed{s}.csv'); hv=d.hypervolume.ffill().values
    a.annotate(t,xy=(xx,hv[xx-1]),xytext=(xx-12,yy if s==0 else hv[xx-1]-0.035),fontsize=6.5,ha=ha,va='center',color=sty[s][0],arrowprops=dict(arrowstyle='-',lw=0.6,color=sty[s][0]))
a.set_xlim(0,302); a.set_ylim(0,0.19); a.set_xlabel('Number of DFT evaluations'); a.set_ylabel('Hypervolume relative to JP-10')
a.legend(frameon=False,fontsize=7,loc='lower right',bbox_to_anchor=(1.0,0.12),handlelength=2.2)
b=ax[1]; o=pd.read_csv('lookahead_errors.csv'); o=o[o.seed==0].copy(); o['blk']=pd.cut(o.it,[0,11,22,33,44,55],labels=['1–11','12–22','23–33','34–44','45–55'])
C=['#1f5a96','#d55e00','#3a923a']; L=['NHOC$_\\mathrm{v}$','NHOC$_\\mathrm{m}$','$\\varepsilon_\\mathrm{C}$']; w=0.26; xs=np.arange(5)
for k in range(3):
    g=o[o.obj==k].groupby('blk',observed=True); r=(g.err.mean()/g.err0.mean()).values
    b.bar(xs+(k-1)*w,r,width=w*0.92,color=C[k],label=L[k])
b.axhline(1,ls='--',c='0.45',lw=0.8); b.text(4.45,1.02,'training-set mean',ha='right',va='bottom',fontsize=6.5,color='0.4')
b.set_xticks(xs); b.set_xticklabels(['1–11','12–22','23–33','34–44','45–55']); b.set_xlabel('Iterations (seed 0)')
b.set_ylabel('Look-ahead MAE / baseline MAE'); b.set_ylim(0,1.15); b.legend(frameon=False,fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.17),handlelength=1.2,columnspacing=1)
fig.canvas.draw(); rr=fig.canvas.get_renderer(); top=max(x.get_position().y1 for x in ax)
for x_,l in zip(ax,'ab'):
    bb=x_.get_tightbbox(rr).transformed(fig.transFigure.inverted()); fig.text(bb.x0,top+0.06,f'({l})',fontsize=9,fontweight='bold',color=ink)
out='scaffolds/JP10/figures/Fig5_optimization'
for ext in ('pdf','svg'): fig.savefig(f'{out}.{ext}',bbox_inches='tight')
fig.savefig(out+'.png',dpi=600,bbox_inches='tight'); fig.savefig(out+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
