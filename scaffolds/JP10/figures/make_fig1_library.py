import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
fam='Liberation Sans' if any('Liberation Sans' in f.name for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
d=pd.read_csv('scaffolds/JP10/library/library_JP10.csv'); x=d[d.substituents!='parent']; N=len(x)
def cls(s):
    if any(k in s for k in ['cyclopropyl','spiro-cyclopropane','fused-cyclopropane']): return 0
    if any(k in s for k in ['cyclobutyl','spiro-cyclobutane']): return 1
    if 'cyclopentyl' in s: return 2
    return 3
x=x.assign(c=x.substituents.apply(cls))
ink='#1a1a1a'; base='#9db3c8'; accent='#1f5a96'; red='#c0392b'
plt.rcParams.update({'font.size':8,'font.family':fam,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':ink,
  'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.linewidth':0.8,'xtick.major.width':0.8,'ytick.major.width':0.8,
  'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False})
W=17.1/2.54
fig,ax=plt.subplots(2,2,figsize=(W,W*0.70),gridspec_kw={'hspace':0.55,'wspace':0.42})
labels=['Three-membered ring','Acyclic alkyl only','Four-membered ring','Cyclopentyl']; order=[0,3,1,2]
cnt=x.c.value_counts(); vals=[cnt[i] for i in order]; pct=[v/N*100 for v in vals]
y=np.arange(4)[::-1]; a=ax[0,0]; a.barh(y,pct,color=[base,base,base,accent],height=0.62)
for yi,p,v in zip(y,pct,vals): a.text(p+1.2,yi,f'{p:.1f}% ({v})',va='center',fontsize=7.5,color=ink)
a.set_yticks(y); a.set_yticklabels(labels); t=a.get_yticklabels()[3]; t.set_color(accent); t.set_fontweight('bold')
a.set_xlim(0,68); a.set_xlabel('Fraction of library (%)'); a.tick_params(axis='y',length=0); a.spines['left'].set_visible(False)
def fmt(v): return '<1' if v<1 else f'{v:.0f}'
def bars(a,s,xlabel,cols=None):
    p=s.reindex(range(s.index.min(),s.index.max()+1),fill_value=0)/N*100
    a.bar(p.index,p.values,color=cols or base,width=0.62)
    for xi,v in zip(p.index,p.values): a.text(xi,v+0.8,fmt(v),ha='center',fontsize=7.5,color=ink)
    a.set_xlabel(xlabel); a.set_ylabel('Fraction of library (%)'); a.set_xticks(p.index); a.set_ylim(0,p.max()*1.18)
nc=x.n_carbons.value_counts().sort_index()
bars(ax[0,1],nc,'Number of carbon atoms',[accent if c>=14 else base for c in nc.index])
ax[0,1].text(0.02,0.97,'C$_{14}$–C$_{16}$: 88%',transform=ax[0,1].transAxes,va='top',fontsize=7.5,color=accent)
bars(ax[1,0],x.n_new_stereocentres.value_counts().sort_index(),'Number of new stereocentres')
a=ax[1,1]; a.hist(x.sa_score,bins=np.arange(4.2,5.66,0.05),color=base,edgecolor='white',linewidth=0.4)
a.axvline(4.12,ls='--',c=red,lw=1); a.axvspan(5.62,5.8,color='#eeeeee',zorder=0,lw=0); a.axvline(5.62,c='0.3',lw=0.9)
ymax=a.get_ylim()[1]; a.text(4.15,ymax*0.95,'JP-10\n(4.12)',fontsize=7.5,color=red,va='top')
a.text(5.59,ymax*0.95,'cut-off\n(5.62)',fontsize=7.5,color='0.25',ha='right',va='top')
a.set_xlim(4.05,5.8); a.set_xlabel('SA score'); a.set_ylabel('Number of molecules')
fig.canvas.draw(); r=fig.canvas.get_renderer()
for a,l in zip(ax.flat,'abcd'):
    bb=a.get_tightbbox(r).transformed(fig.transFigure.inverted()); pos=a.get_position()
    fig.text(bb.x0,pos.y1+0.03,f'({l})',fontsize=9,fontweight='bold',color=ink,ha='left',va='bottom')
out='scaffolds/JP10/figures/Fig1_library_overview'
fig.savefig(out+'.pdf',bbox_inches='tight'); fig.savefig(out+'.svg',bbox_inches='tight')
fig.savefig(out+'.png',dpi=600,bbox_inches='tight'); fig.savefig(out+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
print(fam)
