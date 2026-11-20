import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
ink='#1a1a1a'; red='#c0392b'
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':ink,
  'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.linewidth':0.8,'xtick.major.width':0.8,'ytick.major.width':0.8,
  'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False})
d=pd.read_csv('scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv'); p=d.iloc[0]; x=d.iloc[1:].copy()
def cls(s):
    if any(k in s for k in ['cyclopropyl','spiro-cyclopropane','fused-cyclopropane']): return '3'
    if any(k in s for k in ['cyclobutyl','spiro-cyclobutane']): return '4'
    if 'cyclopentyl' in s: return 'cp'
    return 'ac'
x['c']=x.substituents.apply(cls)
W=17.1/2.54; fig,ax=plt.subplots(1,2,figsize=(W,W*0.44),gridspec_kw={'width_ratios':[1.25,1],'wspace':0.5})
# (a) full objective space coloured by NHOC_m
a=ax[0]; vmin,vmax=x.NHOC_m_MJkg.min(),x.NHOC_m_MJkg.max(); cm='viridis'
for A in ax: A.axhline(p.NHOC_v_MJL,ls='--',c='0.55',lw=0.7,zorder=0); A.axvline(p.strain_per_C_kJmol,ls='--',c='0.55',lw=0.7,zorder=0)
dm=x[~x.pareto_optimal]; po=x[x.pareto_optimal]
a.scatter(dm.strain_per_C_kJmol,dm.NHOC_v_MJL,c=dm.NHOC_m_MJkg,s=5,cmap=cm,vmin=vmin,vmax=vmax,linewidths=0,zorder=2)
sc=a.scatter(po.strain_per_C_kJmol,po.NHOC_v_MJL,c=po.NHOC_m_MJkg,s=15,cmap=cm,vmin=vmin,vmax=vmax,edgecolors=ink,linewidths=0.4,zorder=3)
a.scatter([p.strain_per_C_kJmol],[p.NHOC_v_MJL],marker='*',s=120,c=red,edgecolors=ink,linewidths=0.6,zorder=6)
zx,zy=(7.4,11.2),(39.3,41.6); a.add_patch(Rectangle((zx[0],zy[0]),zx[1]-zx[0],zy[1]-zy[0],fill=False,lw=0.8,ec=ink,zorder=7))
a.text(zx[0],zy[1]+0.06,'zoom in (b)',fontsize=6.5,va='bottom',ha='left',color=ink)
a.set_xlim(5,29.5); a.set_ylim(37.6,42.5); a.set_xlabel('$\\varepsilon_\\mathrm{C}$ (kJ mol$^{-1}$)'); a.set_ylabel('NHOC$_\\mathrm{v}$ (MJ L$^{-1}$)')
cb=fig.colorbar(sc,ax=a,pad=0.02,fraction=0.05); cb.set_label('NHOC$_\\mathrm{m}$ (MJ kg$^{-1}$)'); cb.outline.set_linewidth(0.6); cb.ax.tick_params(width=0.6,length=2.5)
a.legend(handles=[Line2D([],[],marker='*',ls='',ms=9,mfc=red,mec=ink,mew=0.6,label='JP-10'),
   Line2D([],[],marker='o',ls='',ms=4,mfc='0.6',mec=ink,mew=0.4,label='Pareto-optimal (162)'),
   Line2D([],[],marker='o',ls='',ms=2.3,mfc='0.6',mec='none',label='dominated')],loc='lower right',fontsize=6.5,frameon=False)
# (b) zoom, coloured by class, outperformers ringed
b=ax[1]; b.fill_between([zx[0],p.strain_per_C_kJmol],p.NHOC_v_MJL,zy[1],color='#f2f2f2',lw=0,zorder=0)
st={'3':('#bdbdbd','three-membered ring'),'4':('#8c8c8c','four-membered ring'),'ac':('#e08b3a','acyclic alkyl only'),'cp':('#1f5a96','cyclopentyl')}
z=x[(x.strain_per_C_kJmol.between(*zx))&(x.NHOC_v_MJL.between(*zy))]
for k in [k for k in ['3','4','ac','cp'] if (z.c==k).any()]:
    g=z[z.c==k]; b.scatter(g.strain_per_C_kJmol,g.NHOC_v_MJL,s=14,color=st[k][0],edgecolors='white',linewidths=0.3,zorder=3 if k!='cp' else 4,label=st[k][1])
dom=z[z.dominates_JP10]; b.scatter(dom.strain_per_C_kJmol,dom.NHOC_v_MJL,s=34,facecolors='none',edgecolors=ink,linewidths=0.6,zorder=5,label='outperforms JP-10')
b.scatter([p.strain_per_C_kJmol],[p.NHOC_v_MJL],marker='*',s=120,c=red,edgecolors=ink,linewidths=0.6,zorder=6)
b.text(zx[0]+0.1,zy[1]-0.05,'better than JP-10 in\nNHOC$_\\mathrm{v}$ and $\\varepsilon_\\mathrm{C}$',fontsize=6.3,color='0.4',va='top')
b.set_xlim(*zx); b.set_ylim(*zy); b.set_xlabel('$\\varepsilon_\\mathrm{C}$ (kJ mol$^{-1}$)'); b.set_ylabel('NHOC$_\\mathrm{v}$ (MJ L$^{-1}$)')
b.legend(loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,fontsize=6.3,frameon=False,handletextpad=0.2,columnspacing=0.9,borderaxespad=0.3)
fig.canvas.draw(); rr=fig.canvas.get_renderer(); top=max(A.get_position().y1 for A in ax)
for A,l in zip(ax,'ab'):
    bb=A.get_tightbbox(rr).transformed(fig.transFigure.inverted()); fig.text(bb.x0,top+0.10,f'({l})',fontsize=9,fontweight='bold',color=ink)
out='scaffolds/JP10/figures/Fig6_objective_space'
for ext in ('pdf','svg'): fig.savefig(f'{out}.{ext}',bbox_inches='tight')
fig.savefig(out+'.png',dpi=600,bbox_inches='tight'); fig.savefig(out+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
print(len(z), z.c.value_counts().to_dict(), dom.c.value_counts().to_dict(), x.dominates_JP10.sum())
