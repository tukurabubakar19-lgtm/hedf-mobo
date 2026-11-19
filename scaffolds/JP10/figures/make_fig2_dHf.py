import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=pd.read_csv('/tmp/bench_prod.csv')
d=d[~d.name.isin(['Methane','Ethane','Propane','Isobutane','Neopentane','Cyclopropane'])].copy()
d['name']=d.name.replace({'endo-THDCPD':'endo-THDCPD','Bicyclo[1.1.0]butane':'Bicyclo[1.1.0]butane'})
three={'Spiropentane','Bicyclo[1.1.0]butane','Quadricyclane'}
ink='#1a1a1a'; base='#9db3c8'; accent='#1f5a96'; red='#c0392b'
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':ink,
  'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.linewidth':0.8,'xtick.major.width':0.8,'ytick.major.width':0.8,
  'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False})
W=17.1/2.54; fig,ax=plt.subplots(1,2,figsize=(W,W*0.47),gridspec_kw={'width_ratios':[1,1.05],'wspace':0.62})
a=ax[0]; lo,hi=-230,680
a.plot([lo,hi],[lo,hi],color='0.45',lw=0.8,ls='--',zorder=0)
c=[accent if n in three else base for n in d.name]
a.scatter(d.exp,d.calc,s=26,c=c,edgecolors=ink,linewidths=0.5,zorder=3)
cub=d[d.name=='Cubane'].iloc[0]
a.scatter([603.4],[cub.calc],s=26,facecolors='white',edgecolors=ink,linewidths=0.7,zorder=3)
a.annotate('',xy=(603.4+6,cub.calc),xytext=(cub.exp-6,cub.calc),arrowprops=dict(arrowstyle='->',lw=0.6,color='0.35'))
lab={'Cubane':(cub.exp-70,cub.calc-10,'right'),'Quadricyclane':(339.1-20,335.7+55,'right'),'Bicyclo[1.1.0]butane':(217+18,220.1-55,'left'),'Spiropentane':(185.1+18,179.2-80,'left')}
for n,(tx,ty,ha) in lab.items():
    r=d[d.name==n].iloc[0]; a.annotate(n,xy=(r.exp,r.calc),xytext=(tx,ty),fontsize=7,ha=ha,color=ink,arrowprops=dict(arrowstyle='-',lw=0.5,color='0.45'))
a.set_xlim(lo,hi); a.set_ylim(lo,hi); a.set_aspect('equal')
a.set_xlabel('Experimental $\\Delta_\\mathrm{f}H^\\circ$(g) (kJ mol$^{-1}$)'); a.set_ylabel('Computed $\\Delta_\\mathrm{f}H^\\circ$(g) (kJ mol$^{-1}$)')
e=d.err.values; a.text(0.04,0.96,f'n = {len(d)}\nMAE = {np.abs(e).mean():.1f} kJ mol$^{{-1}}$\nMSE = {e.mean():+.1f} kJ mol$^{{-1}}$',transform=a.transAxes,va='top',fontsize=7.5)
b=ax[1]; s=d.sort_values('err'); y=np.arange(len(s))
b.axvspan(-5,5,color='#f0f0f0',zorder=0,lw=0); b.axvline(0,color=ink,lw=0.8)
b.barh(y,s.err,color=[accent if n in three else base for n in s.name],height=0.66,zorder=2)
b.set_yticks(y); b.set_yticklabels(s.name,fontsize=7); b.tick_params(axis='y',length=0); b.spines['left'].set_visible(False)
yc=list(s.name).index('Cubane'); b.scatter([cub.calc-603.4],[yc],marker='o',s=22,facecolors='white',edgecolors=ink,linewidths=0.7,zorder=4)
b.text(cub.calc-603.4+0.8,yc,'vs 603.4',va='center',fontsize=6.5,color='0.3')
b.set_xlim(-13,13); b.set_ylim(-1.7,len(s)-0.4); b.set_xlabel('Computed − experimental (kJ mol$^{-1}$)')
b.text(-4.7,-1.15,'shaded: ±5 kJ mol$^{-1}$',ha='left',va='center',fontsize=6.5,color='0.4')
from matplotlib.patches import Patch
b.legend(handles=[Patch(color=accent,label='contains three-membered rings'),Patch(color=base,label='other hydrocarbons')],loc='lower left',fontsize=6.5,frameon=False,bbox_to_anchor=(-0.02,1.0),ncol=2,handlelength=1.2,columnspacing=1.0)
fig.canvas.draw(); r=fig.canvas.get_renderer()
for a_,l in zip(ax,'ab'):
    bb=a_.get_tightbbox(r).transformed(fig.transFigure.inverted()); pos=a_.get_position()
    fig.text(bb.x0,pos.y1+0.035,f'({l})',fontsize=9,fontweight='bold',color=ink,ha='left',va='bottom')
out='scaffolds/JP10/figures/Fig2_dHf_validation'
for ext in ('pdf','svg'): fig.savefig(f'{out}.{ext}',bbox_inches='tight')
fig.savefig(out+'.png',dpi=600,bbox_inches='tight'); fig.savefig(out+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
print(d.err.abs().mean(), d.err.mean(), cub.calc-603.4)
