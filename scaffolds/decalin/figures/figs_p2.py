import pandas as pd, numpy as np, glob, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ink='#1a1a1a'; base='#9db3c8'; acc='#1f5a96'; red='#c0392b'
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.8,
 'xtick.major.width':0.8,'ytick.major.width':0.8,'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False,'axes.edgecolor':ink})
W=17.1/2.54
def save(fig,n):
    fig.savefig(n+'.pdf',bbox_inches='tight'); fig.savefig(n+'.png',dpi=600,bbox_inches='tight'); fig.savefig(n+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
def letters(fig,axs,dy=0.04):
    fig.canvas.draw(); rr=fig.canvas.get_renderer(); top=max(a.get_position().y1 for a in axs)
    for a,l in zip(axs,'abcdefgh'):
        bb=a.get_tightbbox(rr).transformed(fig.transFigure.inverted()); fig.text(bb.x0,top+dy,f'({l})',fontsize=9,fontweight='bold',color=ink)
D='scaffolds/decalin/'
lib=pd.read_csv(D+'library/library_DEC.csv')
def cls(s):
    if s=='parent': return 'parent'
    if any(k in s for k in ['cyclopropyl','spiro-cyclopropane','fused-cyclopropane']): return '3'
    if any(k in s for k in ['cyclobutyl','spiro-cyclobutane']): return '4'
    if 'cyclopentyl' in s: return 'cp'
    return 'ac'
lib['c']=lib.substituents.apply(cls)
names={'3':'three-membered ring','4':'four-membered ring','cp':'cyclopentyl','ac':'acyclic only'}
order=['3','4','ac','cp']
# ---------- Fig 1 workflow
fig,ax=plt.subplots(figsize=(W,W*0.36)); ax.set_xlim(0,100); ax.set_ylim(0,36); ax.axis('off')
def box(x,y,w,h,t,fc='white',ec=ink,bold=False,fs=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=0.8))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=ink,fontweight='bold' if bold else 'normal',linespacing=1.15)
def arr(x1,y1,x2,y2): ax.add_artist(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=0.8,color=ink))
box(1,13,15,10,'cis- and trans-\ndecalin\n× 12 modifications')
box(21,13,15,10,'Library\n4,762 molecules\n(mono + di)',fc='#eef2f6')
box(41,13,15,10,'Random order\n(seed 2026)\n4 shards')
box(59.5,13,19.5,10,'DFT protocol\nB3LYP-D3(BJ) geometry\nM06-2X energy',fs=6.2)
box(83,22,16.5,10,'Structure–property\nmap of the whole\nlibrary',fc='#eef2f6')
box(83,4,16.5,10,'Benchmark of\nsearch strategies\nagainst ground truth',fc='#eef2f6')
arr(16.6,18,20.4,18); arr(36.6,18,40.4,18); arr(56.6,18,58.9,18); arr(79.6,19.5,82.4,26); arr(79.6,16.5,82.4,9)
ax.text(69.2,10.5,'NHOC$_\\mathrm{v}$, NHOC$_\\mathrm{m}$, $\\varepsilon_\\mathrm{C}$',ha='center',fontsize=6.5,color='0.35')
save(fig,'P2_Fig1_workflow')
# ---------- Fig 2 library
fig,axs=plt.subplots(1,4,figsize=(W,W*0.3),gridspec_kw={'wspace':0.55})
d=lib[lib.c!='parent']
a=axs[0]; ys=np.arange(4)
for j,(sc,col,lab) in enumerate([('DECC',acc,'cis'),('DECT',base,'trans')]):
    v=[(d[(d.scaffold==sc)].c==k).mean()*100 for k in order]
    a.barh(ys+(0.2 if j==0 else -0.2),v,height=0.38,color=col,label=lab)
a.set_yticks(ys); a.set_yticklabels([names[k] for k in order]); a.set_xlabel('share of library (%)')
a=axs[1]; cs=np.arange(11,17)
for j,(sc,col) in enumerate([('DECC',acc),('DECT',base)]):
    v=[((d.scaffold==sc)&(d.n_carbons==c)).sum() for c in cs]; a.bar(cs+(-0.2 if j==0 else 0.2),v,width=0.38,color=col)
a.set_xlabel('carbon atoms'); a.set_ylabel('molecules'); a.set_xticks(cs)
a=axs[2]; ss=sorted(d.n_new_stereocentres.unique())
for j,(sc,col) in enumerate([('DECC',acc),('DECT',base)]):
    v=[((d.scaffold==sc)&(d.n_new_stereocentres==s)).sum() for s in ss]; a.bar(np.array(ss)+(-0.2 if j==0 else 0.2),v,width=0.38,color=col)
a.set_xlabel('new stereocentres'); a.set_ylabel('molecules'); a.set_xticks(ss)
a=axs[3]; bins=np.linspace(1.5,5.2,30)
a.hist(d[d.scaffold=='DECC'].sa_score,bins=bins,color=acc,histtype='step',lw=1.1); a.hist(d[d.scaffold=='DECT'].sa_score,bins=bins,color=base,histtype='step',lw=1.1)
a.axvline(1.679,ls='--',c=ink,lw=0.7); a.text(1.75,a.get_ylim()[1]*0.92,'parents',fontsize=6.3,color=ink)
a.set_xlabel('SA score'); a.set_ylabel('molecules')
from matplotlib.patches import Patch as _P
fig.legend(handles=[_P(fc=acc,label='cis-decalin'),_P(fc=base,label='trans-decalin')],loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False,fontsize=6.8)
letters(fig,axs,dy=0.06); save(fig,'P2_Fig2_library')
# ---------- interim DFT data
x=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D+'runs/exhaustive_DEC_shard*of4.csv'))]); x=x[x.status=='ok'].copy()
x['sub']=x.mol_id.map(lib.set_index('mol_id').substituents); x['c']=x['sub'].apply(cls)
r=(39.91,42.24,9.62); x['dom']=(x.NHOC_v_MJL>r[0])&(x.NHOC_m_MJkg>r[1])&(x.strain_per_C_kJmol<r[2])
xd=x[x.c!='parent']
# Fig 3 objective space (interim)
fig,axs=plt.subplots(1,2,figsize=(W,W*0.42),gridspec_kw={'wspace':0.3})
colc={'3':'#bdbdbd','4':'#8c8c8c','ac':'#e08b3a','cp':acc}
for a,sc,tt in [(axs[0],'DECC','cis-decalin derivatives'),(axs[1],'DECT','trans-decalin derivatives')]:
    a.axhline(r[0],ls='--',c='0.55',lw=0.7,zorder=0); a.axvline(r[2],ls='--',c='0.55',lw=0.7,zorder=0)
    a.fill_between([0,r[2]],r[0],42.0,color='#f2f2f2',lw=0,zorder=0)
    g=xd[xd.scaffold==sc]
    for k in order:
        h=g[g.c==k]; a.scatter(h.strain_per_C_kJmol,h.NHOC_v_MJL,s=6 if k!='cp' else 12,color=colc[k],lw=0,zorder=3 if k!='cp' else 4,label=names[k])
    dd=g[g.dom]; a.scatter(dd.strain_per_C_kJmol,dd.NHOC_v_MJL,s=40,facecolors='none',edgecolors=ink,lw=0.7,zorder=5,label='outperforms JP-10')
    a.scatter([r[2]],[r[0]],marker='*',s=110,c=red,edgecolors=ink,lw=0.5,zorder=6,label='JP-10')
    a.set_xlim(0,26); a.set_ylim(35.9,42.0); a.set_xlabel('$\\varepsilon_\\mathrm{C}$ (kJ mol$^{-1}$)'); a.set_ylabel('NHOC$_\\mathrm{v}$ (MJ L$^{-1}$)')
    a.text(0.98,0.04,f'{tt}\n(n = {len(g)})',transform=a.transAxes,ha='right',va='bottom',fontsize=6.8,color=ink)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=6,frameon=False,fontsize=6.5,handletextpad=0.2,columnspacing=0.9)
letters(fig,axs,dy=0.03); save(fig,'P2_Fig3_objective_space_INTERIM')
# Fig 4 structure-property (interim)
fig,axs=plt.subplots(1,3,figsize=(W,W*0.34),gridspec_kw={'wspace':0.45})
for a,col,lab in [(axs[0],'density_gcm3','$\\rho$ (g cm$^{-3}$)'),(axs[1],'strain_per_C_kJmol','$\\varepsilon_\\mathrm{C}$ (kJ mol$^{-1}$)'),(axs[2],'NHOC_v_MJL','NHOC$_\\mathrm{v}$ (MJ L$^{-1}$)')]:
    pos=[]; data=[]; cols=[]
    for i,k in enumerate(order):
        for j,sc in enumerate(['DECC','DECT']):
            data.append(xd[(xd.c==k)&(xd.scaffold==sc)][col].values); pos.append(i*3+j); cols.append(acc if sc=='DECC' else base)
    bp=a.boxplot(data,positions=pos,widths=0.8,patch_artist=True,showfliers=False,medianprops=dict(color=ink,lw=0.8),whiskerprops=dict(lw=0.7),capprops=dict(lw=0.7),boxprops=dict(lw=0.6))
    for p,c in zip(bp['boxes'],cols): p.set_facecolor(c); p.set_edgecolor(ink)
    a.set_xticks([i*3+0.5 for i in range(4)]); a.set_xticklabels(['3-ring','4-ring','acyclic','cyclo-\npentyl']); a.set_ylabel(lab)
    if col=='NHOC_v_MJL': a.axhline(r[0],ls='--',c=red,lw=0.7); a.text(10.6,r[0]+0.08,'JP-10',color=red,fontsize=6.3,ha='right')
    if col=='strain_per_C_kJmol': a.axhline(r[2],ls='--',c=red,lw=0.7); a.text(10.6,r[2]+0.4,'JP-10',color=red,fontsize=6.3,ha='right')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=acc,ec=ink,lw=0.6,label='cis'),Patch(fc=base,ec=ink,lw=0.6,label='trans')],loc='lower center',bbox_to_anchor=(0.5,0.98),ncol=2,frameon=False,fontsize=6.8)
letters(fig,axs,dy=0.1); save(fig,'P2_Fig5_structure_property_INTERIM')
print(len(xd), xd.dom.sum())
