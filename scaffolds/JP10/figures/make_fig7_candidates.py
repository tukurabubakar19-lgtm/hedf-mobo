import pandas as pd, numpy as np, io, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
ink='#1a1a1a'
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','pdf.fonttype':42,'svg.fonttype':'none'})
d=pd.read_csv('scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv').set_index('mol_id')
items=[('JP10-00000','JP-10 (parent)','ref'),
 ('JP10-04519','cyclopentyl (C2), methyl (C1)','cp'),('JP10-04521','cyclopentyl (C2), methyl (C10)','cp'),('JP10-04526','cyclopentyl (C2), methyl (C8)','cp'),
 ('JP10-01294','isopropyl (C2), methyl (C6)','ac'),('JP10-05782','isopropyl (C3), isopropyl (C3)','ac'),
 ('JP10-04512','cyclopentyl (C2),\nfused cyclopropane (C3–C4)','hv'),('JP10-05938','isopropyl (C6),\nspiro-cyclobutane (C5)','hv'),('JP10-04524','cyclopentyl (C2), methyl (C6)','hv'),
 ('JP10-05310','ethyl (C10), tert-butyl (C10)','hm')]
cat={'ref':('reference','#c0392b'),'cp':('outperforms JP-10','#1f5a96'),'ac':('outperforms JP-10','#e08b3a'),
     'hv':('high NHOC$_\\mathrm{v}$','#555555'),'hm':('high NHOC$_\\mathrm{m}$','#3a923a')}
ALT={'JP10-05310','JP10-04521'}
NOH=pd.read_csv('scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv').set_index('mol_id').loc['JP10-04521','smiles']
rdDepictor.SetPreferCoordGen(True)
core=Chem.MolFromSmiles('C1CC2C3CCC(C3)C2C1'); rdDepictor.Compute2DCoords(core)
def draw(smi,cg=True):
    m=Chem.MolFromSmiles(smi)
    if not cg:
        rdDepictor.SetPreferCoordGen(False); rdDepictor.Compute2DCoords(m); rdDepictor.SetPreferCoordGen(True)
    else:
     try: rdDepictor.GenerateDepictionMatching2DStructure(m,core,acceptFailure=False)
     except Exception as e: print('fallback',smi); rdDepictor.Compute2DCoords(m)
    dr=rdMolDraw2D.MolDraw2DCairo(1100,900); o=dr.drawOptions()
    if smi==NOH:
        m=rdMolDraw2D.PrepareMolForDrawing(m,addChiralHs=False); o.prepareMolsBeforeDrawing=False
    o.bondLineWidth=5; o.fixedBondLength=110; o.padding=0.08; o.addStereoAnnotation=False; o.clearBackground=True
    o.setBackgroundColour((1,1,1,0)); o.useBWAtomPalette()
    dr.DrawMolecule(m); dr.FinishDrawing(); im=Image.open(io.BytesIO(dr.GetDrawingText())).convert('RGBA')
    a=np.array(im); mask=(a[...,3]>0)&(a[...,:3].min(-1)<200); ys,xs=np.where(mask); p=30
    im=im.crop((max(xs.min()-p,0),max(ys.min()-p,0),xs.max()+p,ys.max()+p))
    # pad to common box 1100x800 keeping scale
    bg=Image.new('RGBA',(1000,820),(255,255,255,0)); bg.paste(im,((1000-im.width)//2,(820-im.height)//2)); return bg
W=16.7/2.54; fig,axs=plt.subplots(2,5,figsize=(W,W*0.50)); fig.subplots_adjust(left=0.005,right=0.995,top=0.92,bottom=0.02,wspace=0.06,hspace=0.5)
for i,(ax,(mid,name,c)) in enumerate(zip(axs.flat,items)):
    lab,col=cat[c]; r=d.loc[mid]; ax.imshow(draw(r.smiles,cg=mid not in ALT)); ax.set_axis_off()
    ax.set_title(f'{i+1}',fontsize=9,fontweight='bold',color=col if c!='hv' else ink,loc='left',pad=2)
    ax.set_title(lab,fontsize=6.2,color=col,loc='right',pad=2)
    ax.text(0.5,-0.02,name,transform=ax.transAxes,ha='center',va='top',fontsize=6.2,color=ink,linespacing=1.1)
    off=-0.20 if '\n' in name else -0.13
    ax.text(0.5,off,f'{r.NHOC_v_MJL:.2f} | {r.NHOC_m_MJkg:.2f} | {r.strain_per_C_kJmol:.1f}',transform=ax.transAxes,ha='center',va='top',fontsize=6.2,color='0.3')
fig.text(0.5,0.985,'Values: NHOC$_\\mathrm{v}$ (MJ L$^{-1}$) | NHOC$_\\mathrm{m}$ (MJ kg$^{-1}$) | $\\varepsilon_\\mathrm{C}$ (kJ mol$^{-1}$)',ha='center',va='top',fontsize=6.5,color='0.3')
out='scaffolds/JP10/figures/Fig7_lead_candidates'
for ext in ('pdf','svg'): fig.savefig(f'{out}.{ext}',bbox_inches='tight',dpi=600)
fig.savefig(out+'.png',dpi=600,bbox_inches='tight'); fig.savefig(out+'.tif',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
for mid,_,_ in items: r=d.loc[mid]; print(mid,r.formula,round(r.NHOC_v_MJL,2),round(r.NHOC_m_MJkg,2),round(r.density_gcm3,3),round(r.strain_per_C_kJmol,1),round(r.sa_score,2),r.dominates_JP10,r.pareto_optimal)
