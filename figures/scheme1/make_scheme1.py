"""Scheme 1 (revised): retrosynthetic analysis of lead 2 (1-methyl-2-cyclopentyl-exo-tricyclo[5.2.1.0^2,6]decane)."""
import io, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
ink='#1a1a1a'; acc='#1f5a96'
plt.rcParams.update({'font.size':8,'font.family':'Liberation Sans','pdf.fonttype':42,'svg.fonttype':'none'})
rdDepictor.SetPreferCoordGen(True)
core=Chem.MolFromSmiles('C1CC2C3CCC(C3)C2C1'); rdDepictor.Compute2DCoords(core)
SCALE=95
def mol_img(smi, template=True, stereo=True):
    m=Chem.MolFromSmiles(smi)
    if not stereo: Chem.RemoveStereochemistry(m)
    if template:
        try: rdDepictor.GenerateDepictionMatching2DStructure(m,core,refPatt=Chem.MolFromSmarts('[#6]1~[#6]~[#6]2~[#6]3~[#6]~[#6]~[#6](~[#6]3)~[#6]~2~[#6]~1'),acceptFailure=False)
        except Exception: rdDepictor.Compute2DCoords(m)
    else: rdDepictor.Compute2DCoords(m)
    dr=rdMolDraw2D.MolDraw2DCairo(1200,1000); o=dr.drawOptions()
    o.bondLineWidth=5; o.fixedBondLength=SCALE; o.padding=0.05; o.addStereoAnnotation=False
    o.setBackgroundColour((1,1,1,0)); o.useBWAtomPalette(); o.baseFontSize=0.9
    dr.DrawMolecule(m); dr.FinishDrawing(); im=Image.open(io.BytesIO(dr.GetDrawingText())).convert('RGBA')
    a=np.array(im); mask=(a[...,3]>0)&(a[...,:3].min(-1)<200); ys,xs=np.where(mask); p=12
    return im.crop((xs.min()-p,ys.min()-p,xs.max()+p,ys.max()+p))
S={
 'target':'C[C@]12CC[C@H](C1)[C@@H]1CCC[C@@]12C1CCCC1',
 'endo':'CC12CCC(C1)C1CCCC21C1CCCC1',
 'ketone':'CC12C=CC(C1)C1CCC(=O)C21C1CCCC1',
 'mcpd':'CC1=CC=CC1',
 'enone':'O=C1CCC=C1C1CCCC1',
 'ylidene':'O=C1CCCC1=C1CCCC1',
 'cpone':'O=C1CCCC1',
}
imgs={k:mol_img(v, template=k in ('target','endo','ketone'), stereo=(k=='target')) for k,v in S.items()}
W=17.1/2.54; H=W*0.50
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,171); ax.set_ylim(4,171*0.50+4); ax.set_axis_off()
PX=0.036  # mm per pixel of the drawings (common scale)
def place(k,x,y):
    im=imgs[k]; w,h=im.width*PX,im.height*PX
    ax.imshow(im,extent=(x-w/2,x+w/2,y-h/2,y+h/2),zorder=2); return w,h
def label(x,y,num,name=None):
    ax.text(x,y,num,ha='center',va='top',fontsize=8,fontweight='bold',color=ink)
    if name: ax.text(x,y-3.6,name,ha='center',va='top',fontsize=6.3,color='0.25',linespacing=1.1)
def retro(x0,x1,y,above,below,vertical=False):
    """open retrosynthetic arrow (double shaft) pointing from target to precursors"""
    g=0.75
    if not vertical:
        hl=2.6
        ax.plot([x0,x1-hl*0.55],[y+g,y+g],color=ink,lw=0.9,solid_capstyle='butt')
        ax.plot([x0,x1-hl*0.55],[y-g,y-g],color=ink,lw=0.9,solid_capstyle='butt')
        ax.plot([x1-hl,x1,x1-hl],[y+2.1,y,y-2.1],color=ink,lw=0.9,solid_joinstyle='miter')
        xm=(x0+x1)/2
        ax.text(xm,y+2.8,above,ha='center',va='bottom',fontsize=6.3,color=ink,linespacing=1.1)
        ax.text(xm,y-2.8,below,ha='center',va='top',fontsize=6.3,color=acc,linespacing=1.1)
    else:
        x=x0; y0,y1=y,above  # reuse args: y0 start, y1 end
def retro_down(x,y0,y1,left,right):
    g=0.75; hl=2.6
    ax.plot([x+g,x+g],[y0,y1+hl*0.55],color=ink,lw=0.9); ax.plot([x-g,x-g],[y0,y1+hl*0.55],color=ink,lw=0.9)
    ax.plot([x-2.1,x,x+2.1],[y1+hl,y1,y1+hl],color=ink,lw=0.9)
    ax.text(x-3.2,(y0+y1)/2,left,ha='right',va='center',fontsize=6.3,color=ink,linespacing=1.1)
    ax.text(x+3.2,(y0+y1)/2,right,ha='left',va='center',fontsize=6.3,color=acc,linespacing=1.1)
def plus(x,y): ax.text(x,y,'+',ha='center',va='center',fontsize=11,color=ink)
# ---- row 1 (left to right): 2  =>  11  =>  12
y1=72
place('target',16,y1); label(16,y1-11,'2','lead candidate (exo)')
retro(31,51,y1,'isomerization\n(endo → exo)','AlCl$_3$ (refs 70, 71)')
place('endo',66,y1); label(66,y1-11,'11','endo isomer')
retro(81,101,y1,'hydrogenation,\ndeoxygenation','H$_2$, HDO catalyst\n(ref. 72)')
place('ketone',118,y1); label(118,y1-11,'12','Diels–Alder adduct')
retro_down(118,y1-20,y1-33,'Diels–Alder','AlCl$_3$\n(refs 74, 75)')
y2=27
place('mcpd',152,y2); label(152,y2-10,'13','1-methylcyclo-\npentadiene')
ax.text(152,y2+8,'by cracking of methyl-\ncyclopentadiene dimer',ha='center',va='bottom',fontsize=5.8,color=acc,linespacing=1.1)
plus(135,y2)
def retro_left(x0,x1,y,above,below):
    g=0.75; hl=2.6
    ax.plot([x0,x1+hl*0.55],[y+g,y+g],color=ink,lw=0.9); ax.plot([x0,x1+hl*0.55],[y-g,y-g],color=ink,lw=0.9)
    ax.plot([x1+hl,x1,x1+hl],[y+2.1,y,y-2.1],color=ink,lw=0.9)
    xm=(x0+x1)/2
    ax.text(xm,y+2.8,above,ha='center',va='bottom',fontsize=6.3,color=ink,linespacing=1.1)
    ax.text(xm,y-2.8,below,ha='center',va='top',fontsize=6.3,color=acc,linespacing=1.1)
place('enone',117,y2); label(117,y2-10,'14','2-cyclopentylcyclo-\npent-2-en-1-one')
retro_left(102,83,y2,'isomerization','Br or I catalyst,\nheat (ref. 73)')
place('ylidene',68,y2); label(68,y2-10,'15','2-cyclopentylidene-\ncyclopentanone')
retro_left(53,35,y2,'aldol\ncondensation','solid base\n(ref. 72)')
ax.text(18.5,y2,'2 ×',ha='right',va='center',fontsize=8,color=ink)
place('cpone',25,y2); label(25,y2-10,'16','cyclopentanone')
ax.text(25,y2+8,'from lignocellulose\n(ref. 72)',ha='center',va='bottom',fontsize=5.8,color=acc,linespacing=1.1)
out='Scheme1_retrosynthesis_lead2'
fig.savefig(out+'.png',dpi=600); fig.savefig(out+'.pdf'); fig.savefig(out+'.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
Image.open(out+'.png').resize((1600,800)).save('preview.png')
