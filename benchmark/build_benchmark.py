# NOTE (30 Nov 2026): this script built the first version of benchmark_hydrocarbons.csv. Several entries were later
# replaced by primary sources directly in the CSV, which is now the authoritative record; do not re-run this script.
"""Build benchmark_hydrocarbons.csv: experimental thermochemistry for C/H benchmark compounds.

Rules: every number comes from a cited source; nothing is estimated here.
Values in kJ/mol at 298.15 K unless noted. 'derived' columns are arithmetic on cited
values and are marked as such. Flags mark conflicts and items to verify.
"""
import csv
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

N = None
CHEMEO = "Cheméo (indexing NIST WebBook)"

# diamantane: C14H20, 3 symmetry classes (validated); 1-methyl at a medial bridgehead (built below)
DIAMANTANE = "C1C2CC3C4C1C5CC(C4)CC3C5C2"

rows = [
 # id, name, smiles, stereo_note, cas, phase, dHf_gas, u, dHf_cond, u, dHc_cond, u, dH_phase(vap/sub), u, rho, rho_T, uses, src_gas, src_cond, src_phase, src_rho, url, flags
 ("R01","Methane","C","",'74-82-8',"gas",-74.6,N,N,N,N,N,N,N,N,N,"isodesmic_ref",
  "Engineering ToolBox table of organic ΔfH°",'','','',"https://www.engineeringtoolbox.com/standard-enthalpy-formation-value-Gibbs-free-energy-entropy-heat-capacity-organic-d_1979.html",
  "Replace with ATcT value before production use"),
 ("R02","Ethane","CC","","[CAS NEEDED]","gas",-83.7,N,N,N,N,N,N,N,N,N,"isodesmic_ref",
  "Chickos, UMSL teaching table DHfTab2",'','','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc","Replace with ATcT value"),
 ("R03","Propane","CCC","","[CAS NEEDED]","gas",-104.6,N,-120.9,N,N,N,N,N,N,N,"isodesmic_ref",
  "Chickos DHfTab2 (Engineering ToolBox gives -103.8)","Engineering ToolBox (liquid)",'','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc","Sources differ by 0.8; use ATcT"),
 ("R04","n-Butane","CCCC","","[CAS NEEDED]","gas",-125.5,N,N,N,N,N,N,N,N,N,"isodesmic_ref",
  "Chickos DHfTab2",'','','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc",""),
 ("R05","Isobutane","CC(C)C","",'75-28-5',"gas",-134.3,N,N,N,N,N,N,N,N,N,"isodesmic_ref",
  "Chickos DHfTab2 (Engineering ToolBox gives -135)",'','','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc",""),
 ("R06","Neopentane","CC(C)(C)C","","[CAS NEEDED]","gas",-168.2,N,N,N,N,N,N,N,N,N,"isodesmic_ref",
  "Chickos DHfTab2",'','','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc",""),
 ("R07","Cyclopropane","C1CC1","",'75-19-4',"gas",53.30,0.59,35.2,N,N,N,N,N,N,N,"isodesmic_ref;strain_ref",
  "Knowlton & Rossini 1949 (NIST WebBook)","Engineering ToolBox (liquid)",'','',"https://webbook.nist.gov/cgi/cbook.cgi?ID=C75194&Mask=1",""),
 ("R08","Cyclobutane","C1CCC1","",'287-23-0',"gas",28.4,N,3.7,N,N,N,N,N,N,N,"isodesmic_ref;strain_ref",
  "Chickos DHfTab2 (Engineering ToolBox gives 27.7)","Engineering ToolBox (liquid)",'','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc",""),
 ("R09","Cyclopentane","C1CCCC1","",'287-92-3',"liquid",-76.6,N,-105.1,N,N,N,N,N,N,N,"isodesmic_ref;dHf_benchmark",
  "Chickos DHfTab2 (Engineering ToolBox -76.4)","Engineering ToolBox (liquid)",'','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc",""),
 ("R10","Cyclohexane","C1CCCCC1","",'110-82-7',"liquid",-123.4,N,-156.4,N,-3919.6,N,N,N,0.779,"[T NEEDED]","isodesmic_ref;dHf_benchmark;density_fit",
  "Chickos DHfTab2; Wikipedia data page gives -123.1","Wikipedia cyclohexane data page",'',"chemeurope (Wikipedia mirror), T not stated","https://www.Wikipedia.org/wiki/Cyclohexane_(data_page)",
  "dHvap not taken: derive or cite; density T unstated"),
 ("R11","Methylcyclopropane","CC1CC1","",'594-11-6',"liquid",N,N,1.70,0.67,-2719.10,0.59,N,N,N,N,"dHf_benchmark",
  '',CHEMEO,'','',"https://chemeo.com/cid/13-193-3/Methylcyclopropane.pdf",""),
 ("R12","Spiropentane","C1CC12CC2","",'157-40-4',"liquid",185.10,0.75,N,N,N,N,27.5,0.1,N,N,"strain_ref;dHvap_fit",
  CHEMEO,'',CHEMEO+" (ΔvapH)",'',"https://www.chemeo.com/cid/38-472-6/Spiropentane","bp 312 K: liquid at 298 K only just; ΔcH(gas) -3296.0±0.71"),
 ("R13","Bicyclo[1.1.0]butane","C1C2C1C2","",'157-33-5',"gas",217.00,0.80,N,N,N,N,N,N,N,N,"strain_ref",
  CHEMEO,'','','',"https://www.chemeo.com/cid/35-824-8/Bicyclo%5B1.1.0%5Dbutane.pdf",""),
 ("R14","Methylcyclohexane","CC1CCCCC1","",'108-87-2',"liquid",N,N,-191.1,N,-4564.3,1.9,N,N,N,N,"dHf_benchmark",
  '',"Moore et al. 1940, reanalysed by Cox & Pilcher 1970 (NIST WebBook)",'','',"https://webbook.nist.gov/cgi/cbook.cgi?ID=C108872&Mask=2","ΔfH(l) is NIST simple calculation from ΔcH"),
 ("R15","Ethylene","C=C","","[CAS NEEDED]","gas",52.3,N,N,N,N,N,N,N,N,N,"isodesmic_ref",
  "Chickos DHfTab2",'','','',"https://www.umsl.edu/~chickosj/chem469/DHfTab2.doc","Needed for bond-separation of C=C compounds; replace with ATcT"),
 ("F01","Norbornane","C1CC2CCC1C2","",'279-23-2',"solid",-54.90,1.10,-95.00,1.10,-4374.59,0.97,47.3,N,N,N,"dHf_benchmark;dHsub_fit",
  CHEMEO+"; other entries -52.0, -54.7±4.7",CHEMEO+"; other entries -92.1, -102.0",CHEMEO+" (ΔsubH)",'',"https://www.chemeo.com/cid/67-744-2/Norbornane.pdf",
  "CONFLICT: gas-solid = 40.1 vs listed ΔsubH 47.3; check primary sources"),
 ("F02","2-Ethylnorbornane","CCC1CC2CCC1C2","stereo unspecified (exo/endo)",'2146-41-0',"liquid",N,N,-140.30,1.90,-5688.00,1.80,N,N,N,N,"dHf_benchmark",
  '',CHEMEO,'','',"https://www.chemeo.com/cid/51-189-6/Bicyclo-2-2-1-heptane-2-ethyl.pdf","isomer composition of sample unknown"),
 ("F03","Norbornadiene","C1=CC2C=CC1C2","",'121-46-0',"liquid",212.50,1.20,178.70,1.00,-4076.70,1.00,34.83,0.10,N,N,"dHf_benchmark;dHvap_fit",
  "Active Thermochemical Tables 1.112 (via Cheméo)",CHEMEO,"An & Xie 1993, Thermochim. Acta 220, 17-25",'',"https://www.chemeo.com/cid/62-532-2/2,5-Norbornadiene",
  "CONFLICT: older gas values 240-247.6 and liquid 213.8±3.0 also listed; An&Xie QC→NBD isomerization supports the 213.8 liquid set. Resolve before fitting"),
 ("F04","Quadricyclane","C1C2C3C2C2C1C32","",'278-06-8',"liquid",339.10,2.30,302.10,2.20,-4200.00,2.20,37.85,0.04,0.9796,"[T NEEDED, ~293-298]","dHf_benchmark;dHvap_fit;density_fit",
  CHEMEO,CHEMEO+"; a second entry 216.3±1.1 looks inconsistent","An & Xie 1993 (vaporization calorimetry)","Kinetics & thermochemistry paper, J. Phys. Org. Chem. Table 1 (KPFU staff file); review gives 0.983",
  "https://www.chemeo.com/cid/60-386-7/Tetracyclo-3-2-0-0-2-7-0-4-6-heptane.pdf","Liquid isomerization QC→NBD = -89.03±1.18 (An & Xie 1993)"),
 ("F05","exo-THDCPD (JP-10)","C1C[C@@H]2[C@H]3CC[C@H](C3)[C@@H]2C1","exo, cis-fused (RDKit geometry check; MMFF 4.7 kcal/mol below endo)",'2825-82-3',"liquid",N,N,-123.0,N,N,N,49.1,2.3,0.9357,293.15,"dHf_benchmark;dHvap_fit;density_fit;reference_point",
  "Exp. gas values -74/-85/-110 are derived from scattered liquid data (Zehe & Jaffe 2010)","Smith & Good 1979 AIAA J. (others: -134 MIL-P-87107C; -159 CPIA 363)","Chickos et al. 2002 (correlation GC)","Cheméo-indexed binary-mixture density study (935.72 kg/m3)",
  "https://ntrs.nasa.gov/api/citations/20110016006/downloads/20110016006.pdf",
  "CONFLICT: exp. liquid ΔfH scattered (-123/-134/-159). Zehe & Jaffe 2010 recommend (computed) gas -77.3, liquid -126.4. NHOC 39.6 MJ/L; fp -79 °C; ν(-20 °C) 8.8 cSt (Harvey, US patent 10113130)"),
 ("F06","endo-THDCPD","C1C[C@@H]2[C@@H]3CC[C@@H](C3)[C@@H]2C1","endo, cis-fused (RDKit geometry check)","[CAS NEEDED]","solid",-60.2,N,N,N,N,N,51.2,2.4,N,N,"dHf_benchmark;dHsub_fit",
  "Boyd et al. 1971 J. Phys. Chem. (via Zehe & Jaffe 2010); Chickos et al. 2002 give -61.9±3.2",'',"Chickos et al. 2002 (ΔsubH; ΔvapH 50.2±2.3)",'',
  "https://ntrs.nasa.gov/api/citations/20110016006/downloads/20110016006.pdf","Zehe & Jaffe computed: gas -64.5, liquid -114.7"),
 ("F07","trans-Decalin","C1CC[C@H]2CCCC[C@@H]2C1","trans (H-C-C-H dihedral 166°, RDKit check)",'493-02-7',"liquid",-182.2,2.3,-230.7,0.92,-6276.96,0.92,48.5,N,0.870,"[T NEEDED]","dHf_benchmark;dHvap_fit;density_fit",
  "Speros & Rossini 1960 (NIST WebBook)","Speros & Rossini 1960 (NIST WebBook)","Speros & Rossini 1960 (as used by NIST)","Review, Trans. Tianjin Univ. (Springer s12209-020-00273-5)",
  "https://webbook.nist.gov/cgi/cbook.cgi?ID=C493027&Mask=B",""),
 ("F08","cis-Decalin","C1CC[C@H]2CCCC[C@H]2C1","cis (H-C-C-H dihedral -44°, RDKit check)",'493-01-6',"liquid",-169.2,2.3,-219.5,0.92,-6288.22,0.92,50.2,2.1,0.89306,298.15,"dHf_benchmark;dHvap_fit;density_fit",
  CHEMEO,CHEMEO+" (also -219.9±1.3)",CHEMEO+" (also 50.3)","Cheméo-indexed binary-mixture study (893.06 kg/m3)",
  "https://www.chemeo.com/cid/27-518-7/Naphthalene-decahydro-cis.pdf","mp ≈ 230 K"),
 ("F09","trans-Hexahydroindane","C1CC[C@H]2CCC[C@@H]2C1","[VERIFY trans assignment]",'3296-50-2',"liquid",-131.6,2.1,N,N,N,N,N,N,N,N,"dHf_benchmark",
  "Browne & Rossini 1960 (NIST WebBook)",'','','',"https://webbook.nist.gov/cgi/inchi?ID=C3296502&Mask=1",""),
 ("F10","Bicyclohexyl","C1CCC(CC1)C1CCCCC1","",'92-51-3',"liquid",N,N,-273.3,1.2,-7593.0,1.0,N,N,N,N,"dHf_benchmark",
  '',"Good & Lee 1976 J. Chem. Thermodyn. 8, 643 (NIST WebBook); also -276.4±3.1",'','',"https://webbook.nist.gov/cgi/cbook.cgi?ID=C92513&Mask=2",""),
 ("F11","1,1'-Bicyclopentyl","C1CCC(C1)C1CCCC1","","[CAS NEEDED]","liquid",N,N,-179.30,1.00,N,N,N,N,N,N,"dHf_benchmark",
  '',CHEMEO,'','',"https://www.chemeo.com/cid/40-969-2/1-1-Bicyclopentyl.pdf",""),
 ("C01","Adamantane","C1C2CC3CC1CC(C2)C3","",'281-23-2',"solid",-134.40,2.30,-192.50,0.40,N,N,58.5,0.7,N,N,"dHf_benchmark;dHsub_fit;isodesmic_ref",
  "NIST WebBook selected value (used by Zehe & Jaffe 2010)",CHEMEO+" (range -188.4 to -197.2)",CHEMEO+" (18 entries, 52.6-62.3)",'',"https://chemeo.com/cid/42-164-3/Adamantane",
  "ΔcH(s) -6024.5±0.71 pairs with ΔfH(s) -197.2±0.79, not -192.5 (checked); [VERIFY] which pair is Kabo et al. 2011 J. Phys. Chem. B 115(33); ΔsubH choice"),
 ("C02","Protoadamantane","C1CC2CC3CC1CC2C3","",'53130-19-1',"solid",-85.90,2.50,-150.80,1.70,-6070.90,1.70,64.9,N,N,N,"dHf_benchmark;dHsub_fit",
  CHEMEO,CHEMEO,CHEMEO,'',"https://www.chemeo.com/cid/40-465-1/Protoadamantane.pdf",""),
 ("C03","1-Methyladamantane","CC12CC3CC(CC(C3)C1)C2","",'768-91-2',"solid",N,N,-243.0,2.0,N,N,67.8,1.3,N,N,"dHf_benchmark;dHsub_fit",
  '',CHEMEO+" (also -237.3±1.3)",CHEMEO,'',"https://webbook.nist.gov/cgi/cbook.cgi?ID=C768912",""),
 ("C04","2,2-Dimethyladamantane","CC1(C)C2CC3CC(C2)CC1C3","",'19740-34-2',"solid",-183.0,3.0,-256.0,3.0,-7324.0,3.0,73.6,1.3,N,N,"dHf_benchmark;dHsub_fit",
  CHEMEO,CHEMEO,CHEMEO,'',"https://webbook.nist.gov/cgi/cbook.cgi?ID=C19740342",""),
 ("C05","1,3,5,7-Tetramethyladamantane","CC12CC3(C)CC(C)(C1)CC(C)(C2)C3","",'1687-36-1',"solid",N,N,-362.1,1.9,-8577.0,2.0,N,N,N,N,"dHf_benchmark",
  '',"Clark, Knox et al. 1979 (NIST WebBook); Steele & Watt 1977 give -379±4",'','',"https://webbook.nist.gov/cgi/cbook.cgi?ID=C1687361","CONFLICT 17 kJ/mol between sources"),
 ("C06","Diamantane",DIAMANTANE,"[VERIFY SMILES]","[CAS NEEDED]","solid",-144.5,1.7,-240.4,1.5,N,N,95.9,N,N,N,"dHf_benchmark;dHsub_fit",
  "Derived: Clark et al. ΔfH(cr) + ΔsubH (as reported by Dorofeeva & Ryzhova)","Clark et al. recommended value (via Dorofeeva & Ryzhova)","Clark et al. (via Dorofeeva & Ryzhova); other values 92.1 etc.",'',
  "https://istina.ipmnet.ru/download/258216372/1kjKkQ:ChMi6v4udIJ-VHkaZQWr1q6AR1s/","CONFLICT: crystal ΔfH reports differ by ~50 kJ/mol; G4 isodesmic disagrees with -144.5"),
 ("C07","1-Methyldiamantane","[BUILT]","[VERIFY SMILES: methyl at medial bridgehead]",'26460-76-4',"solid",-166.7,3.6,-247.4,3.3,-8799.4,3.3,80.7,N,N,N,"dHf_benchmark;dHsub_fit",
  CHEMEO,CHEMEO,CHEMEO,'',"https://www.chemeo.com/cid/21-634-4/1-Methyldiadamantane.pdf",""),
 ("C08","Cubane","C12C3C4C1C1C2C3C41","",'277-10-1',"solid",622.2,4.2,542.0,3.0,-4833.27,N,55.2,2.0,N,N,"dHf_benchmark;strain_ref",
  CHEMEO+" (based on old ΔsubH ≈ 80)","Kybett et al. 1966 (via Cheméo/NIST)","Bashir-Hashemi et al. 2004, Thermochim. Acta 424",'',"https://www.chemeo.com/cid/24-410-9/Cubane.pdf",
  "CONFLICT: with ΔsubH 55.2 the gas value is ~597; Agapito et al. 2015 (W1-F12) give gas 603.4±4, solid 548.6±4.5. Do NOT use 622.2 unrevised"),
 ("T01","alpha-Pinene","CC1=CCC2CC1C2(C)C","racemic/unspecified",'2437-95-8',"liquid",N,N,N,N,N,N,N,N,0.85388,298.15,"density_fit",
  '','','',"Cheméo-indexed LLE study (853.88 kg/m3)","https://www.chemeo.com/cid/70-176-9/alpha-Pinene","density-only entry"),
]

# build 1-methyldiamantane: methyl on a CH bonded to 2 CH + 1 CH2 (medial)
dm = Chem.MolFromSmiles(DIAMANTANE)
def ch_type(a):
    nb = [n for n in a.GetNeighbors()]
    return sum(1 for n in nb if n.GetTotalNumHs() == 1)
medial = [a.GetIdx() for a in dm.GetAtoms() if a.GetTotalNumHs() == 1 and ch_type(a) == 2]
rw = Chem.RWMol(dm); new = rw.AddAtom(Chem.Atom(6)); rw.AddBond(medial[0], new, Chem.BondType.SINGLE)
m = rw.GetMol(); Chem.SanitizeMol(m); MEDIAMANTANE = Chem.MolToSmiles(m)

cols = ["id","name","smiles","stereo_note","cas","inchikey","formula","mw","phase_298K",
        "dHf_gas_kJmol","dHf_gas_unc","dHf_cond_kJmol","dHf_cond_unc","dHc_cond_kJmol","dHc_cond_unc",
        "dH_vap_or_sub_kJmol","dH_vap_or_sub_unc","derived_dHf_gas_minus_cond","density_g_cm3","density_T_K",
        "uses","source_gas","source_cond","source_phase_change","source_density","url","flags"]
out = []
for r in rows:
    r = list(r)
    if r[2] == "[BUILT]": r[2] = MEDIAMANTANE
    mol = Chem.MolFromSmiles(r[2]); assert mol is not None, r[1]
    assert set(a.GetSymbol() for a in mol.GetAtoms()) <= {"C"}, r[1]  # implicit H only
    (iid,name,smi,stn,cas,ph,g,gu,c,cu,hc,hcu,pv,pvu,rho,rT,uses,sg,sc,sp,sr,url,fl) = r
    der = round(g - c, 1) if (g is not None and c is not None) else None
    out.append(dict(zip(cols,[iid,name,smi,stn,cas,Chem.MolToInchiKey(mol),CalcMolFormula(mol),
        round(Descriptors.MolWt(mol),3),ph,g,gu,c,cu,hc,hcu,pv,pvu,der,rho,rT,uses,sg,sc,sp,sr,url,fl])))

with open("benchmark_hydrocarbons.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for o in out: w.writerow({k: ("" if v is None else v) for k,v in o.items()})

# consistency report: gas - cond vs listed phase-change enthalpy
print(f"{len(out)} compounds written")
for o in out:
    d, p = o["derived_dHf_gas_minus_cond"], o["dH_vap_or_sub_kJmol"]
    if d is not None and p is not None and abs(d - p) > 3:
        print(f"  check {o['name']}: gas-cond={d}, listed phase change={p}")
    print(f"  {o['id']} {o['formula']:8s} {o['name']}")
