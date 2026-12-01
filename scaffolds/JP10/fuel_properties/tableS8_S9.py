"""Tables S8 and S9 of the Supplementary Material.

S8: Joback Tb (raw and anchored to JP-10) and Catoire-Naudet flash point for JP-10 and the 14 leads of Table S7.
S9: synthetic accessibility scores (Ertl & Schuffenhauer 2009; values from Table S4) for JP-10, the 14 leads
    and a reference isomer of RJ-4, with the percentile of each lead among the 612 evaluated molecules.
Run from the repo root.
"""
import os, sys
import pandas as pd
from rdkit import Chem, RDConfig
from thermo.group_contribution.joback import Joback
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer

S4 = 'scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv'
TB_JP10_EXP = 460.3
IDS = ['JP10-00000', 'JP10-04519', 'JP10-04521', 'JP10-04526', 'JP10-04557', 'JP10-04666', 'JP10-04525', 'JP10-04522',
       'JP10-04528', 'JP10-04734', 'JP10-04527', 'JP10-04524', 'JP10-04512', 'JP10-01294', 'JP10-02910']


def fp_catoire(tb, dhvap, n):
    return 1.4773 * tb ** 0.796863 * dhvap ** 0.168453 * n ** -0.05948


s = pd.read_csv(S4).set_index('mol_id')
off = TB_JP10_EXP - Joback(s.loc['JP10-00000', 'smiles']).estimate()['Tb']
rows = []
for i in IDS:
    r = s.loc[i]
    tbj = Joback(r.smiles).estimate()['Tb']
    tb = tbj + off
    fp = fp_catoire(tb, r.dHvap_kJmol, int(r.n_carbons)) - 273.15
    rows.append(dict(mol_id=i, substituents=r.substituents, n_carbons=int(r.n_carbons), Tb_joback_K=round(tbj, 1),
                     Tb_anchored_C=round(tb - 273.15, 1), dHvap_kJmol=round(r.dHvap_kJmol, 1), FP_C=round(fp, 1),
                     sa_score=round(r.sa_score, 2),
                     sa_percentile=round(100 * (s.sa_score < r.sa_score).mean(), 0)))
d = pd.DataFrame(rows)
d['dFP_vs_JP10_C'] = (d.FP_C - d.FP_C.iloc[0]).round(1)
rj4 = round(sascorer.calculateScore(Chem.MolFromSmiles('CC1CC2C3CC(C)C(C3)C2C1')), 2)
d.to_csv('scaffolds/JP10/fuel_properties/tableS8_S9.csv', index=False)
print(f'Joback offset {off:+.1f} K; SA score of 2,5-dimethyl-THDCPD (RJ-4 isomer) = {rj4}')
print(d.to_string(index=False))
