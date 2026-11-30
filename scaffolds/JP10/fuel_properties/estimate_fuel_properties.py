"""Boiling point and flash point estimates for JP-10 and the lead candidates (Table 6).

Tb: Joback group contribution, shifted by the offset that reproduces the measured normal boiling point of JP-10
    (460.3 K, Bruno et al., NISTIR 6640, 2006).
FP: Catoire and Naudet, J. Phys. Chem. Ref. Data 2004, 33, 1083 (closed cup):
    FP/K = 1.4773 Tb^0.796863 dvapH^0.168453 n^-0.05948, with dvapH(298 K) in kJ/mol from the production protocol.
Run from the repo root: python scaffolds/JP10/fuel_properties/estimate_fuel_properties.py
"""
import pandas as pd
from thermo.group_contribution.joback import Joback

S4 = 'scaffolds/JP10/tables/TableS4_JP10_evaluated_molecules.csv'
OUT = 'scaffolds/JP10/fuel_properties/fuel_properties_leads.csv'
TB_JP10_EXP = 460.3
LEADS = [('1', 'JP10-00000'), ('2', 'JP10-04519'), ('3', 'JP10-04521'), ('4', 'JP10-04526'), ('5', 'JP10-01294'),
         ('6', 'JP10-05782'), ('7', 'JP10-04512'), ('8', 'JP10-05938'), ('9', 'JP10-04524'), ('10', 'JP10-05310')]


def fp_catoire(tb, dhvap, n):
    return 1.4773 * tb ** 0.796863 * dhvap ** 0.168453 * n ** -0.05948


def main():
    s = pd.read_csv(S4).set_index('mol_id')
    off = TB_JP10_EXP - Joback(s.loc['JP10-00000', 'smiles']).estimate()['Tb']
    rows = []
    for no, i in LEADS:
        r = s.loc[i]
        tb_j = Joback(r.smiles).estimate()['Tb']
        tb = tb_j + off
        fp = fp_catoire(tb, r.dHvap_kJmol, int(r.n_carbons))
        rows.append(dict(no=no, mol_id=i, substituents=r.substituents, n_carbons=int(r.n_carbons),
                         Tb_joback_K=round(tb_j, 1), Tb_anchored_K=round(tb, 1), Tb_anchored_C=round(tb - 273.15, 1),
                         dHvap_kJmol=round(r.dHvap_kJmol, 2), FP_C=round(fp - 273.15, 1),
                         NHOC_v_MJL=round(r.NHOC_v_MJL, 2), density_gcm3=round(r.density_gcm3, 3)))
    d = pd.DataFrame(rows)
    d['dFP_vs_JP10_C'] = (d.FP_C - d.FP_C.iloc[0]).round(1)
    d['dTb_vs_JP10_C'] = (d.Tb_anchored_C - d.Tb_anchored_C.iloc[0]).round(1)
    d.to_csv(OUT, index=False)
    print(f'Joback offset for JP-10: {off:+.1f} K')
    print(d.drop(columns=['mol_id']).to_string(index=False))


if __name__ == '__main__':
    main()
