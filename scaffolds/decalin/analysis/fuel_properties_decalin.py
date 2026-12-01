"""Boiling point and flash point estimates for the decalin shortlist.

Tb: Joback group contribution, anchored separately to the measured normal boiling point of each
    parent (cis 466 K, trans 460 K; NIST Chemistry WebBook averages of 15 and 17 values).
    Joback has no stereochemistry, so the two parents share one raw estimate and the anchor
    carries the whole 6 K cis/trans difference.
FP: Catoire and Naudet, J. Phys. Chem. Ref. Data 2004, 33, 1083 (closed cup):
    FP/K = 1.4773 Tb^0.796863 dvapH^0.168453 n^-0.05948, dvapH(298 K) in kJ/mol.
Run from the repo root.
"""
import glob
import pandas as pd
from thermo.group_contribution.joback import Joback

TB_EXP = {'DECC': 466.0, 'DECT': 460.0}          # NIST WebBook averages
DVAP_EXP = {'DECC': 50.2, 'DECT': 48.5}           # Speros and Rossini 1960
RHO_EXP = {'DECC': 0.897, 'DECT': 0.870}          # Sigma-Aldrich 110469/110477, 25 C
PARENT = {'DECC': 'DEC-02036', 'DECT': 'DEC-00000'}


def fp_catoire(tb, dhvap, n):
    return 1.4773 * tb ** 0.796863 * dhvap ** 0.168453 * n ** -0.05948


def main():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('scaffolds/decalin/runs/exhaustive_DEC_shard*.csv'))])
    ok = df[df.status == 'ok'].set_index('mol_id')
    short = pd.read_csv('scaffolds/decalin/analysis/shortlist_interim.csv')

    off = {}
    for sc, pid in PARENT.items():
        off[sc] = TB_EXP[sc] - Joback(ok.loc[pid, 'smiles']).estimate()['Tb']

    rows = []
    for _, r in short.iterrows():
        m = ok.loc[r.mol_id]
        tbj = Joback(m.smiles).estimate()['Tb']
        tb = tbj + off[m.scaffold]
        rows.append(dict(mol_id=r.mol_id, role=r.role, scaffold=m.scaffold, sub=r['sub'],
                         n_carbons=int(m.n_carbons), Tb_joback_K=round(tbj, 1),
                         Tb_anchored_C=round(tb - 273.15, 1), dHvap_kJmol=round(m.dHvap_kJmol, 1),
                         FP_C=round(fp_catoire(tb, m.dHvap_kJmol, int(m.n_carbons)) - 273.15, 1),
                         NHOC_v_MJL=round(m.NHOC_v_MJL, 2), density_gcm3=round(m.density_gcm3, 3)))
    d = pd.DataFrame(rows)
    base = {sc: d[(d.scaffold == sc) & (d.role == 'parent')].FP_C.iloc[0] for sc in PARENT}
    d['dFP_vs_parent_C'] = [round(r.FP_C - base[r.scaffold], 1) for r in d.itertuples()]
    d.to_csv('scaffolds/decalin/analysis/fuel_properties_decalin.csv', index=False)

    val = []
    for sc, pid in PARENT.items():
        m = ok.loc[pid]
        tb = Joback(m.smiles).estimate()['Tb'] + off[sc]
        val.append(dict(parent=sc, dHvap_calc=round(m.dHvap_kJmol, 1), dHvap_exp=DVAP_EXP[sc],
                        rho_calc=round(m.density_gcm3, 3), rho_exp=RHO_EXP[sc],
                        Tb_anchored_C=round(tb - 273.15, 1), Tb_exp_C=round(TB_EXP[sc] - 273.15, 1),
                        FP_calc_C=round(fp_catoire(tb, m.dHvap_kJmol, 10) - 273.15, 1),
                        FP_exp_inputs_C=round(fp_catoire(TB_EXP[sc], DVAP_EXP[sc], 10) - 273.15, 1),
                        FP_lit_C=58.0))
    v = pd.DataFrame(val)
    v.to_csv('scaffolds/decalin/analysis/parent_validation_decalin.csv', index=False)
    print('Joback offsets (K):', {k: round(x, 1) for k, x in off.items()})
    print(v.to_string(index=False))
    print()
    print(d.to_string(index=False))


if __name__ == '__main__':
    main()
