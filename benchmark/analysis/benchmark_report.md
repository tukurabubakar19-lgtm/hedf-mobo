# Step 4 benchmark report: HED hydrocarbon DFT protocol

Run: Kaggle T4, gpu4pyscf. 34/34 molecules finished, total 1.69 GPU h.
Opt + frequencies: B3LYP-D3(BJ)/6-31G(d) (DF). Electronic energy: M06-2X/def2-TZVP (DF) single point.
Analytic Hessian worked for 32 molecules; the two largest (C14H24, C15H22) used the finite-difference
fallback (~30 min each). Bicyclopentyl has two soft torsional modes (23i, 17i cm-1): tolerated.

## 1. Gas-phase heat of formation (objective f2 input)

| Scheme | n | MSE | MAE | RMSE | MaxAE |
|---|---|---|---|---|---|
| Isodesmic bond separation (BSR) | 19 | +28.8 | 30.6 | 36.8 | 66.7 |
| Homodesmotic (HD) | 19 | -3.1 | 9.2 | 12.6 | 30.0 |
| **HD + cyclopropane ring reference (HD-3MR)** | 18 | +1.4 | **5.4** | 6.6 | 16.5 |

(kJ/mol. HD-3MR adds delta3 = +12.07 kJ/mol per three-membered ring, fixed by cyclopropane only, so
cyclopropane is excluded from its statistics.) The worst HD-3MR case is cubane against the old
622.2 kJ/mol; against the re-evaluated 603.4 (Agapito et al. 2015) the error is +2.3, and the MaxAE falls to 10.8.

| name | dHf_gas_exp | dHf_BSR | dHf_HD | dHf_HD3 | err_HD | err_HD3 |
|---|---|---|---|---|---|---|
| Adamantane | -134.4 | -87.4 | -127.7 | -127.7 | 6.7 | 6.7 |
| Protoadamantane | -85.9 | -43.2 | -83.5 | -83.5 | 2.4 | 2.4 |
| 2,2-Dimethyladamantane | -183.0 | -122.6 | -172.2 | -172.2 | 10.8 | 10.8 |
| Diamantane | -144.5 | -77.8 | -144.5 | -144.5 | 0.0 | 0.0 |
| 1-Methyldiamantane | -166.7 | -102.3 | -174.0 | -174.0 | -7.3 | -7.3 |
| Cubane | 622.2 | 658.5 | 605.7 | 605.7 | -16.5 | -16.5 |
| Norbornane | -54.9 | -22.8 | -47.5 | -47.5 | 7.4 | 7.4 |
| Quadricyclane | 339.1 | 352.3 | 310.4 | 334.6 | -28.7 | -4.5 |
| endo-THDCPD | -60.2 | -12.8 | -53.1 | -53.1 | 7.1 | 7.1 |
| trans-Decalin | -182.2 | -145.7 | -177.4 | -177.4 | 4.8 | 4.8 |
| cis-Decalin | -169.2 | -134.7 | -166.4 | -166.4 | 2.8 | 2.8 |
| trans-Hexahydroindane | -131.6 | -95.2 | -124.6 | -124.6 | 7.0 | 7.0 |
| n-Butane | -125.5 | -120.8 | -125.4 | -125.4 | 0.1 | 0.1 |
| Cyclopropane | 53.3 | 48.2 | 41.2 |  | -12.1 |  |
| Cyclobutane | 28.4 | 36.3 | 27.1 | 27.1 | -1.4 | -1.4 |
| Cyclopentane | -76.6 | -60.1 | -71.7 | -71.7 | 4.9 | 4.9 |
| Cyclohexane | -123.4 | -106.1 | -120.0 | -120.0 | 3.4 | 3.4 |
| Spiropentane | 185.1 | 175.9 | 155.1 | 179.2 | -30.0 | -5.9 |
| Bicyclo[1.1.0]butane | 217.0 | 214.2 | 196.4 | 220.5 | -20.6 | 3.5 |

### Why the ring correction is needed (functional test, HD errors in kJ/mol)

| Molecule | 3-rings | M06-2X | wB97M-V | DF-MP2 |
|---|---|---|---|---|
| Cyclopropane | 1 | -12.1 | -2.8 | -1.3 |
| Spiropentane | 2 | -30.0 | -12.7 | -2.8 |
| Bicyclo[1.1.0]butane | 2 | -20.6 | -0.6 | +2.0 |
| Quadricyclane | 2 | -28.7 | -22.1 | -20.8 |
| Cyclobutane | 0 | -1.4 | -4.4 | -2.5 |
| Cyclohexane | 0 | +3.4 | +1.2 | -2.8 |
| Norbornane | 0 | +7.4 | -3.5 | -13.7 |
| Adamantane | 0 | +6.7 | -6.6 | -23.1 |
| Cubane (vs 603.4) | 0 | +2.3 | -22.2 | -2.8 |

M06-2X under-binds by about 12 kJ/mol per three-membered ring but is the best of the three for
cages without three-membered rings. MP2 is good for small rings but poor for adamantane and
norbornane; wB97M-V fails for cubane and is about 4x more expensive. Keeping M06-2X and adding a
cyclopropane reference is the cheapest route that is also the most accurate.

Independent check: the computed gas-phase quadricyclane → norbornadiene enthalpy is -59.1 kJ/mol
uncorrected and -83.2 kJ/mol with 2 x delta3, against the experimental -86.0 (An & Xie 1993,
liquid value corrected with the two ΔHvap). This supports both the correction and the older literature
set (QC 339.1, NBD ≈ 248 kJ/mol), not the 212.5 kJ/mol NBD value labelled ATcT on Cheméo (not used: the benchmark uses the An and Xie 1993 isomerization value).

## 2. 0.001 au surface property models

## density model

Literature model (Politzer et al. 2009, crystal densities): n=6, MAE=0.237 g/cm³, RMSE=0.239
Refitted: coef=['2.092', '-0.009014', '-0.458'], n=6, MAE=0.0055 g/cm³, leave-one-out MAE=0.0126

## dHvap model

Literature model (Politzer et al. 2005): n=6, MAE=4.13 kJ/mol, RMSE=4.8
Refitted: coef=['8.254', '2.175', '-67.54'], n=6, MAE=2.08 kJ/mol, leave-one-out MAE=5.63

## dHsub model

Literature model (Byrd and Rice 2006): n=9, MAE=9 kJ/mol, RMSE=11.2
Refitted: coef=['0.001283', '5.829', '15.39'], n=9, MAE=5.89 kJ/mol, leave-one-out MAE=9.62


**Decisions:**
- **Density:** the literature CHNO model (MAE 0.24 g/cm³) cannot be used for hydrocarbons. The
  hydrocarbon refit, rho = 2.092(M/V) - 0.00901(nu sigma²tot) - 0.458, gives leave-one-out MAE 0.013
  g/cm³ (~1.4%), but it rests on only 6 points. It stays PROVISIONAL until about 20 more liquid
  densities are added.
- **ΔHvap:** keep the literature Politzer coefficients (MAE 4.1 kJ/mol with no fitting). The refit's
  leave-one-out error (5.6) is worse, i.e. it over-fits.
- **ΔHsub:** only needed for solid derivatives. Literature MAE 9 kJ/mol; refit no better (LOO 9.6).

## 3. Protocol proposed for freezing (production, Papers 1-10)
1. Geometry + frequencies: B3LYP-D3(BJ)/6-31G(d), DF, gpu4pyscf; finite-difference Hessian fallback.
   Production may use xTB thermal corrections (to validate on 20 library molecules first).
2. Energy: M06-2X/def2-TZVP single point.
3. ΔfH(gas): HD scheme + cyclopropane reference (HD-3MR). MAE 5.4 kJ/mol (n = 18).
4. ΔfH(liq) = ΔfH(gas) - ΔHvap (Politzer); density: hydrocarbon refit (provisional).
5. Strain (f3): -ΔrH(HD) per carbon, with the 3MR correction applied.

## 4. Open issues
- **Unsaturated substituents:** HD is defined for saturated carbons only. About half of the JP-10
  library contains vinyl, ethynyl or allyl groups, so it needs either (a) an unsaturated reference
  set (ethylene, propene, isobutene, acetylene, propyne) plus validation molecules, or (b) restriction
  of Paper 1 to saturated derivatives.
- **More data needed:** ~20 more experimental liquid densities.
- **Literature values to settle:** the cubane and NBD/QC experimental values (see above).


## Update (30 Nov 2026)
Experimental values for the C1-C5 alkanes, cyclobutane, cyclopentane, cyclohexane and ethylene were replaced by primary or critically evaluated sources (see benchmark_hydrocarbons.csv). With the frozen production references the GFN2-xTB production statistics are unchanged (n = 18, MSE +1.4, MAE 4.9, MaxAE 11.5 kJ/mol); DFT-thermal rows: BSR +28.9/30.6/66.7, HD -3.1/9.1/30.0, HD+delta3 +1.5/5.3/16.5. Using the calorimetric reference values instead shifts all dHf(gas) by +1.0 to +2.1 kJ/mol and NHOC_v by at most 0.011 MJ/L, with no change in classification against JP-10.
