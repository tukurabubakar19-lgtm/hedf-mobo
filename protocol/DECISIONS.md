# Protocol decisions log

| Date | Decision | Evidence |
|---|---|---|
| 2026-11-08 | ΔfH(gas): HD homodesmotic scheme + cyclopropane reference (δ3 = +11.96 kJ/mol per 3-ring, xTB thermal) | Benchmark MAE 4.9 kJ/mol (n=18) vs 9.2 HD, 30.6 BSR; QC→NBD check −83 vs −86 exp |
| 2026-11-08 | Energy level stays M06-2X/def2-TZVP | wB97M-V (cubane −22) and DF-MP2 (adamantane −23) worse on cages |
| 2026-11-08 | Thermal corrections from GFN2-xTB (no DFT Hessian) | Shift vs DFT thermal: MAE 0.85, max 4.9 kJ/mol; removes 30-min FD Hessians for ≥37 atoms |
| 2026-11-08 | ΔHvap: literature Politzer coefficients | MAE 4.1 kJ/mol; refit over-fits (LOO 5.6) |
| 2026-11-08 | Density: hydrocarbon refit (PROVISIONAL, n=6, LOO 0.013 g/cm³) | Literature CHNO model MAE 0.24 g/cm³ |
| 2026-11-08 | SA filter relative: SA ≤ SA(parent)+1.5 | JP-10 = 4.12, RJ-4 = 4.79 > 4.5 |
| 2026-11-08 | Paper 1 library saturated only (no vinyl/ethynyl/allyl) | HD scheme sp3-only; fuel storage stability |
| 2026-11-08 | Viscosity constraint ≤ 8 mm²/s to be revised (JP-10 = 8.8 cSt at −20 °C) | [PENDING user decision] |
| 2026-11-08 | Experimental cubane ΔfH(g): use re-evaluated ~603 kJ/mol; NBD/QC: older set (QC 339.1, NBD ≈ 248) | Calculations + An & Xie isomerization |
