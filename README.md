# hedf-mobo

Quantum-chemistry-guided multi-objective Bayesian optimization (MOBO) of
high-energy-density hydrocarbon fuels.

This repository holds the code, the frozen computational protocol and the data
for a series of studies, one per molecular scaffold. All scaffolds share one
pipeline and one validation benchmark. Each paper corresponds to a tagged
release of this repository.

**Status:** private working repository. Paper 1 (JP-10 derivatives) is in
preparation; the JP-10 calculations are complete: three optimization runs (seeds 0, 1, 2),
the random sample and the final-candidate checks.

## What the workflow does

1. Builds a library of stereo-defined, saturated derivatives of a scaffold.
2. Computes three objectives for a molecule with a fixed protocol:
   volumetric net heat of combustion (NHOC_v), gravimetric net heat of
   combustion (NHOC_m) and strain energy per carbon.
3. Uses Gaussian-process surrogates (Tanimoto kernel on Morgan fingerprints)
   and the qLogNEHVI acquisition function to choose which molecules to compute
   next.

Everything runs on free cloud GPUs (Kaggle, Tesla T4), about four minutes per
molecule.

## Protocol v1.0 (frozen 2026-11-08)

| Step | Method |
|---|---|
| Conformers | ETKDGv3 (20) → MMFF94 → GFN2-xTB ranking |
| Geometry | B3LYP-D3(BJ)/6-31G(d), density fitting (GPU4PySCF + geomeTRIC) |
| Energy | M06-2X/def2-TZVP single point |
| Thermal correction | GFN2-xTB RRHO at the xTB minimum |
| ΔfH°(g) | Homodesmotic scheme with a cyclopropane reference for three-membered rings |
| ΔHvap, density | Electrostatic-potential descriptors on the 0.001 a.u. surface |

Full settings are in `protocol/protocol_v1.json`; the reasons for each choice
are in `protocol/DECISIONS.md`. Benchmark accuracy: mean absolute error
4.9 kJ/mol in ΔfH°(g) for 18 hydrocarbons (`benchmark/analysis/`).

The experimental reference values and their sources are in
`benchmark/benchmark_hydrocarbons.csv` and
`benchmark/density_calibration/density_calibration_set.csv`; these two files
are the authoritative record. `benchmark/build_benchmark.py` built the first
version of the benchmark file and still carries the "[VERIFY]" flags of that
draft, as do some archived Kaggle notebooks that printed it. All of those
flags were resolved with primary sources in the two CSV files.

## Layout

```
pipeline/     shared code
  01_build_library.py     library enumeration for a scaffold
  hedf_core.py            property evaluation for one molecule (protocol v1.0)
  05_mobo.py              optimization loop (mobo / random / scalarized)
  06_random_sample.py     independent random-sample baseline
  07_final_checks.py      conformer and frequency checks on final candidates
protocol/     frozen protocol and decision log
benchmark/    validation set, scripts, per-molecule results, fits, parity plots
scaffolds/
  scaffolds_10.csv        the ten scaffolds of the project
  JP10/
    library/              3,733-member library (and the earlier version with mirror images)
    runs/                 optimization logs (seeds 0, 1, 2), random sample
    final_checks/         extended conformer search and DFT frequencies for 15 candidates
    molecules/            one JSON per evaluated molecule: properties, optimized geometry, surface descriptors
    tables/               Table S4: all 612 evaluated molecules
    notebooks/            Kaggle notebooks used for the production runs
    figures/              figures of Paper 1 (600 dpi)
```

## Reproducing a run

The production runs were made with the notebooks in
`scaffolds/JP10/notebooks/` on Kaggle (GPU T4, internet on). Each notebook
installs its own dependencies, restores earlier results from its inputs and is
resumable. The main packages are PySCF, GPU4PySCF, geomeTRIC, tblite, RDKit,
PyTorch, BoTorch and GPyTorch; the versions used are printed at the top of each
notebook log.

To run the optimizer without DFT (for testing):

```
python pipeline/05_mobo.py --library scaffolds/JP10/library/library_JP10.csv \
    --out selftest --mock --seed 0 --n-init 24 --q 5 --budget 35
```

## JP-10 results in brief

- Computed JP-10: NHOC_v 39.9 MJ/L (measured 39.6), density 0.945 g/cm³ (measured 0.936).
- Seed 0 (diversity seeds) and seed 1 (stratified seeds), 300 evaluations each,
  reach the same hypervolume (0.179 and 0.180) and the same best molecule;
  seed 1 gets there in about half the evaluations.
- Seed 2 (diversity seeds) finds the best structural family only after 286
  evaluations and ends at a hypervolume of 0.146.
- 61 of the 612 evaluated molecules exceed JP-10 in all three objectives;
  in a random sample of 147 the proportion is 2.0%.
- Extended conformer searches and DFT frequencies for 15 candidates leave the
  ranking unchanged.

## To do before public release

- Licence (code and data) — to be agreed with the supervisor.
- `CITATION.cff` with the final author list.
- Zenodo DOI for the release that accompanies Paper 1.
