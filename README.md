# Direct Methods 2027: shakedown of auxetic AA6061-T6 specimens

This folder has everything needed to recreate the results and figures of the paper: the
experimental shakedown analysis of the DIC measurements, the theoretical and numerical
shakedown bounds, and the paper figures. Every folder has its codes and the data they read.
Every code starts with an introduction (PLEASE READ BEFORE RUNNING) that explains what it does,
what files it needs and what it writes.

| Folder | What it does | Runs in | Size |
|---|---|---|---|
| `Experimental` | classifies every cyclic test (shakedown, alternating plasticity, ratcheting) from its DIC measurement | Anaconda (one code in ABAQUS) | 3.8 GB |
| `Theoretical` | shakedown bounds from the geometry and the yield stress (three-hinge chain model) | Anaconda | < 1 MB |
| `Numerical` | shakedown bounds from the FE model (static theorem, solved with Clarabel) | ABAQUS, then Anaconda | 0.4 GB |
| `Paper Figures` | the figures of the paper, drawn from the results of the other folders | Anaconda | 4 MB |

## Requirements

- **Python 3.8 or later** (Anaconda) with numpy, pandas, scipy and matplotlib.
- For `Numerical` only: cvxpy, clarabel and joblib (`pip install cvxpy clarabel joblib`).
- **ABAQUS** (2024 or later, for its Python 3) only to rebuild the two files that come from FE
  results: the elastic reference of `Experimental` and the residual basis of `Numerical`. Both
  are already included, so ABAQUS is not needed to run the rest.

Every code finds its files relative to its own folder, so the whole `Direct Methods 2027`
folder can be moved anywhere. Keep the four folders side by side: `Paper Figures` reads the
results of the other three.

## Run order

```
Experimental   (optional) abaqus python "AA6061-T6 FE Elastic Reference V12102026.py"
               the ten "#.. DIC Shakedown Analysis V12102026.py" codes, in any order
Theoretical    "AA6061-T6 Theoretical Shakedown Bounds V12102026.py"
Numerical      (optional) abaqus python "AA6061-T6 Numerical Shakedown Basis V12102026.py"
               "AA6061-T6 Numerical Shakedown Bounds V12102026.py"
Paper Figures  the four figure codes, in any order (after the three folders above)
```

The Anaconda codes are written in cells (`# %%`) and can be run cell by cell in Spyder, or as
a whole. Every section of the analysis codes saves a check figure in `results/figures`.

## Experimental

One code per test. The name gives the test, the mean force and the force range:
`#5B AA6061-T6 Fm=800 Famp=1200 DIC Shakedown Analysis V12102026.py`. All ten codes are the same
except for their CONFIG cell; #7A also reads `image_numbers.csv` (see the note under its title).

```
Experimental/
  #2A ... #8A  DIC Shakedown Analysis V12102026.py      (10 codes)
  AA6061-T6 FE Elastic Reference V12102026.py           (ABAQUS: writes data/FE/..._Disp.csv)
  data/
    #2A ... #8A/
      Nodal Displacements/    one DIC export per image (*_<n>.csv)
      Nodal Uncertainties/    99 exports of the unloaded specimen (measurement noise)
      <...>_mesh_nodes.csv, <...>_mesh_elements.csv     the DIC mesh
      <...>.csv               force and time from the test machine
    FE/
      Reference_Elastic_02122026.inp / .odb             elastic FE model of the specimen
      Reference_Elastic_02122026_Disp.csv               its nodal displacement and strain
  results/
    #2A.json ... #8A.json     regime, rates, loop widths, noise and the frames used
    figures/                  check figures of every section
```

| Test | FM [N] | FAMP [N] | Regime |
|---|---|---|---|
| #2A | 1400 | 800 | SD |
| #2B | 1000 | 1600 | R |
| #3A | 1600 | 600 | SD |
| #4A | 1400 | 1200 | AP/R |
| #4B | 1000 | 800 | SD |
| #5A | 1600 | 800 | SD |
| #5B | 800 | 1200 | AP |
| #6A | 1200 | 1600 | R |
| #7A | 600 | 400 | SD |
| #8A | 1000 | 2000 | R |

SD shakedown, AP alternating plasticity, R ratcheting, AP/R alternating plasticity near
ratcheting (the verdict depends on the gauge radius).

Each code saves the strains of all the DIC exports as strain_cache_<test>.npz in Nodal Displacements, and reads that cache on later runs, which then take seconds. The caches of the ten tests are included (458 MB). If a cache is deleted, the code reads the exports again and rebuilds it.

## Theoretical

`AA6061-T6 Theoretical Shakedown Bounds V12102026.py` needs no data: the geometry and the yield
stress are in its CONFIG cell. It writes `results/Auxetic AA6061-T6.json` and the Bree diagram.

- F_EL = 443.1 N (first yield, with Peterson's stress concentration factors)
- F_PL = 1513.7 N (lambda = 1) and 1747.8 N (lambda = 2/sqrt(3))

## Numerical

```
Numerical/
  AA6061-T6 Numerical Shakedown Basis V12102026.py      (ABAQUS: odb -> basis)
  AA6061-T6 Numerical Shakedown Bounds V12102026.py     (Anaconda: basis -> shakedown bounds)
  data/
    Slotted_Min025.inp / .odb          elastic-perfectly plastic FE job, loaded up to collapse
    shakedown_basis_slotted.npz        elastic field and residual-stress modes (from the odb)
  results/
    Auxetic AA6061-T6 sweep.npz / .csv     the shakedown boundary
    Auxetic AA6061-T6 numerical.json       all the numbers
    figures/
```

The bounds code solves one second-order cone program per load ratio (21 ratios, about 10 to 18
minutes with 7 in parallel, 2 to 3 GB of RAM each). The sweep is saved, and is solved again
only if the inputs change.

- F_EL = 489.5 N (first yield), F_PL = 1958.9 N (FE limit load)
- corner of the shakedown domain: FAMP = 979.0 N (= 2 F_EL), FM = 1398.5 N

## Paper Figures

```
Paper Figures/
  Loading Profile Schematic V12102026.py     -> figures/Loading_Profile_Schematic.svg
  DIC FE Mesh Illustration V12102026.py      -> figures/DIC_FE_Mesh_Illustration.svg
  Loop Illustration V12102026.py             -> figures/Loop_Illustration.svg
  Bree Diagram V12102026.py                  -> figures/bree_slotted_3regime.svg
  figures/                                   the figures (.svg, .png and .pdf)
```

The file names are the ones the paper's tex uses. The three drawings of the paper
(`Specimen_Design.svg`, `Unit_Cell_Comp.svg`, `Setup.svg`) are not made by code and are not
in this folder yet.

---

Thank you for taking the time to read our work. If you have any questions, comments, critiques
or concerns, you can reach me at rom524@lehigh.edu. I hope you find this information helpful.
