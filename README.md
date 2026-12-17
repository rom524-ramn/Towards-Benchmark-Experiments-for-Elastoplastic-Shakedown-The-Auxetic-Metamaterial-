# Direct Methods 2027: shakedown of auxetic AA6061-T6 specimens

This repository has the codes behind the paper. It is in two parts:

1. **[Reproducing the paper](#part-1-reproducing-the-paper).** The codes that produced the
   paper's results and figures, and how to run them on the data, which are on Harvard Dataverse.
2. **[Using your own DIC or FE software](#part-2-using-your-own-dic-or-fe-software).** Two
   example converters, for anyone who wants to use the analysis with a different DIC or FE
   setup than ours.

Every code starts with an introduction (PLEASE READ BEFORE RUNNING) that explains what it does,
what files it needs and what it writes.

# Part 1: Reproducing the paper

| Folder | What it does | Runs in | Data on Dataverse |
|---|---|---|---|
| `Experimental` | classifies every cyclic test as shakedown or no shakedown from its DIC measurement | Anaconda (one optional code in ABAQUS) | 3.8 GB |
| `Theoretical` | shakedown bounds from the geometry and the yield stress (three-hinge chain model) | Anaconda | none |
| `Numerical` | shakedown bounds from the FE model (static theorem, solved with Clarabel) | ABAQUS, then Anaconda | 0.4 GB |
| `Paper Figures` | the figures of the paper, drawn from the results of the other folders | Anaconda | none |

The results (`results/` of every folder) and the figures are already in the repository, so the
data are only needed to run the codes again.

## Step 1: get the data

The data (DIC exports, force records, DIC meshes and FE models) are on Harvard Dataverse:
**https://doi.org/10.7910/DVN/1T1JXJ**. They come as one zip per part: one per test
(`Experimental_data_2A.zip` ... `Experimental_data_8A.zip`), the elastic FE model shared by all
the tests (`Experimental_data_FE.zip`), and the FE data of the numerical bounds
(`Numerical_data.zip`). Every zip keeps the folders of this repository. The easiest way is the
download code, which needs only Python:

```
python "Download Data V12102026.py"              everything
python "Download Data V12102026.py" 2A FE        test #2A only (every test also needs FE)
```

It downloads the zips into `downloads/`, checks them against `data_checksums.md5` and unpacks
them in the right folders. If you download the zips by hand from the dataset page (Files tab,
Download), put them in `downloads/` and run the same code: it checks and unpacks them without
going to the internet.

| Code | Parts it needs |
|---|---|
| `#.. DIC Shakedown Analysis` | its test, and FE |
| `AA6061-T6 FE Elastic Reference` (ABAQUS) | FE |
| `AA6061-T6 Numerical Shakedown Basis` (ABAQUS) and `Bounds` | Numerical |
| `AA6061-T6 Theoretical Shakedown Bounds` | none |
| `DIC FE Mesh Illustration` | 6A and FE |
| the other figure codes | none (they read the results) |

## Step 2: install

- **Python 3.8 or later** (Anaconda) with numpy, pandas, scipy and matplotlib.
- For `Numerical` only: cvxpy, clarabel and joblib (`pip install cvxpy clarabel joblib`).
- **ABAQUS** (2024 or later, for its Python 3) only to rebuild the two files that come from FE
  results. Both are included in the data, so ABAQUS is not needed to run the rest.

Every code finds its files relative to its own folder, so the repository (with its data) can be
moved anywhere, as long as the folders stay side by side.

## Step 3: the experimental analysis

There is one code per test, and the name gives the test, the mean force and the force range:
`#5B AA6061-T6 Fm=800 Famp=1200 DIC Shakedown Analysis V12102026.py`. All ten codes are the same
except for their CONFIG cell, which already points to the right files. To run one, open it in
Spyder and run the cells top to bottom (or run the whole file). Nothing has to be changed.

**What each code reads.** Every test has its own folder in `Experimental/data`, and all the
tests share the FE reference:

| File | CONFIG name | What the code uses it for |
|---|---|---|
| `data/<test>/Nodal Displacements/<name>_nodal_results_<n>.csv` | `DISP_DIR` | DIC strain at every node, one file per image `n` |
| `data/<test>/Nodal Uncertainties/<name>_nodal_uncertainties_results_<n>.csv` | `NOISE_DIR` | images of the unloaded specimen, for the measurement noise |
| `data/<test>/<name>_mesh_nodes.csv` | `MESH_CSV` | position of every DIC node, to select the region around the slot |
| `data/<test>/<force record>.csv` | `FORCE_CSV` | force and time from the test machine, to find the cycles and to place every image in time |
| `data/FE/Reference_Elastic_02122026_Disp.csv` | `FE_CSV` | elastic FE strain, to find the two notch roots of the slot |

**What each code writes.**

```
Experimental/results/<test>.json                  verdict, strain accumulation rates, noise and the images used
Experimental/results/figures/<test> 1 ... 7 .png  a check figure for every section
```

```
data/<test>/  (DIC exports, noise images, DIC mesh, force record) ─┐
data/FE/Reference_Elastic_02122026_Disp.csv  ──────────────────────┴─> #.. DIC Shakedown Analysis ─> results/<test>.json + figures
```

| Test | FM [N] | FAMP [N] | Verdict |
|---|---|---|---|
| #2A | 1400 | 800 | SD |
| #2B | 1000 | 1600 | NSD |
| #3A | 1600 | 600 | SD |
| #4A | 1400 | 1200 | SD* |
| #4B | 1000 | 800 | SD |
| #5A | 1600 | 800 | SD |
| #5B | 800 | 1200 | SD |
| #6A | 1200 | 1600 | NSD |
| #7A | 600 | 400 | SD |
| #8A | 1000 | 2000 | NSD |

SD shakedown, NSD no shakedown. *The verdict of #4A depends on the gauge radius: with gauges of
0.5 and 0.6 mm it has not shaken down.

Notes:
- The first run of a code reads all the DIC exports and saves them as
  `strain_cache_<test>.npz` in `Nodal Displacements`; later runs take seconds. The caches of
  the ten tests are already in the data zips. If a cache is deleted, it is rebuilt.
- #7A also reads `image_numbers.csv` (see the note under its title).
- (Optional, ABAQUS) `AA6061-T6 FE Elastic Reference V12102026.py` rebuilds the FE reference
  CSV from `data/FE/Reference_Elastic_02122026.odb`:
  `abaqus python "AA6061-T6 FE Elastic Reference V12102026.py"`.

## Step 4: the theoretical and numerical bounds

- `Theoretical/AA6061-T6 Theoretical Shakedown Bounds V12102026.py` needs no data: the geometry
  and the yield stress are in its CONFIG cell. It writes `results/Auxetic AA6061-T6.json` and
  the Bree diagram. F_EL = 443.1 N (first yield, with Peterson's stress concentration factors),
  F_PL = 1513.7 N (lambda = 1) and 1747.8 N (lambda = 2/sqrt(3)).
- `Numerical/AA6061-T6 Numerical Shakedown Basis V12102026.py` (ABAQUS, optional) reads the
  elastic-perfectly plastic FE job `data/Slotted_Min025.odb` and writes
  `data/shakedown_basis_slotted.npz` (already in the data). Then
  `AA6061-T6 Numerical Shakedown Bounds V12102026.py` reads that file and solves one
  second-order cone program per load ratio (21 ratios, about 10 to 18 minutes with 7 in
  parallel, 2 to 3 GB of RAM each). It writes the shakedown boundary to
  `results/Auxetic AA6061-T6 sweep.npz / .csv` and all the numbers to
  `results/Auxetic AA6061-T6 numerical.json`. F_EL = 489.5 N, F_PL = 1958.9 N, and the corner
  of the shakedown domain is at FAMP = 979.0 N (= 2 F_EL), FM = 1398.5 N.

## Step 5: the paper figures

Run after Steps 3 and 4. Each code writes its figure in `Paper Figures/figures` (.svg, .png
and .pdf), with the file name the paper's tex uses:

```
Loading Profile Schematic V12102026.py     -> Loading_Profile_Schematic.svg
DIC FE Mesh Illustration V12102026.py      -> DIC_FE_Mesh_Illustration.svg
Bree Diagram Two Regimes V12102026.py      -> bree_slotted_2regime.svg
Strain History V12102026.py                -> strain_history_2A_2B.svg
```

The three drawings of the paper (`Specimen_Design.svg`, `Unit_Cell_Comp.svg`, `Setup.svg`) are
not made by code and are not in this folder.

## Run order

```
(first)        python "Download Data V12102026.py"
Experimental   (optional) abaqus python "AA6061-T6 FE Elastic Reference V12102026.py"
               the ten "#.. DIC Shakedown Analysis V12102026.py" codes, in any order
Theoretical    "AA6061-T6 Theoretical Shakedown Bounds V12102026.py"
Numerical      (optional) abaqus python "AA6061-T6 Numerical Shakedown Basis V12102026.py"
               "AA6061-T6 Numerical Shakedown Bounds V12102026.py"
Paper Figures  the four figure codes, in any order
```

# Part 2: Using your own DIC or FE software

We measured with EikoTwin DIC and computed the elastic reference with ABAQUS, and the analysis
codes read the files those two programs give. Other labs use other DIC and FE software, so we
have included two converters as examples, in the hope that anyone with a different setup can
still run the analysis on their own measurements without rewriting it. They have been tested on
our data, but other setups may need some changes.

**What the analysis codes need.** Any software can be used if its results are written in these
formats. Positions are in mm, in the axes of the FE model (the DIC mesh has to be placed on the
FE geometry).

| File | Format |
|---|---|
| DIC mesh, `<name>_mesh_nodes.csv` | `;`-separated, columns `Internal Node Number;Original Node Number;PosX;PosY;PosZ` |
| one DIC export per image, `Nodal Displacements/<name>_nodal_results_<n>.csv` | `;`-separated, columns `Original Node Number;UX;UY;UZ;Eps11;Eps22;Eps33;Eps12;Eps13;Eps23`. The codes use `Eps11`, `Eps22` and `Eps12` (engineering shear strain). Every node of the region of interest has to be in every image. |
| noise images, `Nodal Uncertainties/<name>_nodal_uncertainties_results_<n>.csv` | same, with the columns named `SigmaUX ... SigmaE11 ...`; the codes use `SigmaE11` |
| force record | CSV with the column names on its second line: a column with "time" in its name (s) and one with "[N]" (N). Image `n` is at time `n / FPS_DIC + MACHINE_OFFSET` (CONFIG). |
| FE reference | `,`-separated, columns `NodeLabel,X,Y,Z,UX,UY,UZ,E11,E22,E33,E12,E13,E23,...`. The codes use `X`, `Y`, `Z` and `E11`, on the face of largest `Z` (the face the camera sees). |

**The two examples** are in `Converters`. Their details (settings, how to run them, how they
were checked) are in [Converters/README.md](Converters/README.md).

| Example | Converts | Codes |
|---|---|---|
| DIC: ZEISS ARAMIS | ARAMIS results -> the DIC files above | `ARAMIS DIC Results Export` (inside ARAMIS), `ARAMIS To EikoTwin Format` |
| FE: FEniCSx (open source) | an ABAQUS input file -> a FEniCSx model, solved with FEniCSx -> the FE reference above | `ABAQUS Inp To FEniCS Model`, `Experimental/AA6061-T6 FE Elastic Reference FEniCS`, `FE To Reference CSV` |

`FE To Reference CSV` reads any FE result with nodal displacement and strain fields (XDMF, VTU,
VTK, Exodus and others), so it can also be used with other FE codes. With the FEniCSx
reference, the ten analysis codes give the same results as with the ABAQUS one.

---

Thank you for taking the time to read our work. If you have any questions, comments, critiques
or concerns, you can reach me at rom524@lehigh.edu. I hope you find this information helpful.
