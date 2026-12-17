# Converters: using other DIC and FE software

The analysis codes of `Experimental` read the exports of EikoTwin (DIC) and an elastic FE
reference written from ABAQUS (the formats are in the main README, Part 2). The codes in this
folder are two examples of how the results of other software can be rewritten in those formats,
so the analysis codes run on them without any change. They have been tested on our data; other
setups may need some changes.

```
Converters/
  ARAMIS DIC Results Export V12102026.py   (inside ZEISS ARAMIS: one CSV per stage, every point)
  ARAMIS To EikoTwin Format V12102026.py   (Anaconda: those CSVs -> a test folder in Experimental/data)
  ABAQUS Inp To FEniCS Model V12102026.py  (Anaconda: ABAQUS .inp -> FEniCSx model file)
  FE To Reference CSV V12102026.py         (Anaconda: FE result, XDMF or any meshio format -> reference CSV)
Experimental/
  AA6061-T6 FE Elastic Reference FEniCS V12102026.py   (FEniCSx: solves the model file)
```

## DIC: ZEISS ARAMIS

1. Run `ARAMIS DIC Results Export V12102026.py` in the ARAMIS Script Editor, with the project
   open. It writes one CSV per stage, with every point.
2. Run `ARAMIS To EikoTwin Format V12102026.py` in Anaconda. It writes the test in the EikoTwin
   format (mesh files, `Nodal Displacements`, `Nodal Uncertainties`) in `Experimental/data`.
   Set in its CONFIG:
   - the folder of the ARAMIS CSVs and the test name;
   - the static images (unloaded specimen, stages of the same project before loading), for the
     noise;
   - the position of the ARAMIS points on the FE model: a rotation and shift, or two or more
     landmarks (points known in both axes, such as slot ends). EikoTwin does this by itself;
     ARAMIS gives the points in its own axes.
3. Copy one of the analysis codes and set its CONFIG (test name, mesh and force files, frame
   rate, region of interest).

The strains are ARAMIS's stretch tensor minus the identity (its technical strain; Green-Lagrange
is an option), with the shear written as engineering shear, as in EikoTwin. Only the points
valid in every image are kept.

Check: on an ARAMIS project (images 100 to 400), the strains and positions written match the
ARAMIS values to 5e-6.

## FE: FEniCSx

1. `ABAQUS Inp To FEniCS Model V12102026.py` (Anaconda) reads the ABAQUS input file and writes
   the same model as a FEniCSx model file (`<name>_model.h5`, with a readable `_model.json` and
   a `_model.xdmf` to check it in ParaView): mesh, materials, node sets, reference points,
   kinematic couplings, boundary conditions and concentrated loads.
2. `Experimental/AA6061-T6 FE Elastic Reference FEniCS V12102026.py` (FEniCSx) solves that
   model file and writes the usual FEniCSx output (XDMF). It reads everything from the model
   file, so it solves any model the translator writes.
3. `FE To Reference CSV V12102026.py` (Anaconda) turns the XDMF into the reference CSV. It
   reads any FE result with nodal displacement and strain fields (XDMF directly; VTU, VTK,
   Exodus and others with meshio), so it also works for other FE codes.

To use the new reference, set `FE_CSV` in the CONFIG of the analysis codes to the CSV written.

```
python "ABAQUS Inp To FEniCS Model V12102026.py"                 (in Converters, Anaconda)
conda create -n fenicsx -c conda-forge python=3.12 fenics-dolfinx=0.11 h5py scipy matplotlib
conda activate fenicsx
python "AA6061-T6 FE Elastic Reference FEniCS V12102026.py"      (in Experimental)
conda deactivate
python "FE To Reference CSV V12102026.py"                        (in Converters, Anaconda)
```

The `conda create` line is needed only once.

What the translator supports: input files as ABAQUS CAE writes them (parts, an assembly and
instances); elements C3D20(R), C3D8(R/I), C3D10 and C3D4, one family per model (R and I
elements are solved fully integrated); isotropic elastic materials; kinematic couplings;
`*Boundary` and `*Cload` of the first step. Anything else (pressure loads, several steps,
nonlinear geometry, other constraints) stops the code with a message.

Checks:
- bars in tension (C3D8, C3D8R, C3D20 with two materials and collapsed elements, C3D10, C3D4):
  the strains are exact (to 1e-13), and a cantilever in bending is within 1 % of beam theory;
- the paper's model: the FEniCSx and ABAQUS strains agree to 0.02 % (median) and within 0.2 %
  at the roots of the central slot, and the grip displacement within 0.3 %;
- with the FEniCSx reference, the ten analysis codes give the same results as with the ABAQUS
  one.
