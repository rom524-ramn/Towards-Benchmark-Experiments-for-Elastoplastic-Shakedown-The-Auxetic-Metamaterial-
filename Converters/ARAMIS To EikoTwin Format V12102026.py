# -*- coding: utf-8 -*-
"""
ARAMIS to EikoTwin format

Introduction (PLEASE READ BEFORE RUNNING)

The DIC Shakedown Analysis codes read the exports of EikoTwin. This code rewrites the export of
a ZEISS ARAMIS project in that format, so the same analysis codes can be run on a test measured
with ARAMIS, without changing them.

What it reads: the folder written by "ARAMIS DIC Results Export V12102026.py" (run inside ARAMIS), with one file
Camera1_Image_<n>.csv per image. Every file has one row per point of the ARAMIS surface
component (Point_Index), with its reference position (X_ref_mm, Y_ref_mm, Z_ref_mm), its
displacement (U_mm, V_mm), the stretch tensor of ARAMIS (ex_raw, ey_raw, exy_raw: the stretches
on the diagonal, and the tensor shear on the off-diagonal) and a flag Strain_Valid. The first
stage of the project is the reference image, where every strain is zero.

What it writes, in OUTPUT_DIR, the files of one test as EikoTwin writes them:
    <TEST_NAME>_mesh_nodes.csv          the points, as the nodes of the DIC mesh
    <TEST_NAME>_mesh_elements.csv       a triangulation of the points (only used for figures)
    Nodal Displacements/<TEST_NAME>_nodal_results_<n>.csv                one per image
    Nodal Uncertainties/<TEST_NAME>_nodal_uncertainties_results_<n>.csv  one per static image
    conversion/                         a summary (JSON) and check figures

How the ARAMIS values become EikoTwin values:
  - Node numbers are the ARAMIS point indices.
  - Strains: ARAMIS gives the stretch tensor U. STRAIN_MEASURE = 'biot' writes U - I (the
    technical strain of ARAMIS, Strain_X = ex_raw - 1); 'green' writes the Green-Lagrange strain
    (U U - I) / 2. Both are the same as the small strain to first order.
  - Eps12 is written as the ENGINEERING shear strain (twice the tensor shear), as EikoTwin does,
    so the analysis codes (SHEAR_ENG = True) halve it as usual.
  - Only the points valid in the reference image and in EVERY converted image are kept in the
    mesh file: the analysis codes stop if a node of the ROI is missing in an image.
  - Positions, displacements and strains are moved to the axes of the FE model. The analysis
    codes take the strain of the nearest FE node at every DIC node, so the points must lie on
    the FE model. EikoTwin does this by itself (its mesh is the FE mesh); ARAMIS gives the
    points in its own axes. The move is either the rotation and shift in CONFIG, or the best
    rotation and shift of two or more landmarks (points known in both axes). If FE_CSV is given,
    the code checks the result: it measures how far every point is from the nearest node of
    the FE face, and draws both. An automatic fit of the points to the FE nodes was tried and
    left out: both fill an area, so only the slot edges constrain the fit, and the repeated
    slots of the lattice give many false matches.

Static images: the noise of the analysis is measured on images of the unloaded specimen. They
must be stages of the SAME ARAMIS project (same reference and points), so record some images
before loading and list them in STATIC_IMAGES. The reference image itself cannot be used (its
strain is zero by definition).

The force record is not part of the DIC export: the analysis codes read it from the test machine
file, as for the EikoTwin tests.

This code is divided as follows:
    CONFIG      export folder, test name, strain measure, axes, static images
    Section 1   ARAMIS exports
    Section 2   reference points and their position on the FE model
    Section 3   conversion of every image
    Section 4   mesh files, summary and check figures

-Rodrigo Manzano, 12/12/2026
"""

import os, re, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree, Delaunay
from joblib import Parallel, delayed


# CONFIG
"folder of the ARAMIS export (one Camera1_Image_<n>.csv per image, from 'ARAMIS DIC Results Export V12102026.py')"
ARAMIS_DIR = r"D:\ARAMOS_EXPORT\Full_Export"
"name of the test: every file written starts with it, as in EikoTwin"
TEST_NAME = 'Unit Cell Verification'
"folder of the test in the EikoTwin format: next to the other tests, in Experimental/data"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Experimental', 'data', TEST_NAME)
"images to convert: None for all of them, or (first, last) image numbers"
IMAGES = None
"images of the unloaded specimen, for the noise (stages of the same project, not the reference)"
STATIC_IMAGES = [101, 102]
"strain written: 'biot' (U - I, the technical strain of ARAMIS) or 'green' (Green-Lagrange)"
STRAIN_MEASURE = 'biot'
"ARAMIS axes -> FE axes: rotation about the ARAMIS origin (degrees, counterclockwise), then shift (mm)"
ROTATION_DEG = 0.0
SHIFT_MM = (0.0, 0.0)
"""
or landmarks: two or more points given in both axes, [((x_aramis, y_aramis), (x_fe, y_fe)), ...],
for example the ends of two slots read in ARAMIS and in the FE model. They replace the rotation
and shift above. None to use the rotation and shift.
"""
LANDMARKS = None
"optional FE nodal CSV (as Reference_Elastic_02122026_Disp.csv), to check the points against the FE face"
FE_CSV = None
"triangles of the mesh file longer than this many point spacings are left out (holes, edges)"
EDGE_FACTOR = 2.5
"parallel workers for the conversion"
N_JOBS = 12

DISP_DIR = os.path.join(OUTPUT_DIR, 'Nodal Displacements')
NOISE_DIR = os.path.join(OUTPUT_DIR, 'Nodal Uncertainties')
CHECK_DIR = os.path.join(OUTPUT_DIR, 'conversion')
"columns read from every ARAMIS file"
ARAMIS_COLUMNS = ['Point_Index', 'U_mm', 'V_mm', 'ex_raw', 'ey_raw', 'exy_raw', 'Strain_Valid']
assert STRAIN_MEASURE in ('biot', 'green'), "STRAIN_MEASURE must be 'biot' or 'green'"


"save a figure in the check folder"
def finish(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(CHECK_DIR, name + '.png'), dpi=150)
    plt.close(fig)


# %% Section 1 — ARAMIS exports
"""
Finds the image files of the export and their image numbers. The image number is the number at
the end of the file name (Camera1_Image_000101.csv is image 101), as in the ARAMIS stage names.
"""
if __name__ == '__main__':
    for folder in (DISP_DIR, NOISE_DIR, CHECK_DIR):
        os.makedirs(folder, exist_ok=True)

    aramis_files = {}
    for file_name in os.listdir(ARAMIS_DIR):
        match = re.search(r'_Image_(\d+)\.csv$', file_name)
        if match:
            aramis_files[int(match.group(1))] = os.path.join(ARAMIS_DIR, file_name)
    all_numbers = np.array(sorted(aramis_files))
    assert len(all_numbers) > 0, f"no *_Image_<n>.csv files in {ARAMIS_DIR}"
    reference_number = int(all_numbers[0])
    if IMAGES is None:
        image_numbers = all_numbers
    else:
        image_numbers = all_numbers[(all_numbers >= IMAGES[0]) & (all_numbers <= IMAGES[1])]
    missing_static = [number for number in STATIC_IMAGES if number not in aramis_files]
    assert not missing_static, f"static images not in the export: {missing_static}"
    assert reference_number not in STATIC_IMAGES, \
        f"image {reference_number} is the reference (zero strain): leave it out of STATIC_IMAGES"
    print(f"1  {len(all_numbers)} ARAMIS images ({all_numbers[0]}..{all_numbers[-1]}), "
          f"reference image {reference_number} | converting {len(image_numbers)} | "
          f"static images {len(STATIC_IMAGES)}")


# %% Section 2 — reference points and their position on the FE model
"""
The points with a valid reference position are read from the reference image and moved to the
FE axes, by the rotation and shift of CONFIG or by the landmarks. With landmarks, the rotation
and shift are the best fit of the pairs (Kabsch: least squares, no scaling, no mirror), and the
distance left at every landmark is printed: it should be about the precision the landmarks
were read with. If FE_CSV is given, the distance from every point to the nearest node of the
FE face seen by the camera is printed and drawn. It should be below about half an FE element
everywhere; a band of larger distances along the slot edges means the points are shifted.
"""
def rotation_matrix(degrees):
    angle = np.radians(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def fit_landmarks(aramis_points, fe_points):
    "rotation and shift that bring the ARAMIS landmarks onto the FE landmarks (least squares)"
    aramis_points, fe_points = np.asarray(aramis_points, float), np.asarray(fe_points, float)
    aramis_mean, fe_mean = aramis_points.mean(0), fe_points.mean(0)
    u, s, vt = np.linalg.svd((aramis_points - aramis_mean).T @ (fe_points - fe_mean))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, sign]) @ u.T
    shift = fe_mean - rotation @ aramis_mean
    residual = np.linalg.norm(aramis_points @ rotation.T + shift - fe_points, axis=1)
    return rotation, shift, residual


if __name__ == '__main__':
    reference = pd.read_csv(aramis_files[reference_number],
                            usecols=['Point_Index', 'X_ref_mm', 'Y_ref_mm', 'Z_ref_mm'])
    reference = reference.dropna().drop_duplicates('Point_Index').sort_values('Point_Index')
    point_index = reference['Point_Index'].astype(int).values
    aramis_xy = reference[['X_ref_mm', 'Y_ref_mm']].values
    point_z = reference['Z_ref_mm'].values
    "median distance between neighbouring points"
    spacing = float(np.median(cKDTree(aramis_xy).query(aramis_xy, k=2)[0][:, 1]))

    landmark_residual = None
    if LANDMARKS is None:
        rotation = rotation_matrix(ROTATION_DEG)
        shift = np.array(SHIFT_MM, dtype=float)
    else:
        assert len(LANDMARKS) >= 2, "LANDMARKS needs two or more pairs"
        rotation, shift, landmark_residual = fit_landmarks([pair[0] for pair in LANDMARKS],
                                                           [pair[1] for pair in LANDMARKS])
        print("2  landmarks: distance left at each one [mm]: "
              + ", ".join(f"{value:.3f}" for value in landmark_residual))
    point_xy = aramis_xy @ rotation.T + shift
    rotation_deg = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
    print(f"2  {len(point_index)} points with a reference position | spacing {spacing:.3f} mm | "
          f"rotation {rotation_deg:.4f} deg, shift ({shift[0]:.4f}, {shift[1]:.4f}) mm")

    fe_check = None
    if FE_CSV is not None:
        fe = pd.read_csv(FE_CSV)
        fe.columns = [name.strip() for name in fe.columns]
        fe_face = fe[np.abs(fe['Z'] - fe['Z'].max()) < 1e-4][['X', 'Y']].values
        fe_distance = cKDTree(fe_face).query(point_xy)[0]
        fe_check = dict(median_mm=float(np.median(fe_distance)),
                        percentile_99_mm=float(np.percentile(fe_distance, 99)),
                        largest_mm=float(fe_distance.max()))
        print(f"2  distance to the nearest FE node: median {fe_check['median_mm']:.3f} mm, "
              f"99 % below {fe_check['percentile_99_mm']:.3f} mm, largest {fe_check['largest_mm']:.3f} mm")


# %% Section 3 — conversion of every image
"""
Every image is read, its strain is computed from the stretch tensor and moved to the FE axes
(E_fe = R E R^T, displacements u_fe = R u), and it is written with only its valid points. The
images are converted in parallel; each one returns the points that were not valid in it.
"""
def convert_image(source, target, number, point_index, rotation, measure, static):
    data = pd.read_csv(source, usecols=ARAMIS_COLUMNS)
    data = data.drop_duplicates('Point_Index').set_index('Point_Index').reindex(point_index)
    ex, ey, exy = data['ex_raw'].values, data['ey_raw'].values, data['exy_raw'].values
    if measure == 'biot':
        strain_11, strain_22, strain_12 = ex - 1, ey - 1, exy
    else:
        strain_11 = 0.5 * (ex ** 2 + exy ** 2 - 1)
        strain_22 = 0.5 * (ey ** 2 + exy ** 2 - 1)
        strain_12 = 0.5 * (ex + ey) * exy
    tensor = np.stack([np.stack([strain_11, strain_12], -1), np.stack([strain_12, strain_22], -1)], -2)
    tensor = np.einsum('ij,njk,lk->nil', rotation, tensor, rotation)
    displacement = data[['U_mm', 'V_mm']].values @ rotation.T
    valid = ((data['Strain_Valid'].values == 1) & np.isfinite(tensor).all((1, 2))
             & np.isfinite(displacement).all(1))
    prefix = 'Sigma' if static else ''
    table = pd.DataFrame({'Original Node Number': point_index,
                          prefix + 'UX': displacement[:, 0], prefix + 'UY': displacement[:, 1],
                          prefix + ('E11' if static else 'Eps11'): tensor[:, 0, 0],
                          prefix + ('E22' if static else 'Eps22'): tensor[:, 1, 1],
                          prefix + ('E12' if static else 'Eps12'): 2 * tensor[:, 0, 1]})[valid]
    table.to_csv(target, sep=';', index=False, float_format='%.5e')
    return number, point_index[~valid]


if __name__ == '__main__':
    jobs = [(aramis_files[number], os.path.join(DISP_DIR, f"{TEST_NAME}_nodal_results_{number}.csv"),
             int(number), False) for number in image_numbers]
    jobs += [(aramis_files[number],
              os.path.join(NOISE_DIR, f"{TEST_NAME}_nodal_uncertainties_results_{number}.csv"),
              int(number), True) for number in STATIC_IMAGES]
    start = time.time()
    print(f"3  converting {len(jobs)} files with {N_JOBS} workers ...")
    outputs = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(convert_image)(source, target, number, point_index, rotation, STRAIN_MEASURE, static)
        for source, target, number, static in jobs)
    invalid_count = {number: len(invalid) for number, invalid in outputs}
    ever_invalid = np.unique(np.concatenate([invalid for number, invalid in outputs]))
    print(f"3  done in {(time.time() - start) / 60:.1f} min | points not valid in some image: "
          f"{len(ever_invalid)} of {len(point_index)}")


# %% Section 4 — mesh files, summary and check figures
"""
The mesh file keeps only the points valid in every converted image, so the analysis codes never
find a missing node. The elements are a Delaunay triangulation of those points without the
triangles longer than EDGE_FACTOR point spacings (they would bridge the slots and the edges);
the analysis codes do not use them, only the mesh figure does.
"""
if __name__ == '__main__':
    kept = ~np.isin(point_index, ever_invalid)
    nodes = pd.DataFrame({'Internal Node Number': np.arange(kept.sum()),
                          'Original Node Number': point_index[kept],
                          'PosX': point_xy[kept, 0], 'PosY': point_xy[kept, 1], 'PosZ': point_z[kept]})
    nodes.to_csv(os.path.join(OUTPUT_DIR, f"{TEST_NAME}_mesh_nodes.csv"), sep=';', index=False,
                 float_format='%.6e')

    triangles = Delaunay(point_xy[kept]).simplices
    corners = point_xy[kept][triangles]
    longest_edge = np.max([np.linalg.norm(corners[:, a] - corners[:, b], axis=1)
                           for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    triangles = triangles[longest_edge <= EDGE_FACTOR * spacing]
    kept_index = point_index[kept]
    elements = pd.DataFrame({'Internal Element Number': np.arange(len(triangles)),
                             'Original Element Number': np.arange(len(triangles)),
                             'Original Node1': kept_index[triangles[:, 0]],
                             'Original Node2': kept_index[triangles[:, 1]],
                             'Original Node3': kept_index[triangles[:, 2]]})
    elements.to_csv(os.path.join(OUTPUT_DIR, f"{TEST_NAME}_mesh_elements.csv"), sep=';', index=False)

    summary = dict(aramis_dir=ARAMIS_DIR, test_name=TEST_NAME, reference_image=reference_number,
                   images=[int(image_numbers[0]), int(image_numbers[-1]), int(len(image_numbers))],
                   static_images=[int(number) for number in STATIC_IMAGES],
                   strain_measure=STRAIN_MEASURE, shear='engineering (2 x tensor shear)',
                   rotation_deg=rotation_deg, shift_mm=[float(shift[0]), float(shift[1])],
                   landmarks=LANDMARKS,
                   landmark_residual_mm=None if landmark_residual is None else landmark_residual.tolist(),
                   fe_csv=FE_CSV, distance_to_fe=fe_check, point_spacing_mm=spacing,
                   points_reference=int(len(point_index)), points_kept=int(kept.sum()),
                   points_dropped=int(len(ever_invalid)), elements=int(len(triangles)),
                   invalid_points_per_image={str(number): count for number, count in
                                             sorted(invalid_count.items()) if count})
    with open(os.path.join(CHECK_DIR, 'conversion summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)

    "figure: kept points, dropped points and (if given) the FE face"
    fig, ax = plt.subplots(figsize=(7, 7))
    if FE_CSV is not None:
        ax.plot(fe_face[:, 0], fe_face[:, 1], '.', ms=2, color='0.7', label='FE face nodes')
    ax.plot(point_xy[kept, 0], point_xy[kept, 1], ',', color='tab:blue')
    ax.plot([], [], '.', color='tab:blue', label=f'kept points ({kept.sum()})')
    ax.plot(point_xy[~kept, 0], point_xy[~kept, 1], 'x', ms=4, color='tab:red',
            label=f'dropped points ({(~kept).sum()})')
    ax.set_aspect('equal')
    ax.set_xlabel('X [mm] (FE axes)')
    ax.set_ylabel('Y [mm] (FE axes)')
    ax.legend(fontsize=8, loc='upper right')
    finish(fig, '1 points on the FE axes')

    "figure: number of invalid points per image"
    fig, ax = plt.subplots(figsize=(8, 3))
    numbers = sorted(invalid_count)
    ax.plot(numbers, [invalid_count[number] for number in numbers], lw=0.8)
    ax.set_xlabel('image number')
    ax.set_ylabel('invalid points')
    ax.grid(alpha=.3)
    finish(fig, '2 invalid points per image')
    print(f"4  mesh: {kept.sum()} nodes, {len(triangles)} elements | written to {OUTPUT_DIR}")
