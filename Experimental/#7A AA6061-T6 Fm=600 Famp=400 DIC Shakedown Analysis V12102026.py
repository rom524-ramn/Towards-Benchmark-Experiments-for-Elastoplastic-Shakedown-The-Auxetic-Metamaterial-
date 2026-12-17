# -*- coding: utf-8 -*-
"""
#7A — Fm = 600 N, Famp = 400 N

#7A is different from the other specimens in two ways. The images were taken at 2 per second
and the exports are numbered in order (1, 2, 3, ...), not by image, so the image number of every
export is read from image_numbers.csv (Section 1). The force file has no units in its header, so
the time and the force are read by column (Section 1).

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to analyse the DIC exports coming from EikoTwin DIC in order to classify
the specimen as having shaken down or not, using the cyclic response at the two notch roots
of the slot together with the load-cell record. For the shakedown criterion, the strain at
the notch roots stops accumulating from cycle to cycle: the strain accumulation rate at the
peaks of the last cycles stays below a limit. Otherwise, the specimen has not shaken down.

Important:
Please keep in mind that the rest of the code has been written to be compatible with the
exports of EikoTwin version 2026.1.1.3, in which all the nodal results of an image
(displacements and strains) are pooled in a single file. If you use another version, or a 
different software, you will have to manually adjust how everythign is read. In theory,
the rest of the code should work without further issues, but I haven't tested that.

You will need five sets of files (and their paths) for the CONFIG cell:
  - the DIC nodal exports from EikoTwin, one CSV per image, named <name>_<image number>.csv;
  - the 'Nodal Uncertainties' exports of the static images of the unloaded specimen, also one
    CSV per image (Section 6);
  - the DIC mesh file, <name>_mesh_nodes.csv, also exported from EikoTwin;
  - the load-cell record, a CSV with a time column in seconds and a force column in newtons;
  - the elastic FE solution of the specimen, a CSV with the node coordinates X, Y, Z and
    the strains E11 and E22.
    
Observation:    
For my solution, I used X as the load axis, but if your simulation runs differently, you
can decide which load axis to use with LOAD_AXIS in the CONFIG cell. The code runs on
Python 3.8 or later and needs numpy, pandas, scipy and matplotlib.


To run the specimen, you only need to set the CONFIG cell, then run the cells top to 
bottom in Spyder (or the whole file). The first run reads every DIC export (a few minutes) 
and saves a cache next to them;later runs take about a minute. The output goes to the 
folder 'results' next to this script:
    results/#7A.json            all the numbers of the analysis
    results/figures/#7A *.png   the check figures of every section

This code is divided as follows:
    CONFIG      specimen settings: paths, loads, synchronisation, region of interest
    Section 0   analysis settings (the same for every specimen)
    Section 1   force record, DIC synchronisation, cycles
    Section 2   DIC mesh and region of interest (ROI)
    Section 3   DIC strain and sync check
    Section 4   FE elastic strain: notch roots and virtual strain gauges
    Section 5   shakedown criterion: equivalent strain at the gauges and its strain
                accumulation rate
    Section 6   measurement noise at the gauges, from static images
    Section 7   sensitivity of the rate to the gauge radius
    Section 8   classification and results file
Sections 1 to 7 each end with figures to check that the step worked.

Notation:
    FM    mean force
    FAMP  force range, Fmax - Fmin
    FA    FAMP / 2, used only to normalise the force
    From Section 2 on, X is the load axis and Y the transverse axis, for the DIC and the
    FE model alike.
    
If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to 
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

plt.rcParams.update({'font.size': 11, 'figure.dpi': 100, 'figure.max_open_warning': 0})


# CONFIG - This is what you change from specimen to specimen.
"The rest of the blocks should look the same unless there is a problem specific to the specimen you are analysing."
SPECIMEN  = '#7A'
"the files of this specimen are in the folder data next to this script"
DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
BASE      = os.path.join(DATA_DIR, SPECIMEN)
"nodal exports, <name>_<frame>.csv"
DISP_DIR  = os.path.join(BASE, 'Nodal Displacements')
"static images of the unloaded specimen, <name>_<image>.csv"
NOISE_DIR = os.path.join(BASE, 'Nodal Uncertainties')
MESH_CSV  = os.path.join(BASE, '#7A AA6061-T6 Fm=600 Fa=200 02=5212026_mesh_nodes.csv')
FORCE_CSV = os.path.join(BASE, '#7A AA6061 T6 Fm=600 Fa=200 05212026.csv')
"image number of every export (the exports are numbered 1, 2, 3, ... in the order of the images)"
IMAGE_CSV = os.path.join(BASE, 'image_numbers.csv')
"FE elastic solution"
FE_CSV    = os.path.join(DATA_DIR, 'FE', 'Reference_Elastic_02122026_Disp.csv')

"N, mean force and force range Fmax - Fmin"
FM, FAMP  = 600.0, 400.0

"Synchronisation: DIC image k is at time t = k / FPS_DIC + MACHINE_OFFSET of the force record"
"Hz, DIC acquisition rate"
FPS_DIC        = 2.0
"s, time offset of the DIC images; check it with the sync check of Section 3"
MACHINE_OFFSET = -51.75
"s, ignore the force record after this time (None = all of it)"
T_STOP         = None
"""DIC frame numbers to exclude. For some tests, I ran more than 155 cycles, but I noticed there were issues with later cycles.
I was not able to figure out what went wrong, so I added this option to be abel to trim and analyze only the cycles that worked."""
BAD_FRAMES     = []

"Axes and region of interest"
"model axis along the load ('Y' swaps X and Y on input)"
LOAD_AXIS = 'X'
"mm, load axis"
ROI_X     = (520.0, 537.0)
"mm, transverse axis"
ROI_Y     = (1105.0, 1145.0)


# %% Section 0 — analysis settings (the same for every specimen)
"False: figures are only saved"
SHOW_FIGURES = True
"colours of side 1 and side 2 in the figures"
SIDE_COLOURS = ('tab:red', 'tab:blue')

"Shakedown criterion (Sections 5 and 7)"
"per cycle, limit on the rate of the peak equivalent strain"
RATE_LIM  = 2e-5
"cycles in the rate window (the last 50 cycles of the test)"
RATE_LAST = 50
"mm, radius of the virtual strain gauge"
R_GAUGE   = 1.0
"mm, the verdict must not change for these gauge radii (Section 7)"
R_BAND    = (0.5, 1.5)
"mm, radii of the sensitivity scan"
R_SCAN    = np.round(np.arange(0.3, 2.0001, 0.1), 2)

"Strain and file settings"
"EikoTwin strain columns (model axes)"
E_COLS    = ('Eps11', 'Eps22', 'Eps12')
"Eps12 is the ENGINEERING shear strain -> halved (Section 3)"
SHEAR_ENG = True
"cache the DIC strains next to the exports"
CACHE     = True

"half range"
FA      = FAMP / 2
"position of the load-axis strain in E_COLS"
K_AX    = 1 if LOAD_AXIS == 'Y' else 0

"Cycle detection: upward crossings of F_LEVEL, re-armed DEADBAND below it"
F_LEVEL  = FM + 0.025 * FAMP
DEADBAND = 0.15 * FAMP

"the results and figures are saved in the folder 'results' next to this script"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# %% Section 1 — force record, DIC synchronisation, cycles
"""
Uses only the force file and the names of the DIC exports. Every DIC image is placed on the
machine clock and given its force, and the cycles are found from the force record.
"""

"saves a figure in results/figures and shows it (or only saves it when SHOW_FIGURES is False)"
def finish(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{SPECIMEN} {name}.png"), dpi=120)
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


"Force record, resampled onto a uniform time grid"
"""
The machine I used exported the force in kgf. I used a simple equation to transform it into
newtons. Keep this in mind when you are loading your force: this code reads the time column
and the column whose name contains "[N]", with the column names on the second line of the file.
The load cell samples unevenly (30-80 Hz), so the record is resampled at its median interval.
"""
force_file = pd.read_csv(FORCE_CSV, header=1)
force_file.columns = [name.strip() for name in force_file.columns]
"#7A: the force file has no units in its header: column 0 is the time [s], 1 the force in kgf, 2 the force in N"
time_raw  = force_file.iloc[:, 0].astype(float).values
force_raw = force_file.iloc[:, 2].astype(float).values
"check that column 2 is column 1 times g"
force_kgf = force_file.iloc[:, 1].astype(float).values
loaded = np.abs(force_kgf) > 1
assert abs(np.median(force_raw[loaded] / force_kgf[loaded]) - 9.80665) < 1e-3, "force file: column 2 is not the force in N"

dt_force   = np.median(np.diff(time_raw))
time_force = np.arange(time_raw[0], time_raw[-1], dt_force)
force      = np.interp(time_force, time_raw, force_raw)
if T_STOP is not None:
    before_stop = time_force <= T_STOP
    time_force, force = time_force[before_stop], force[before_stop]
    print(f"1  force record cut at t = {T_STOP:.1f} s")

"DIC images on the clock of the force record: t = image number / FPS_DIC + MACHINE_OFFSET"
"list the DIC exports, with the image number at the end of each file name"
dic_files = []
for file_name in os.listdir(DISP_DIR):
    match = re.search(r'_(\d+)\.csv$', file_name)
    if match:
        dic_files.append((int(match.group(1)), file_name))
dic_files.sort()
export_numbers = np.array([number for number, file_name in dic_files])
assert len(export_numbers) > 0, f"no *_<number>.csv files in {DISP_DIR}"

"#7A: the exports are numbered in order, so the image number of every export is read from IMAGE_CSV"
image_list = pd.read_csv(IMAGE_CSV)
image_of_export = dict(zip(image_list['export'], image_list['image']))
image_numbers = np.array([image_of_export[number] for number in export_numbers])
"time and force of each image (NaN when the image falls outside the force record)"
image_time  = image_numbers / FPS_DIC + MACHINE_OFFSET
image_force = np.interp(image_time, time_force, force, left=np.nan, right=np.nan)
outside_record = ~np.isfinite(image_force)
excluded       = np.isin(image_numbers, BAD_FRAMES)
kept           = ~outside_record & ~excluded
frame_numbers = export_numbers[kept]
frame_time    = image_time[kept]
frame_force   = image_force[kept]

"Cycles: between consecutive upward crossings of F_LEVEL"
"""
F_LEVEL lies slightly above the mean, where the waveform is less steep. A new crossing is
accepted only after the force has dropped DEADBAND below the level (no spurious cycles).
"""
crossings = []
armed = True
for sample in range(1, len(force)):
    if armed and force[sample - 1] < F_LEVEL <= force[sample]:
        crossings.append(sample)
        armed = False
    elif not armed and force[sample] < F_LEVEL - DEADBAND:
        armed = True
"cycle boundaries [s]"
cycle_edges = time_force[np.array(crossings, int)]
n_cycles = len(cycle_edges) - 1
assert n_cycles >= 2, f"only {n_cycles} cycles found — check FM / FAMP"
cycle_numbers = np.arange(1, n_cycles + 1)

"cycle of each image (0 = before cycling: pre-load and ramp)"
frame_cycle = np.digitize(frame_time, cycle_edges)
in_cycling  = (frame_cycle > 0) & (frame_cycle <= n_cycles)
"continuous cycle count of each image (12.5 = halfway through cycle 12)"
cycle_frac  = np.interp(frame_time, cycle_edges, np.arange(1, len(cycle_edges) + 1))

"Peak image of each cycle (the image with the highest force)"
peak_cycles = []
peak_frames = []
for cycle in cycle_numbers:
    images_of_cycle = np.where(frame_cycle == cycle)[0]
    if len(images_of_cycle) < 2:
        continue
    peak_cycles.append(cycle)
    peak_frames.append(images_of_cycle[np.argmax(frame_force[images_of_cycle])])
peak_cycles = np.array(peak_cycles)
peak_frames = np.array(peak_frames)

"summary"
images_per_cycle = np.median(np.bincount(frame_cycle)[1:n_cycles + 1])
print(f"1  force record: {len(force)} samples at {1 / dt_force:.1f} Hz")
print(f"   DIC exports: {len(export_numbers)} | used {kept.sum()} | "
      f"outside the force record {outside_record.sum()} | excluded {excluded.sum()}")
print(f"   cycles: {n_cycles} | period {np.median(np.diff(cycle_edges)):.2f} s | "
      f"{images_per_cycle:.0f} images per cycle")
print(f"   peak images: {len(peak_cycles)} | median peak force {np.median(frame_force[peak_frames]):.0f} N")

"figure: force record, DIC images and cycle boundaries; top, the whole test; bottom, a zoom on 5 cycles"
fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(13, 8))
for ax, marker_size in ((ax_full, 2), (ax_zoom, 6)):
    ax.plot(time_force, force, 'k-', lw=.6, label='force record')
    ax.plot(frame_time, frame_force, '.', ms=marker_size, color='tab:blue',
            label=f'DIC images ({len(frame_numbers)})')
    for edge in cycle_edges:
        ax.axvline(edge, color='tab:red', lw=.6, alpha=.5)
    ax.set(xlabel='test time [s]', ylabel='force [N]')
    ax.grid(alpha=.3)
ax_full.set_title(f'{SPECIMEN} — force record, DIC images and cycle boundaries (red)')
ax_full.legend(fontsize=9, loc='lower right')

"zoom: 5 cycles in the middle of the cycles with DIC images, with the peak image of each cycle circled"
zoom_first = min(int(np.median(peak_cycles)), n_cycles - 4)
ax_zoom.plot(frame_time[peak_frames], frame_force[peak_frames], 'o', ms=10, mfc='none',
             mec='tab:red', mew=1.5, label='peak image of the cycle')
ax_zoom.set_xlim(cycle_edges[zoom_first - 1], cycle_edges[zoom_first + 4])
ax_zoom.set_title(f'zoom on cycles {zoom_first}-{zoom_first + 4}')
ax_zoom.legend(fontsize=9, loc='lower right')
finish(fig, '1 force and cycles')


# %% Section 2 — DIC mesh and region of interest
"""
Reads the node numbers and positions of the DIC mesh and keeps the nodes inside the region of
interest (ROI) set in CONFIG.
"""
mesh = pd.read_csv(MESH_CSV, sep=';')
"remove the spaces from the column names"
mesh.columns = [name.strip().replace(' ', '') for name in mesh.columns]
mesh = mesh.drop_duplicates('OriginalNodeNumber')
nodes = np.sort(mesh['OriginalNodeNumber'].astype(int).values)
node_positions = mesh.set_index('OriginalNodeNumber').loc[nodes, ['PosX', 'PosY']]
node_X = node_positions['PosX'].values
node_Y = node_positions['PosY'].values
"from here on, X is the load axis"
if LOAD_AXIS == 'Y':
    node_X, node_Y = node_Y, node_X

"nodes inside the ROI"
in_roi = ((node_X >= ROI_X[0]) & (node_X <= ROI_X[1]) &
          (node_Y >= ROI_Y[0]) & (node_Y <= ROI_Y[1]))
roi_X = node_X[in_roi]
roi_Y = node_Y[in_roi]
assert in_roi.sum() > 0, "ROI is empty — check ROI_X / ROI_Y in CONFIG"
print(f"2  DIC mesh: {len(nodes)} nodes | inside the ROI: {in_roi.sum()} nodes")

"figure: DIC mesh (grey), nodes inside the ROI (blue) and the ROI box (red)"
fig, ax = plt.subplots(figsize=(6, 8))
ax.plot(node_X, node_Y, '.', ms=3, color='0.75', label=f'DIC mesh ({len(nodes)} nodes)')
ax.plot(roi_X, roi_Y, '.', ms=3, color='tab:blue', label=f'inside the ROI ({in_roi.sum()} nodes)')
ax.plot([ROI_X[0], ROI_X[1], ROI_X[1], ROI_X[0], ROI_X[0]],
        [ROI_Y[0], ROI_Y[0], ROI_Y[1], ROI_Y[1], ROI_Y[0]], 'r-', lw=1.2, label='ROI')
ax.set_aspect('equal')
ax.set(xlabel='X, load axis [mm]', ylabel='Y, transverse axis [mm]',
       title=f'{SPECIMEN} — DIC mesh and region of interest')
ax.legend(fontsize=9, loc='upper right')
ax.grid(alpha=.3)
finish(fig, '2 mesh and ROI')


# %% Section 3 — DIC strain and sync check
"""
Reads the strain tensor (Eps11, Eps22, Eps12) at the ROI nodes from every DIC export. This is
the only place where the exports are read. The first run takes a few minutes, so the strains
are saved in a cache file next to the exports, and the later runs load that file instead. The
cache is rebuilt by itself if the exports or the ROI change.
"""
roi_nodes  = nodes[in_roi]
cache_file = os.path.join(DISP_DIR, f"strain_cache_{SPECIMEN}.npz")

cache_ok = False
if CACHE and os.path.isfile(cache_file):
    cache = np.load(cache_file)
    cache_ok = (np.array_equal(cache['export_numbers'], export_numbers)
                and np.array_equal(cache['roi_nodes'], roi_nodes))
if cache_ok:
    strain_all = cache['strain']
    print(f"3  DIC strain loaded from {os.path.basename(cache_file)}")
else:
    strain_all = np.full((len(dic_files), len(roi_nodes), 3), np.nan)
    for row, (number, file_name) in enumerate(dic_files):
        export = pd.read_csv(os.path.join(DISP_DIR, file_name), sep=';')
        export.columns = [name.strip().replace(' ', '') for name in export.columns]
        export = export.drop_duplicates('OriginalNodeNumber').set_index('OriginalNodeNumber')
        strain_all[row] = export.reindex(roi_nodes)[list(E_COLS)].values
        if row % 400 == 0:
            print(f"3  reading the DIC exports: {row}/{len(dic_files)}")
    if CACHE:
        np.savez_compressed(cache_file, export_numbers=export_numbers, roi_nodes=roi_nodes,
                            strain=strain_all)

"strain of the images kept in Section 1: images x ROI nodes x (Eps11, Eps22, Eps12)"
strain = strain_all[np.searchsorted(export_numbers, frame_numbers)]
if SHEAR_ENG:
    "engineering shear strain -> tensor shear strain"
    strain[..., 2] *= 0.5
"load-axis strain: images x ROI nodes"
eps_load = strain[..., K_AX]

missing = ~np.isfinite(eps_load).all(1)
if missing.any():
    raise ValueError(f"{missing.sum()} images have missing ROI values: "
                     f"{frame_numbers[missing].tolist()[:30]} — add them to BAD_FRAMES in CONFIG")
print(f"   strain at {len(roi_nodes)} ROI nodes in {len(strain)} images")

"Sync check"
"""
The mean load-axis strain of the ROI is correlated with the force record shifted by trial
corrections. The mean strain of each cycle is removed first, so the strain accumulation does not bias
the result. The best extra shift should be about 0; otherwise set
MACHINE_OFFSET = MACHINE_OFFSET + shift in CONFIG.
"""
SYNC_SHIFTS = np.arange(-3.0, 3.0001, 0.02)
cycling_images  = np.where(in_cycling)[0]
cycle_of_image  = frame_cycle[cycling_images]
roi_mean_strain = eps_load[cycling_images].mean(1)
cycle_mean = (np.bincount(cycle_of_image, weights=roi_mean_strain)
              / np.maximum(np.bincount(cycle_of_image), 1))
strain_variation = roi_mean_strain - cycle_mean[cycle_of_image]

correlations = []
for shift in SYNC_SHIFTS:
    shifted_force = np.interp(frame_time[cycling_images] + shift, time_force, force)
    correlations.append(np.corrcoef(strain_variation, shifted_force)[0, 1])
correlations = np.array(correlations)
sync_shift = float(SYNC_SHIFTS[np.argmax(correlations)])
sync_corr  = float(correlations.max())
print(f"   sync check: best extra shift {sync_shift:+.2f} s (correlation {sync_corr:.3f})")
if abs(sync_shift) > 0.1:
    print("   !! check MACHINE_OFFSET")

"figure: correlation between strain and force against the extra shift (the peak should be at 0)"
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(SYNC_SHIFTS, correlations, 'k-', lw=1.2)
ax.axvline(0, color='grey', ls=':')
ax.axvline(sync_shift, color='tab:red', ls='--')
ax.set(xlabel='extra shift of the force record [s]', ylabel='correlation',
       title=f'{SPECIMEN} — sync check: best {sync_shift:+.2f} s')
ax.grid(alpha=.3)
finish(fig, '3 sync check')


# %% Section 4 — FE elastic strain: notch roots and virtual strain gauges
"""
Each DIC node takes the load-axis strain of the nearest FE node (the DIC mesh is registered to
the FE geometry). The FE strain is used here to find the notch roots. Only ratios of FE
strains are used, so the load at which the FE model was solved does not matter.
"""
fe = pd.read_csv(FE_CSV)
fe.columns = [name.strip() for name in fe.columns]
if LOAD_AXIS == 'Y':
    fe = fe.rename(columns={'X': 'Y', 'Y': 'X'})
"keep the FE nodes of the specimen face seen by the DIC camera"
fe = fe[np.abs(fe['Z'] - fe['Z'].max()) < 1e-4]
"nearest FE node of each DIC node, and their distance"
fe_distance, fe_nearest = cKDTree(fe[['X', 'Y']].values).query(np.column_stack([node_X, node_Y]))
print(f"4  DIC -> FE node match: largest distance in the ROI {fe_distance[in_roi].max():.1e} mm")

"FE load-axis strain at the ROI nodes, and its absolute value"
fe_load_strain = fe['E22' if LOAD_AXIS == 'Y' else 'E11'].values[fe_nearest][in_roi]
fe_strain = np.abs(fe_load_strain)

"Notch root on each side of the slot and the nodes around it"
"""
The ROI is split at its transverse middle. On each side, the notch root is the node with the
largest FE elastic load-axis strain. For each side, the code keeps every node within the largest
radius of R_SCAN (the candidates for the virtual strain gauges) and its distance to the root.
"""
roi_xy = np.column_stack([roi_X, roi_Y])
roi_middle = 0.5 * (roi_Y.min() + roi_Y.max())
sides = []
for side_nodes in (np.where(roi_Y < roi_middle)[0], np.where(roi_Y >= roi_middle)[0]):
    root = int(side_nodes[np.argmax(fe_strain[side_nodes])])
    distance = np.linalg.norm(roi_xy[side_nodes] - roi_xy[root], axis=1)
    near = distance <= R_SCAN.max() + 1e-9
    sides.append(dict(root=root, pool=side_nodes[near].astype(int), dist=distance[near]))

for number, side in enumerate(sides, start=1):
    gauge_nodes = side['pool'][side['dist'] <= R_GAUGE + 1e-9]
    gauge_ratio = fe_strain[gauge_nodes].mean() / fe_strain[side['root']]
    print(f"   side {number}: notch root node {roi_nodes[side['root']]} | gauge r = {R_GAUGE} mm: "
          f"{len(gauge_nodes)} nodes, mean FE strain {gauge_ratio:.2f} of the root value")

"figure: FE strain over the ROI with the notch roots (stars) and the gauge nodes (circled); right, zoom on each root"
fig, axes = plt.subplots(1, 3, figsize=(15, 6.5))
for ax in axes:
    points = ax.scatter(roi_X, roi_Y, c=fe_strain / fe_strain.max(), cmap='viridis', s=16)
    for number, side in enumerate(sides, start=1):
        root_x, root_y = roi_X[side['root']], roi_Y[side['root']]
        gauge_nodes = side['pool'][side['dist'] <= R_GAUGE + 1e-9]
        ax.plot(roi_X[gauge_nodes], roi_Y[gauge_nodes], 'o', ms=10, mfc='none', mec='red', mew=1.3,
                label='gauge nodes' if number == 1 else None)
        ax.plot(root_x, root_y, '*', ms=15, color='red', mec='k', label='notch root' if number == 1 else None)
        ax.add_patch(plt.Circle((root_x, root_y), R_GAUGE, fill=False, color='red', ls='--'))
    ax.set_aspect('equal')
    ax.set(xlabel='X, load axis [mm]', ylabel='Y, transverse axis [mm]')
axes[0].set_title(f'{SPECIMEN} — FE elastic strain over the ROI')
axes[0].legend(fontsize=9, loc='upper right')
fig.colorbar(points, ax=axes[0], shrink=0.8, label='FE strain / its maximum')
for ax, number, side in zip(axes[1:], (1, 2), sides):
    root_x, root_y = roi_X[side['root']], roi_Y[side['root']]
    ax.set_xlim(root_x - 2.5, root_x + 2.5)
    ax.set_ylim(root_y - 2.5, root_y + 2.5)
    ax.set_title(f'side {number}: gauge r = {R_GAUGE} mm (dashed)')
finish(fig, '4 notch roots and gauges')


# %% Section 5 — shakedown criterion: equivalent strain at the gauges and its strain accumulation rate
"""
Computes the equivalent strain at every ROI node and image. The virtual strain gauge of each side
is the mean equivalent strain of the nodes within R_GAUGE of its notch root, read at the peak
image of every cycle. Its strain accumulation rate (the rate) is the least-squares slope against
the cycle number over the last RATE_LAST cycles. The specimen has shaken down if the larger rate
of the two sides stays below RATE_LIM, and has not shaken down otherwise.
"""

"Equivalent strain"
"""
From the in-plane principal strains e1 and e2, with e3 = -(e1 + e2) (incompressibility). The
strain is used as exported, i.e. relative to the reference image of the unloaded specimen.
"""
"in-plane principal strains from the centre and radius of Mohr's circle"
mohr_centre = 0.5 * (strain[..., 0] + strain[..., 1])
mohr_radius = np.sqrt((0.5 * (strain[..., 0] - strain[..., 1]))**2 + strain[..., 2]**2)
e1 = mohr_centre + mohr_radius
e2 = mohr_centre - mohr_radius
"equivalent strain: images x ROI nodes"
equivalent_strain = (2 / np.sqrt(3)) * np.sqrt(e1**2 + e1 * e2 + e2**2)
print(f"5  equivalent strain at {len(roi_nodes)} ROI nodes in {len(equivalent_strain)} images")

"Virtual strain gauges and their rate"
"equivalent strain of every ROI node at the peak image of each cycle: cycles x ROI nodes"
peak_strain = equivalent_strain[peak_frames]
"nodes with a value at every peak"
valid_node = np.isfinite(peak_strain).all(0)
peak_cycle_numbers = peak_cycles.astype(float)
"the rate window: the last RATE_LAST cycles with DIC"
in_window = peak_cycle_numbers >= peak_cycle_numbers[-1] - RATE_LAST + 1
window_cycles = peak_cycle_numbers[in_window]


"ROI nodes of side k (0 or 1) within radius R of its notch root"
def gauge(k, R):
    side = sides[k]
    return [int(node) for node in side['pool'][side['dist'] <= R + 1e-9] if valid_node[int(node)]]


"least-squares rate of the gauge strain over the window, with its standard error"
def rate(gauge_nodes):
    gauge_strain = peak_strain[:, gauge_nodes].mean(1)
    (slope, intercept), covariance = np.polyfit(window_cycles, gauge_strain[in_window], 1, cov=True)
    return dict(rate=float(slope), se=float(np.sqrt(covariance[0, 0])), intercept=float(intercept),
                strain=gauge_strain, n_nodes=len(gauge_nodes))


gauge_rates = [rate(gauge(k, R_GAUGE)) for k in range(2)]
larger = max(gauge_rates, key=lambda result: result['rate'])
SHAKEDOWN = bool(larger['rate'] < RATE_LIM)

"Trend: rate over the first and the second half of the window"
half = len(window_cycles) // 2
for result in gauge_rates:
    window_strain = result['strain'][in_window]
    (rate_first, _), cov_first = np.polyfit(window_cycles[:half], window_strain[:half], 1, cov=True)
    (rate_second, _), cov_second = np.polyfit(window_cycles[half:], window_strain[half:], 1, cov=True)
    result['trend'] = dict(first=float(rate_first), second=float(rate_second),
                           se=float(np.sqrt(cov_first[0, 0] + cov_second[0, 0])))

print(f"   shakedown criterion, cycles {int(window_cycles[0])}-{int(window_cycles[-1])} "
      f"(limit {RATE_LIM:.0e} per cycle, +/- 2 SE):")
for number, result in enumerate(gauge_rates, start=1):
    trend = result['trend']
    print(f"   side {number} ({result['n_nodes']} nodes): first peak {100 * result['strain'][0]:.2f} % | "
          f"rate {result['rate']:+.2e} +/- {2 * result['se']:.1e}")
    print(f"      rate over the two halves of the window: {trend['first']:+.1e} -> "
          f"{trend['second']:+.1e} (+/- {2 * trend['se']:.1e})")
print(f"   -> {'SHAKEDOWN' if SHAKEDOWN else 'NO SHAKEDOWN'} (larger rate {larger['rate']:+.2e})")

"figure: gauge strain against the cycle number, with the peaks (dots) and the rate fit (dashed)"
fig, ax = plt.subplots(figsize=(13, 5))
peak_x = cycle_frac[peak_frames]
labels = []
for k, result in enumerate(gauge_rates):
    colour = SIDE_COLOURS[k]
    gauge_strain_all = np.nanmean(equivalent_strain[:, gauge(k, R_GAUGE)], 1)
    ax.plot(cycle_frac[in_cycling], gauge_strain_all[in_cycling], '-', lw=.5, color=colour, alpha=.5,
            label=f'side {k + 1}, gauge mean ({result["n_nodes"]} nodes)')
    ax.plot(peak_x, result['strain'], 'o', ms=4, mfc='white', mec=colour, mew=1.2, zorder=5)
    ax.plot(peak_x[in_window], np.polyval([result['rate'], result['intercept']], window_cycles),
            '--', lw=2, color=colour, zorder=6)
    labels.append(f"side {k + 1}: rate {result['rate']:+.2e} ± {2 * result['se']:.1e} per cycle")
ax.text(0.02, 0.97, "\n".join(labels), transform=ax.transAxes, va='top', ha='left', fontsize=10,
        bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=.9))
"vertical limits from the bulk of the data, so a few outlying images do not squeeze the plot"
low, high = np.nanpercentile([np.nanmean(equivalent_strain[in_cycling][:, gauge(k, R_GAUGE)], 1)
                              for k in range(2)], [0.2, 99.8])
ax.set_ylim(low - 0.05 * (high - low), high + 0.30 * (high - low))
ax.set(xlabel='cycle', ylabel='equivalent strain [-]',
       title=f'{SPECIMEN} — virtual gauge r = {R_GAUGE} mm at the notch roots '
             f'(dots: peaks; dashed: rate fit, last {in_window.sum()} cycles)')
ax.legend(fontsize=9, loc='lower right')
ax.grid(alpha=.3)
finish(fig, '5 gauge strain and rate')


# %% Section 6 — measurement noise at the gauges (static images)
"""
Reads the 'Nodal Uncertainties' exports: static images of the unloaded specimen, one CSV per
image. Nothing moves between these images, so the strain they show is measurement noise. The
noise is the standard deviation of the load-axis strain over the images, at every ROI node and
for the mean of each gauge of Section 5. From the gauge noise, the code also computes the
standard error that the noise alone would give to the rate, and compares it with the measured
standard error and with RATE_LIM.
"""
"export number of every static image, read from the end of its name"
static_files = {}
for file_name in os.listdir(NOISE_DIR):
    match = re.search(r'_(\d+)\.csv$', file_name)
    if match:
        static_files[int(match.group(1))] = file_name
static_numbers = sorted(static_files)
assert len(static_numbers) > 1, f"no *_<number>.csv files in {NOISE_DIR}"

"EikoTwin names the strain columns of these exports SigmaE11, SigmaE22, ..."
static_column = 'SigmaE22' if LOAD_AXIS == 'Y' else 'SigmaE11'
"load-axis strain of every static image at the ROI nodes: images x ROI nodes"
static_strain = np.full((len(static_numbers), len(roi_nodes)), np.nan)
for row, number in enumerate(static_numbers):
    export = pd.read_csv(os.path.join(NOISE_DIR, static_files[number]), sep=';')
    export.columns = [name.strip().replace(' ', '') for name in export.columns]
    export = export.drop_duplicates('OriginalNodeNumber').set_index('OriginalNodeNumber')
    static_strain[row] = export.reindex(roi_nodes)[static_column].values

"noise of every ROI node: standard deviation over the static images"
node_noise = np.nanstd(static_strain, 0)
"spread of the cycle numbers of the rate window, sqrt(sum (N - mean N)^2)"
cycle_spread = np.sqrt(np.sum((window_cycles - window_cycles.mean())**2))
gauge_noise = []
for k in range(2):
    gauge_nodes = gauge(k, R_GAUGE)
    "mean strain of the gauge nodes in every static image"
    gauge_static = np.nanmean(static_strain[:, gauge_nodes], 1)
    noise_std = float(np.nanstd(gauge_static))
    gauge_noise.append(dict(static=gauge_static, node_std=node_noise[gauge_nodes], std=noise_std,
                            rate_se=noise_std / cycle_spread))

print(f"6  measurement noise from {len(static_numbers)} static images (load-axis strain):")
print(f"   ROI nodes: median std {np.nanmedian(node_noise):.1e} "
      f"(90 % of the nodes below {np.nanpercentile(node_noise, 90):.1e})")
for number, (noise, result) in enumerate(zip(gauge_noise, gauge_rates), start=1):
    print(f"   side {number}: gauge nodes std {noise['node_std'].min():.1e}-{noise['node_std'].max():.1e} | "
          f"gauge mean std {noise['std']:.1e}")
    print(f"      rate SE from the noise {noise['rate_se']:.1e} (measured {result['se']:.1e}) | "
          f"RATE_LIM = {RATE_LIM / noise['rate_se']:.0f} x the noise SE")

"figure: left, noise of every ROI node with the gauges (dashed); right, gauge mean in every static image"
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw=dict(width_ratios=[1, 2]))
points = axes[0].scatter(roi_X, roi_Y, c=node_noise, cmap='magma_r', s=16,
                         vmax=np.nanpercentile(node_noise, 98))
for k, side in enumerate(sides):
    root_x, root_y = roi_X[side['root']], roi_Y[side['root']]
    axes[0].add_patch(plt.Circle((root_x, root_y), R_GAUGE, fill=False, color=SIDE_COLOURS[k], ls='--', lw=1.5))
axes[0].set_aspect('equal')
axes[0].set(xlabel='X, load axis [mm]', ylabel='Y, transverse axis [mm]',
            title=f'{SPECIMEN} — noise of each ROI node')
fig.colorbar(points, ax=axes[0], shrink=0.8, label='std over the static images [-]')
for k, noise in enumerate(gauge_noise):
    axes[1].plot(static_numbers, noise['static'], 'o-', ms=3, lw=.8, color=SIDE_COLOURS[k],
                 label=f"side {k + 1}: std {noise['std']:.1e}")
axes[1].axhline(0, color='grey', ls=':')
axes[1].set(xlabel='static image', ylabel='gauge mean load-axis strain [-]',
            title=f'gauge mean (r = {R_GAUGE} mm) in each static image')
axes[1].legend(fontsize=9, loc='upper right')
axes[1].grid(alpha=.3)
finish(fig, '6 measurement noise')


# %% Section 7 — sensitivity of the rate to the gauge radius
"""
Repeats the rate and the verdict of Section 5 for every gauge radius in R_SCAN. A larger gauge
takes in nodes farther from the notch root, where the strain grows less, so its rate is lower.
If the verdict changes for any radius within R_BAND, the specimen is radius-dependent.
"""
scan = []
for R in R_SCAN:
    "rates of the two sides for this radius"
    rates_at_R = [rate(gauge(k, R)) for k in range(2)]
    larger_rate = max(result['rate'] for result in rates_at_R)
    scan.append(dict(R=float(R), rate=[result['rate'] for result in rates_at_R],
                     se=[result['se'] for result in rates_at_R], shakedown=bool(larger_rate < RATE_LIM)))
"verdicts for the radii inside R_BAND"
in_band = [entry for entry in scan if R_BAND[0] - 1e-9 <= entry['R'] <= R_BAND[1] + 1e-9]
no_shakedown_radii = [entry['R'] for entry in in_band if not entry['shakedown']]
RADIUS_DEPENDENT = len({entry['shakedown'] for entry in in_band}) > 1

print(f"7  gauge radii {R_BAND[0]}-{R_BAND[1]} mm: no shakedown for r = "
      f"{', '.join(f'{R:.1f}' for R in no_shakedown_radii) if no_shakedown_radii else 'none'}")
print(f"   -> {'verdict changes: RADIUS-DEPENDENT' if RADIUS_DEPENDENT else 'same verdict for every radius'}")

"figure: rate of each side against the gauge radius (± 2 SE), with the limit and the band of radii"
radii = np.array([entry['R'] for entry in scan])
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.axvspan(*R_BAND, color='grey', alpha=.12, lw=0, label='R_BAND')
for k in range(2):
    side_rate = np.array([entry['rate'][k] for entry in scan])
    side_se = np.array([entry['se'][k] for entry in scan])
    ax.fill_between(radii, (side_rate - 2 * side_se) / 1e-5, (side_rate + 2 * side_se) / 1e-5,
                    color=SIDE_COLOURS[k], alpha=.12, lw=0)
    ax.plot(radii, side_rate / 1e-5, '-o', ms=3.5, lw=1.4, color=SIDE_COLOURS[k], label=f'side {k + 1} (± 2 SE)')
ax.axhline(RATE_LIM / 1e-5, color='k', ls='--', lw=1.2, label='RATE_LIM')
ax.axvline(R_GAUGE, color='crimson', ls=':', lw=1.6, label=f'R_GAUGE = {R_GAUGE} mm')
ax.set(xlabel='gauge radius [mm]', ylabel='rate [1e-5 per cycle]',
       title=f'{SPECIMEN} — rate against the gauge radius' + (' (radius-dependent)' if RADIUS_DEPENDENT else ''))
ax.legend(fontsize=9)
ax.grid(alpha=.3)
finish(fig, '7 rate vs gauge radius')


# %% Section 8 — classification and results file
"""
The verdict follows from the shakedown criterion of Section 5:
    larger rate below RATE_LIM          -> SD    (shakedown)
    larger rate at or above RATE_LIM    -> NSD   (no shakedown)
If the verdict changes with the gauge radius within R_BAND (Section 7), the verdict is still the
one of R_GAUGE, and the results file marks the specimen as radius-dependent. All the numbers are
then written to results/<SPECIMEN>.json.
"""
REGIME = 'SD' if SHAKEDOWN else 'NSD'
print(f"8  {SPECIMEN}: REGIME = {REGIME}" + (" (radius-dependent)" if RADIUS_DEPENDENT else ""))


def json_safe(value):
    "Turn numpy values into plain Python values for the JSON file (NaN becomes null)."
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


"""
the specimen and its result; cycles_analysed is the last cycle with DIC, and window is the
first and last cycle of the window used for the rate
"""
results = dict(specimen=SPECIMEN, FM=FM, FAMP=FAMP, regime=REGIME,
               cycles_analysed=int(peak_cycles[-1]), window=[int(window_cycles[0]), int(window_cycles[-1])])
"synchronisation of the DIC with the force record (Sections 1 and 3)"
results['sync'] = dict(offset=MACHINE_OFFSET, extra_shift=sync_shift, correlation=sync_corr)
"shakedown criterion (Sections 5 and 7)"
results['shakedown'] = dict(limit=RATE_LIM, shakedown=bool(SHAKEDOWN), radius_dependent=bool(RADIUS_DEPENDENT),
                            sides=[dict(rate=side['rate'], se=side['se'], n_nodes=side['n_nodes'],
                                        first_peak=side['strain'][0], trend=side['trend'])
                                   for side in gauge_rates],
                            radius_scan=scan)
"measurement noise (Section 6)"
results['noise'] = dict(images=len(static_numbers), node_median=float(np.nanmedian(node_noise)),
                        sides=[dict(std=noise['std'], rate_se=noise['rate_se']) for noise in gauge_noise])
"equivalent strain of each gauge at every image of the cycling and at every peak, for plotting"
gauge_equivalent = [equivalent_strain[:, gauge(k, R_GAUGE)].mean(1) for k in range(2)]
results['frames'] = dict(cycle=frame_cycle[in_cycling], cycle_frac=cycle_frac[in_cycling],
                         force=frame_force[in_cycling],
                         eq1=gauge_equivalent[0][in_cycling], eq2=gauge_equivalent[1][in_cycling])
results['peaks'] = dict(cycle=peak_cycles, eq1=gauge_rates[0]['strain'], eq2=gauge_rates[1]['strain'])

results_file = os.path.join(OUT_DIR, f"{SPECIMEN}.json")
with open(results_file, 'w') as fh:
    json.dump(json_safe(results), fh)
print(f"   results written to {results_file}")
