# -*- coding: utf-8 -*-
"""
Residual-stress basis for the numerical shakedown bounds (runs inside ABAQUS)

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to build the input of the numerical shakedown code (AA6061-T6 Numerical
Shakedown Bounds V12102026.py) from an elastic-perfectly plastic ABAQUS job of the specimen,
loaded monotonically up to collapse. From every frame of the job it reads the stress at every
Gauss point, the force and the largest equivalent plastic strain (PEEQ), and it gives:
    the elastic stress per unit force, from the last frame with PEEQ = 0 everywhere
    the residual stress of every plastic frame: the FE stress minus the elastic stress at the
        same force. Both balance the same force, so the residual balances zero force: it is
        self-equilibrated.
    the residual basis: an SVD of the residual stresses in the von Mises metric, with the
        number of modes K chosen by the Gavish-Donoho threshold
The basis is written to the folder 'data' next to this script, where the shakedown code reads
it. The force-displacement curve of the job also gives the FE limit (collapse) load.

Important: this code runs in the ABAQUS Python, not in Anaconda. Open a command window in this
folder and type
    abaqus python "AA6061-T6 Numerical Shakedown Basis V12102026.py"
It takes about 30 seconds.

Observation: the job must be small-strain (NLGEOM off) and elastic-perfectly plastic. The
stresses at a given force do not depend on the Young's modulus, so neither does the basis.

You need the following files, in the folder 'data' next to this script:
    <ODB_NAME>     the elastic-perfectly plastic job (here Slotted_Min025.odb)
The output goes to:
    data/<BASIS_NAME>                          the basis, read by the shakedown code
    results/figures/<NAME> basis <n>.png       one check figure per section

This code is divided as follows:
    CONFIG      the job and how its force is read
    Section 0   settings (the same for every job)
    Section 1   stress, force and PEEQ of every frame
    Section 2   elastic stress per unit force
    Section 3   residual stresses
    Section 4   residual basis (SVD)
    Section 5   basis file

Notation:
    G       number of Gauss points
    S       stress, stored as [xx, yy, zz, xy, yz, xz]
    PEEQ    equivalent plastic strain
    K       number of residual modes kept
    Units: mm, MPa, N.

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from odbAccess import openOdb
from abaqusConstants import INTEGRATION_POINT


# CONFIG - This is what you change from specimen to specimen.
"The rest of the blocks should look the same unless there is a problem specific to the job you are analysing."
"name of the specimen, used in the figure names"
NAME = 'Auxetic AA6061-T6'
"elastic-perfectly plastic job, in the folder 'data'"
ODB_NAME = 'Slotted_Min025.odb'
"step of the job that loads the specimen up to collapse"
STEP_NAME = 'Loading'
"""
How the force of every frame is read:
    'reaction'  sum of the reaction force RF_COMPONENT over the node set RP_SET (displacement control)
    'ramp'      PEAK_FORCE times the step time over the step period (force control)
"""
FORCE_FROM   = 'reaction'
RP_SET       = 'RP'
RF_COMPONENT = 2
PEAK_FORCE   = None
"name of the basis file, written to the folder 'data'"
BASIS_NAME = 'shakedown_basis_slotted.npz'


# %% Section 0 — settings (the same for every job)
"relative error allowed between the FE stress and the elastic superposition at the check frame"
ELASTIC_CHECK_TOL = 0.05
"the check stops the code only if the check frame is nearly elastic (largest PEEQ below this)"
ELASTIC_CHECK_PEEQ = 1e-3
"a frame is a residual snapshot if |residual| > SNAPSHOT_TOL |S| (drops the elastic frames)"
SNAPSHOT_TOL = 1e-6
"column of every ABAQUS stress component in [xx, yy, zz, xy, yz, xz]"
COLUMN_OF = {'S11': 0, 'S22': 1, 'S33': 2, 'S12': 3, 'S23': 4, 'S13': 5}

"von Mises as a norm: sigma_vm = || VM_MATRIX @ S ||"
deviator = np.eye(3) - np.ones((3, 3)) / 3.0
VM_MATRIX = np.zeros((6, 6))
VM_MATRIX[0:3, 0:3] = np.sqrt(1.5) * deviator
VM_MATRIX[3, 3] = VM_MATRIX[4, 4] = VM_MATRIX[5, 5] = np.sqrt(3.0)

"the job is read from 'data', the figures are saved in 'results/figures', next to this script"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
FIG_DIR = os.path.join(SCRIPT_DIR, 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
ODB_FILE = os.path.join(DATA_DIR, ODB_NAME)
BASIS_FILE = os.path.join(DATA_DIR, BASIS_NAME)


"saves a check figure as results/figures/<NAME> basis <number>.png"
def save_figure(fig, number, title):
    fig.tight_layout()
    figure_file = os.path.join(FIG_DIR, f"{NAME} basis {number} {title}.png")
    fig.savefig(figure_file, dpi=150)
    plt.close(fig)
    print(f"  figure saved: {figure_file}")


# %% Section 1 — stress, force and PEEQ of every frame
"""
For every frame of the step: the stress at every Gauss point (sorted by element and
integration point), the force and the largest PEEQ. The element centroids are kept to draw the
fields as maps in the shakedown code.
"""
"stress of one frame at every Gauss point, as (keys, (G, 6) stress)"
def read_stress(frame):
    field = frame.fieldOutputs['S'].getSubset(position=INTEGRATION_POINT)
    columns = [COLUMN_OF[label] for label in field.componentLabels]
    labels, points, values = [], [], []
    for block in field.bulkDataBlocks:
        labels.append(np.asarray(block.elementLabels, dtype=np.int64))
        points.append(np.asarray(block.integrationPoints, dtype=np.int64))
        values.append(np.asarray(block.data, dtype=float))
    labels, points, values = np.concatenate(labels), np.concatenate(points), np.concatenate(values)
    stress = np.zeros((len(values), 6))
    stress[:, columns] = values
    "a unique key for every (element, integration point)"
    keys = labels * 1000 + points
    order = np.argsort(keys, kind='stable')
    return keys[order], stress[order]


"force of one frame"
def read_force(frame, step, odb):
    if FORCE_FROM == 'reaction':
        node_set = odb.rootAssembly.nodeSets[RP_SET]
        values = frame.fieldOutputs['RF'].getSubset(region=node_set).values
        return float(sum(value.data[RF_COMPONENT - 1] for value in values))
    return frame.frameValue / step.timePeriod * PEAK_FORCE


"largest PEEQ of one frame"
def read_peeq(frame):
    if 'PEEQ' not in frame.fieldOutputs.keys():
        return np.nan
    return max(float(np.max(block.data)) for block in frame.fieldOutputs['PEEQ'].bulkDataBlocks)


print("STRESS, FORCE AND PEEQ OF EVERY FRAME")
odb = openOdb(ODB_FILE, readOnly=True)
material = odb.materials[list(odb.materials.keys())[0]]
sigma_Y = float(material.plastic.table[0][0])
young_modulus, poisson_ratio = material.elastic.table[0][:2]
step = odb.steps[STEP_NAME]
keys = None
frame_force, frame_peeq, frame_stress = [], [], []
for frame in step.frames:
    frame_keys, stress = read_stress(frame)
    if keys is None:
        keys = frame_keys
    elif not np.array_equal(frame_keys, keys):
        raise RuntimeError(f"frame {frame.frameId}: the Gauss points differ from the first frame")
    frame_force.append(read_force(frame, step, odb))
    frame_peeq.append(read_peeq(frame))
    frame_stress.append(stress)
frame_force, frame_peeq = np.array(frame_force), np.array(frame_peeq)

"element centroids, from the nodes of the instance that holds the stresses"
instance = odb.rootAssembly.instances[frame.fieldOutputs['S'].bulkDataBlocks[0].instance.name]
node_coordinates = {node.label: node.coordinates for node in instance.nodes}
element_centroid = {element.label: np.mean([node_coordinates[label] for label in element.connectivity], axis=0)
                    for element in instance.elements}
gauss_point_xy = np.array([element_centroid[key // 1000][:2] for key in keys])
odb.close()

G = len(keys)
mesh_hash = hashlib.md5(keys.tobytes()).hexdigest()
F_collapse = float(np.max(np.abs(frame_force)))
print(f"  {ODB_NAME}, step '{STEP_NAME}': {len(frame_stress)} frames, G = {G} Gauss points")
print(f"  material: E = {young_modulus:.0f} MPa, nu = {poisson_ratio}, sigma_Y = {sigma_Y:.2f} MPa")
print(f"  force {frame_force.min():.1f} .. {frame_force.max():.1f} N, largest PEEQ {np.nanmax(frame_peeq):.3e}")
print(f"  FE limit (collapse) load: {F_collapse:.1f} N")

"check figure: force and largest PEEQ of every frame"
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(frame_force, 'o-', ms=3, color='#185FA5')
ax.axhline(F_collapse, color='#185FA5', ls='--', lw=1, label=f'FE limit load {F_collapse:.1f} N')
ax.set_xlabel('frame')
ax.set_ylabel('force [N]', color='#185FA5')
ax.legend(loc='lower right')
peeq_axis = ax.twinx()
peeq_axis.semilogy(np.where(frame_peeq > 0, frame_peeq, np.nan), 's-', ms=3, color='#d1495b')
peeq_axis.set_ylabel('largest PEEQ', color='#d1495b')
ax.set_title(f'{ODB_NAME}: force and largest PEEQ of every frame')
save_figure(fig, 1, 'force and PEEQ')


# %% Section 2 — elastic stress per unit force
"""
The elastic stress per unit force is the FE stress of the last loaded frame with PEEQ = 0
everywhere, divided by its force. The next loaded frame is compared with the elastic
superposition (force times the unit field). If that frame is nearly elastic (largest PEEQ below
ELASTIC_CHECK_PEEQ), it must match within ELASTIC_CHECK_TOL; a larger error then means a wrong
force source or a wrong step. If it is already well into plasticity, the stresses have
redistributed and the error is only printed.
"""
print("\nELASTIC STRESS PER UNIT FORCE")
elastic_frames = np.flatnonzero((frame_peeq == 0.0) & (np.abs(frame_force) > 0))
if len(elastic_frames) == 0:
    raise RuntimeError("no loaded frame with PEEQ = 0: add smaller increments at the start of the step")
reference_frame = int(elastic_frames[-1])
unit_elastic_stress = frame_stress[reference_frame] / frame_force[reference_frame]
print(f"  from frame {reference_frame} (F = {frame_force[reference_frame]:.3f} N, PEEQ = 0 everywhere)")

check_frame = next(i for i in range(reference_frame + 1, len(frame_stress)) if frame_force[i] != 0)
superposition = frame_force[check_frame] * unit_elastic_stress
relative_error = np.linalg.norm(frame_stress[check_frame] - superposition) / np.linalg.norm(superposition)
print(f"  check at frame {check_frame} (F = {frame_force[check_frame]:.2f} N, largest PEEQ "
      f"{frame_peeq[check_frame]:.2e}): relative error {relative_error:.3e} (allowed {ELASTIC_CHECK_TOL})")
if relative_error > ELASTIC_CHECK_TOL and frame_peeq[check_frame] < ELASTIC_CHECK_PEEQ:
    raise RuntimeError("the FE stress does not follow the elastic superposition: wrong force source or wrong step")
if relative_error > ELASTIC_CHECK_TOL:
    print(f"  warning: frame {check_frame} is already plastic (largest PEEQ above {ELASTIC_CHECK_PEEQ}), so the "
          "check is only indicative; smaller first increments in the job would give a strict check")

"check figure: von Mises of the FE stress against the elastic superposition, at the check frame"
von_mises_fe = np.linalg.norm(frame_stress[check_frame] @ VM_MATRIX.T, axis=1)
von_mises_superposition = np.linalg.norm(superposition @ VM_MATRIX.T, axis=1)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(von_mises_superposition, von_mises_fe, '.', ms=2, color='#185FA5')
top = max(von_mises_fe.max(), von_mises_superposition.max())
ax.plot([0, top], [0, top], 'k--', lw=1, label='equal')
ax.axhline(sigma_Y, color='#d1495b', lw=1, label=f'$\\sigma_Y$ = {sigma_Y:g} MPa')
ax.set_xlabel('von Mises, elastic superposition [MPa]')
ax.set_ylabel('von Mises, FE [MPa]')
ax.set_title(f'frame {check_frame}, F = {frame_force[check_frame]:.0f} N: relative error {relative_error:.2e}')
ax.legend()
save_figure(fig, 2, 'elastic check')


# %% Section 3 — residual stresses
"""
The residual stress of every loaded frame is the FE stress minus the elastic stress at the same
force. The elastic frames give a zero residual and are left out.
"""
print("\nRESIDUAL STRESSES")
snapshots, snapshot_frames = [], []
for frame_number, (stress, force) in enumerate(zip(frame_stress, frame_force)):
    if force == 0:
        continue
    residual = stress - force * unit_elastic_stress
    if np.linalg.norm(residual) > SNAPSHOT_TOL * np.linalg.norm(stress):
        snapshots.append(residual)
        snapshot_frames.append(frame_number)
snapshots = np.array(snapshots)
snapshot_frames = np.array(snapshot_frames)
n_snapshots = len(snapshots)
print(f"  {n_snapshots} residual snapshots (frames {snapshot_frames[0]} to {snapshot_frames[-1]})")

"check figure: largest von Mises of the residual stress against the force"
largest_residual = np.array([np.linalg.norm(residual @ VM_MATRIX.T, axis=1).max() for residual in snapshots])
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(frame_force[snapshot_frames], largest_residual, 'o-', ms=3, color='#185FA5')
ax.set_xlabel('force [N]')
ax.set_ylabel('largest von Mises of the residual stress [MPa]')
ax.set_title('residual stress of every plastic frame')
save_figure(fig, 3, 'residual stresses')


# %% Section 4 — residual basis (SVD)
"""
SVD of the residual stresses in the von Mises metric, through the small Gram matrix of the
snapshots. The number of modes K comes from the Gavish-Donoho hard threshold (unknown noise).
Every mode is built from the raw snapshots, mode_k = sum_i residual_i V_ik / s_k, so it is a
self-equilibrated stress field, and the modes are orthonormal in the von Mises metric.
"""
print("\nRESIDUAL BASIS (SVD)")
weighted = np.einsum('ij,mgj->mgi', VM_MATRIX, snapshots).reshape(n_snapshots, G * 6)
eigenvalues, eigenvectors = np.linalg.eigh(weighted @ weighted.T)
order = np.argsort(eigenvalues)[::-1]
eigenvalues, eigenvectors = np.clip(eigenvalues[order], 0.0, None), eigenvectors[:, order]
singular_values = np.sqrt(eigenvalues)

"Gavish-Donoho threshold"
beta = min(G * 6, n_snapshots) / max(G * 6, n_snapshots)
omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
threshold = omega * np.median(singular_values)
K = max(int(np.sum(singular_values > threshold)), 1)
print(f"  Gavish-Donoho: beta = {beta:.3e}, threshold = {threshold:.3e}  ->  K = {K} of {n_snapshots}")
print("  singular values (first 10):", np.array2string(singular_values[:10], precision=1, max_line_width=120))

modes = np.einsum('mk,mgc->kgc', eigenvectors[:, :K] / singular_values[:K], snapshots)
weighted_modes = np.einsum('ij,kgj->kgi', VM_MATRIX, modes).reshape(K, -1)
orthonormality_error = np.abs(weighted_modes @ weighted_modes.T - np.eye(K)).max()
print(f"  orthonormality check: max |U^T U - I| = {orthonormality_error:.2e}")

"check figure: singular values and the modes kept"
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(np.arange(1, n_snapshots + 1), singular_values / singular_values[0], 'o-', ms=3, color='#185FA5')
ax.axvline(K, color='#d1495b', ls='--', lw=1, label=f'Gavish-Donoho K = {K}')
ax.set_xlabel('mode number')
ax.set_ylabel('singular value / first')
ax.grid(True, which='both', alpha=0.3)
ax.legend()
ax.set_title('singular values of the residual stresses')
save_figure(fig, 4, 'singular values')


# %% Section 5 — basis file
"everything the shakedown code needs, plus the job data used to build it"
np.savez(BASIS_FILE,
         unit_elastic_stress=unit_elastic_stress, modes=modes, singular_values=singular_values, K=K,
         gauss_point_keys=keys, gauss_point_xy=gauss_point_xy, mesh_hash=np.bytes_(mesh_hash),
         sigma_Y=sigma_Y, young_modulus=young_modulus, poisson_ratio=poisson_ratio,
         F_collapse=F_collapse, frame_force=frame_force, frame_peeq=frame_peeq,
         reference_frame=reference_frame, snapshot_frames=snapshot_frames, odb_name=ODB_NAME)
print(f"\nbasis written to {BASIS_FILE}")
print(f"  G = {G}, K = {K}, sigma_Y = {sigma_Y:.2f} MPa, FE limit load = {F_collapse:.1f} N")
