# -*- coding: utf-8 -*-
"""
FE elastic reference for the DIC shakedown analysis (runs inside ABAQUS)

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to write the elastic reference field that the DIC shakedown analysis codes
read: the displacement and the strain of every node of the elastic FE model of the specimen.
The analysis codes use it to find the notch roots of the slot. They only use ratios of FE
strains, so the force of the FE model does not matter.

From the last frame of the elastic job it reads:
    the nodal displacement U
    the strain E at the nodes: ABAQUS gives E at the element nodes (one value per element that
        shares the node), so the values of every node are averaged. Their scatter is written
        too: it is largest where the FE strain is poorly resolved (the slot roots).
It also checks that the job is elastic: no inelastic strain, and the strain proportional to the
reaction force in every frame.

Important: this code runs in the ABAQUS Python, not in Anaconda. Open a command window in this
folder and type
    abaqus python "AA6061-T6 FE Elastic Reference V12102026.py"
It takes about a minute.

You need the following files, in the folder 'data/FE' next to this script:
    <ODB_NAME>     the elastic FE job (here Reference_Elastic_02122026.odb, from the .inp of the
                   same name)
The output goes to:
    data/FE/<OUTPUT_NAME>                       the reference field, read by the analysis codes
    results/figures/FE reference <n>.png        one check figure per section

This code is divided as follows:
    CONFIG      the job and its load axis
    Section 0   settings (the same for every job)
    Section 1   step, frame and instance
    Section 2   is the job elastic?
    Section 3   strain at the nodes
    Section 4   reference file

Notation:
    U       displacement;  E  total strain;  IE  inelastic strain;  RF  reaction force
    X is the load axis of the AA6061 model. Units: mm, N.

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL, INTEGRATION_POINT


# CONFIG - This is what you change from model to model.
"The rest of the blocks should look the same unless there is a problem specific to the model you are analysing."
"elastic FE job, in the folder 'data/FE'"
ODB_NAME = 'Reference_Elastic_02122026.odb'
"name of the reference file, written to 'data/FE' (the analysis codes read this name)"
OUTPUT_NAME = 'Reference_Elastic_02122026_Disp.csv'
"step and instance (None: the last step and the first instance), and frame (-1: the last)"
STEP_NAME = None
INSTANCE_NAME = None
FRAME_NUMBER = -1
"load axis: 0 = X, 1 = Y, 2 = Z (the AA6061 model is loaded along X)"
LOAD_DOF = 0
"'E' total strain (the job is elastic); 'EE' elastic strain (only if the job yielded)"
STRAIN_FIELD = 'E'


# %% Section 0 — settings (the same for every job)
"strain components written, in this order"
STRAIN_COMPONENTS = ['E11', 'E22', 'E33', 'E12', 'E13', 'E23']
"largest inelastic over total strain for the job to count as elastic"
INELASTIC_TOL = 1e-3
"largest coefficient of variation of strain over force across the frames for the job to count as linear"
LINEARITY_TOL = 0.02
"the job is read from 'data/FE', the figures are saved in 'results/figures', next to this script"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FE_DIR = os.path.join(SCRIPT_DIR, 'data', 'FE')
FIG_DIR = os.path.join(SCRIPT_DIR, 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
ODB_FILE = os.path.join(FE_DIR, ODB_NAME)
OUTPUT_FILE = os.path.join(FE_DIR, OUTPUT_NAME)


"saves a check figure as results/figures/FE reference <number> <title>.png"
def save_figure(fig, number, title):
    fig.tight_layout()
    figure_file = os.path.join(FIG_DIR, f"FE reference {number} {title}.png")
    fig.savefig(figure_file, dpi=150)
    plt.close(fig)
    print(f"  figure saved: {figure_file}")


"sum of the reaction force along the load axis over all nodes (nan if RF was not written)"
def total_reaction(frame):
    if 'RF' not in frame.fieldOutputs:
        return float('nan')
    return float(sum(np.asarray(block.data)[:, LOAD_DOF].sum() for block in frame.fieldOutputs['RF'].bulkDataBlocks))


"largest absolute component of a field at the integration points (nan if the field is absent)"
def largest_at_points(frame, name):
    if name not in frame.fieldOutputs:
        return float('nan')
    largest = 0.0
    for block in frame.fieldOutputs[name].getSubset(position=INTEGRATION_POINT).bulkDataBlocks:
        values = np.asarray(block.data)
        if values.size:
            largest = max(largest, float(np.abs(values).max()))
    return largest


# %% Section 1 — step, frame and instance
odb = openOdb(ODB_FILE, readOnly=True)
step_name = STEP_NAME if STEP_NAME is not None else list(odb.steps.keys())[-1]
step = odb.steps[step_name]
frame = step.frames[FRAME_NUMBER]
instance = (odb.rootAssembly.instances[INSTANCE_NAME] if INSTANCE_NAME
            else list(odb.rootAssembly.instances.values())[0])
fields = frame.fieldOutputs
print("STEP, FRAME AND INSTANCE")
print(f"  {ODB_NAME}: step '{step_name}', {len(step.frames)} frames, frame time {frame.frameValue:g}")
print(f"  instance {instance.name}: {len(instance.nodes)} nodes")
print(f"  fields: {sorted(fields.keys())}")


# %% Section 2 — is the job elastic?
"""
The analysis codes only use ratios of FE strains, which is valid only if the job is linear.
Two checks: the inelastic strain is negligible at the frame used, and the largest strain over
the reaction force is the same in every frame.
"""
print("\nIS THE JOB ELASTIC?")
largest_inelastic = largest_at_points(frame, 'IE')
largest_peeq = largest_at_points(frame, 'PEEQ')
largest_strain = largest_at_points(frame, 'E')
if np.isfinite(largest_inelastic):
    print(f"  largest |IE| {largest_inelastic:.4e}, largest |E| {largest_strain:.4e}, "
          f"ratio {largest_inelastic / largest_strain:.3e} (allowed {INELASTIC_TOL})")
    if largest_inelastic / largest_strain > INELASTIC_TOL:
        print("  warning: the job has yielded; use an elastic-only material or a frame below first yield")
if np.isfinite(largest_peeq):
    print(f"  largest PEEQ {largest_peeq:.4e}")

"strain over force in every loaded frame"
frame_force = np.array([total_reaction(step_frame) for step_frame in step.frames])
frame_strain = np.array([largest_at_points(step_frame, 'E') for step_frame in step.frames])
loaded = np.isfinite(frame_force) & (np.abs(frame_force) > 1e-9) & np.isfinite(frame_strain)
strain_per_force = frame_strain[loaded] / np.abs(frame_force[loaded])
variation = float(strain_per_force.std() / strain_per_force.mean()) if strain_per_force.size >= 3 else float('nan')
print(f"  {loaded.sum()} loaded frames: largest |E| / RF = {strain_per_force.mean():.4e} per N, "
      f"coefficient of variation {variation:.4f} (allowed {LINEARITY_TOL})")
if variation > LINEARITY_TOL:
    print("  warning: the strain is not proportional to the force; the job is not linear")

"check figure: largest strain against the reaction force of every frame"
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(np.abs(frame_force[loaded]), frame_strain[loaded], 'o', color='#185FA5', label='frames')
force_line = np.array([0, np.abs(frame_force[loaded]).max()])
ax.plot(force_line, strain_per_force.mean() * force_line, 'k--', lw=1, label='proportional')
ax.set_xlabel(f'reaction force RF{LOAD_DOF + 1} [N]')
ax.set_ylabel('largest |E|')
ax.set_title(f'linearity of the job: coefficient of variation {variation:.4f}')
ax.legend()
save_figure(fig, 1, 'linearity')


# %% Section 3 — strain at the nodes
"""
The strain at the element nodes is accumulated per node, and its mean and scatter (standard
deviation over the elements that share the node) are kept. The components are found by their
labels, so a plane element (no E33, E13, E23) does not shift E12 into another column.
"""
print(f"\nSTRAIN AT THE NODES ({STRAIN_FIELD}, ELEMENT_NODAL)")
coordinates = {node.label: node.coordinates for node in instance.nodes}
largest_label = max(coordinates.keys())
strain_field = fields[STRAIN_FIELD]
component_labels = list(strain_field.componentLabels)
component_index = [component_labels.index(name) if name in component_labels else None for name in STRAIN_COMPONENTS]
print("  components:", dict(zip(STRAIN_COMPONENTS, ['-' if i is None else i for i in component_index])))

strain_sum = np.zeros((largest_label + 1, 6))
strain_square = np.zeros((largest_label + 1, 6))
contributions = np.zeros(largest_label + 1)
n_values = 0
for block in strain_field.getSubset(region=instance, position=ELEMENT_NODAL).bulkDataBlocks:
    labels = np.asarray(block.nodeLabels, dtype=np.int64)
    values = np.asarray(block.data, dtype=np.float64)
    if labels.size == 0:
        continue
    n_values += labels.size
    for column, index in enumerate(component_index):
        if index is None or index >= values.shape[1]:
            continue
        np.add.at(strain_sum[:, column], labels, values[:, index])
        np.add.at(strain_square[:, column], labels, values[:, index] ** 2)
    np.add.at(contributions, labels, 1.0)
has_strain = contributions > 0
if not has_strain.any():
    raise RuntimeError("no strain values: check the instance")
count = np.where(has_strain, contributions, 1.0)[:, None]
strain_mean = strain_sum / count
strain_scatter = np.sqrt(np.maximum(strain_square / count - strain_mean ** 2, 0.0))
print(f"  {n_values} element-nodal values over {int(has_strain.sum())} nodes "
      f"({n_values / has_strain.sum():.2f} per node)")
e11, e11_scatter = strain_mean[has_strain, 0], strain_scatter[has_strain, 0]
e11_range = float(np.abs(e11).max())
print(f"  E11 from {e11.min():.4e} to {e11.max():.4e}")
for text, value in (('median', np.median(e11_scatter)), ('95th percentile', np.percentile(e11_scatter, 95)),
                    ('largest', e11_scatter.max())):
    print(f"  scatter of E11 between elements, {text}: {value:.3e} ({100 * value / e11_range:.3f} % of the largest |E11|)")

"check figure: E11 on the top face (the face the camera sees)"
labels_with_strain = np.flatnonzero(has_strain)
xyz = np.array([coordinates[label] for label in labels_with_strain if label in coordinates])
labels_with_strain = np.array([label for label in labels_with_strain if label in coordinates])
on_top = np.abs(xyz[:, 2] - xyz[:, 2].max()) < 1e-4
fig, ax = plt.subplots(figsize=(12, 4))
points = ax.scatter(xyz[on_top, 0], xyz[on_top, 1], c=strain_mean[labels_with_strain[on_top], 0], s=1, cmap='viridis')
plt.colorbar(points, ax=ax, label='E11')
ax.set_aspect('equal')
ax.set_xlabel('X [mm]')
ax.set_ylabel('Y [mm]')
ax.set_title('E11 at the nodes of the top face')
save_figure(fig, 2, 'strain')


# %% Section 4 — reference file
"""
One row per node: label, coordinates, displacement, mean strain, then the number of elements
that share the node and the scatter of E11, E22 and E12. Nodes with no strain get zeros and
nElem = 0.
"""
print("\nREFERENCE FILE")
header = ['NodeLabel', 'X', 'Y', 'Z', 'UX', 'UY', 'UZ'] + STRAIN_COMPONENTS + ['nElem', 'E11_sd', 'E22_sd', 'E12_sd']
node_x, node_y, node_z = [], [], []
n_missing = 0
with open(OUTPUT_FILE, 'w', newline='') as fh:
    writer = csv.writer(fh)
    writer.writerow(header)
    for value in fields['U'].values:
        label = value.nodeLabel
        position = coordinates.get(label, (0.0, 0.0, 0.0))
        displacement = value.data
        uz = displacement[2] if len(displacement) > 2 else 0.0
        if label <= largest_label and contributions[label] > 0:
            mean, scatter, n_elements = strain_mean[label], strain_scatter[label], int(contributions[label])
        else:
            mean, scatter, n_elements = np.zeros(6), np.zeros(6), 0
            n_missing += 1
        writer.writerow([label, position[0], position[1], position[2], displacement[0], displacement[1], uz,
                         mean[0], mean[1], mean[2], mean[3], mean[4], mean[5],
                         n_elements, scatter[0], scatter[1], scatter[3]])
        node_x.append(position[0])
        node_y.append(position[1])
        node_z.append(position[2])
if n_missing:
    print(f"  {n_missing} nodes have a displacement but no strain (nElem = 0)")
reaction = total_reaction(frame)
odb.close()
print(f"  reaction force at the frame used: RF{LOAD_DOF + 1} = {reaction:.6f} N")
node_x, node_y, node_z = np.array(node_x), np.array(node_y), np.array(node_z)
print(f"  mesh: X {node_x.min():.4f} .. {node_x.max():.4f}, Y {node_y.min():.4f} .. {node_y.max():.4f}, "
      f"Z {node_z.min():.4f} .. {node_z.max():.4f}")
print(f"  nodes on the top face (Z = {node_z.max():g}), the face the analysis codes keep: "
      f"{int((np.abs(node_z - node_z.max()) < 1e-4).sum())}")
print(f"  written: {OUTPUT_FILE}")

"check figure: the reference file read back, displacement along the load axis on the top face"
written = np.genfromtxt(OUTPUT_FILE, delimiter=',', names=True)
top = np.abs(written['Z'] - written['Z'].max()) < 1e-4
fig, ax = plt.subplots(figsize=(12, 4))
points = ax.scatter(written['X'][top], written['Y'][top], c=written[['UX', 'UY', 'UZ'][LOAD_DOF]][top], s=1,
                    cmap='coolwarm')
plt.colorbar(points, ax=ax, label=f"U{'XYZ'[LOAD_DOF]} [mm]")
ax.set_aspect('equal')
ax.set_xlabel('X [mm]')
ax.set_ylabel('Y [mm]')
ax.set_title('reference file: displacement along the load axis, top face')
save_figure(fig, 3, 'displacement')
