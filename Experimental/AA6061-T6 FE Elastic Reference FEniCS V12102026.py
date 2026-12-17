# -*- coding: utf-8 -*-
"""
FE elastic reference with FEniCSx (solver of a model translated from ABAQUS)

Introduction (PLEASE READ BEFORE RUNNING)

The DIC shakedown analysis codes read an elastic FE reference field: the position, displacement
and strain of every node of an elastic FE model of the specimen. They use it to find the notch
roots of the slot, and only as ratios of strains, so the force of the model does not matter.
The reference of the paper comes from ABAQUS. This code solves the same model with FEniCSx
(open source), so the analysis does not depend on the FE software.

The model is not written here: it is read from the model file that "Converters/ABAQUS Inp To
FEniCS Model V12102026.py" writes from the ABAQUS input file. Everything comes from that file:
  - the mesh (in the FEniCSx order), the material of every element, and the ties between the
    copies of a node (collapsed elements, see the translator);
  - the reference points and the kinematic couplings: a coupled node moves with its reference
    point as a rigid body, u = u_RP + theta_RP x (X - X_RP), in the coupled directions;
  - the boundary conditions (prescribed displacements and rotations) and the concentrated loads.
The displacement has the degree of the elements (quadratic for C3D20 and C3D10). The stiffness
matrix is assembled with FEniCSx and solved with scipy: the unknowns are the displacements of
the nodes (one per tied group) that are not coupled, and the 6 degrees of freedom of every
reference point. The strain at a node is the average of the strains of the elements that share
it (as ABAQUS does at the nodes), and their scatter is kept too.

What it reads and writes:
    data/FE/<MODEL_FILE>                    the model file (from the translator)
    data/FE/<OUTPUT_NAME>.xdmf / .h5        displacement and nodal strain (fields 'Displacement',
                                            'Strain', 'Strain scatter', 'Elements per node'), the
                                            usual FEniCSx output. "Converters/FE To Reference CSV
                                            V12102026.py" turns it into the reference CSV of the
                                            analysis codes.
    results/figures/FEniCS reference E11 face.png   check figure

This code runs in a conda environment with FEniCSx 0.11 (here called 'fenicsx'), not in the
Anaconda base. To make it, once, from an Anaconda Prompt:
    conda create -n fenicsx -c conda-forge python=3.12 fenics-dolfinx=0.11 h5py scipy matplotlib
To run it, from an Anaconda Prompt in this folder:
    conda activate fenicsx
    python "AA6061-T6 FE Elastic Reference FEniCS V12102026.py"
It takes less than a minute.

Checks: bars in tension (C3D8, C3D8R, C3D20 with two materials and collapsed elements, C3D10,
C3D4) give the exact strains (to 1e-13), and a cantilever in bending is within 1 % of beam
theory. On the paper's model, the FEniCSx and ABAQUS strains agree to 0.02 % (median) and within
0.2 % at the roots of the central slot, the grip displacement within 0.3 %, and the ten
analysis codes give the same results with either reference.

This code is divided as follows:
    CONFIG      model file, output
    Section 1   model file
    Section 2   FEniCSx mesh and materials
    Section 3   elastic solution
    Section 4   strain at the nodes and output

Units: those of the model (here mm, N, MPa).

-Rodrigo Manzano, 12/12/2026
"""

import os, json, time
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpi4py import MPI
import basix, basix.ufl, ufl
from dolfinx import fem, io, mesh as dolfinx_mesh


# CONFIG
"the files are in the folder data/FE next to this script"
FE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'FE')
"model file written by the translator from the ABAQUS input file"
MODEL_FILE = os.path.join(FE_DIR, 'Reference_Elastic_02122026_model.h5')
"output folder and name"
OUTPUT_DIR = FE_DIR
OUTPUT_NAME = 'Reference_Elastic_02122026_FEniCS'

FIGURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'figures')
os.makedirs(FIGURE_DIR, exist_ok=True)


"save a figure in the figures folder"
def finish(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, name + '.png'), dpi=150)
    plt.close(fig)


# %% Section 1 — model file
"""
Reads the mesh, ties, node groups and the model description, and checks that the edges and
faces of the cells are numbered as in this version of basix.
"""
start = time.time()
with h5py.File(MODEL_FILE, 'r') as h5:
    geometry = np.array(h5['mesh/geometry'])
    cells = np.array(h5['mesh/cells'])
    cell_material = np.array(h5['mesh/cell_material'])
    collapsed = np.array(h5['mesh/collapsed']).astype(bool)
    ties = np.array(h5['ties']).reshape(-1, 2)
    model = json.loads(h5.attrs['model'])
    groups = {name: np.array(h5['groups/' + key]) for name, key in model['groups'].items()}
    stored_edges = json.loads(h5.attrs['basix_edges'])
    stored_faces = json.loads(h5.attrs['basix_faces'])
cell_type, degree = model['cell_type'], model['degree']
topology = basix.topology(getattr(basix.CellType, cell_type))
assert [list(edge) for edge in topology[1]] == stored_edges and [list(face) for face in topology[2]] == stored_faces, \
    "the model file numbers the cells differently from this version of basix"

"every node of a tied group is represented by its root node"
root = np.arange(len(geometry))
for copy, node in ties:
    root[copy] = node
for _ in range(10):
    root = root[root]
print(f"1  {model['source']}: {len(cells)} {cell_type} cells of degree {degree}, {len(geometry)} nodes, "
      f"{len(ties)} ties, {collapsed.sum()} collapsed cells | {len(model['couplings'])} couplings, "
      f"{len(model['boundaries'])} boundary conditions, {len(model['loads'])} loads")
for text in model['notes']:
    print("   note:", text)


# %% Section 2 — FEniCSx mesh and materials
"""
The mesh is built with the coordinate element of the model (Lagrange, degree 1 or 2), and every
cell gets the Young's modulus and Poisson's ratio of its material (piecewise constant).
"""
coordinate_element = basix.ufl.element('Lagrange', cell_type, degree, shape=(3,))
msh = dolfinx_mesh.create_mesh(MPI.COMM_WORLD, cells, ufl.Mesh(coordinate_element), geometry)
input_row = np.asarray(msh.geometry.input_global_indices)
n_cells = msh.topology.index_map(3).size_local
all_cells = np.arange(n_cells, dtype=np.int32)
original_cell = np.asarray(msh.topology.original_cell_index)
volume = fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=msh)))

constants = fem.functionspace(msh, ('DG', 0))
young = fem.Function(constants)
poisson = fem.Function(constants)
constant_dof = constants.dofmap.list[:, 0]
young.x.array[constant_dof] = [model['materials'][m]['young_modulus'] for m in cell_material[original_cell]]
poisson.x.array[constant_dof] = [model['materials'][m]['poisson_ratio'] for m in cell_material[original_cell]]
print(f"2  mesh built | volume {volume:.4f} | materials: "
      + ", ".join(f"{m['name']} (E {m['young_modulus']}, nu {m['poisson_ratio']})" for m in model['materials']))


# %% Section 3 — elastic solution
"""
Unknowns. Every degree of freedom of the mesh belongs to a node; the copies of a node are one
node (its root). The vector x holds the 3 displacements of every root node and the 6 degrees of
freedom (3 displacements, 3 rotations) of every reference point: u_mesh = A x. A coupled
displacement is not an unknown: it follows its reference point, x = C q, where q holds the
uncoupled node displacements and the reference point degrees of freedom. Then
    K_q = C^T A^T K A C,   f_q = C^T f_x
Boundary conditions prescribe entries of q; the rest is solved with scipy. The reaction of every
boundary condition is K_q q - f_q at its entries.
"""
V = fem.functionspace(msh, ('Lagrange', degree, (3,)))
u_trial, v_test = ufl.TrialFunction(V), ufl.TestFunction(V)
lame_mu = young / (2 * (1 + poisson))
lame_lambda = young * poisson / ((1 + poisson) * (1 - 2 * poisson))


def strain_of(u):
    return ufl.sym(ufl.grad(u))


def stress_of(u):
    return 2 * lame_mu * strain_of(u) + lame_lambda * ufl.tr(strain_of(u)) * ufl.Identity(3)


stiffness = fem.assemble_matrix(fem.form(ufl.inner(stress_of(u_trial), strain_of(v_test)) * ufl.dx)).to_scipy().tocsr()
"node of every dof block: the dofs and the geometry nodes have the same layout in every cell"
geometry_dofmap = np.asarray(msh.geometry.dofmaps[0] if hasattr(msh.geometry, 'dofmaps') else msh.geometry.dofmap)
dof_node = np.empty(V.dofmap.index_map.size_local, dtype=np.int64)
dof_node[V.dofmap.list.ravel()] = geometry_dofmap.ravel()
assert np.abs(V.tabulate_dof_coordinates() - msh.geometry.x[dof_node]).max() < 1e-8, "dofs are not on the nodes"
dof_root = root[input_row[dof_node]]

"root nodes and reference points: the vector x"
root_nodes, dof_root_index = np.unique(dof_root, return_inverse=True)
index_of_root = {int(node): k for k, node in enumerate(root_nodes)}
points = [point['label'] for point in model['reference_points']]
point_xyz = {point['label']: np.array(point['xyz']) for point in model['reference_points']}
n_node_dofs = 3 * len(root_nodes)
n_x = n_node_dofs + 6 * len(points)


def node_entry(node, component):
    return 3 * index_of_root[int(node)] + component


def point_entry(label, dof):
    return n_node_dofs + 6 * points.index(label) + dof - 1


block_size = 3
n_dofs = len(dof_node) * block_size
mesh_to_x = scipy.sparse.csr_matrix(
    (np.ones(n_dofs), (np.arange(n_dofs), (3 * np.repeat(dof_root_index, 3) + np.tile(np.arange(3), len(dof_node))))),
    shape=(n_dofs, n_x))

"couplings: x = C q"
coupled = {}
for coupling in model['couplings']:
    label = coupling['point']
    for node in set(root[groups[coupling['group']]].tolist()):
        if node not in index_of_root:
            continue
        arm = geometry[node] - point_xyz[label]
        for component in [d - 1 for d in coupling['dofs'] if d <= 3]:
            entry = node_entry(node, component)
            if entry in coupled:
                raise ValueError("a node is in two couplings")
            "u_c = u_RP,c + (theta x arm)_c"
            terms = {point_entry(label, component + 1): 1.0}
            other, last = (component + 1) % 3, (component + 2) % 3
            terms[point_entry(label, 4 + other)] = arm[last]
            terms[point_entry(label, 4 + last)] = -arm[other]
            coupled[entry] = terms
q_entries = np.array([entry for entry in range(n_x) if entry not in coupled])
q_of_entry = -np.ones(n_x, dtype=np.int64)
q_of_entry[q_entries] = np.arange(len(q_entries))
rows, columns, values = [], [], []
for entry in range(n_x):
    if entry in coupled:
        for source, factor in coupled[entry].items():
            rows.append(entry); columns.append(q_of_entry[source]); values.append(factor)
    else:
        rows.append(entry); columns.append(q_of_entry[entry]); values.append(1.0)
x_from_q = scipy.sparse.csr_matrix((values, (rows, columns)), shape=(n_x, len(q_entries)))
transform = (mesh_to_x @ x_from_q).tocsr()
stiffness_q = (transform.T @ stiffness @ transform).tocsr()

"loads, on the reference points or on every node of a group"
force_x = np.zeros(n_x)
for load in model['loads']:
    if load['kind'] == 'point':
        force_x[point_entry(load['point'], load['dof'])] += load['value']
    elif load['dof'] <= 3:
        for node in set(root[groups[load['group']]].tolist()):
            force_x[node_entry(node, load['dof'] - 1)] += load['value']
force_q = x_from_q.T @ force_x

"boundary conditions: prescribed entries of q (rotations of the nodes of a solid do not exist)"
prescribed_value = {}
"entries of q of every boundary condition, by degree of freedom (for the reactions)"
boundary_entries = []
for boundary in model['boundaries']:
    entries_of_dof = {}
    for dof in boundary['dofs']:
        if boundary['kind'] == 'point':
            entries_of_dof[dof] = [q_of_entry[point_entry(boundary['point'], dof)]]
        elif dof <= 3:
            entries_of_dof[dof] = []
            for node in set(root[groups[boundary['group']]].tolist()):
                entry = node_entry(node, dof - 1)
                if entry in coupled:
                    raise ValueError("a boundary condition on a coupled node")
                entries_of_dof[dof].append(q_of_entry[entry])
    for entries in entries_of_dof.values():
        for entry in entries:
            prescribed_value[int(entry)] = boundary['value']
    boundary_entries.append(entries_of_dof)
prescribed = np.zeros(len(q_entries), bool)
prescribed[list(prescribed_value)] = True
"reference point degrees of freedom that nothing holds or loads (no stiffness) are set to 0"
diagonal = stiffness_q.diagonal()
idle = (~prescribed) & (np.abs(diagonal) < 1e-12 * np.abs(diagonal).max())
prescribed |= idle
q = np.zeros(len(q_entries))
q[list(prescribed_value)] = list(prescribed_value.values())
free = ~prescribed
solve_start = time.time()
q[free] = scipy.sparse.linalg.spsolve(stiffness_q[free][:, free].tocsc(),
                                      force_q[free] - stiffness_q[free][:, prescribed] @ q[prescribed])
reaction = stiffness_q @ q - force_q
residual = np.abs(reaction[free]).max() / max(np.abs(force_q).max(), np.abs(reaction).max(), 1e-30)
print(f"3  {len(q)} unknowns ({free.sum()} free, {idle.sum()} idle) solved in {time.time() - solve_start:.1f} s | "
      f"relative residual {residual:.1e}")
for boundary, entries_of_dof in zip(model['boundaries'], boundary_entries):
    where = f"reference point {boundary['point']}" if boundary['kind'] == 'point' else boundary['group']
    print(f"   reaction on {where}: " + ", ".join(f"dof {dof} {reaction[np.array(entries, dtype=np.int64)].sum():.3f}"
                                                for dof, entries in entries_of_dof.items()))
for label in points:
    motion = q[[q_of_entry[point_entry(label, dof)] for dof in range(1, 7)]]
    print(f"   reference point {label}: u = ({motion[0]:.6g}, {motion[1]:.6g}, {motion[2]:.6g}), "
          f"rotation = ({motion[3]:.6g}, {motion[4]:.6g}, {motion[5]:.6g})")
displacement = fem.Function(V, name='Displacement')
displacement.x.array[:] = transform @ q


# %% Section 4 — strain at the nodes and output
"""
The strain of every cell is evaluated at its nodes, and every node takes the average of the
cells that share it (and their scatter); the copies of a node are averaged together. At the
collapsed edge of a degenerate cell the Jacobian is zero, and the strain there is not defined
(or is very large near it). ABAQUS takes nodal values from the integration points, inside the
element. Here, the strain of the collapsed cells is taken at points moved 10 % of the way to
the cell centre, and any value that is still not finite is left out of the average.
"""
"the nodes of the reference cell, in the order of the cell dofs (the same as the cell nodes)"
reference_points = V.element.interpolation_points
reference_points = np.asarray(reference_points() if callable(reference_points) else reference_points)
cell_strain = fem.Expression(strain_of(displacement), reference_points).eval(msh, all_cells)
cell_strain = cell_strain.reshape(n_cells, len(reference_points), 3, 3)
collapsed_cells = all_cells[collapsed[original_cell]]
if len(collapsed_cells):
    centre = reference_points.mean(0)
    inner_points = centre + 0.9 * (reference_points - centre)
    cell_strain[collapsed_cells] = fem.Expression(strain_of(displacement), inner_points).eval(
        msh, collapsed_cells).reshape(len(collapsed_cells), len(reference_points), 3, 3)

node_root = root[input_row]
root_of_entry = np.searchsorted(root_nodes, node_root[geometry_dofmap.ravel()])
entry_strain = cell_strain.reshape(-1, 3, 3)
finite = np.isfinite(entry_strain).all((1, 2))
strain_sum = np.zeros((len(root_nodes), 3, 3))
strain_square = np.zeros((len(root_nodes), 3, 3))
count = np.zeros(len(root_nodes), int)
np.add.at(strain_sum, root_of_entry[finite], entry_strain[finite])
np.add.at(strain_square, root_of_entry[finite], entry_strain[finite] ** 2)
np.add.at(count, root_of_entry[finite], 1)
assert count.min() > 0, "a node has no finite strain"
root_strain = strain_sum / count[:, None, None]
root_scatter = np.sqrt(np.maximum(strain_square / count[:, None, None] - root_strain ** 2, 0))
"values of every geometry node (FEniCSx order)"
geometry_root = np.searchsorted(root_nodes, node_root)
nodal_strain = root_strain[geometry_root]

"functions on the nodes: their dofs are on the geometry nodes"
def nodal_function(space, values, name):
    function = fem.Function(space, name=name)
    node_of_dof = np.empty(space.dofmap.index_map.size_local, dtype=np.int64)
    node_of_dof[space.dofmap.list.ravel()] = geometry_dofmap.ravel()
    function.x.array[:] = values[node_of_dof].reshape(-1)
    return function


tensors = fem.functionspace(msh, ('Lagrange', degree, (3, 3)))
scalars = fem.functionspace(msh, ('Lagrange', degree))
strain_function = nodal_function(tensors, nodal_strain, 'Strain')
scatter_function = nodal_function(tensors, root_scatter[geometry_root], 'Strain scatter')
count_function = nodal_function(scalars, count[geometry_root].astype(float), 'Elements per node')
with io.XDMFFile(MPI.COMM_WORLD, os.path.join(OUTPUT_DIR, OUTPUT_NAME + '.xdmf'), 'w') as xdmf:
    xdmf.write_mesh(msh)
    xdmf.write_function(displacement)
    xdmf.write_function(strain_function)
    xdmf.write_function(scatter_function)
    xdmf.write_function(count_function)

"figure: E11 on the face of largest Z (the face seen by the camera)"
x = msh.geometry.x
face = np.abs(x[:, 2] - x[:, 2].max()) < 1e-6
fig, ax = plt.subplots(figsize=(10, 3))
plot = ax.scatter(x[face, 0], x[face, 1], c=nodal_strain[face, 0, 0], s=1, cmap='viridis')
fig.colorbar(plot, ax=ax, label='E11')
ax.set_aspect('equal')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_title(f"FEniCSx elastic solution of {model['source']}")
finish(fig, 'FEniCS reference E11 face')
largest = np.argmax(np.where(face, nodal_strain[:, 0, 0], -np.inf))
print(f"4  largest E11 on the face {nodal_strain[largest, 0, 0]:.5f} at ({x[largest, 0]:.3f}, {x[largest, 1]:.3f}) | "
      f"written {OUTPUT_NAME}.xdmf | total {time.time() - start:.0f} s")
