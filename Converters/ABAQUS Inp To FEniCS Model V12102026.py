# -*- coding: utf-8 -*-
"""
ABAQUS input file to FEniCSx model

Introduction (PLEASE READ BEFORE RUNNING)

This code reads an ABAQUS input file (.inp) of a linear elastic static job and writes the same
model as a file that the FEniCSx solver of the package ("Experimental/AA6061-T6 FE Elastic
Reference FEniCS V12102026.py") reads. The model file does not need FEniCSx to be written, and
it can be opened in ParaView to check it.

What it reads from the input file:
  - parts, their nodes and elements, node sets and element sets ('generate' too), and the solid
    sections (which material every element has);
  - the instances of the parts (a translation is applied; a rotation is not supported);
  - the assembly: reference points (assembly nodes), node sets, node surfaces, and kinematic
    couplings (*Coupling + *Kinematic, with or without a list of degrees of freedom);
  - the materials (*Elastic, isotropic: Young's modulus and Poisson's ratio);
  - the boundary conditions (*Boundary: PINNED, ENCASTRE, XSYMM ... or dof ranges with a value)
    and the concentrated loads (*Cload), before and in the first step.
Elements: C3D20 and C3D20R (quadratic hexahedra), C3D8, C3D8R and C3D8I (linear hexahedra),
C3D10 (quadratic tetrahedra) and C3D4 (linear tetrahedra). One element family per model.
FEniCSx integrates every element fully: reduced-integration and incompatible-mode elements of
ABAQUS (R, I) become their fully integrated version. Anything else (other elements, pressure
loads, several steps, nonlinear geometry) stops the code or is reported.

How the elements are written:
  - The nodes are renumbered in the order of FEniCSx (basix). Quadratic hexahedra of ABAQUS have
    20 nodes (serendipity); FEniCSx uses 27 (Lagrange), so the 6 face centres and the centre of
    every element are added from the 20-node shape functions: the geometry is the same.
  - Collapsed (degenerate) elements, with a repeated node, are written with a copy of every
    node at the same place, and the copies are tied to their nodes (in the solver they are one
    node, as in ABAQUS). FEniCSx cannot build a cell that repeats a node.

What it writes, next to the input file (or in OUTPUT_DIR):
    <name>_model.h5     the model: mesh, ties, node sets, and the model description
    <name>_model.json   the model description, readable (materials, reference points,
                        couplings, boundary conditions, loads)
    <name>_model.xdmf   the ABAQUS mesh and the node sets used, to open in ParaView

This code runs in Anaconda (numpy, h5py).

This code is divided as follows:
    CONFIG      input file, output folder
    Section 1   reading the input file
    Section 2   nodes, sets, materials and model description
    Section 3   elements in the FEniCSx order
    Section 4   model file

-Rodrigo Manzano, 12/12/2026
"""

import os, re, json
import numpy as np
import h5py


# CONFIG
"ABAQUS input file"
INP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Experimental', 'data', 'FE',
                        'Reference_Elastic_02122026.inp')
"folder of the model file (None: the folder of the input file)"
OUTPUT_DIR = None

OUTPUT_DIR = OUTPUT_DIR or os.path.dirname(os.path.abspath(INP_FILE))
MODEL_NAME = os.path.splitext(os.path.basename(INP_FILE))[0] + '_model'

"""
Element types: FEniCSx cell, degree, and the ABAQUS mid-edge nodes (pairs of corners, in the
ABAQUS order of the nodes after the corners). Corner k of basix is ABAQUS corner VERTEX_MAP[k].
Basix numbers the edges and faces of the cells as below; the solver checks it against basix.
"""
ELEMENT_TYPES = {
    'C3D20': ('hexahedron', 2), 'C3D20R': ('hexahedron', 2),
    'C3D8': ('hexahedron', 1), 'C3D8R': ('hexahedron', 1), 'C3D8I': ('hexahedron', 1),
    'C3D10': ('tetrahedron', 2), 'C3D4': ('tetrahedron', 1)}
CORNERS = {'hexahedron': 8, 'tetrahedron': 4}
VERTEX_MAP = {'hexahedron': [0, 1, 3, 2, 4, 5, 7, 6], 'tetrahedron': [0, 1, 2, 3]}
ABAQUS_MID_EDGES = {
    'hexahedron': [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)],
    'tetrahedron': [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]}
BASIX_EDGES = {
    'hexahedron': [[0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3], [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]],
    'tetrahedron': [[2, 3], [1, 3], [1, 2], [0, 3], [0, 2], [0, 1]]}
BASIX_FACES = {
    'hexahedron': [[0, 1, 2, 3], [0, 1, 4, 5], [0, 2, 4, 6], [1, 3, 5, 7], [2, 3, 6, 7], [4, 5, 6, 7]],
    'tetrahedron': [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]}
"XDMF names of the ABAQUS elements, for the ParaView file (same node order as ABAQUS)"
XDMF_TOPOLOGY = {('hexahedron', 2): 'Hexahedron_20', ('hexahedron', 1): 'Hexahedron',
                 ('tetrahedron', 2): 'Tetrahedron_10', ('tetrahedron', 1): 'Tetrahedron'}
"degrees of freedom of the ABAQUS boundary types"
BOUNDARY_TYPES = {'PINNED': [1, 2, 3], 'ENCASTRE': [1, 2, 3, 4, 5, 6], 'XSYMM': [1, 5, 6], 'YSYMM': [2, 4, 6],
                  'ZSYMM': [3, 4, 5], 'XASYMM': [2, 3, 4], 'YASYMM': [1, 3, 5], 'ZASYMM': [1, 2, 6]}


# %% Section 1 — reading the input file
"""
The file is read keyword by keyword (lines starting with *), with the data lines that follow.
Names are not case sensitive in ABAQUS, so they are kept in capitals. Nodes are known by
(instance, label) in the assembly; the assembly nodes (reference points) by (None, label).
"""
def keyword_and_options(line):
    parts = [item.strip() for item in line[1:].split(',')]
    options = {}
    for item in parts[1:]:
        if '=' in item:
            key, value = item.split('=', 1)
            options[key.strip().lower()] = value.strip().strip('"').upper()
        elif item:
            options[item.strip().lower()] = True
    return parts[0].lower(), options


def numbers_of(line):
    return [item.strip() for item in line.split(',') if item.strip()]


with open(INP_FILE) as fh:
    raw_lines = [line.rstrip() for line in fh if not line.startswith('**') and line.strip()]

blocks = []
for line in raw_lines:
    if line.startswith('*'):
        keyword, options = keyword_and_options(line)
        blocks.append([keyword, options, []])
    elif blocks:
        blocks[-1][2].append(line)

parts, instances, materials = {}, {}, {}
assembly_nodes, assembly_nsets, assembly_elsets, surfaces, couplings = {}, {}, {}, {}, []
boundaries, loads, warnings = [], [], []
part = instance = material = None
in_assembly, step_count, last_coupling = False, 0, None
for keyword, options, data in blocks:
    if keyword == 'part':
        part = parts.setdefault(options['name'], dict(nodes={}, elements=[], nsets={}, elsets={}, sections=[]))
    elif keyword == 'end part':
        part = None
    elif keyword == 'assembly':
        in_assembly = True
    elif keyword == 'end assembly':
        in_assembly = False
    elif keyword == 'instance':
        instance = options['name']
        instances[instance] = dict(part=options['part'], translation=np.zeros(3))
        if data:
            instances[instance]['translation'] = np.array([float(v) for v in numbers_of(data[0])[:3]])
        if len(data) > 1:
            raise ValueError(f"instance {instance} is rotated: not supported")
    elif keyword == 'end instance':
        instance = None
    elif keyword == 'node' and part is not None:
        for line in data:
            values = numbers_of(line)
            part['nodes'][int(values[0])] = [float(v) for v in values[1:4]]
    elif keyword == 'node' and in_assembly:
        for line in data:
            values = numbers_of(line)
            assembly_nodes[int(values[0])] = [float(v) for v in values[1:4]]
    elif keyword == 'element' and part is not None:
        element_type = options['type']
        if element_type not in ELEMENT_TYPES:
            raise ValueError(f"element type {element_type} is not supported (supported: {sorted(ELEMENT_TYPES)})")
        if element_type.endswith(('R', 'I')):
            warnings.append(f"{element_type}: written as the fully integrated element")
        numbers = [int(v) for line in data for v in numbers_of(line)]
        nodes_per_element = {'C3D20': 20, 'C3D20R': 20, 'C3D10': 10}.get(element_type, CORNERS[ELEMENT_TYPES[element_type][0]])
        rows = np.array(numbers).reshape(-1, nodes_per_element + 1)
        part['elements'].append((element_type, rows[:, 0], rows[:, 1:]))
        if 'elset' in options:
            part['elsets'].setdefault(options['elset'], []).extend(rows[:, 0].tolist())
    elif keyword in ('nset', 'elset'):
        name = options[keyword]
        numbers = [v for line in data for v in numbers_of(line)]
        if 'generate' in options:
            first, last, step = (int(v) for v in (numbers + ['1'])[:3])
            labels = list(range(first, last + 1, step))
        else:
            labels = numbers
        if part is not None:
            target = part['nsets' if keyword == 'nset' else 'elsets'].setdefault(name, [])
            target.extend(int(v) for v in labels)
        elif in_assembly:
            target = (assembly_nsets if keyword == 'nset' else assembly_elsets).setdefault(name, [])
            for value in labels:
                if isinstance(value, str) and not value.lstrip('-').isdigit():
                    "a set made of other sets"
                    target.append(('SET', value.upper()))
                else:
                    target.append((options.get('instance'), int(value)))
    elif keyword == 'solid section' and part is not None:
        part['sections'].append((options['elset'], options['material']))
    elif keyword == 'surface':
        if options.get('type') != 'NODE':
            raise ValueError(f"surface {options['name']}: only node surfaces (type=NODE) are supported")
        surfaces[options['name']] = [numbers_of(line)[0].upper() for line in data]
    elif keyword == 'coupling':
        last_coupling = dict(reference=options['ref node'], surface=options['surface'], dofs=None)
        couplings.append(last_coupling)
    elif keyword == 'kinematic':
        dofs = []
        for line in data:
            values = [int(v) for v in numbers_of(line)]
            dofs.extend(range(values[0], (values[1] if len(values) > 1 else values[0]) + 1))
        last_coupling['dofs'] = sorted(set(dofs)) if dofs else [1, 2, 3, 4, 5, 6]
    elif keyword in ('distributing', 'tie', 'mpc', 'equation', 'rigid body'):
        raise ValueError(f"*{keyword} is not supported")
    elif keyword == 'material':
        material = options['name']
    elif keyword == 'elastic':
        if options.get('type', 'ISOTROPIC') != 'ISOTROPIC':
            raise ValueError(f"material {material}: only isotropic elasticity is supported")
        values = numbers_of(data[0])
        materials[material] = dict(young_modulus=float(values[0]), poisson_ratio=float(values[1]))
    elif keyword in ('plastic', 'density', 'expansion'):
        warnings.append(f"material {material}: *{keyword} is not used (linear elastic model)")
    elif keyword == 'step':
        step_count += 1
        if step_count > 1:
            warnings.append("only the first step is used")
        if options.get('nlgeom') == 'YES':
            warnings.append("nlgeom=YES: the model is solved with small strains")
    elif keyword == 'boundary' and step_count <= 1:
        for line in data:
            values = numbers_of(line)
            if values[1].upper() in BOUNDARY_TYPES:
                boundaries.append(dict(target=values[0].upper(), dofs=BOUNDARY_TYPES[values[1].upper()], value=0.0))
            else:
                first = int(values[1])
                last = int(values[2]) if len(values) > 2 and values[2] else first
                value = float(values[3]) if len(values) > 3 else 0.0
                boundaries.append(dict(target=values[0].upper(), dofs=list(range(first, last + 1)), value=value))
    elif keyword == 'cload' and step_count <= 1:
        for line in data:
            values = numbers_of(line)
            loads.append(dict(target=values[0].upper(), dof=int(values[1]), value=float(values[2])))
    elif keyword in ('dload', 'dsload', 'temperature', 'dflux') and step_count <= 1:
        raise ValueError(f"*{keyword} is not supported (only *Cload)")
if not instances:
    "a model without an assembly: every part is its own instance"
    instances = {name: dict(part=name, translation=np.zeros(3)) for name in parts}
print(f"1  {len(parts)} parts, {len(instances)} instances, {len(materials)} materials, {len(couplings)} couplings, "
      f"{len(boundaries)} boundary conditions, {len(loads)} loads")
for text in warnings:
    print("   note:", text)


# %% Section 2 — nodes, sets, materials and model description
"""
The nodes of all the instances are numbered in one list (rows). A name in a boundary condition,
load or surface is an assembly set, an instance set (INSTANCE.SET), an instance node
(INSTANCE.LABEL) or an assembly node (LABEL). Sets of assembly nodes are reference points.
"""
row_of_node, node_xyz, element_lists = {}, [], []
for instance, info in instances.items():
    part = parts[info['part']]
    for label, xyz in part['nodes'].items():
        row_of_node[(instance, label)] = len(node_xyz)
        node_xyz.append(np.array(xyz) + info['translation'])
    material_of_element = {}
    for elset, material in part['sections']:
        for label in part['elsets'][elset]:
            material_of_element[label] = material
    for element_type, labels, connectivity in part['elements']:
        rows = np.vectorize(lambda label: row_of_node[(instance, label)])(connectivity)
        names = [material_of_element.get(label) for label in labels]
        if None in names:
            raise ValueError(f"instance {instance}: elements without a solid section")
        element_lists.append((element_type, rows, names))
node_xyz = np.array(node_xyz)
families = {ELEMENT_TYPES[element_type] for element_type, _, _ in element_lists}
if len(families) > 1:
    raise ValueError(f"one element family per model is supported; this model has {families}")
cell_type, degree = families.pop()
abaqus_rows = np.vstack([rows for _, rows, _ in element_lists])
material_names = sorted(materials)
cell_material = np.array([material_names.index(name) for _, _, names in element_lists for name in names])


def resolve(reference):
    "('nodes', set of node rows) or ('points', list of assembly labels) for a name"
    reference = reference.upper()
    if reference in assembly_nsets:
        rows, points = set(), []
        for owner, value in assembly_nsets[reference]:
            if owner == 'SET':
                kind, members = resolve(value)
                (rows.update(members) if kind == 'nodes' else points.extend(members))
            elif owner is None:
                points.append(value)
            else:
                rows.add(row_of_node[(owner, value)])
        if rows and points:
            raise ValueError(f"set {reference} mixes mesh nodes and reference points")
        return ('points', points) if points else ('nodes', rows)
    if reference in surfaces:
        rows = set()
        for member in surfaces[reference]:
            rows.update(resolve(member)[1])
        return 'nodes', rows
    if '.' in reference:
        instance, name = reference.split('.', 1)
        if name.isdigit():
            return 'nodes', {row_of_node[(instance, int(name))]}
        return 'nodes', {row_of_node[(instance, label)] for label in parts[instances[instance]['part']]['nsets'][name]}
    if reference.isdigit():
        return 'points', [int(reference)]
    raise ValueError(f"cannot find the set or node '{reference}'")


"named node groups of the model (sets of rows) and reference points (assembly nodes)"
node_groups, reference_points = {}, {}
model = dict(source=os.path.basename(INP_FILE), cell_type=cell_type, degree=degree,
             materials=[dict(name=name, **materials[name]) for name in material_names],
             reference_points=[], couplings=[], boundaries=[], loads=[], notes=warnings)


def target_of(reference):
    kind, members = resolve(reference)
    if kind == 'nodes':
        node_groups[reference] = members
        return dict(kind='nodes', group=reference)
    if len(members) != 1:
        raise ValueError(f"'{reference}' should name one reference point")
    label = members[0]
    if label not in reference_points:
        reference_points[label] = assembly_nodes[label]
    return dict(kind='point', point=label)


for coupling in couplings:
    reference = target_of(coupling['reference'])
    model['couplings'].append(dict(point=reference['point'], group=target_of(coupling['surface'])['group'],
                                   dofs=coupling['dofs'] or [1, 2, 3, 4, 5, 6]))
for boundary in boundaries:
    model['boundaries'].append(dict(target_of(boundary['target']), dofs=boundary['dofs'], value=boundary['value']))
for load in loads:
    model['loads'].append(dict(target_of(load['target']), dof=load['dof'], value=load['value']))
model['reference_points'] = [dict(label=label, xyz=xyz) for label, xyz in sorted(reference_points.items())]
print(f"2  {len(node_xyz)} nodes, {len(abaqus_rows)} elements ({cell_type}, degree {degree}), "
      f"materials {[(m['name'], m['young_modulus'], m['poisson_ratio']) for m in model['materials']]} | "
      f"node groups {[(name, len(rows)) for name, rows in node_groups.items()]} | reference points {sorted(reference_points)}")


# %% Section 3 — elements in the FEniCSx order
"""
1. A node repeated in an element gets a copy (tied to it), so every element has distinct nodes.
2. The nodes are put in the basix order: corners, then the mid-edge nodes of the basix edges.
   Hexahedra of degree 2 get the face centres (one per face, shared by the two elements) and
   the element centre, from the 20-node shape functions:
       face centre     = -1/4 (4 corners) + 1/2 (4 mid-edge nodes)
       element centre  = -1/4 (8 corners) + 1/4 (12 mid-edge nodes)
3. A collapsed element (an edge of zero length) is detached: it gets its own copy of every node,
   tied to the node. A new node (copy, face or centre) is in a node group if its corner nodes
   all are.
"""
corners = CORNERS[cell_type]
vertex_map = VERTEX_MAP[cell_type]
mid_edge_of_pair = {frozenset(pair): corners + k for k, pair in enumerate(ABAQUS_MID_EDGES[cell_type])}
xyz_list = list(node_xyz)
ties = []
"copies of repeated nodes"
element_rows = abaqus_rows.copy()
for element, rows in enumerate(element_rows):
    seen = set()
    for k, row in enumerate(rows):
        if row in seen:
            xyz_list.append(xyz_list[row])
            element_rows[element, k] = len(xyz_list) - 1
            ties.append((len(xyz_list) - 1, int(row)))
        seen.add(row)
repeated = int(len(ties))
"the node that every copy stands for (a face is found by these, so a face is shared even when one element holds a copy)"
node_of_row = {copy: node for copy, node in ties}


def add_node(xyz, members_of_corners):
    "a new node, in the node groups that hold all of members_of_corners"
    xyz_list.append(xyz)
    row = len(xyz_list) - 1
    for rows in node_groups.values():
        if all(member in rows for member in members_of_corners):
            rows.add(row)
    return row


cells = []
face_node_of_key = {}
for rows in element_rows:
    vertex_rows = [rows[corner] for corner in vertex_map]
    cell = list(vertex_rows)
    if degree == 2:
        for v0, v1 in BASIX_EDGES[cell_type]:
            cell.append(rows[mid_edge_of_pair[frozenset((vertex_map[v0], vertex_map[v1]))]])
        if cell_type == 'hexahedron':
            for face in BASIX_FACES[cell_type]:
                key = tuple(sorted(node_of_row.get(vertex_rows[v], vertex_rows[v]) for v in face))
                if key not in face_node_of_key:
                    face_corners = [vertex_map[v] for v in face]
                    face_mids = [mid_edge_of_pair[frozenset((a, b))] for i, a in enumerate(face_corners)
                                 for b in face_corners[i + 1:] if frozenset((a, b)) in mid_edge_of_pair]
                    xyz = -0.25 * np.sum([xyz_list[rows[c]] for c in face_corners], 0) \
                        + 0.5 * np.sum([xyz_list[rows[m]] for m in face_mids], 0)
                    face_node_of_key[key] = add_node(xyz, list(key))
                cell.append(face_node_of_key[key])
            xyz = -0.25 * np.sum([xyz_list[r] for r in rows[:8]], 0) + 0.25 * np.sum([xyz_list[r] for r in rows[8:20]], 0)
            cell.append(add_node(xyz, [node_of_row.get(r, r) for r in rows[:8]]))
    cells.append(cell)
cells = np.array(cells, dtype=np.int64)

"detach the collapsed elements"
collapsed = np.zeros(len(cells), bool)
for element, cell in enumerate(cells):
    if any(np.allclose(xyz_list[cell[a]], xyz_list[cell[b]]) for a, b in BASIX_EDGES[cell_type]):
        collapsed[element] = True
        for k, row in enumerate(cell):
            copy = add_node(xyz_list[row], [row])
            ties.append((copy, int(row)))
            cells[element, k] = copy
geometry = np.array(xyz_list)
ties = np.array(ties, dtype=np.int64).reshape(-1, 2)
assert all(len(set(cell)) == cells.shape[1] for cell in cells), "an element still repeats a node"
print(f"3  {len(cells)} cells of {cells.shape[1]} nodes | {len(geometry)} nodes ({len(geometry) - len(node_xyz)} added) | "
      f"{repeated} repeated nodes copied, {collapsed.sum()} collapsed elements detached, {len(ties)} ties")


# %% Section 4 — model file
"""
HDF5 file: /mesh (geometry, cells in the basix order, material of every cell, collapsed cells),
/ties (copy, node), /groups/<n> (node rows of every node group), the basix edge and face order
used (checked by the solver), and the model description (JSON, also written beside it). The
XDMF file shows the ABAQUS mesh and every node group (1 on its nodes) in ParaView.
"""
group_names = sorted(node_groups)
model['groups'] = {name: f"group_{k}" for k, name in enumerate(group_names)}
h5_path = os.path.join(OUTPUT_DIR, MODEL_NAME + '.h5')
with h5py.File(h5_path, 'w') as h5:
    h5['mesh/geometry'] = geometry
    h5['mesh/cells'] = cells
    h5['mesh/cell_material'] = cell_material
    h5['mesh/collapsed'] = collapsed.astype(np.int8)
    h5['ties'] = ties
    for name in group_names:
        h5['groups/' + model['groups'][name]] = np.array(sorted(node_groups[name]), dtype=np.int64)
    h5['view/geometry'] = node_xyz
    h5['view/topology'] = abaqus_rows
    for name in group_names:
        marker = np.zeros(len(node_xyz))
        marker[[row for row in node_groups[name] if row < len(node_xyz)]] = 1
        h5['view/' + model['groups'][name]] = marker
    h5.attrs['model'] = json.dumps(model)
    h5.attrs['basix_edges'] = json.dumps(BASIX_EDGES[cell_type])
    h5.attrs['basix_faces'] = json.dumps(BASIX_FACES[cell_type])
with open(os.path.join(OUTPUT_DIR, MODEL_NAME + '.json'), 'w') as fh:
    json.dump(model, fh, indent=1)

h5_name = os.path.basename(h5_path)
attributes = ''.join(
    f'      <Attribute Name="{name}" AttributeType="Scalar" Center="Node">\n'
    f'        <DataItem Dimensions="{len(node_xyz)}" Format="HDF">{h5_name}:/view/{model["groups"][name]}</DataItem>\n'
    f'      </Attribute>\n' for name in group_names)
xdmf = (f'<?xml version="1.0"?>\n<Xdmf Version="3.0">\n  <Domain>\n    <Grid Name="{MODEL_NAME}" GridType="Uniform">\n'
        f'      <Topology TopologyType="{XDMF_TOPOLOGY[(cell_type, degree)]}" NumberOfElements="{len(abaqus_rows)}">\n'
        f'        <DataItem Dimensions="{abaqus_rows.shape[0]} {abaqus_rows.shape[1]}" NumberType="Int" Format="HDF">{h5_name}:/view/topology</DataItem>\n'
        f'      </Topology>\n      <Geometry GeometryType="XYZ">\n'
        f'        <DataItem Dimensions="{len(node_xyz)} 3" Format="HDF">{h5_name}:/view/geometry</DataItem>\n'
        f'      </Geometry>\n{attributes}    </Grid>\n  </Domain>\n</Xdmf>\n')
with open(os.path.join(OUTPUT_DIR, MODEL_NAME + '.xdmf'), 'w') as fh:
    fh.write(xdmf)
print(f"4  written {MODEL_NAME}.h5, .json and .xdmf in {OUTPUT_DIR}")
