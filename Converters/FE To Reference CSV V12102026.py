# -*- coding: utf-8 -*-
"""
FE to reference CSV

Introduction (PLEASE READ BEFORE RUNNING)

The DIC Shakedown Analysis codes read the elastic FE reference as a CSV with one row per node:
    NodeLabel, X, Y, Z, UX, UY, UZ, E11, E22, E33, E12, E13, E23 (and, from ABAQUS, nElem and
    the scatter E11_sd, E22_sd, E12_sd)
They use X, Y, Z and the load-axis strain (E11 or E22) of the nodes on the face seen by the
camera (largest Z), to find the notch roots. For ABAQUS this file is written by "AA6061-T6 FE
Elastic Reference V12102026.py". This code writes the same file from the result of any other FE
code, so the analysis does not depend on ABAQUS.

What it reads: a result file with the nodes of the model and two nodal fields, the displacement
(3 components) and the strain tensor (9 components, row by row, or 6 in the order xx, yy, zz,
xy, yz, xz):
  - XDMF + HDF5 (the output of FEniCSx, for example "AA6061-T6 FE Elastic Reference FEniCS
    V12102026.py"), read directly with h5py;
  - any other format that meshio reads (VTU, VTK, Exodus, ...), if meshio is installed.
The strain must be the tensor strain (FEniCSx: sym(grad u)); the shear is written as
ENGINEERING shear (E12 = 2 eps12), as ABAQUS writes it. Optional fields with the number of
elements per node and the scatter of the strain are written as nElem and the _sd columns.

Nodes at the same position (copies of a node, from collapsed elements or from the way the FE
code stores the mesh) are written once, with the mean of their values.

This code runs in Anaconda (numpy, pandas, h5py).

This code is divided as follows:
    CONFIG      input file, field names, output file
    Section 1   nodes and fields
    Section 2   reference CSV

-Rodrigo Manzano, 12/12/2026
"""

import os
import xml.etree.ElementTree as ElementTree
import numpy as np
import pandas as pd


# CONFIG
"folder of the FE files of the package (Experimental/data/FE)"
FE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Experimental', 'data', 'FE')
"FE result file (.xdmf, or any format meshio reads)"
INPUT_FILE = os.path.join(FE_DIR, 'Reference_Elastic_02122026_FEniCS.xdmf')
"names of the fields in the file (None for the optional ones if the file does not have them)"
DISPLACEMENT_FIELD = 'Displacement'
STRAIN_FIELD = 'Strain'
SCATTER_FIELD = 'Strain scatter'
COUNT_FIELD = 'Elements per node'
"reference CSV written (to use it, set FE_CSV in the CONFIG of the analysis codes to this file)"
OUTPUT_FILE = os.path.join(FE_DIR, 'Reference_Elastic_02122026_FEniCS_Disp.csv')
"nodes closer than this [mm] are the same node"
MERGE_TOLERANCE = 1e-6


# %% Section 1 — nodes and fields
"""
XDMF: the XML file names the HDF5 datasets of the geometry and of every field (Attribute with
Center="Node"). Other formats: meshio gives the points and the point data.
"""
def read_xdmf(path):
    folder = os.path.dirname(os.path.abspath(path))
    import h5py
    root = ElementTree.parse(path).getroot()

    def dataset(data_item):
        file_name, dataset_path = data_item.text.strip().split(':', 1)
        with h5py.File(os.path.join(folder, file_name), 'r') as h5:
            return np.array(h5[dataset_path])

    geometry = dataset(root.find('.//Geometry/DataItem'))
    fields = {}
    for attribute in root.iter('Attribute'):
        if attribute.get('Center') == 'Node':
            fields[attribute.get('Name')] = dataset(attribute.find('DataItem'))
    return geometry, fields


def read_other(path):
    import meshio
    result = meshio.read(path)
    return result.points, dict(result.point_data)


if INPUT_FILE.lower().endswith('.xdmf'):
    node_xyz, fields = read_xdmf(INPUT_FILE)
else:
    node_xyz, fields = read_other(INPUT_FILE)
for name in (DISPLACEMENT_FIELD, STRAIN_FIELD):
    assert name in fields, f"field '{name}' not in the file; the nodal fields are {sorted(fields)}"
print(f"1  {len(node_xyz)} nodes | fields: {', '.join(sorted(fields))}")


"strain tensor of every node, from 9 (row by row) or 6 (xx, yy, zz, xy, yz, xz) components"
def as_tensor(values):
    values = np.asarray(values, float).reshape(len(values), -1)
    if values.shape[1] == 9:
        return values.reshape(-1, 3, 3)
    assert values.shape[1] == 6, "a strain field needs 9 or 6 components"
    xx, yy, zz, xy, yz, xz = values.T
    return np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1),
                     np.stack([xz, yz, zz], -1)], -2)


displacement = np.asarray(fields[DISPLACEMENT_FIELD], float).reshape(len(node_xyz), -1)[:, :3]
strain = as_tensor(fields[STRAIN_FIELD])
scatter = as_tensor(fields[SCATTER_FIELD]) if SCATTER_FIELD in fields else None
count = np.asarray(fields[COUNT_FIELD], float).ravel() if COUNT_FIELD in fields else None


# %% Section 2 — reference CSV
"""
Nodes at the same position are merged (mean of their values). The columns and the shear
convention are those of the ABAQUS reference file.
"""
position_key = np.round(node_xyz / MERGE_TOLERANCE).astype(np.int64)
unique_key, node_point = np.unique(position_key, axis=0, return_inverse=True)
node_point = node_point.ravel()
n_points = len(unique_key)
copies = np.bincount(node_point, minlength=n_points)


def merged(values):
    values = np.asarray(values, float).reshape(len(node_point), -1)
    total = np.zeros((n_points, values.shape[1]))
    np.add.at(total, node_point, values)
    return total / copies[:, None]


point_xyz = merged(node_xyz)
point_u = merged(displacement)
point_strain = merged(strain.reshape(-1, 9)).reshape(-1, 3, 3)
table = pd.DataFrame({'NodeLabel': np.arange(1, n_points + 1),
                      'X': point_xyz[:, 0], 'Y': point_xyz[:, 1], 'Z': point_xyz[:, 2],
                      'UX': point_u[:, 0], 'UY': point_u[:, 1], 'UZ': point_u[:, 2],
                      'E11': point_strain[:, 0, 0], 'E22': point_strain[:, 1, 1], 'E33': point_strain[:, 2, 2],
                      'E12': 2 * point_strain[:, 0, 1], 'E13': 2 * point_strain[:, 0, 2],
                      'E23': 2 * point_strain[:, 1, 2]})
if count is not None:
    table['nElem'] = np.rint(merged(count)[:, 0]).astype(int)
if scatter is not None:
    point_scatter = merged(scatter.reshape(-1, 9)).reshape(-1, 3, 3)
    table['E11_sd'] = point_scatter[:, 0, 0]
    table['E22_sd'] = point_scatter[:, 1, 1]
    table['E12_sd'] = 2 * point_scatter[:, 0, 1]
table.to_csv(OUTPUT_FILE, index=False)

face = np.abs(table['Z'] - table['Z'].max()) < 1e-4
print(f"2  {n_points} nodes written ({len(node_xyz) - n_points} copies merged), {face.sum()} on the face "
      f"seen by the camera | largest E11 there {table.loc[face, 'E11'].max():.5f} | {OUTPUT_FILE}")
