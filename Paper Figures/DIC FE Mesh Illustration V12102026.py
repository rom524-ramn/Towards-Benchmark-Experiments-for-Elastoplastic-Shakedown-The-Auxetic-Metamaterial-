# -*- coding: utf-8 -*-
"""
DIC and FE mesh illustration

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to draw the figure of the FE mesh of the auxetic AA6061-T6 specimen and of the
DIC mesh registered to it, for the paper:
    (a) the whole FE model, one face (C3D20 element outlines), with the DIC region outlined
    (b) a zoom on the DIC region: the FE elements (grey) with the DIC triangles (red) on top.
        Every DIC node is an FE surface node.

You need the following files, from the folder 'Experimental' next to this one:
    Experimental/data/FE/Reference_Elastic_02122026.inp      the FE model (shared by every test)
    Experimental/data/#6A/<...>_mesh_nodes.csv, _mesh_elements.csv
                                                             the DIC mesh (the same for every test)
The code runs on Python 3.8 or later and needs numpy, pandas and matplotlib. The figure is
saved in the folder 'figures' next to this script:
    figures/DIC_FE_Mesh_Illustration.svg (and .png, .pdf)

This code is divided as follows:
    CONFIG      input files
    Section 0   settings
    Section 1   FE mesh
    Section 2   DIC mesh
    Section 3   figure

Notation:
    X is the load axis and Y the transverse axis. Units: mm.

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D


# CONFIG - This is what you change to use another model or mesh.
"FE model, in Experimental/data/FE"
FE_INP_NAME = 'Reference_Elastic_02122026.inp'
"specimen whose DIC mesh is drawn, and the names of its mesh files in Experimental/data/<SPECIMEN>"
SPECIMEN = '#6A'
DIC_NODES_NAME = '#6A AA6061 T6 Fm=1200 Fa=800_mesh_nodes.csv'
DIC_ELEMENTS_NAME = '#6A AA6061 T6 Fm=1200 Fa=800_mesh_elements.csv'


# %% Section 0 — settings
"False: the figure is only saved"
SHOW_FIGURES = True
"colours of the FE mesh, of the DIC mesh and of the region box"
C_FE, C_DIC = '#9a9a9a', '#c0392b'
"the data is read from the folder 'Experimental', and the figure is saved in 'figures', next to this script"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTAL_DATA = os.path.join(SCRIPT_DIR, '..', 'Experimental', 'data')
FE_INP = os.path.join(EXPERIMENTAL_DATA, 'FE', FE_INP_NAME)
DIC_NODES = os.path.join(EXPERIMENTAL_DATA, SPECIMEN, DIC_NODES_NAME)
DIC_ELEMENTS = os.path.join(EXPERIMENTAL_DATA, SPECIMEN, DIC_ELEMENTS_NAME)
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# %% Section 1 — FE mesh
"""
The nodes and the C3D20 elements of the part are read from the input file. Of every element,
the face on the top surface (Z = largest Z) is kept: corners 1-4 and 5-8 of a C3D20 element
are its two end faces.
"""
nodes, elements, block, numbers = {}, [], None, []
with open(FE_INP) as fh:
    for line in fh:
        text = line.strip()
        if text.startswith('*'):
            if text.lower().startswith('*end part'):
                break
            if text.lower() == '*node':
                block = 'node'
            elif text.lower().startswith('*element'):
                block = 'element'
            else:
                block = None
            continue
        if block == 'node':
            values = text.split(',')
            nodes[int(values[0])] = (float(values[1]), float(values[2]), float(values[3]))
        elif block == 'element':
            "an element is its label and 20 nodes, and may span two lines"
            numbers += [int(value) for value in text.rstrip(',').split(',') if value.strip()]
            if len(numbers) >= 21:
                elements.append(numbers[1:21])
                numbers = []
node_labels = np.array(sorted(nodes))
node_xyz = np.array([nodes[label] for label in node_labels])
index_of = {label: i for i, label in enumerate(node_labels)}
z_top = node_xyz[:, 2].max()
top_faces = []
for element in elements:
    for face in (element[0:4], element[4:8]):
        corners = node_xyz[[index_of[label] for label in face]]
        if np.all(np.abs(corners[:, 2] - z_top) < 1e-6):
            top_faces.append(corners[:, :2])
top_faces = np.array(top_faces)
print(f"FE: {len(node_labels)} nodes, {len(elements)} C3D20 elements, {len(top_faces)} faces on Z = {z_top:g}")


# %% Section 2 — DIC mesh
"""
The DIC nodes and triangles, with the node positions in the FE coordinates. The DIC region is
the bounding box of the nodes.
"""
dic_nodes = pd.read_csv(DIC_NODES, sep=';')
dic_nodes.columns = [column.strip().replace(' ', '') for column in dic_nodes.columns]
dic_elements = pd.read_csv(DIC_ELEMENTS, sep=';')
dic_elements.columns = [column.strip().replace(' ', '') for column in dic_elements.columns]
node_position = dic_nodes.drop_duplicates('OriginalNodeNumber').set_index('OriginalNodeNumber')[['PosX', 'PosY']]
triangles = np.stack([node_position.loc[dic_elements[f'OriginalNode{k}']].values for k in (1, 2, 3)], axis=1)
x0, x1 = node_position.PosX.min(), node_position.PosX.max()
y0, y1 = node_position.PosY.min(), node_position.PosY.max()
print(f"DIC: {len(node_position)} nodes, {len(triangles)} triangles, X {x0:.1f}-{x1:.1f}, Y {y0:.1f}-{y1:.1f} mm")


# %% Section 3 — figure
"""
Panel (a): the FE model with the DIC region and the load arrows. Panel (b): the zoom on the
DIC region. Dashed lines join the box in (a) to panel (b).
"""
fig = plt.figure(figsize=(12, 5.6))
grid_spec = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.12)
panel_a, panel_b = fig.add_subplot(grid_spec[0]), fig.add_subplot(grid_spec[1])

panel_a.add_collection(PolyCollection(top_faces, facecolors='#f2f2f2', edgecolors=C_FE, linewidths=0.25))
panel_a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=C_DIC, lw=1.6, zorder=5))
panel_a.set_title('(a) FE model', fontsize=12, loc='left')

"panel (b): the FE faces near the DIC region, and the DIC triangles on top"
margin = 1.0
near_region = np.all((top_faces[:, :, 0] > x0 - 3) & (top_faces[:, :, 0] < x1 + 3) &
                     (top_faces[:, :, 1] > y0 - 3) & (top_faces[:, :, 1] < y1 + 3), axis=1)
panel_b.add_collection(PolyCollection(top_faces[near_region], facecolors='#f2f2f2', edgecolors=C_FE, linewidths=0.5))
panel_b.add_collection(PolyCollection(triangles, facecolors='none', edgecolors=C_DIC, linewidths=0.55, zorder=4))
panel_b.set_xlim(x0 - margin, x1 + margin)
panel_b.set_ylim(y0 - margin, y1 + margin)
panel_b.set_title('(b) DIC mesh on the FE mesh', fontsize=12, loc='left')

for ax in (panel_a, panel_b):
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

"lines from the box in (a) to panel (b)"
for (xa, ya), (xb, yb) in (((x1, y1), (0, 1)), ((x1, y0), (0, 0))):
    fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA=panel_a.transData, coordsB=panel_b.transAxes,
                                   color=C_DIC, lw=0.8, ls='--'))

"legend of panel (b)"
panel_b.legend([Line2D([], [], color=C_FE, lw=1.2), Line2D([], [], color=C_DIC, lw=1.2)],
               ['FE mesh (C3D20, surface)', 'DIC mesh (T3)'], loc='upper center',
               bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=10)

"load arrows at both ends of the model"
x_min, x_max = node_xyz[:, 0].min(), node_xyz[:, 0].max()
y_min, y_max = node_xyz[:, 1].min(), node_xyz[:, 1].max()
y_middle = 0.5 * (y_min + y_max)
for x_start, length in ((x_min - 1.5, -9), (x_max + 1.5, 9)):
    panel_a.annotate('', xy=(x_start + length, y_middle), xytext=(x_start, y_middle), annotation_clip=False,
                     arrowprops=dict(arrowstyle='-|>', lw=1.6, color='black', mutation_scale=14))
panel_a.text(x_max + 11.5, y_middle, r'$F$', va='center', ha='left', fontsize=13)
panel_a.set_xlim(x_min - 12, x_max + 15)
panel_a.set_ylim(y_min - 8, y_max + 2)

"scale bars: 10 mm in (a), 2 mm in (b)"
for ax, length, (x_start, y_start), text_offset in ((panel_a, 10, (x_min, y_min - 4), 1.2),
                                                     (panel_b, 2, (x0, y0 - 0.6), 0.25)):
    ax.plot([x_start, x_start + length], [y_start, y_start], 'k-', lw=2, clip_on=False, solid_capstyle='butt')
    ax.text(x_start + length / 2, y_start - text_offset, f'{length} mm', ha='center', va='top', fontsize=9)

figure_file = os.path.join(FIG_DIR, 'DIC_FE_Mesh_Illustration')
for extension in ('png', 'pdf', 'svg'):
    fig.savefig(f"{figure_file}.{extension}", dpi=300, bbox_inches='tight')
print(f"figure saved: {figure_file}.svg (and .png, .pdf)")
if SHOW_FIGURES:
    plt.show()
else:
    plt.close(fig)
