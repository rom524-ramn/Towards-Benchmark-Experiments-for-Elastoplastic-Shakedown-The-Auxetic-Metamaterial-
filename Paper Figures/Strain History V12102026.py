# -*- coding: utf-8 -*-
"""
Peak strain history of two tests at both notch roots

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to draw the peak strain history figure of the paper: the mean equivalent
strain of the virtual strain gauge at the peak of every cycle, at both notch roots, for two
tests side by side. The fitting window of the shakedown criterion (the last cycles of the test)
is shaded, and the fitted line and its rate are drawn on it. It does not compute anything new:
everything comes from the results files of the folder 'Experimental'.

You need the following files, from the folder next to this one:
    Experimental/results/<SPECIMEN>.json          one per test drawn
The code runs on Python 3.8 or later and needs numpy and matplotlib. The figure is saved in
the folder 'figures' next to this script:
    figures/strain_history_<TESTS>.svg (and .png, .pdf)

This code is divided as follows:
    CONFIG      which tests to draw
    Section 0   settings
    Section 1   results of the tests
    Section 2   figure

Notation:
    side 1, side 2   the two notch roots (critical locations s = 1, 2)
    rate             strain accumulation rate over the window, per cycle

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, json
import numpy as np
import matplotlib.pyplot as plt


# CONFIG - This is what you change to draw other tests.
"tests drawn, one panel each, from left to right"
TESTS = ['#2A', '#2B']


# %% Section 0 — settings
"False: the figure is only saved"
SHOW_FIGURES = True
"font sizes of the axis labels, tick labels, legend and panel titles"
FS_AXES, FS_TICKS, FS_LEGEND, FS_TITLE = 20, 17, 14, 18
plt.rcParams.update({'font.size': FS_TICKS, 'axes.labelsize': FS_AXES, 'xtick.labelsize': FS_TICKS,
                     'ytick.labelsize': FS_TICKS, 'legend.fontsize': FS_LEGEND})
"colours of the two notch roots, of the fitted lines and of the window"
C_SIDE = ('#1f6fb4', '#e08a1e')
C_FIT, C_WINDOW = '#0b0b0b', '#e4e3df'
"the results are read from 'Experimental/results', and the figure is saved in 'figures'"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTAL_DIR = os.path.join(SCRIPT_DIR, '..', 'Experimental', 'results')
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# %% Section 1 — results of the tests
"""
For every test: the cycle numbers, the peak gauge strain of both sides, the fitting window, and
the rate and standard error of both sides. The fitted line is drawn through the mean of the
window with the slope of the results file, and its mean is checked against the data.
"""
print("RESULTS OF THE TESTS")
tests = []
for name in TESTS:
    with open(os.path.join(EXPERIMENTAL_DIR, f'{name}.json')) as fh:
        results = json.load(fh)
    cycles = np.asarray(results['peaks']['cycle'], dtype=float)
    peak_strain = [np.asarray(results['peaks'][key], dtype=float) for key in ('eq1', 'eq2')]
    first_cycle, last_cycle = results['window']
    in_window = (cycles >= first_cycle) & (cycles <= last_cycle)
    sides = results['shakedown']['sides']
    "check: the slope fitted here must give the rate of the results file"
    for side_number, strain in enumerate(peak_strain):
        slope = np.polyfit(cycles[in_window], strain[in_window], 1)[0]
        print(f"  {name} side {side_number + 1}: rate {sides[side_number]['rate']:.3e} "
              f"(refitted {slope:.3e}), first peak {strain[0] * 100:.2f} %, last {strain[-1] * 100:.2f} %")
    tests.append(dict(name=name, FM=results['FM'], FAMP=results['FAMP'], cycles=cycles, strain=peak_strain,
                      window=(first_cycle, last_cycle), in_window=in_window, sides=sides,
                      verdict='shakedown' if results['shakedown']['shakedown'] else 'no shakedown'))


# %% Section 2 — figure
"""
One panel per test: the peak strain of both sides (in %) against the cycle number, the shaded
window and the fitted lines. Each panel has its own strain axis, since the strain levels differ.
"""
"the loads and rates go in the caption and the table; the panels only carry the test and its verdict"
fig, axes = plt.subplots(1, len(tests), figsize=(6.2 * len(tests), 4.6))
axes = np.atleast_1d(axes)
for panel_number, (ax, test) in enumerate(zip(axes, tests)):
    ax.axvspan(*test['window'], color=C_WINDOW, alpha=0.8, lw=0, label='Fitting window')
    for side_number, strain in enumerate(test['strain']):
        rate = test['sides'][side_number]['rate']
        ax.plot(test['cycles'], strain * 100, 'o', ms=3.2, color=C_SIDE[side_number], label=f"Side {side_number + 1}")
        window_cycles = test['cycles'][test['in_window']]
        window_mean = strain[test['in_window']].mean()
        fitted = window_mean + rate * (window_cycles - window_cycles.mean())
        ax.plot(window_cycles, fitted * 100, '-', color=C_FIT, lw=1.8, zorder=5,
                label='Fitted rate' if side_number == 0 else None)
    ax.set_title(f"{'abcdefgh'[panel_number]}) {test['name']}: {test['verdict']}", fontsize=FS_TITLE)
    ax.set_xlabel('Cycle $N$')
    ax.set_xlim(0, test['cycles'].max() + 3)
    ax.grid(True, alpha=0.3)
    for edge in ('top', 'right'):
        ax.spines[edge].set_visible(False)
axes[0].set_ylabel(r'Peak gauge strain $\bar{\varepsilon}_s$ [%]')
"one legend for both panels, under them"
handles, labels = axes[0].get_legend_handles_labels()
order = [labels.index(label) for label in ('Side 1', 'Side 2', 'Fitted rate', 'Fitting window')]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='lower center', ncol=4,
           frameon=False, markerscale=2.0, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.09, 1, 1))
figure_file = os.path.join(FIG_DIR, 'strain_history_' + '_'.join(name.strip('#') for name in TESTS))
for extension in ('png', 'pdf', 'svg'):
    fig.savefig(f"{figure_file}.{extension}", dpi=150)
print(f"\nfigure saved: {figure_file}.svg (and .png, .pdf)")
if SHOW_FIGURES:
    plt.show()
else:
    plt.close(fig)
