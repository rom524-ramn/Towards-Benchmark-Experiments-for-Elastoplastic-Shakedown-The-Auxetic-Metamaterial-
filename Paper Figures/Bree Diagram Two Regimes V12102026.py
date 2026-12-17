# -*- coding: utf-8 -*-
"""
Bree diagram of the auxetic specimen, with the two-regime experimental classification

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to draw the Bree diagram of the paper. It brings together the results of the
other three folders, and does not solve anything:
    the numerical shakedown bound, elastic limit and collapse load (folder 'Numerical')
    the theoretical shakedown bound and elastic limit (folder 'Theoretical')
    the load and the verdict of the shakedown criterion of every test (folder 'Experimental')
    the experimental collapse load (CONFIG)
Every test is drawn as shakedown or no shakedown, from the shakedown criterion (the entry
'shakedown' of its results file). A test whose verdict changes with the gauge radius is
outlined in red. Run the codes of those folders first.

You need the following files, from the folders next to this one:
    Numerical/results/<NAME> sweep.npz            the numerical shakedown boundary
    Theoretical/results/<NAME>.json               the theoretical bounds
    Experimental/results/<SPECIMEN>.json          one per test
The code runs on Python 3.8 or later and needs numpy and matplotlib. The figure is saved in
the folder 'figures' next to this script:
    figures/bree_slotted_2regime.svg (and .png, .pdf)

This code is divided as follows:
    CONFIG      what to draw
    Section 0   settings
    Section 1   results of the other folders
    Section 2   shakedown bounds
    Section 3   figure

Notation:
    FM      mean force;  FAMP  force range, Fmax - Fmin
    F_EL    elastic limit;  F_PL  limit (collapse) load
    SD, NSD   shakedown, no shakedown (strain-accumulation rate below / above the limit)

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, json, glob
import numpy as np
import matplotlib.pyplot as plt


# CONFIG - This is what you change to draw another specimen or other tests.
"name of the specimen in the Numerical and Theoretical results"
NAME = 'Auxetic AA6061-T6'
"tests drawn (None: every JSON in Experimental/results)"
TESTS = None
"N, collapse load measured in the test (None: not drawn)"
F_COLLAPSE_EXP = 2150.0
"draw the theoretical bounds"
SHOW_THEORY = True


# %% Section 0 — settings
"False: the figure is only saved"
SHOW_FIGURES = True
"font sizes of the axis labels, tick labels, legend and specimen names"
FS_AXES, FS_TICKS, FS_LEGEND, FS_POINTS = 22, 19, 12, 15
plt.rcParams.update({'font.size': FS_TICKS, 'axes.labelsize': FS_AXES, 'xtick.labelsize': FS_TICKS,
                     'ytick.labelsize': FS_TICKS, 'legend.fontsize': FS_LEGEND})
"colours of the two verdicts"
C_SD, C_NSD = '#1f6fb4', '#d1495b'
"N, boundary points closer than this in FAMP are taken as the same (the vertical branch)"
MERGE_TOL = 0.5
"the results are read from the folders next to this one, and the figure is saved in 'figures'"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.join(SCRIPT_DIR, '..')
SWEEP_FILE = os.path.join(PACKAGE_DIR, 'Numerical', 'results', f'{NAME} sweep.npz')
THEORY_FILE = os.path.join(PACKAGE_DIR, 'Theoretical', 'results', f'{NAME}.json')
EXPERIMENTAL_DIR = os.path.join(PACKAGE_DIR, 'Experimental', 'results')
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# %% Section 1 — results of the other folders
print("RESULTS OF THE OTHER FOLDERS")
sweep = np.load(SWEEP_FILE)
FAMP_bound, FM_bound = sweep['FAMP'], sweep['FM']
F_EL, F_COLLAPSE, sigma_Y = float(sweep['F_EL']), float(sweep['F_PL']), float(sweep['sigma_Y'])
print(f"  numerical: {len(FAMP_bound)} boundary points ({int(sweep['M'])} modes), F_EL = {F_EL:.1f} N, "
      f"F_PL = {F_COLLAPSE:.1f} N, sigma_Y = {sigma_Y:.2f} MPa")

theory = None
if SHOW_THEORY:
    with open(THEORY_FILE) as fh:
        theory_results = json.load(fh)
    "the theoretical bound with the upper constraint factor (lambda = 2 / sqrt(3))"
    theory = dict(model=theory_results['model'], F_EL=theory_results['elastic_limit']['F_EL'],
                  F_PL=theory_results['limit_load']['F_PL_upper'], lam=theory_results['limit_load']['lambda_up'])
    print(f"  theoretical ({theory['model']}, lambda {theory['lam']:.3f}): F_EL = {theory['F_EL']:.1f} N, "
          f"F_PL = {theory['F_PL']:.1f} N")

"tests: name, FM, FAMP, verdict (SD or NSD) and whether it depends on the gauge radius"
test_points = []
for results_file in sorted(glob.glob(os.path.join(EXPERIMENTAL_DIR, '*.json'))):
    with open(results_file) as fh:
        test = json.load(fh)
    if TESTS is None or test['specimen'] in TESTS:
        criterion = test['shakedown']
        verdict = 'SD' if criterion['shakedown'] else 'NSD'
        test_points.append((test['specimen'], test['FM'], test['FAMP'], verdict, bool(criterion['radius_dependent'])))
print(f"  experimental: {len(test_points)} tests")
for name, FM, FAMP, verdict, radius_dependent in test_points:
    print(f"    {name}: FM = {FM:.0f} N, FAMP = {FAMP:.0f} N, {verdict}"
          + ("  (depends on the gauge radius)" if radius_dependent else ""))


# %% Section 2 — shakedown bounds
"""
The two branches of the bounds:
    limit load branch:   Fmax = FM + FAMP / 2 <= F_PL   (sloped line in the diagram)
    force range branch:  FAMP = Fmax - Fmin <= 2 F_EL   (vertical line)
"""
Fmax_bound = FM_bound + FAMP_bound / 2
on_vertical_branch = FAMP_bound >= FAMP_bound.max() - MERGE_TOL
on_sloped_branch = ~on_vertical_branch
"corner: the first point that reaches the vertical branch"
corner = int(np.argmax(on_vertical_branch))
print("\nSHAKEDOWN BOUNDS")
if theory is not None:
    print(f"  theoretical: Fmax <= F_PL = {theory['F_PL']:7.1f} N,  FAMP <= 2 F_EL = {2 * theory['F_EL']:7.1f} N")
print(f"  numerical: sloped branch Fmax {Fmax_bound[on_sloped_branch].min():.1f} to "
      f"{Fmax_bound[on_sloped_branch].max():.1f} N ({on_sloped_branch.sum()} points), vertical branch FAMP "
      f"{FAMP_bound[on_vertical_branch].min():.1f} to {FAMP_bound[on_vertical_branch].max():.1f} N "
      f"({on_vertical_branch.sum()} points; 2 F_EL = {2 * F_EL:.1f} N)")
print(f"  corner: FAMP = {FAMP_bound[corner]:.1f} N, FM = {FM_bound[corner]:.1f} N, Fmax = {Fmax_bound[corner]:.1f} N")


"the two-branch bound, cut at Fmin = 0 (FM = FAMP / 2)"
def bound_line(F_el, F_pl):
    if F_pl - F_el >= F_el:
        return [0, 2 * F_el, 2 * F_el], [F_pl, F_pl - F_el, F_el]
    return [0, F_pl], [F_pl, F_pl / 2]


"a line of constant Fmax on the tension side: from (0, Fmax) to Fmin = 0 at (Fmax, Fmax / 2)"
def constant_fmax(Fmax):
    return [0.0, Fmax], [Fmax, Fmax / 2]


"the numerical boundary as FM(FAMP): on the vertical branch, only the highest point is kept"
order = np.argsort(FAMP_bound, kind='stable')
merged_FAMP, merged_FM = [FAMP_bound[order[0]]], [FM_bound[order[0]]]
for x_value, y_value in zip(FAMP_bound[order[1:]], FM_bound[order[1:]]):
    if x_value - merged_FAMP[-1] < MERGE_TOL:
        merged_FAMP[-1], merged_FM[-1] = max(merged_FAMP[-1], x_value), max(merged_FM[-1], y_value)
    else:
        merged_FAMP.append(x_value)
        merged_FM.append(y_value)
merged_FAMP, merged_FM = np.array(merged_FAMP), np.array(merged_FM)


# %% Section 3 — figure
"""
Regions: collapse (above the larger collapse load), compressive (Fmin < 0), elastic (up to the
larger elastic limit) and shakedown (up to the larger of the numerical and theoretical bounds).
"""
F_top_collapse = max(F_COLLAPSE, F_COLLAPSE_EXP or 0.0)
x_max = max([F_top_collapse * 1.12] + [point[2] * 1.08 for point in test_points])
y_max = max([F_top_collapse] + [point[1] for point in test_points]) * 1.08
fig, ax = plt.subplots(figsize=(11, 9))
force_range = np.linspace(0.0, x_max, 400)

"collapse and compressive regions; numerical (dashed) and experimental (solid) collapse loads"
ax.fill_between(force_range, F_top_collapse - force_range / 2, y_max, color='grey', alpha=0.13, lw=0,
                label='Inadmissible')
ax.fill_between(force_range, 0, force_range / 2, color='black', alpha=0.22, lw=0, label='Compressive ($F_{min}$ < 0)')
ax.plot(*constant_fmax(F_COLLAPSE), '--', color='black', lw=1.8, zorder=4, label='Numerical Collapse Load')
if F_COLLAPSE_EXP:
    ax.plot(*constant_fmax(F_COLLAPSE_EXP), '-', color='black', lw=1.8, zorder=4, label='Experimental Fracture')

"elastic region up to the larger of the numerical and theoretical elastic limits"
elastic_top = max(F_EL, theory['F_EL'] if theory is not None else 0.0)
elastic_range = np.linspace(0.0, elastic_top, 50)
ax.fill_between(elastic_range, elastic_range / 2, elastic_top - elastic_range / 2, color='#2a78d6', alpha=0.18, lw=0,
                label='Elastic domain')
ax.plot(*constant_fmax(F_EL), '--', color='#0b3d91', lw=2.0, zorder=5, label='Numerical Elastic Limit')
if theory is not None:
    ax.plot(*constant_fmax(theory['F_EL']), '--', color='#5aa9e6', lw=2.0, dashes=(3, 2), zorder=5,
            label='Theoretical Elastic Limit')

"shakedown region from the elastic region up to the larger of the numerical and theoretical bounds"
region_ends = [merged_FAMP[-1]]
if theory is not None:
    theory_end = min(2 * theory['F_EL'], theory['F_PL'])
    region_ends.append(theory_end)
x_grid = np.unique(np.concatenate([np.linspace(0, max(region_ends), 600), merged_FAMP, region_ends,
                                   np.array(region_ends) + 1e-6]))
x_grid = x_grid[x_grid <= max(region_ends)]
upper = np.where(x_grid <= merged_FAMP[-1], np.interp(x_grid, merged_FAMP, merged_FM), np.nan)
if theory is not None:
    upper = np.fmax(upper, np.where(x_grid <= theory_end, theory['F_PL'] - x_grid / 2, np.nan))
lower = np.maximum(x_grid / 2, elastic_top - x_grid / 2)
ax.fill(np.r_[x_grid, x_grid[::-1]], np.r_[upper, lower[::-1]], color='#5cc45c', alpha=0.22, lw=0,
        label='Shakedown domain')
ax.plot(FAMP_bound, FM_bound, '--', color='#006400', lw=2.6, zorder=5, label='Numerical Shakedown Bound')
ax.plot(FAMP_bound, FM_bound, 'o', ms=3.5, color='#006400', zorder=5)
if theory is not None:
    x_line, y_line = bound_line(theory['F_EL'], theory['F_PL'])
    ax.plot(x_line, y_line, '--', color='#5cc45c', lw=2.4, zorder=4, label='Theoretical Shakedown Bound')

"tests, coloured by verdict; a verdict that depends on the gauge radius is outlined in red"
verdict_label = {'SD': 'Shakedown', 'NSD': 'No shakedown'}
"the shakedown tests are drawn first, so the legend lists them first"
test_points.sort(key=lambda point: (point[3] != 'SD', point[4]))
labels_used = set()
for name, FM, FAMP, verdict, radius_dependent in test_points:
    label = verdict_label[verdict] + (' (depends on gauge radius)' if radius_dependent else '')
    if label in labels_used:
        label = None
    labels_used.add(label)
    edge_colour, edge_width = (C_NSD, 2.6) if radius_dependent else ('white', 1.2)
    ax.scatter(FAMP, FM, s=130, marker='o', color=C_SD if verdict == 'SD' else C_NSD,
               edgecolor=edge_colour, lw=edge_width, zorder=7, label=label)
    ax.annotate(name, (FAMP, FM), xytext=(9, 7), textcoords='offset points', fontsize=FS_POINTS, zorder=9,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=.75))

ax.set(xlim=(0, x_max), ylim=(0, y_max), xlabel=r'$F_{amp} = F_{max} - F_{min}$ [N]', ylabel=r'$F_{mean}$ [N]')
ax.grid(True, alpha=0.3)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
ax.legend(loc='upper right', ncol=1, frameon=True, framealpha=0.95, fontsize=FS_LEGEND)
fig.tight_layout()
figure_file = os.path.join(FIG_DIR, 'bree_slotted_2regime')
for extension in ('png', 'pdf', 'svg'):
    fig.savefig(f"{figure_file}.{extension}", dpi=150)
print(f"\nfigure saved: {figure_file}.svg (and .png, .pdf)")
if SHOW_FIGURES:
    plt.show()
else:
    plt.close(fig)
