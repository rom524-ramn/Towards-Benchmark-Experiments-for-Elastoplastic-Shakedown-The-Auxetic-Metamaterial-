# -*- coding: utf-8 -*-
"""
Numerical shakedown bounds of the slotted auxetic specimen

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to compute the shakedown domain of the specimen from the FE model, with the
static (Melan) theorem, and to draw it as a Bree diagram. It reads the basis written by
'AA6061-T6 Numerical Shakedown Basis V12102026.py': the elastic stress per unit force and the
residual-stress modes of an elastic-perfectly plastic FE job. For a cycle of the force between
FM - FA and FM + FA, the largest load factor lambda that still shakes down is found from

    max lambda   such that   || lambda F sigma_E + rho(alpha) ||_vm <= sigma_Y
                             at every Gauss point and for F = FM - FA and F = FM + FA,
    rho(alpha) = sum_k alpha_k mode_k   (the residual stress, a sum of the modes)

This is a second-order cone program, solved with Clarabel through cvxpy. Repeating it for
several ratios FA / FM gives the boundary of the shakedown domain.

Important: the sweep (21 ratios) takes about 18 minutes with 7 solves in parallel, and every
solve needs 2 to 3 GB of RAM. The sweep is saved, so with RUN_SWEEP = False the code only
reads it again and redraws the figures (seconds). If the saved sweep is missing, or was solved
with other inputs, it is solved again.

Observation: the code runs on Python 3.8 or later and needs numpy, matplotlib, cvxpy, clarabel
and joblib (pip install cvxpy clarabel joblib).

You need the following files, in the folder 'data' next to this script:
    <BASIS_NAME>    the basis (here shakedown_basis_slotted.npz)
The output goes to the folder 'results' next to this script:
    results/<NAME> sweep.npz and .csv           the shakedown boundary
    results/<NAME> numerical.json                all the numbers
    results/figures/<NAME> bounds <n>.png       one check figure per section

This code is divided as follows:
    CONFIG      the basis, the sweep and what to show on the diagram
    Section 0   settings (the same for every specimen)
    Section 1   basis and elastic limit
    Section 2   von Mises as a cone
    Section 3   shakedown sweep
    Section 4   Bree diagram and results file

Notation:
    FM      mean force;  FA  force amplitude, FAMP / 2;  FAMP  force range, Fmax - Fmin
    lambda  load factor: the cycle (FM, FA) = lambda (1, FA / FM) is on the shakedown boundary
    F_EL    elastic limit (first yield) of the FE model
    F_PL    FE limit (collapse) load, the largest force the elastic-perfectly plastic job carried
    K       number of residual modes
    Units: mm, MPa, N.

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, time, json
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# CONFIG - This is what you change from specimen to specimen.
"The rest of the blocks should look the same unless there is a problem specific to the specimen you are analysing."
"name of the specimen, used in the figure title and the file names"
NAME = 'Auxetic AA6061-T6'
"basis written by the basis code, in the folder 'data'"
BASIS_NAME = 'shakedown_basis_slotted.npz'

"MPa, yield stress (None: the value of the FE job, stored in the basis)"
SIGMA_Y = None
"largest number of residual modes used (None: all K modes of the basis)"
MAX_MODES = None
"ratios FA / FM of the sweep, from 0 (constant force) to 1 (Fmin = 0)"
AMPLITUDE_RATIOS = np.linspace(0.0, 1.0, 21)
"""
False: read the saved sweep and only redraw the figures.
True: solve the sweep again (needed after a change of the basis, SIGMA_Y, MAX_MODES or AMPLITUDE_RATIOS).
"""
RUN_SWEEP = False
"ratios solved in parallel (1: one after the other, about 50 minutes)"
N_JOBS = 7

"Optional data on the diagram (None or [] to leave it out)"
"tests, as (FM, FAMP)"
TEST_LOADS = []
"shade the region where Fmin < 0"
SHOW_COMPRESSIVE = True


# %% Section 0 — settings (the same for every specimen)
"False: the figures are only saved"
SHOW_FIGURES = True
"font size of the figures"
FONT_SIZE = 14
"Clarabel tolerances and largest number of iterations"
SOLVER_TOL = 1e-6
SOLVER_MAX_ITER = 500
"N, boundary points closer than this in FAMP are taken as the same (the vertical branch)"
MERGE_TOL = 0.5

"colours of the elastic, shakedown and not-shakedown regions"
C_EL, C_SD, C_NOT_SD = "#2a78d6", "#006400", "#eb6834"
"colours of the text, of secondary lines and of the grid"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

"the basis is read from 'data'; the results and figures are saved in 'results', next to this script"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASIS_FILE = os.path.join(SCRIPT_DIR, 'data', BASIS_NAME)
OUT_DIR = os.path.join(SCRIPT_DIR, 'results')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
SWEEP_FILE = os.path.join(OUT_DIR, f"{NAME} sweep.npz")
plt.rcParams.update({"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 3,
                     "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1})


"saves a check figure as results/figures/<NAME> bounds <number> <title>.png"
def save_figure(fig, number, title):
    fig.tight_layout()
    figure_file = os.path.join(FIG_DIR, f"{NAME} bounds {number} {title}.png")
    fig.savefig(figure_file, dpi=200)
    print(f"  figure saved: {figure_file}")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


"map of a value at every Gauss point, drawn at the element centroids"
def draw_map(ax, values, label, colour_map='viridis'):
    order = np.argsort(values)
    points = ax.scatter(gauss_point_xy[order, 0], gauss_point_xy[order, 1], c=values[order], s=1,
                        cmap=colour_map, rasterized=True)
    plt.colorbar(points, ax=ax, label=label, shrink=0.8)
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')


# %% Section 1 — basis and elastic limit
"""
The elastic stress per unit force, the residual modes, the element centroids and the FE data
are read from the basis. The elastic limit is the force at which the largest von Mises stress
of the elastic field reaches sigma_Y.
"""
print("BASIS AND ELASTIC LIMIT")
basis = np.load(BASIS_FILE)
unit_elastic_stress = basis['unit_elastic_stress']
modes = basis['modes']
singular_values = basis['singular_values']
gauss_point_xy = basis['gauss_point_xy']
K = int(basis['K'])
G = unit_elastic_stress.shape[0]
if MAX_MODES is not None and MAX_MODES < K:
    modes = modes[:MAX_MODES]
M = modes.shape[0]
sigma_Y = float(basis['sigma_Y']) if SIGMA_Y is None else float(SIGMA_Y)
F_PL = float(basis['F_collapse'])
young_modulus = float(basis['young_modulus'])

"von Mises as a norm: sigma_vm = || VM_MATRIX @ S ||, with S = [xx, yy, zz, xy, yz, xz]"
deviator = np.eye(3) - np.ones((3, 3)) / 3.0
VM_MATRIX = np.zeros((6, 6))
VM_MATRIX[0:3, 0:3] = np.sqrt(1.5) * deviator
VM_MATRIX[3, 3] = VM_MATRIX[4, 4] = VM_MATRIX[5, 5] = np.sqrt(3.0)
unit_von_mises = np.linalg.norm(unit_elastic_stress @ VM_MATRIX.T, axis=1)
F_EL = sigma_Y / unit_von_mises.max()

print(f"  {BASIS_NAME} (from {basis['odb_name']}): G = {G} Gauss points, {M} of K = {K} modes")
print(f"  FE job: E = {young_modulus:.0f} MPa, sigma_Y = {sigma_Y:.2f} MPa")
print(f"  F_EL = {F_EL:.1f} N (first yield),  F_PL = {F_PL:.1f} N (FE limit load)")

"check figure: von Mises stress at the elastic limit, and where the specimen yields first"
first_yield = np.argmax(unit_von_mises)
fig, ax = plt.subplots(figsize=(6, 10))
draw_map(ax, F_EL * unit_von_mises, 'von Mises at $F_{EL}$ [MPa]')
ax.plot(*gauss_point_xy[first_yield], 'r+', ms=16, mew=2, label='first yield')
ax.legend(loc='upper right')
ax.set_title(f'elastic field at $F_{{EL}}$ = {F_EL:.1f} N')
save_figure(fig, 1, 'elastic field')


# %% Section 2 — von Mises as a cone
"""
The von Mises stress is a quadratic form, sigma_vm^2 = S^T (VM^T VM) S. Only the stress
components that are not zero anywhere enter (plane stress: xx, yy and xy). With the Cholesky
factor C of the form, sigma_vm = || C S ||, so the yield condition at every Gauss point is a
cone of dimension 3 instead of 6.
"""
print("\nVON MISES AS A CONE")
components = np.flatnonzero(np.abs(unit_elastic_stress).max(0) + np.abs(modes).max((0, 1)) > 0)
cholesky_factor = np.linalg.cholesky((VM_MATRIX.T @ VM_MATRIX)[np.ix_(components, components)]).T
n_components = len(components)
print("  stress components used:", [['xx', 'yy', 'zz', 'xy', 'yz', 'xz'][c] for c in components],
      f"-> cone dimension {n_components}")

"elastic field and modes in the cone coordinates"
weighted_elastic = unit_elastic_stress[:, components] @ cholesky_factor.T
weighted_modes = np.einsum('kgc,dc->gdk', modes[:, :, components], cholesky_factor).reshape(G * n_components, M)

"the cone norm must give the von Mises stress"
cone_error = np.abs(np.linalg.norm(weighted_elastic, axis=1) - unit_von_mises).max() / unit_von_mises.max()
print(f"  check: cone norm against von Mises, largest relative difference {cone_error:.2e}")

"check figure: von Mises stress of the first residual mode"
mode_von_mises = np.linalg.norm(weighted_modes[:, 0].reshape(G, n_components), axis=1)
fig, ax = plt.subplots(figsize=(6, 10))
draw_map(ax, mode_von_mises / mode_von_mises.max(), 'von Mises / largest', 'magma')
ax.set_title('first residual mode')
save_figure(fig, 2, 'first residual mode')


# %% Section 3 — shakedown sweep
"""
For every ratio FA / FM, the largest lambda such that the cycle lambda (1 - FA/FM) to
lambda (1 + FA/FM) shakes down. The point on the boundary is FM = lambda, FAMP = 2 lambda FA/FM.
"""
"largest lambda with the cycle lambda (force_mean -/+ force_amplitude) inside the shakedown domain"
def solve_lambda(force_mean, force_amplitude):
    load_factor = cp.Variable(nonneg=True)
    alpha = cp.Variable(M)
    residual = cp.reshape(weighted_modes @ alpha, (G, n_components), order='C')
    constraints = [cp.norm(load_factor * force * weighted_elastic + residual, 2, axis=1) <= sigma_Y
                   for force in (force_mean - force_amplitude, force_mean + force_amplitude)]
    problem = cp.Problem(cp.Maximize(load_factor), constraints)
    problem.solve(solver=cp.CLARABEL, tol_gap_rel=SOLVER_TOL, tol_gap_abs=SOLVER_TOL, max_iter=SOLVER_MAX_ITER)
    return load_factor.value, problem.status


"one ratio of the sweep, with its solve time"
def solve_ratio(ratio):
    start = time.perf_counter()
    load_factor, status = solve_lambda(1.0, ratio)
    return ratio, load_factor, status, time.perf_counter() - start


print("\nSHAKEDOWN SWEEP")
"the saved sweep is used only if it was solved with the same inputs"
reason_to_solve = ''
if RUN_SWEEP:
    reason_to_solve = 'RUN_SWEEP = True'
elif not os.path.isfile(SWEEP_FILE):
    reason_to_solve = 'no saved sweep'
else:
    saved = np.load(SWEEP_FILE)
    same_ratios = all(np.any(np.isclose(saved['ratio'], ratio)) for ratio in AMPLITUDE_RATIOS)
    same_job = 'young_modulus' in saved.files and np.isclose(float(saved['young_modulus']), young_modulus)
    if (int(saved['M']) != M or not np.isclose(float(saved['sigma_Y']), sigma_Y) or not same_ratios
            or not np.isclose(float(saved['F_EL']), F_EL) or not same_job):
        reason_to_solve = 'the saved sweep was solved with other inputs'

if not reason_to_solve:
    ratio, FM_bound, FAMP_bound = saved['ratio'], saved['FM'], saved['FAMP']
    print(f"  read {SWEEP_FILE} ({len(ratio)} ratios, M = {M} modes); set RUN_SWEEP = True to solve it again")
else:
    print(f"  {reason_to_solve}: solving {len(AMPLITUDE_RATIOS)} ratios, {N_JOBS} in parallel "
          f"(about 18 minutes for 21 ratios, 7 at a time)", flush=True)
    rows = []
    sweep_start = time.perf_counter()
    if N_JOBS > 1:
        from joblib import Parallel, delayed
        solutions = Parallel(n_jobs=N_JOBS, return_as='generator')(delayed(solve_ratio)(r) for r in AMPLITUDE_RATIOS)
    else:
        solutions = (solve_ratio(r) for r in AMPLITUDE_RATIOS)
    for r, load_factor, status, solve_time in solutions:
        if status in ('optimal', 'optimal_inaccurate') and load_factor is not None:
            rows.append((r, load_factor, 2 * load_factor * r))
            print(f"  FA/FM = {r:.2f} -> FM = {load_factor:7.1f}  FAMP = {2 * load_factor * r:7.1f}  "
                  f"(Fmax = {load_factor * (1 + r):7.1f}, Fmin = {load_factor * (1 - r):7.1f})  [{solve_time:.0f} s]"
                  + ('' if status == 'optimal' else '  (inaccurate)'), flush=True)
        else:
            print(f"  FA/FM = {r:.2f} -> SKIPPED (status {status}) [{solve_time:.0f} s]", flush=True)
    print(f"  sweep time {time.perf_counter() - sweep_start:.0f} s")
    ratio, FM_bound, FAMP_bound = (np.array(column) for column in zip(*rows))
    np.savez(SWEEP_FILE, ratio=ratio, FM=FM_bound, FAMP=FAMP_bound, F_EL=F_EL, F_PL=F_PL, sigma_Y=sigma_Y, M=M,
             young_modulus=young_modulus)
    np.savetxt(SWEEP_FILE.replace('.npz', '.csv'),
               np.c_[ratio, FM_bound, FAMP_bound, FM_bound + FAMP_bound / 2, FM_bound - FAMP_bound / 2],
               delimiter=',', fmt='%.4f', comments='',
               header='FA/FM,FM [N],FAMP [N],Fmax [N],Fmin [N]')
    print(f"  sweep saved: {SWEEP_FILE} and .csv")

Fmax_bound = FM_bound + FAMP_bound / 2
"corner: the first boundary point on the vertical (FAMP = 2 F_EL) branch"
on_vertical_branch = FAMP_bound >= FAMP_bound.max() - MERGE_TOL
corner = int(np.argmax(on_vertical_branch))
print(f"  constant force (FA = 0): Fmax = {Fmax_bound[0]:.1f} N  (F_PL = {F_PL:.1f} N)")
print(f"  vertical branch: FAMP = {FAMP_bound[on_vertical_branch].min():.1f} to "
      f"{FAMP_bound[on_vertical_branch].max():.1f} N  (2 F_EL = {2 * F_EL:.1f} N)")
print(f"  corner: FAMP = {FAMP_bound[corner]:.1f} N, FM = {FM_bound[corner]:.1f} N, Fmax = {Fmax_bound[corner]:.1f} N")

"check figure: Fmax on the boundary against FA / FM, with the two branches F_PL and FAMP = 2 F_EL"
fig, ax = plt.subplots(figsize=(8, 5.5))
ratio_line = np.linspace(0.01, 1, 400)
ax.axhline(F_PL, color=INK2, ls='--', lw=1.4, label=f'$F_{{PL}}$ = {F_PL:.0f} N')
ax.plot(ratio_line, F_EL * (1 + ratio_line) / ratio_line, color=C_EL, ls='--', lw=1.4,
        label=r'$F_{amp} = 2F_{EL}$')
ax.plot(ratio, Fmax_bound, 'o-', ms=5, color=C_SD, label='shakedown boundary (Clarabel)')
ax.set_ylim(0, 1.15 * F_PL)
ax.set_xlabel('$F_A / F_M$')
ax.set_ylabel('$F_{max}$ on the boundary [N]')
ax.legend(loc='lower left')
ax.grid(True, color=GRID)
save_figure(fig, 3, 'sweep')


# %% Section 4 — Bree diagram and results file
"""
The diagram has the force range FAMP = Fmax - Fmin on x and the mean force FM on y. A line of
constant Fmax has slope -1/2. The regions are drawn only where Fmin >= 0; the region Fmin < 0
is shaded grey.
"""
F_top = max([F_PL] + [FM + FAMP / 2 for FM, FAMP in (TEST_LOADS or [])])
x_max, y_max = 2.1 * F_top, 1.12 * F_top
force_range = np.linspace(0, x_max, 2000)
"the line Fmin = 0; below it Fmin < 0"
zero_min = force_range / 2
base = zero_min if SHOW_COMPRESSIVE else np.zeros_like(force_range)
"mean force at Fmax = F_EL"
mean_elastic = np.clip(F_EL - force_range / 2, 0, None)

"the boundary as FM(FAMP): on the vertical branch, only the highest point is kept"
order = np.argsort(FAMP_bound, kind='stable')
merged_FAMP, merged_FM = [FAMP_bound[order[0]]], [FM_bound[order[0]]]
for x_value, y_value in zip(FAMP_bound[order[1:]], FM_bound[order[1:]]):
    if x_value - merged_FAMP[-1] < MERGE_TOL:
        merged_FAMP[-1], merged_FM[-1] = max(merged_FAMP[-1], x_value), max(merged_FM[-1], y_value)
    else:
        merged_FAMP.append(x_value)
        merged_FM.append(y_value)
below_range_branch = force_range <= merged_FAMP[-1]
mean_shakedown = np.interp(force_range, merged_FAMP, merged_FM)


"fills a region between two curves, only where Fmin >= 0; returns whether anything was drawn"
def fill_region(lower, upper, where, colour, alpha):
    lower = np.maximum(lower, base)
    drawn = where & (upper > lower)
    ax.fill_between(force_range, lower, upper, where=drawn, color=colour, alpha=alpha, lw=0, zorder=1)
    return bool(drawn.any())


"a line of constant Fmax, cut where it enters the region Fmin < 0"
def constant_fmax(value):
    return ([0, value], [value, value / 2]) if SHOW_COMPRESSIVE else ([0, 2 * value], [value, 0])


fig, ax = plt.subplots(figsize=(11, 9))
ax.set_facecolor("#fcfcfb")
"regions: elastic, shakedown, and not shakedown (above the boundary, and right of the vertical branch)"
not_shakedown_floor = np.where(below_range_branch, mean_shakedown, 0.0)
regions_drawn = [fill_region(np.zeros_like(force_range), mean_elastic, np.ones_like(force_range, bool), C_EL, 0.22),
                 fill_region(mean_elastic, mean_shakedown, below_range_branch, C_SD, 0.30),
                 fill_region(not_shakedown_floor, np.full_like(force_range, y_max),
                             np.ones_like(force_range, bool), C_NOT_SD, 0.15)]
if SHOW_COMPRESSIVE:
    ax.fill_between(force_range, 0, np.minimum(zero_min, y_max), facecolor="#8a8983", alpha=0.22, lw=0, zorder=2)
    ax.plot(force_range, zero_min, color="#8a8983", lw=1, zorder=2)

"elastic limit, shakedown boundary and limit load"
ax.plot(*constant_fmax(F_EL), color=C_EL, lw=1.5, ls="--", zorder=4, label="Elastic limit (FE)")
ax.plot(FAMP_bound, FM_bound, color=C_SD, lw=2.4, ls="--", marker='o', ms=4, zorder=6,
        label=f"Shakedown bound (FE + Clarabel, {M} modes)")
ax.plot(*constant_fmax(F_PL), color=INK2, lw=1.4, ls=(0, (1, 1)), zorder=4, label="Limit load (FE, EPP)")

"tests"
for number, (FM, FAMP) in enumerate(TEST_LOADS or []):
    ax.plot(FAMP, FM, marker="*", ms=14, color=INK, mec="#fcfcfb", mew=1.0, ls="none", zorder=7,
            label="Tests" if number == 0 else None)

"legend: the lines, then only the regions that appear"
region_patches = [Patch(fc=C_EL, alpha=0.35, label="Elastic"),
                  Patch(fc=C_SD, alpha=0.4, label="Shakedown"),
                  Patch(fc=C_NOT_SD, alpha=0.3, label="Not shakedown")]
region_patches = [patch for patch, drawn in zip(region_patches, regions_drawn) if drawn]
if SHOW_COMPRESSIVE:
    region_patches.append(Patch(fc="#8a8983", alpha=0.35, label=r"Compressive ($F_{min} < 0$)"))

ax.set_xlim(0, x_max)
ax.set_ylim(0, y_max)
ax.set_xlabel(r"$F_{amp} = F_{max} - F_{min}$ [N]")
ax.set_ylabel(r"$F_{mean}$ [N]")
ax.set_title(f"{NAME}: FE model ({basis['odb_name']}), $\\sigma_Y$ = {sigma_Y:g} MPa", fontsize=FONT_SIZE, color=INK)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles + region_patches, labels + [patch.get_label() for patch in region_patches],
          loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
save_figure(fig, 4, 'Bree diagram')

"all the numbers, in results/<NAME> numerical.json"
results = dict(name=NAME, basis=BASIS_NAME, odb=str(basis['odb_name']), young_modulus=young_modulus,
               sigma_Y=sigma_Y, gauss_points=G, modes_used=M, modes_in_basis=K,
               F_EL=F_EL, F_PL=F_PL, corner=dict(FAMP=float(FAMP_bound[corner]), FM=float(FM_bound[corner])),
               boundary=[dict(FA_over_FM=float(r), FM=float(fm), FAMP=float(famp), Fmax=float(fm + famp / 2),
                              Fmin=float(fm - famp / 2))
                         for r, fm, famp in zip(ratio, FM_bound, FAMP_bound)])
results_file = os.path.join(OUT_DIR, f"{NAME} numerical.json")
with open(results_file, 'w') as fh:
    json.dump(results, fh, indent=1)
print(f"\nresults written to {results_file}")
