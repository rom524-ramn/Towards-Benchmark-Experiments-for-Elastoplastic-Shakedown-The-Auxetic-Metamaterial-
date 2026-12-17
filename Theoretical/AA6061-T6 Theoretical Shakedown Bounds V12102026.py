# -*- coding: utf-8 -*-
"""
Theoretical shakedown bounds of the slotted auxetic specimen

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to compute the theoretical shakedown domain of a slotted (or round-hole)
auxetic strip from its geometry and yield stress, and to draw it as a Bree diagram. The strip
is modelled as a chain of quarter cells in series, connected by ligament hinges. The code gives
the elastic limit F_EL (first yield at the notch root, with the stress-concentration factors of
Peterson's charts), the limit load F_PL, and the two branches of the shakedown domain:
    force range:              FAMP <= 2 F_EL
    collapse:                 FM + FAMP / 2 <= F_PL
The model is chosen from the geometry:
    slots, xi = 2l/(a-b) < 4    chain of quarter cells (bending dominated or transitional)
    slots, xi >= 4              net section (stretching dominated)
    round holes (a = b)         net section between two semicircular cut-outs
For comparison, the code also gives the bounds of a single periodic quarter cell
(Wang et al. 2024), with the same stress-concentration factors.

You do not need any data files: only the geometry, the thickness, the number of ligaments and
the yield stress, which go in the CONFIG cell. The code runs on Python 3.8 or later and needs
numpy and matplotlib.

To run it, you only need to set the CONFIG cell, then run the cells top to bottom in Spyder
(or the whole file). The output goes to the folder 'results' next to this script:
    results/<NAME>.json                   all the numbers
    results/figures/<NAME> Bree diagram.png

This code is divided as follows:
    CONFIG      geometry, material and what to show on the diagram
    Section 0   settings (the same for every specimen)
    Section 1   geometry and model
    Section 2   stress-concentration factors (Peterson's charts)
    Section 3   elastic limit F_EL
    Section 4   limit load F_PL
    Section 5   shakedown limits, and the single quarter cell for comparison
    Section 6   Bree diagram and results file

Notation:
    a, b    slot length (overall, including the rounded ends) and width; root radius rho = b / 2
    l, t    ligament length and thickness; n ligaments are crossed by a cross-section
    xi      2l / (a - b)
    delta   lever arm of the force across an end quarter over that across an interior quarter
    FM      mean force;  FAMP  force range, Fmax - Fmin;  R = Fmin / Fmax
    lambda  constraint factor of the limit load, 1 <= lambda <= 2 / sqrt(3)
    Units: mm, MPa, N.

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os, math, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# CONFIG - This is what you change from specimen to specimen.
"The rest of the blocks should look the same unless there is a problem specific to the specimen you are analysing."
"name of the specimen, used in the figure title and the file names"
NAME = 'Auxetic AA6061-T6'

"Geometry (a = b gives round holes of diameter b)"
"mm, slot length, overall (including the rounded ends)"
a    = 24
"mm, slot width (the hole diameter if a = b); the notch root radius is b / 2"
b    = 3
"mm, unit-cell length = strip width, so that l = (L0 - a - b) / 2 (None: give l directly in l_in)"
L0   = None
"mm, ligament length, used only if L0 is None"
l_in = 6.5
"mm, thickness"
t    = 1
"ligaments crossed by a cross-section (2 for a strip one cell wide)"
n    = 2

"MPa, yield stress (0.2 % offset)"
sigma_Y = 282.75

"Load introduction, used by the chain model only (None: the load is spread over the full width)"
"mm, tab width (None = strip width)"
W_tab  = None
"mm, width over which the grip loads the tab (None = W_tab)"
W_grip = None
"'centred' or 'edge', matters only if W_grip < W_tab"
grip_position = 'centred'

"Stress-concentration factors: 'peterson' (from the charts), 'direct' (KT_DIRECT) or 'none' (K_t = 1)"
KT_MODE   = 'peterson'
"'direct' only: (K_t,t, K_t,b) for slots, or (K_t,net, unused) for round holes"
KT_DIRECT = (2.0, 1.8)

"upper value of lambda (constrained neck, plane strain); lambda = 1 is always computed"
LAMBDA_UP = 2 / math.sqrt(3)
"draw the bound with LAMBDA_UP too"
SHOW_LAMBDA_UP = True

"load ratios R = Fmin / Fmax at which the shakedown limit is printed"
R_LIST       = [0.0, 0.1, 0.5, 0.7]

"Optional data on the diagram (None or [] to leave it out)"
"tests, as (FM, FAMP)"
TEST_LOADS   = []
"N, FE limit load (elastic-perfectly plastic)"
F_FE_LIMIT   = None
"N, FE first-yield load"
F_FE_ELASTIC = None
"N, experimental peak (fracture) load"
F_EXP_PEAK   = None
"draw the single quarter cell bound (slots with xi < 4 only)"
SHOW_WANG    = True
"shade the region where Fmin < 0"
SHOW_COMPRESSIVE = True


# %% Section 0 — settings (the same for every specimen)
"False: the figure is only saved"
SHOW_FIGURES = True
"font size of the figure"
FONT_SIZE = 14
"xi from which the ligaments stretch rather than bend (net-section model)"
XI_STRETCH_MIN = 4.0

"colours of the elastic and not-shakedown regions"
C_EL, C_NOT_SD = "#2a78d6", "#eb6834"
"colours of the shakedown bounds: lambda = 1 (dark) and LAMBDA_UP (light)"
C_SD_CONS, C_SD_ULT = "#006400", "#5cc45c"
"colours of the text, of secondary lines and of the grid"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

"the results and figures are saved in the folder 'results' next to this script"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# %% Section 1 — geometry and model
"""
Ligament length, strip width, area fraction of the holes, xi and the net area A = n l t of a
cross-section through a column of slots. The model follows from the shape of the holes and xi.
"""
l = (L0 - a - b) / 2 if L0 is not None else l_in
if l is None or l <= 0:
    raise ValueError("l <= 0: the slots overlap (or give L0 / l_in)")
if a < b:
    raise ValueError("a < b: a is the overall slot length, b its width")
width = a + b + 2 * l
circle = abs(a - b) < 1e-9
hole_fraction = 4 * ((a - b) * b + math.pi * b ** 2 / 4) / width ** 2
xi = math.inf if circle else 2 * l / (a - b)
rho = b / 2
A = n * l * t

stretching = (not circle) and xi >= XI_STRETCH_MIN
if circle:
    model = "net section (round holes)"
elif stretching:
    model = "net section (stretching dominated)"
else:
    model = "three-hinge chain"
if circle:
    regime = "round holes (stretching)"
elif xi <= 1:
    regime = "bending dominated"
elif xi < XI_STRETCH_MIN:
    regime = "transitional"
else:
    regime = "stretching dominated"

print("GEOMETRY")
shape = f"round holes, diameter {b:.3f} mm" if circle else f"slots a = {a:.3f}, b = {b:.3f} mm"
print(f"  {shape};  l = {l:.3f} mm,  L0 = a + b + 2l = {width:.3f} mm,  t = {t} mm,  n = {n}")
print(f"  r = a/b = {a / b:.3f},  xi = 2l/(a-b) = {'inf' if circle else format(xi, '.4f')},  "
      f"rho = {rho:.3f} mm,  f = {hole_fraction:.4f} (areal density {1 - hole_fraction:.4f})")
print(f"  net area A = n l t = {A:.3f} mm^2")
print(f"  regime: {regime}  ->  model: {model}")


# %% Section 2 — stress-concentration factors (Peterson's charts)
"""
The slot roots are taken as a single U-notch of depth D = l and root radius rho, at the deepest
curve of the chart (D = d), in tension (K_t,t) and in bending (K_t,b). Round holes are taken as
two opposite semicircular notches in tension (K_t,net).
Peterson's curve fits, with the coefficients verified against the charts:
    K_t = C1 + C2 x + C3 x^2 + C4 x^3
    'sqrt' form: C_i = a_i + b_i sqrt(q) + c_i q,   'quad' form: C_i = a_i + b_i q + c_i q^2,   q = D / rho
    opposite notches: x = 2D / H, H = d + 2D;   single notch: x = D / H, H = d + D;   d = net width = l
"""
PETERSON = {
    ("opposite", "tension"): {"form": "sqrt", "ranges": {"low": (0.1, 2.0), "high": (2.0, 50.0)},
        "low":  [( 0.955,  2.169, -0.081), (-1.557, -4.046,  1.032), ( 4.013,  0.424, -0.748), (-2.461,  1.538, -0.236)],
        "high": [( 1.037,  1.991,  0.002), (-1.886, -2.181, -0.048), ( 0.649,  1.086,  0.142), ( 1.218, -0.922, -0.086)]},
    ("single", "tension"): {"form": "sqrt", "ranges": {"low": (0.5, 2.0), "high": (2.0, 20.0)},
        "low":  [( 0.907,  2.125,  0.023), ( 0.710, -11.289, 1.708), (-0.672, 18.754, -4.046), ( 0.175, -9.759,  2.365)],
        "high": [( 0.953,  2.136, -0.005), (-3.255, -6.281,  0.068), ( 8.203,  6.893,  0.064), (-4.851, -2.793, -0.128)]},
    ("single", "bending"): {"form": "quad", "ranges": {"low": (0.5, 2.0), "high": (2.0, 20.0)},
        "low":  [( 1.795,  1.481, -0.211), (-3.544, -3.677,  0.578), ( 5.459,  3.691, -0.565), (-2.678, -1.531,  0.205)],
        "high": [( 2.966,  0.502, -0.009), (-6.475, -1.126,  0.019), ( 8.023,  1.253, -0.020), (-3.572, -0.634,  0.010)]},
}


"K_t of a notch case ('single' or 'opposite') and load ('tension' or 'bending'), and the chart values used"
def peterson_kt(case, load, D, rho, d):
    fit = PETERSON[(case, load)]
    q = D / rho
    low_range, high_range = fit["ranges"]["low"], fit["ranges"]["high"]
    notes = []
    "outside the chart, K_t is evaluated at its edge"
    if q < low_range[0]:
        notes.append(f"D/rho = {q:.3f} below the chart range ({low_range[0]}); evaluated at {low_range[0]}")
        q = low_range[0]
    if q > high_range[1]:
        notes.append(f"D/rho = {q:.3f} above the chart range ({high_range[1]}); evaluated at {high_range[1]}")
        q = high_range[1]
    D = q * rho
    branch = "low" if q < low_range[1] else "high"
    if case == "opposite":
        H = d + 2 * D
        x = 2 * D / H
    else:
        H = d + D
        x = D / H
    if fit["form"] == "sqrt":
        C = [ai + bi * math.sqrt(q) + ci * q for ai, bi, ci in fit[branch]]
    else:
        C = [ai + bi * q + ci * q ** 2 for ai, bi, ci in fit[branch]]
    K = C[0] + C[1] * x + C[2] * x ** 2 + C[3] * x ** 3
    return K, dict(q=q, x=x, H=H, branch=branch, C=C, notes=notes)


if KT_MODE == "none":
    Kt_tension, Kt_bending, kt_text = 1.0, 1.0, "K_t = 1 (nominal)"
elif KT_MODE == "direct":
    Kt_tension, Kt_bending, kt_text = KT_DIRECT[0], KT_DIRECT[1], "direct input"
elif circle:
    Kt_tension, chart = peterson_kt("opposite", "tension", rho, rho, l)
    Kt_bending = None
    kt_text = (f"Peterson, opposite semicircular notches, tension: d = l = {l:.3f}, D = rho = {rho:.3f}, "
               f"H = {chart['H']:.3f}, x = 2D/H = {chart['x']:.4f}, branch '{chart['branch']}'"
               + "".join("; " + note for note in chart["notes"]))
else:
    Kt_tension, chart_tension = peterson_kt("single", "tension", l, rho, l)
    Kt_bending, chart_bending = peterson_kt("single", "bending", l, rho, l)
    kt_text = (f"Peterson, single U-notch (D = d = l = {l:.3f}, rho = {rho:.3f}, D/rho = {chart_tension['q']:.3f}, "
               f"x = D/H = {chart_tension['x']:.4f}, branch '{chart_tension['branch']}')"
               + "".join("; " + note for note in chart_tension["notes"] + chart_bending["notes"]))

print("\nSTRESS CONCENTRATION")
print(f"  {kt_text}")
print(f"  K_t,t = {Kt_tension:.4f}" + ("" if Kt_bending is None else f",  K_t,b = {Kt_bending:.4f}"))


# %% Section 3 — elastic limit F_EL
"""
Chain model: delta follows from where the grip loads the tab. In the elastic chain, every hinge
carries the moment fraction mu of F_q e (with F_q the force on the half specimen and e the lever
arm of an interior quarter), and its peak stress over the nominal stress F / A is
    P = 1 + 6 |mu| / xi    (hinges S, which also carry the force)    or    6 |mu| / xi    (hinges C).
With the stress concentration, the tensile part is multiplied by K_t,t and the bending part by
K_t,b. The elastic limit is reached at the hinge with the highest peak stress:
    F_EL = A sigma_Y / max P.
Net section: F_EL = A sigma_Y / K_t,t.
"""
if model == "three-hinge chain":
    "lever arm of an interior quarter, position of the hinge, half width of the tab and where the grip load acts"
    e = (a - b) / 2
    hinge_position = a / 2 + l / 2
    tab_half_width = (W_tab if W_tab is not None else width) / 2
    grip_half_width = (W_grip if W_grip is not None else 2 * tab_half_width) / 2
    grip_position_x = tab_half_width - grip_half_width / 2 if grip_position == "centred" else grip_half_width / 2
    delta = (hinge_position - grip_position_x) / e

    "moment fraction of every hinge, and its peak stress without (P) and with (P_K) stress concentration"
    moment_fraction = {"S1": (4 + 7 * delta) / 26, "S2": (5 - delta) / 13, "S3": (8 + delta) / 26,
                       "C1": (57 * delta - 12) / 78, "C2": (12 - 5 * delta) / 26, "C3": (8 + delta) / 26}
    peak_stress = {hinge: (1.0 if hinge[0] == "S" else 0.0) + 6 * abs(mu) / xi
                   for hinge, mu in moment_fraction.items()}
    peak_stress_K = {hinge: (Kt_tension + Kt_bending * (P - 1)) if hinge[0] == "S" else Kt_bending * P
                     for hinge, P in peak_stress.items()}
    critical_nominal = max(peak_stress, key=peak_stress.get)
    critical_hinge = max(peak_stress_K, key=peak_stress_K.get)
    F_EL_nominal = A * sigma_Y / peak_stress[critical_nominal]
    F_EL = A * sigma_Y / peak_stress_K[critical_hinge]
else:
    delta = None
    critical_hinge = "ligament root"
    F_EL_nominal = A * sigma_Y
    F_EL = A * sigma_Y / Kt_tension

print("\nELASTIC LIMIT (first yield)")
if delta is not None:
    print(f"  delta = {delta:.4f};  nominal F_EL = {F_EL_nominal:.1f} N (hinge {critical_nominal})")
print(f"  F_EL = {F_EL:.1f} N   (net stress {F_EL / A:.1f} MPa; critical: {critical_hinge})")


# %% Section 4 — limit load F_PL
"""
Chain model: the limit load is F_PL = A sigma_Y c, with c the smallest of the capacities of the
interior quarters, the end quarters and the net section (static and kinematic theorems give
the same value). The interior quarters give
    c = (sqrt(1 + 1.5 xi^2) - 1) / xi.
Net section: c = 1. With the constraint factor, the limit load is LAMBDA_UP F_PL.
"""
if model == "three-hinge chain":
    "capacity of each candidate mechanism, as sigma_PL / sigma_Y"
    c_interior = (math.sqrt(1 + 1.5 * xi ** 2) - 1) / xi
    c_end = (math.sqrt(4 * delta ** 2 + 2 * xi ** 2) - 2 * abs(delta)) / xi
    collapse_candidates = {"interior quarter cells": c_interior, "end quarter cells": c_end, "net-section yield": 1.0}
    "a negative delta reverses the couple of the end quarter, and quarter 2 becomes a candidate"
    if delta < -c_interior * xi / 4:
        collapse_candidates["quarter 2 (reversed end couple)"] = (
            (math.sqrt(4 * (1 - delta) ** 2 + 3 * xi ** 2) - 2 * (1 - delta)) / xi)
    governing = min(collapse_candidates, key=collapse_candidates.get)
    c = collapse_candidates[governing]
else:
    governing = "net-section yield"
    c = 1.0
F_PL = A * sigma_Y * c
F_PL_upper = LAMBDA_UP * F_PL

print("\nCOLLAPSE (limit load)")
print(f"  governing: {governing},  c = sigma_PL / sigma_Y = {c:.4f}")
print(f"  F_PL = {F_PL:.1f} N (lambda = 1)   |   {F_PL_upper:.1f} N (lambda = {LAMBDA_UP:.4f})")


# %% Section 5 — shakedown limits, and the single quarter cell for comparison
"""
For a load ratio R = Fmin / Fmax, the shakedown limit is the smaller of the two branches:
    Fmax = min(F_PL, 2 F_EL / (1 - R)).
The corner of the domain, where the two branches meet, is at FAMP = 2 F_EL, FM = F_PL - F_EL.
The single quarter cell (Wang et al. 2024) is given for comparison, with the same K_t.
"""
print("\nSHAKEDOWN LIMIT  F_max = min(F_PL, 2 F_EL / (1 - R))")
shakedown_limits = []
for R in R_LIST:
    for lam, F_limit in ((1.0, F_PL), (LAMBDA_UP, F_PL_upper)):
        F_range = 2 * F_EL / (1 - R)
        F_max = min(F_limit, F_range)
        mechanism = "force range" if F_range < F_limit else "collapse"
        shakedown_limits.append(dict(R=R, lam=lam, F_max=F_max, mechanism=mechanism))
        print(f"  R = {R:4.2f}, lambda = {lam:.3f}:  F_max = {F_max:7.1f} N  (SD/EL = {F_max / F_EL:.3f}, {mechanism})")
print(f"  corner of the domain: F_amp = 2 F_EL = {2 * F_EL:.1f} N, F_mean = F_PL - F_EL = {F_PL - F_EL:.1f} N")

wang = None
if model == "three-hinge chain":
    wang = dict(F_EL=A * sigma_Y * xi / (xi * Kt_tension + 3 * Kt_bending),
                F_PL=A * sigma_Y * (math.sqrt(1 + xi ** 2) - 1) / xi)
    print(f"\nWang et al. (2024), single quarter cell (same K_t): F_EL = {wang['F_EL']:.1f} N, "
          f"F_PL = {wang['F_PL']:.1f} N")

"limits of the models for this geometry"
notes = []
if l / t < 3:
    notes.append(f"l/t = {l / t:.2f} < 3: thick ligaments; plane stress is not valid, lambda = 1 is a lower "
                 "bound for collapse, and K_t is an extrapolation (use 3D FE)")
if rho / l > 1 and model == "three-hinge chain":
    notes.append(f"rho/l = {rho / l:.2f} > 1: blunt roots; the hinge idealisation is weak")
if not circle and 3 < xi < XI_STRETCH_MIN:
    notes.append("3 < xi < 4: close to the stretching regime; the chain model is near its limit")
if stretching:
    notes.append("xi >= 4: net-section estimates (the rigid-block hinge model does not apply)")
if circle:
    notes.append("round holes: K_t treats the centreline as a free edge and ignores shielding by the "
                 "neighbouring columns; F_EL is an estimate (verify with FE)")
if notes:
    print("\nNOTES")
    for note in notes:
        print("  - " + note)


# %% Section 6 — Bree diagram and results file
"""
The diagram has the force range FAMP = Fmax - Fmin on x and the mean force FM on y. A line of
constant Fmax has slope -1/2. The regions are drawn only where Fmin >= 0; the region Fmin < 0
is shaded grey.
"""
plt.rcParams.update({"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 3,
                     "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1})
"axis limits: above the highest load shown"
F_top = max([F_PL_upper if SHOW_LAMBDA_UP else F_PL] + [value for value in (F_FE_LIMIT, F_EXP_PEAK) if value]
            + [FM + FAMP / 2 for FM, FAMP in (TEST_LOADS or [])])
x_max, y_max = 2.1 * F_top, 1.12 * F_top
force_range = np.linspace(0, x_max, 2000)
"the line Fmin = 0; below it Fmin < 0"
zero_min = force_range / 2
base = zero_min if SHOW_COMPRESSIVE else np.zeros_like(force_range)
"mean force at Fmax = F_EL, F_PL and LAMBDA_UP F_PL"
mean_elastic = np.clip(F_EL - force_range / 2, 0, None)
mean_collapse = np.clip(F_PL - force_range / 2, 0, None)
mean_collapse_upper = np.clip(F_PL_upper - force_range / 2, 0, None) if SHOW_LAMBDA_UP else mean_collapse
"left of the force range branch"
below_range_branch = force_range <= 2 * F_EL


"fills a region between two curves, only where Fmin >= 0; returns whether anything was drawn"
def fill_region(lower, upper, where, colour, alpha):
    lower = np.maximum(lower, base)
    drawn = where & (upper > lower)
    ax.fill_between(force_range, lower, upper, where=drawn, color=colour, alpha=alpha, lw=0, zorder=1)
    return bool(drawn.any())


"a polyline, cut where it enters the region Fmin < 0"
def cut_at_zero_min(xs, ys):
    if not SHOW_COMPRESSIVE:
        return xs, ys
    if xs[0] == xs[-1]:
        x_points = np.full(2000, xs[0])
        y_points = np.linspace(ys[0], ys[-1], 2000)
    else:
        x_points = np.linspace(xs[0], xs[-1], 2000)
        y_points = np.interp(x_points, xs, ys)
    keep = y_points >= x_points / 2 - 1e-9
    return x_points[keep], y_points[keep]


"a shakedown bound: the limit load branch (Fmax = F_pl) and the force range branch (FAMP = 2 F_el)"
def draw_bound(F_el, F_pl, **style):
    x_limit, y_limit = cut_at_zero_min([0, 2 * F_el], [F_pl, F_pl - F_el])
    x_range, y_range = cut_at_zero_min([2 * F_el, 2 * F_el], [F_pl - F_el, 0])
    ax.plot(np.r_[x_limit, x_range], np.r_[y_limit, y_range], **style)


fig, ax = plt.subplots(figsize=(11, 9))
ax.set_facecolor("#fcfcfb")
"regions: elastic, shakedown (lambda = 1), shakedown up to LAMBDA_UP, not shakedown"
"not shakedown: above the shakedown domain, and everywhere to the right of the force range branch"
not_shakedown_floor = np.where(below_range_branch, mean_collapse_upper, 0.0)
regions_drawn = [fill_region(np.zeros_like(force_range), mean_elastic, below_range_branch, C_EL, 0.22),
                 fill_region(mean_elastic, mean_collapse, below_range_branch, C_SD_CONS, 0.30),
                 fill_region(mean_collapse, mean_collapse_upper, below_range_branch, C_SD_ULT, 0.30),
                 fill_region(not_shakedown_floor, np.full_like(force_range, y_max),
                             np.ones_like(force_range, bool), C_NOT_SD, 0.15)]
if SHOW_COMPRESSIVE:
    ax.fill_between(force_range, 0, np.minimum(zero_min, y_max), facecolor="#8a8983", alpha=0.22, lw=0, zorder=2)
    ax.plot(force_range, zero_min, color="#8a8983", lw=1, zorder=2)

"elastic limit and shakedown bounds"
x_elastic, y_elastic = cut_at_zero_min([0, 2 * F_EL], [F_EL, 0])
ax.plot(x_elastic, y_elastic, color=C_EL, lw=1.5, ls="--", zorder=4, label="Elastic limit")
if SHOW_LAMBDA_UP:
    draw_bound(F_EL, F_PL_upper, color=C_SD_ULT, lw=2.4, ls="--", zorder=5,
               label=rf"Ultimate shakedown bound, {model}, $\lambda={LAMBDA_UP:.3f}$")
draw_bound(F_EL, F_PL, color=C_SD_CONS, lw=2.4, ls="--", zorder=6,
           label=rf"Conservative shakedown bound, {model}, $\lambda=1$")
if SHOW_WANG and wang is not None:
    draw_bound(wang["F_EL"], wang["F_PL"], color=INK2, lw=1.6, ls="-.", zorder=5,
               label="Shakedown bound, Wang et al. (2024)")
"optional lines of constant Fmax: FE limit load, FE first yield, experimental peak load"
for value, line_style, label in ((F_FE_LIMIT, (0, (1, 1)), "Limit load (FE, EPP)"),
                                 (F_FE_ELASTIC, (0, (3, 2)), "First yield (FE)"),
                                 (F_EXP_PEAK, (0, (6, 2)), "Peak load (experiment)")):
    if value:
        x_line, y_line = cut_at_zero_min([0, 2 * value], [value, 0])
        ax.plot(x_line, y_line, color=INK2, lw=1.4, ls=line_style, zorder=4, label=label)

"tests"
for number, (FM, FAMP) in enumerate(TEST_LOADS or []):
    ax.plot(FAMP, FM, marker="*", ms=14, color=INK, mec="#fcfcfb", mew=1.0, ls="none", zorder=7,
            label="Tests" if number == 0 else None)

"legend: the lines, then only the regions that appear"
region_patches = [Patch(fc=C_EL, alpha=0.35, label="Elastic"),
                  Patch(fc=C_SD_CONS, alpha=0.4, label=r"Shakedown, conservative ($\lambda=1$)"),
                  Patch(fc=C_SD_ULT, alpha=0.4, label=rf"Shakedown, up to $\lambda={LAMBDA_UP:.3f}$"),
                  Patch(fc=C_NOT_SD, alpha=0.3, label="Not shakedown")]
region_patches = [patch for patch, drawn in zip(region_patches, regions_drawn) if drawn]
if SHOW_COMPRESSIVE:
    region_patches.append(Patch(fc="#8a8983", alpha=0.35, label=r"Compressive ($F_{min} < 0$)"))

ax.set_xlim(0, x_max)
ax.set_ylim(0, y_max)
ax.set_xlabel(r"$F_{amp} = F_{max} - F_{min}$ [N]")
ax.set_ylabel(r"$F_{mean}$ [N]")
shape = f"round holes Ø{b:g}" if circle else f"a = {a:g}, b = {b:g}, $\\xi$ = {xi:.2f}"
ax.set_title(f"{NAME}: {shape}, l = {l:.3g}, t = {t:g} mm, $\\sigma_Y$ = {sigma_Y:g} MPa",
             fontsize=FONT_SIZE, color=INK)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles + region_patches, labels + [patch.get_label() for patch in region_patches],
          loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout()
figure_file = os.path.join(FIG_DIR, f"{NAME} Bree diagram.png")
fig.savefig(figure_file, dpi=200)
print(f"\nfigure saved: {figure_file}")
if SHOW_FIGURES:
    plt.show()
else:
    plt.close(fig)

"all the numbers, in results/<NAME>.json"
results = dict(name=NAME, model=model,
               geometry=dict(a=a, b=b, l=l, t=t, n=n, rho=rho, width=width, xi=None if circle else xi, A=A),
               sigma_Y=sigma_Y, Kt_tension=Kt_tension, Kt_bending=Kt_bending, delta=delta,
               elastic_limit=dict(F_EL=F_EL, F_EL_nominal=F_EL_nominal, critical_hinge=critical_hinge),
               limit_load=dict(F_PL=F_PL, F_PL_upper=F_PL_upper, lambda_up=LAMBDA_UP, c=c, governing=governing),
               corner=dict(FAMP=2 * F_EL, FM=F_PL - F_EL),
               shakedown_limits=shakedown_limits, single_quarter_cell=wang)
results_file = os.path.join(OUT_DIR, f"{NAME}.json")
with open(results_file, 'w') as fh:
    json.dump(results, fh, indent=1)
print(f"results written to {results_file}")
