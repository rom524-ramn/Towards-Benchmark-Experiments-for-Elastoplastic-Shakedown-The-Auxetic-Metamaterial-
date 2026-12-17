# -*- coding: utf-8 -*-
"""
Loading profile schematic

Introduction (PLEASE READ BEFORE RUNNING)

This code is used to draw the schematic of the cyclic loading profile for the paper: a ramp to
the mean force, a hold, and then cycles between Fmax and Fmin with a hold at each. It has no
numbers (no tick values, grid or legend). Arrows mark the mean force and the force range, and
Fmax and Fmin are labelled.

You do not need any data files. The code runs on Python 3.8 or later and needs numpy and
matplotlib. The figure is saved in the folder 'figures' next to this script:
    figures/Loading_Profile_Schematic.svg (and .png, .pdf)

This code is divided as follows:
    CONFIG      shape of the drawing
    Section 0   settings
    Section 1   waveform
    Section 2   figure

Notation:
    FM      mean force;  FA  force amplitude, FAMP / 2;  FAMP  force range, Fmax - Fmin
    The forces and times are in arbitrary units: only the proportions matter.

If you've made it this far, thank you. If you have any questions, comments, concerns or
critiques about the code, you can reach me at rom524@lehigh.edu and I will be happy to
discuss it with you.

-Rodrigo Manzano, 12/12/2026
"""

import os
import numpy as np
import matplotlib.pyplot as plt


# CONFIG - This is what you change to reshape the drawing.
"number of cycles drawn"
N_CYCLES = 3
"mean force"
FM = 1.0
"force amplitude: Fmax = FM + FA, Fmin = FM - FA"
FA = 0.45
"force per unit time on every ramp"
RATE = 1.0
"hold at FM (start), Fmax and Fmin"
HOLD = 0.25
"True: the range arrow spans Fmin to Fmax and is labelled F_amp (as on the Bree diagram); False: FM to Fmax, F_a"
AMPLITUDE_IS_RANGE = True


# %% Section 0 — settings
"False: the figure is only saved"
SHOW_FIGURES = True
"font size of the labels"
FONT_SIZE = 15
"colours of the waveform, of the reference lines and of the arrows"
C_LINE, C_REFERENCE, C_ARROW = '#1f4e9c', '#7a7a7a', 'black'
"the figure is saved in the folder 'figures' next to this script"
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
F_MAX, F_MIN = FM + FA, FM - FA


# %% Section 1 — waveform
"""
Ramp to FM and hold, then N_CYCLES cycles (up to Fmax and hold, down to Fmin and hold), then
back to FM. Every ramp has the same rate.
"""
time_points, force_points = [0.0], [0.0]


"ramps from the last force to 'force', then holds it for 'hold'"
def ramp_to(force, hold=0.0):
    time_points.append(time_points[-1] + abs(force - force_points[-1]) / RATE)
    force_points.append(force)
    if hold > 0:
        time_points.append(time_points[-1] + hold)
        force_points.append(force)


ramp_to(FM, HOLD)
for cycle in range(N_CYCLES):
    ramp_to(F_MAX, HOLD)
    ramp_to(F_MIN, HOLD)
ramp_to(FM)
time_points, force_points = np.array(time_points), np.array(force_points)
T_END = time_points[-1]
print(f"waveform: {N_CYCLES} cycles, {len(time_points)} points, ends at t = {T_END:.2f}")


# %% Section 2 — figure
fig, ax = plt.subplots(figsize=(9, 4.8))
"the reference lines run past the end of the waveform"
x_lines = T_END + 1.9
ax.plot(time_points, force_points, '-', color=C_LINE, lw=2.4, zorder=3, solid_joinstyle='miter')
for level in (F_MAX, FM, F_MIN):
    ax.plot([0, x_lines], [level, level], '--', color=C_REFERENCE, lw=1.0, zorder=1)

"labels of Fmax and Fmin at the right end of their lines"
for level, text in ((F_MAX, r'$F_{max}$'), (F_MIN, r'$F_{min}$')):
    ax.text(x_lines + 0.08, level, text, va='center', ha='left', fontsize=FONT_SIZE)

"arrows: mean force (0 to FM) and force range (Fmin to Fmax) or amplitude (FM to Fmax)"
arrow_style = dict(arrowstyle='<|-|>', color=C_ARROW, lw=1.4, mutation_scale=14, shrinkA=0, shrinkB=0)
"a white box keeps the labels off the dashed lines"
label_box = dict(boxstyle='square,pad=0.1', fc='white', ec='none')
x_mean, x_amplitude = T_END + 0.55, T_END + 1.35
ax.annotate('', xy=(x_mean, FM), xytext=(x_mean, 0.0), arrowprops=arrow_style)
ax.text(x_mean + 0.08, 0.5 * F_MIN, r'$F_{mean}$', va='center', ha='left', fontsize=FONT_SIZE, bbox=label_box)
if AMPLITUDE_IS_RANGE:
    arrow_start, amplitude_label, label_y = F_MIN, r'$F_{amp}$', 0.5 * (F_MAX + FM)
else:
    arrow_start, amplitude_label, label_y = FM, r'$F_a$', 0.5 * (F_MAX + FM)
ax.annotate('', xy=(x_amplitude, F_MAX), xytext=(x_amplitude, arrow_start), arrowprops=arrow_style)
ax.text(x_amplitude + 0.08, label_y, amplitude_label, va='center', ha='left', fontsize=FONT_SIZE, bbox=label_box)

"axes: no numbers, only labelled axes with arrowheads"
ax.set_xlim(0, x_lines + 0.75)
ax.set_ylim(0, F_MAX * 1.18)
ax.set_xticks([])
ax.set_yticks([])
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_linewidth(1.2)
ax.plot(1, 0, '>k', transform=ax.get_yaxis_transform(), clip_on=False, ms=7)
ax.plot(0, 1, '^k', transform=ax.get_xaxis_transform(), clip_on=False, ms=7)
ax.set_xlabel('Time', fontsize=14)
ax.set_ylabel('Force', fontsize=14)

fig.tight_layout()
figure_file = os.path.join(FIG_DIR, 'Loading_Profile_Schematic')
for extension in ('png', 'pdf', 'svg'):
    fig.savefig(f"{figure_file}.{extension}", dpi=300)
print(f"figure saved: {figure_file}.svg (and .png, .pdf)")
if SHOW_FIGURES:
    plt.show()
else:
    plt.close(fig)
