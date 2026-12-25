"""Figure S1. Single neurons after silencing, and simulated mice with a side lean.

Needs neuron_preference and side_lean_simulation of the first group and previous_choice of the
second group.
"""

import numpy as np
import style

from remnant import report

LIMITS = (-0.8, 2.1)
DOT = "#4d4d4d"
HISTOGRAM = "#c4c4c4"


def panel_a(figure):
    """Late preference of each side-selective neuron on control and silenced trials."""
    neurons = report.load_arrays("neuron_preference", "first")
    style.panel_letter(figure, 0, 0, "A")
    axes = style.add_axes(figure, 11, 5, 36, 36)
    axes.axhline(0, color=style.GUIDE, lw=0.4)
    axes.axvline(0, color=style.GUIDE, lw=0.4)
    axes.plot(LIMITS, LIMITS, color="black", lw=0.5, ls=(0, (4, 3)))
    axes.scatter(
        neurons["late_control"], neurons["late_silenced"], s=1.6, color=DOT, lw=0, rasterized=True
    )
    axes.set_xlim(LIMITS)
    axes.set_ylim(LIMITS)
    axes.set_xticks([0, 1, 2])
    axes.set_yticks([0, 1, 2])
    axes.set_xlabel("Preference, control (s.d.)")
    axes.set_ylabel("Preference, silenced (s.d.)")


def panel_b(figure):
    """Increase in the weight of the previous lick in simulated studies, and as recorded."""
    simulated = report.load("side_lean_simulation", "first")["increases"]
    recorded = report.load("previous_choice", "second")["increase, both silenced"]["value"]
    style.panel_letter(figure, 60, 0, "B")
    axes = style.add_axes(figure, 68, 5, 44, 36)
    axes.hist(simulated, bins=np.arange(-5, 9, 0.5), color=HISTOGRAM, lw=0)
    axes.axvline(recorded, color=style.SILENCED, lw=1.2)
    top = 0.97 * axes.get_ylim()[1]
    axes.text(
        recorded - 0.3, top, "Recorded", ha="right", va="top", color=style.SILENCED, rotation=90
    )
    axes.text(-5.2, top, "Simulated studies", va="top")
    axes.set_xlim(-5.5, 9.5)
    axes.set_xticks([-5, 0, 5])
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Increase in weight of previous lick (points)")


def main():
    figure = style.new_figure(114, 50)
    panel_a(figure)
    panel_b(figure)
    style.save(figure, "figure_s1")


if __name__ == "__main__":
    main()
