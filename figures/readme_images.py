"""The two pictures of the README, saved in docs/.

banner.png: the paths of the graphical abstract, first group.
results.png: four main results, drawn like the panels of the paper.
"""

import graphical_abstract
import matplotlib.pyplot as plt
import numpy as np
import style

from remnant import config, report

DOCS = config.REPOSITORY / "docs"
PIXELS_PER_INCH = 300


def save(figure, name):
    DOCS.mkdir(exist_ok=True)
    figure.savefig(DOCS / f"{name}.png", dpi=PIXELS_PER_INCH, facecolor="white")
    plt.close(figure)


def banner():
    figure = plt.figure(figsize=(7, 2.6))
    graphical_abstract.draw_paths(
        figure, position=[0.31, -0.385, 0.68, 1.62], label_size=9, light_label=(0.185, -0.05)
    )
    left = {"ha": "left", "va": "top"}
    figure.text(0.03, 0.80, "Remnant", fontsize=30, fontweight="bold", color="black", **left)
    figure.text(
        0.032,
        0.52,
        "Short-term memory survives\nbilateral frontal silencing\nin a weakened form",
        fontsize=11.5,
        color="#404040",
        linespacing=1.35,
        **left,
    )
    save(figure, "banner")


def signal_over_time(axes):
    signal = report.load_arrays("signal_over_time", "first")
    time = signal["window_centers"]
    style.trial_time(axes)
    axes.axhline(0, color=style.GUIDE, lw=0.4)
    for condition, color in (("control", style.CONTROL), ("silenced", style.SILENCED)):
        axes.fill_between(
            time, *signal[f"interval_{condition}"], color=color, alpha=0.2, lw=0, zorder=3
        )
        axes.plot(time, signal[f"average_{condition}"], color=color, lw=1.4, zorder=4)
    axes.set_ylim(-0.25, 1.2)
    axes.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes.set_ylabel("Left/right signal")
    axes.text(0.75, 0.85, "Control", ha="right")
    axes.text(0.4, -0.06, "Silenced", ha="center", va="top", color=style.SILENCED)


def two_hemispheres(axes):
    trials = report.load_arrays("single_trial_distribution", "second")
    silenced = trials["example0_light"] == config.BOTH
    for side, color in ((0, style.LEFT), (1, style.RIGHT)):
        shown = silenced & (trials["example0_instructed_right"] == side)
        axes.scatter(*trials["example0_signal"][:, shown], s=7, color=color, lw=0, zorder=3)
    limit = 2.2
    axes.plot([-limit, limit], [-limit, limit], color=style.GUIDE, lw=0.5, zorder=0)
    axes.set_xlim(-limit, limit)
    axes.set_ylim(-limit, limit)
    axes.set_xticks([-1, 0, 1])
    axes.set_yticks([-1, 0, 1])
    axes.set_xlabel("Signal, left ALM")
    axes.set_ylabel("Signal, right ALM", labelpad=1)


def percent_correct(axes):
    results = report.load("performance", "second")
    conditions = (
        ("control", "Control", style.CONTROL),
        ("both silenced", "Silenced", style.SILENCED),
    )
    for x, (condition, _, color) in enumerate(conditions):
        style.estimate(axes, x, results[f"percent correct, {condition}"], color, size=4.5, width=1)
    axes.axhline(50, color="black", lw=0.5, ls=(0, (4, 3)))
    axes.set_xlim(-0.6, 1.6)
    axes.set_xticks([0, 1], [label for _, label, _ in conditions])
    axes.set_ylim(45, 90)
    axes.set_yticks([50, 70, 90])
    axes.set_ylabel("Percent correct")


def weights(axes):
    results = report.load("previous_choice", "second")
    for y, name in ((1, "instructed side"), (0, "previous lick")):
        control, silenced = (
            results[f"weight of {name}, {condition}"] for condition in ("control", "both silenced")
        )
        style.horizontal_estimate(axes, y + 0.13, control, style.CONTROL)
        style.horizontal_estimate(axes, y - 0.13, silenced, style.SILENCED)
    axes.axvline(0, color=style.GUIDE, lw=0.4)
    axes.set_xlim(-5, 75)
    axes.set_xticks([0, 35, 70])
    axes.set_ylim(-0.6, 1.6)
    axes.set_yticks([1, 0], ["Instruction", "Previous\nchoice"])
    axes.tick_params(axis="y", length=0)
    axes.set_xlabel("Weight on the next lick (points)")


def results_strip():
    figure = style.new_figure(178, 48)
    panels = (
        (11, "The memory returns,\nbut weaker", signal_over_time),
        (57, "The two hemispheres\nagree on single trials", two_hemispheres),
        (101, "Fewer choices\nare correct", percent_correct),
        (145, "The previous choice\ngains influence", weights),
    )
    for x, title, draw in panels:
        axes = style.add_axes(figure, x, 10.5, 31, 28)
        draw(axes)
        center = (x + 15.5) / figure.mm[0]
        figure.text(center, 1 - 5 / figure.mm[1], title, ha="center", va="center", fontsize=8)
    save(figure, "results")


def main():
    banner()
    results_strip()


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    main()
