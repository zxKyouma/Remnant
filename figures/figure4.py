"""Figure 4. The returned signal predicts performance across mice (second group)."""

import numpy as np
import style

from remnant import report

GROUP = "second"
TOP, HEIGHT = 5, 31
GUIDE = {"color": "black", "lw": 0.4, "ls": (0, (2, 2)), "zorder": 0}
ERROR_AREA = "#d4d4d4"
ERROR_LINE = "#8c8c8c"
ERROR_TEXT = "#6e6e6e"
CONDITIONS = (
    ("control", "Control", style.CONTROL, style.CONTROL_MOUSE),
    ("silenced", "Both silenced", style.SILENCED, style.SILENCED_MOUSE),
)


def draw_signal_and_outcome(figure):
    style.panel_letter(figure, 0, 0, "A")
    signals = report.load_arrays("correct_by_signal", GROUP)
    edges = np.arange(-4, 5.01, 0.25)
    ticks = {"control": [0, 500, 1000], "silenced": [0, 100, 200]}
    for i, (condition, title, color, _) in enumerate(CONDITIONS):
        axes = style.add_axes(figure, 10 + 28.5 * i, TOP, 20, HEIGHT)
        correct, error = (
            np.histogram(signals[f"{condition}, {outcome}"], edges)[0]
            for outcome in ("correct", "error")
        )
        axes.stairs(error, edges, fill=True, color=ERROR_AREA, lw=0, zorder=1)
        axes.stairs(error, edges, color=ERROR_LINE, lw=0.5, zorder=2)
        axes.stairs(correct, edges, color=color, lw=0.8, zorder=3)
        axes.axvline(0, **GUIDE)
        axes.set_xlim(-4, 5)
        axes.set_xticks([-4, -2, 0, 2, 4])
        axes.set_ylim(0, correct.max() * 1.12)
        axes.set_yticks(ticks[condition])
        axes.set_title(title, color=color)
        axes.set_xlabel("Signal")
        if condition == "control":
            axes.set_ylabel("Trials")
            axes.text(2.1, correct.max() * 0.86, "Correct", va="center")
            axes.text(-3.6, error.max() * 1.3, "Error", va="center", color=ERROR_TEXT)


def draw_correct_by_fifth(figure):
    style.panel_letter(figure, 62, 0, "B")
    results = report.load("correct_by_signal", GROUP)
    fifths = np.arange(1, 6)
    for i, (condition, title, color, mouse_color) in enumerate(CONDITIONS):
        axes = style.add_axes(figure, 71 + 18.5 * i, TOP, 16.5, HEIGHT)
        axes.axhline(50, **GUIDE)
        for values in results[f"percent correct by fifth of each mouse, {condition}"].values():
            axes.plot(fifths, values, color=mouse_color, lw=0.45, zorder=1)
        summaries = results[f"percent correct by fifth, {condition}"]
        axes.plot(fifths, [s["value"] for s in summaries], color=color, lw=1, zorder=3)
        for x, summary in zip(fifths, summaries):
            axes.plot([x, x], [summary["low"], summary["high"]], color=color, lw=0.7, zorder=3)
        axes.set_xlim(0.7, 5.3)
        axes.set_xticks(fifths)
        axes.set_ylim(0, 102)
        axes.set_yticks([0, 50, 100], ["0", "50", "100"] if i == 0 else [""] * 3)
        axes.set_title(title, color=color)
        if i == 0:
            axes.set_ylabel("Correct (%)", labelpad=0)
    width, height = figure.mm
    figure.text(
        88.5 / width,
        1 - (TOP + HEIGHT + 4.05) / height,
        "Signal (fifths of trials)",
        ha="center",
        va="top",
        fontsize=6,
    )


def mouse_scatter(figure, x, values, predicted, actual, limits, ticks):
    """One point per mouse with the standard error of the actual percent correct."""
    axes = style.add_axes(figure, x, TOP, 23.5, HEIGHT)
    axes.errorbar(
        values[predicted],
        values[actual],
        yerr=values["standard error of actual"],
        fmt="none",
        ecolor=style.SILENCED_MOUSE,
        elinewidth=0.5,
        zorder=1,
    )
    axes.plot(
        values[predicted], values[actual], "o", ms=2.5, mfc=style.SILENCED, mec="none", zorder=3
    )
    axes.set_xlim(limits)
    axes.set_ylim(limits)
    axes.set_xticks(ticks)
    axes.set_yticks(ticks)
    return axes


def draw_performance_of_mice(figure):
    results = report.load("performance_link", GROUP)
    values = results["values of each mouse"]
    style.panel_letter(figure, 107.5, 0, "C")
    axes = mouse_scatter(figure, 115.5, values, "predicted", "actual", (42, 95), [50, 70, 90])
    axes.plot([42, 95], [42, 95], **GUIDE)
    axes.set_xlabel("Predicted correct (%)")
    axes.set_ylabel("Actual correct (%)", labelpad=0)

    style.panel_letter(figure, 139.5, 0, "D")
    predicted, actual = "predicted beyond control", "actual beyond control"
    axes = mouse_scatter(figure, 148, values, predicted, actual, (-24, 24), [-20, 0, 20])
    ends = np.array([min(values[predicted]), max(values[predicted])])
    slope = results["slope beyond control performance"]
    axes.plot(ends, slope * ends, color="black", lw=0.7, zorder=2)
    axes.set_xlabel("Predicted, beyond control")
    axes.set_ylabel("Actual, beyond control", labelpad=0)


def main():
    figure = style.new_figure(174, 45)
    draw_signal_and_outcome(figure)
    draw_correct_by_fifth(figure)
    draw_performance_of_mice(figure)
    style.save(figure, "figure4")


if __name__ == "__main__":
    main()
