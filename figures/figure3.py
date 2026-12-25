"""Figure 3. The returned signal is weaker than normal and varies between trials."""

import numpy as np
import style
from matplotlib.patches import Rectangle

from remnant import config, report

BLUE_TRIALS = style.SILENCED_TRIAL
GRAY_TRIALS = "#a3a3a3"
DASHED = {"color": "black", "lw": 0.5, "ls": (0, (4, 3))}
MODEL_LINES = {
    "Weaker": {"color": "#000000", "ls": "-"},
    "Full or absent": {"color": style.FULL_STATE, "ls": (0, (4, 2))},
    "Full, wrong or absent": {"color": style.FULL_STATE, "ls": "-"},
}

# Panel A: share of trials and average of each state, in units of the control state.
AVERAGE = 0.38
SPREAD = 0.2
STATES = {
    "Weaker": [(1.0, AVERAGE, 0.34)],
    "Full or absent": [(AVERAGE, 1, SPREAD), (1 - AVERAGE, 0, SPREAD)],
    "Full, wrong or absent": [(0.5, 1, SPREAD), (0.38, 0, SPREAD), (0.12, -1, SPREAD)],
}

TRIALS_SHOWN = 60
SIGNAL_RANGE = (-2.6, 3.6)


def hide_vertical_axis(axes):
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)


def normal(x, mean, spread):
    return np.exp(-((x - mean) ** 2) / (2 * spread**2)) / spread


def draw_explanations(figure):
    style.panel_letter(figure, 0, 0, "A")
    x = np.linspace(-1.9, 2.1, 500)
    control = normal(x, 1, SPREAD)
    for i, (title, states) in enumerate(STATES.items()):
        axes = style.add_axes(figure, 3, 6 + 13 * i, 31, 9.6)
        density = sum(share * normal(x, mean, spread) for share, mean, spread in states)
        axes.fill_between(x, 0, control / control.max(), color="#dddddd", lw=0, zorder=0)
        axes.plot(x, 0.8 * density / density.max(), lw=0.8, zorder=3, **MODEL_LINES[title])
        axes.plot([AVERAGE, AVERAGE], [0, 1.02], zorder=4, **DASHED)
        axes.set_xlim(-1.9, 2.1)
        axes.set_ylim(0, 1.3)
        hide_vertical_axis(axes)
        axes.set_xticks([-1, 0, 1], ["-1", "0", "1"] if i == 2 else [""] * 3)
        axes.text(-1.9, 1.28, title, va="center", ha="left")
    axes.set_xlabel("Signal on single trials")


def draw_strength(figure):
    style.panel_letter(figure, 38, 0, "B")
    axes = style.add_axes(figure, 48, 6, 35, 35.6)
    x = np.linspace(0, 1, 200)
    axes.plot([0, 1], [1, 1], lw=1, **MODEL_LINES["Full, wrong or absent"])
    axes.plot(x, np.sqrt(x), lw=1, **MODEL_LINES["Full or absent"])
    axes.plot(x, x, lw=1, **MODEL_LINES["Weaker"])
    results = report.load("returned_state", "second")
    signal, strength = results["returned signal"], results["strength"]
    error = {"color": style.SILENCED, "lw": 1.1, "zorder": 4}
    axes.plot([signal["low"], signal["high"]], [strength["value"]] * 2, **error)
    axes.plot([signal["value"]] * 2, [strength["low"], strength["high"]], **error)
    point = {"ms": 4.4, "mec": "none", "mew": 0, "zorder": 6}
    axes.plot(signal["value"], strength["value"], "o", mfc=style.SILENCED, **point)
    axes.plot(1, 1, "o", mfc=style.CONTROL, clip_on=False, **point)
    axes.set_xlim(0, 1.02)
    axes.set_ylim(0, 1.12)
    axes.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes.set_xlabel("Average signal (share of control)")
    axes.set_ylabel("Strength on single trials (share of control)")
    axes.text(0.03, 1.03, "Full, sometimes wrong", va="bottom")
    axes.text(0.03, 0.74, "Full or\nabsent", va="center", linespacing=1.05)
    axes.text(0.72, 0.55, "Weaker", va="center")


def draw_trials_of_mice(figure):
    style.panel_letter(figure, 87, 0, "C")
    axes = style.add_axes(figure, 95.5, 6, 78, 35.6)
    axes.axhline(0, color=style.GUIDE, lw=0.4, zorder=0)
    axes.axhline(1, color=style.GUIDE, lw=0.4, ls=(0, (4, 3)), zorder=0)
    trials = report.load_arrays("single_trial_distribution", "second")
    signals = {
        condition: {
            mouse: trials[condition].mean(0)[trials[f"{condition}_mouse"] == mouse]
            for mouse in np.unique(trials["silenced_mouse"])
        }
        for condition in ("control", "silenced")
    }
    mice = sorted(signals["silenced"], key=lambda mouse: signals["silenced"][mouse].mean())
    rng = np.random.default_rng(0)
    for i, mouse in enumerate(mice):
        for condition, shift, trial_color, mean_color in (
            ("control", -0.21, GRAY_TRIALS, style.CONTROL),
            ("silenced", 0.21, BLUE_TRIALS, style.SILENCED),
        ):
            values = signals[condition][mouse]
            shown = rng.permutation(values)[:TRIALS_SHOWN]
            jitter = rng.uniform(-0.13, 0.13, len(shown))
            x = i + shift
            axes.scatter(
                x + jitter, shown, s=1.1, color=trial_color, lw=0, zorder=2, rasterized=True
            )
            for color, width, layer in (("white", 1.8, 3), (mean_color, 1.1, 4)):
                axes.plot(
                    [x - 0.18, x + 0.18],
                    [values.mean()] * 2,
                    color=color,
                    lw=width,
                    zorder=layer,
                    solid_capstyle="butt",
                )
    axes.set_xlim(-0.6, len(mice) - 0.4)
    axes.set_ylim(-2.6, 4)
    axes.set_yticks([-2, -1, 0, 1, 2, 3])
    axes.set_xticks(range(len(mice)), [str(i + 1) for i in range(len(mice))])
    axes.tick_params(axis="x", length=0)
    axes.set_xlabel("Mouse")
    axes.set_ylabel("Signal on single trials (control = 1)")
    axes.text(0, 1.05, "Control", transform=axes.transAxes, va="center")
    axes.text(
        0.12, 1.05, "Both silenced", transform=axes.transAxes, color=style.SILENCED, va="center"
    )


def draw_distribution(figure):
    style.panel_letter(figure, 0, 54, "D")
    trials = report.load_arrays("single_trial_distribution", "second")
    edges = trials["edges"]
    centers = (edges[1:] + edges[:-1]) / 2
    axes = style.add_axes(figure, 10, 59, 50, 25)
    axes.stairs(trials["recorded"], edges, color=style.SILENCED, lw=0.8)
    for i, (title, line) in enumerate(MODEL_LINES.items()):
        y = 0.56 - 0.06 * i
        axes.plot(centers, trials["expected"][i], lw=1, **line)
        axes.plot([1.35, 1.75], [y, y], lw=1, **line)
        axes.text(1.88, y, title, va="center")
    axes.set_xlim(SIGNAL_RANGE)
    axes.set_ylim(0, 0.58)
    axes.set_yticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    axes.set_xticks([-2, -1, 0, 1, 2, 3], [""] * 6)
    axes.set_ylabel("Density of trials")

    axes = style.add_axes(figure, 10, 86, 50, 11)
    axes.axhline(0, color="black", lw=0.5)
    for difference, line in zip(trials["recorded_minus_expected"], MODEL_LINES.values()):
        axes.plot(centers, difference, lw=1, **line)
    axes.set_xlim(SIGNAL_RANGE)
    axes.set_ylim(-0.13, 0.13)
    axes.set_yticks([-0.1, 0, 0.1], ["-0.1", "0", "0.1"])
    axes.set_xticks([-2, -1, 0, 1, 2, 3])
    axes.set_xlabel("Signal on single silenced trials (control = 1)")
    axes.set_ylabel("Recorded\n- model", labelpad=1)


def draw_model_comparison(figure):
    style.panel_letter(figure, 65, 54, "E")
    results = report.load("graded_or_full", "second")
    simulated = report.load_arrays("graded_or_full", "second")["simulated_totals"]
    for i, (title, totals) in enumerate(
        zip(("Full or absent", "Full, wrong or absent"), simulated)
    ):
        axes = style.add_axes(figure, 75, 59 + 20.5 * i, 47, 17.5)
        counts = axes.hist(totals, bins=np.arange(-250, 260, 10), color="#cfcfcf", lw=0)[0]
        top = counts.max()
        recorded = results[title.lower()]
        axes.axvline(0, color="black", lw=0.4, ls=(0, (2, 2)))
        axes.plot([recorded["value"]] * 2, [0, 0.78 * top], color=style.SILENCED, lw=1)
        axes.plot(
            [recorded["low"], recorded["high"]], [0.39 * top] * 2, color=style.SILENCED, lw=0.7
        )
        axes.set_xlim(-245, 225)
        axes.set_ylim(0, 1.3 * top)
        hide_vertical_axis(axes)
        ticks = [-200, -100, 0, 100, 200]
        axes.set_xticks(ticks, [str(tick) if i == 1 else "" for tick in ticks])
        axes.text(-245, 1.2 * top, title, va="center")
        if i == 0:
            axes.text(
                recorded["value"],
                0.86 * top,
                "Recorded",
                ha="center",
                va="bottom",
                color=style.SILENCED,
            )
            axes.text(150, 0.92 * top, "Simulated", va="bottom", color="#6e6e6e")
    axes.set_xlabel("Log likelihood, difference from the weaker model")


def draw_model_comparison_of_mice(figure):
    style.panel_letter(figure, 129, 54, "F")
    axes = style.add_axes(figure, 140, 59, 33, 38)
    axes.axhline(0, **DASHED)
    fits = report.load_arrays("graded_or_full", "second")
    per_100_trials = 100 * fits["difference_of_mouse"] / fits["trials_of_mouse"][:, None]
    axes.plot([0, 1], per_100_trials.T, color="#b8b8b8", lw=0.4, zorder=1)
    for x in (0, 1):
        axes.plot(
            [x] * len(per_100_trials),
            per_100_trials[:, x],
            "o",
            ms=2.2,
            mfc=style.SILENCED,
            mec="none",
            zorder=3,
        )
    axes.set_xlim(-0.4, 1.4)
    axes.set_xticks([0, 1], ["Full or\nabsent", "Full, wrong\nor absent"])
    axes.set_ylabel("Difference per 100 trials", labelpad=1)


def draw_strength_over_time(figure):
    style.panel_letter(figure, 0, 108, "G")
    axes = style.add_axes(figure, 10, 114, 38, 34)
    results = report.load("strength_over_time", "second")
    centers, strength = results["window centers"], results["strength"]
    axes.plot(centers, [s["value"] for s in strength], color=style.SILENCED, lw=0.8)
    for x, summary in zip(centers, strength):
        style.estimate(axes, x, summary, style.SILENCED)
    controls = report.load("same_age_control", "second")
    same_age = controls["strength of a control memory of the same age"]
    style.estimate(axes, 1.12, same_age, style.CONTROL)
    axes.set_xlim(0.2, 1.3)
    axes.set_ylim(0, 1)
    axes.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes.set_xticks([*centers, 1.12], [*(f"{x:g}" for x in centers), "Control"])
    axes.set_xlabel("Time after light (s)")
    axes.set_ylabel("Strength (share of control)")


def draw_trials_over_time(figure):
    style.panel_letter(figure, 57, 108, "H")
    trials = report.load_arrays("trials_over_time", "first")
    time, values = trials["window_centers"], trials["signal_values"]
    half_step = (time[1] - time[0]) / 2
    for i, (condition, title) in enumerate((("control", "Control"), ("silenced", "Both silenced"))):
        axes = style.add_axes(figure, 67 + 49 * i, 114, 46, 34)
        image = axes.imshow(
            trials[f"{condition}_density"],
            origin="lower",
            extent=(time[0] - half_step, time[-1] + half_step, values[0], values[-1]),
            aspect="auto",
            cmap=style.DENSITY,
            vmin=0,
            vmax=0.75,
        )
        for x in (0, config.DELAY):
            axes.axvline(x, color="black", lw=0.4, ls=(0, (3, 2)))
        axes.axhline(1, color="black", lw=0.4, ls=(0, (3, 2)))
        axes.set_title(title, pad=5)
        axes.set_xticks([0, config.LIGHT_END, config.DELAY], ["0", "0.8", "Go"])
        axes.set_yticks([-1, 0, 1, 2], ["-1", "0", "1", "2"] if i == 0 else [""] * 4)
        axes.set_xlabel("Time from start of delay (s)")
        if i == 0:
            axes.set_ylabel("Signal on single trials (control = 1)")
    axes.add_patch(
        Rectangle((0, 3.06), config.LIGHT_END, 0.11, fc=style.LIGHT_BAR, ec="none", clip_on=False)
    )
    bar_axes = style.add_axes(figure, 165, 116, 1.6, 13)
    bar = figure.colorbar(image, cax=bar_axes, ticks=[0, 0.7])
    bar.ax.set_yticklabels(["0", "0.7"])
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=1.2, pad=1)
    bar_axes.text(0, 1.1, "Density", transform=bar_axes.transAxes, fontsize=5.5, va="bottom")


def main():
    figure = style.new_figure(174, 158)
    draw_explanations(figure)
    draw_strength(figure)
    draw_trials_of_mice(figure)
    draw_distribution(figure)
    draw_model_comparison(figure)
    draw_model_comparison_of_mice(figure)
    draw_strength_over_time(figure)
    draw_trials_over_time(figure)
    style.save(figure, "figure3")


if __name__ == "__main__":
    main()
