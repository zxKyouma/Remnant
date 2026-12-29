"""Figure 1. The memory signal in ALM partially returns after bilateral silencing.

Needs neuron_preference, signal_over_time and decoding_over_time of the first group, performance
and separation_over_time of the second group and, for the brain in A, figures/brain_images.py.
"""

import numpy as np
import schematic
import style
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

from remnant import config, report

SAMPLE_ONSET = -1.3
DASHED = (0, (3, 2))
CHANCE = (0, (4, 3))
SINGLE_MOUSE = "#b8b8b8"
NO_SIDE = "#8f898c"
ONE_HEMISPHERE = style.SILENCED_TRIAL
CONDITIONS = (("control", "Control"), ("silenced", "Both silenced"))
PREFERENCE = LinearSegmentedColormap.from_list(
    "preference",
    [(0, "#4f4f4f"), (0.5, "#ffffff"), (0.68, "#f6b07c"), (0.86, "#c23b2e"), (1, "#4a0d18")],
)


def trial_axis(axes, light=True, labels=True):
    style.trial_time(axes, light, labels)
    axes.axvline(SAMPLE_ONSET, color=style.GUIDE, lw=0.4, ls=DASHED, zorder=1)


def image_trial_axis(axes, labels=True):
    """Trial axis for panels with an image: black lines at the start of the sample and delay."""
    for time in (SAMPLE_ONSET, 0):
        axes.axvline(time, color="black", lw=0.4, ls=DASHED, zorder=3)
    axes.set_xticks([-1.3, 0, 0.8, 1.7], ["-1.3", "0", "0.8", "1.7"] if labels else [])
    if labels:
        axes.set_xlabel("Time from start of delay (s)")


def light_bar(axes, y, height):
    bar = Rectangle((0, y), config.LIGHT_END, height, fc=style.LIGHT_BAR, ec="none", clip_on=False)
    axes.add_patch(bar)


def panel_b(figure, x, y):
    """Percent correct by hemisphere silenced, second group."""
    performance = report.load("performance", "second")
    axes = style.add_axes(figure, x, y, 30, 41)
    axes.axhline(50, color="black", lw=0.5, ls=CHANCE)
    mice = np.array(list(performance["percent correct of each mouse"].values()))
    axes.plot(range(4), mice.T, color=SINGLE_MOUSE, lw=0.4)
    kinds = (
        ("control", "None", style.CONTROL),
        ("left silenced", "Left", ONE_HEMISPHERE),
        ("right silenced", "Right", ONE_HEMISPHERE),
        ("both silenced", "Both", style.SILENCED),
    )
    for i, (kind, _, color) in enumerate(kinds):
        result = performance[f"percent correct, {kind}"]
        style.estimate(axes, i, result, color, size=3.8, width=1)
    axes.set_xlim(-0.3, 3.3)
    axes.set_ylim(45, 100)
    axes.set_yticks([50, 75, 100])
    axes.set_xticks(range(4), [label for _, label, _ in kinds])
    axes.set_xlabel("Light on")
    axes.set_ylabel("Correct (%)")


def panel_c(figure, x, y, neurons):
    """Spikes and average firing of three neurons."""
    time = config.FIRST_BIN + config.BIN * (np.arange(neurons["example_rates"].shape[-1]) + 0.5)
    for i, (spikes, rates) in enumerate(zip(neurons["example_spikes"], neurons["example_rates"])):
        left = x + 19 * i
        shown = (time > -1.6) & (time < config.DELAY)
        top = rates[:, :, shown].max() * 1.08
        for row, (_, label) in enumerate(CONDITIONS):
            axes = style.add_axes(figure, left, y + 23.5 * row, 15, 10.5)
            trial_axis(axes, light=row == 1)
            axes.axis("off")
            raster(axes, spikes[row], time)
            if i == 0:
                position = {"transform": axes.transAxes, "ha": "center", "va": "center"}
                axes.text(-0.62, 0, label, rotation=90, **position)
            if row == 0:
                axes.set_title(f"Neuron {i + 1}", y=1.171, pad=0, va="center")
            axes = style.add_axes(figure, left, y + 11 + 23.5 * row, 15, 10)
            trial_axis(axes, light=row == 1, labels=row == 1)
            for rate, color in zip(rates[row], (style.LEFT, style.RIGHT)):
                axes.plot(time, rate, color=color, lw=0.8)
            axes.set_ylim(0, top)
            axes.set_yticks([0, int(round(top / 2, -1)) or 10])
            if i != 1:
                axes.set_xlabel("")
            if i == 0:
                axes.set_ylabel("Spikes/s", labelpad=1)


def raster(axes, spikes, time):
    """One row per trial, left trials below right trials."""
    trials = spikes.shape[1]
    for side, color in enumerate((style.LEFT, style.RIGHT)):
        for trial, counts in enumerate(spikes[side]):
            row = side * trials + trial
            axes.vlines(time[counts > 0], row + 0.08, row + 0.92, color=color, lw=0.35)
    axes.set_ylim(0, 2 * trials)


def panel_d(figure, x, y, neurons):
    """Preference of all side-selective neurons over time."""
    time = neurons["time"]
    count = len(neurons["control_smoothed"])
    half_bin = (time[1] - time[0]) / 2
    for i, (condition, label) in enumerate(CONDITIONS):
        axes = style.add_axes(figure, x + 29 * i, y, 26, 84)
        image = axes.imshow(
            neurons[f"{condition}_smoothed"],
            aspect="auto",
            cmap=PREFERENCE,
            vmin=-1.4,
            vmax=1.4,
            extent=(time[0] - half_bin, time[-1] + half_bin, count, 0),
            interpolation="antialiased",
            rasterized=True,
        )
        image_trial_axis(axes)
        axes.xaxis.label.set_fontsize(5.5)
        axes.set_xlim(-1.6, 1.7)
        axes.set_yticks([1, count] if i == 0 else [])
        axes.text(0.5, 1.037, label, transform=axes.transAxes, ha="center", va="center")
        if i == 0:
            axes.set_ylabel("Neurons", labelpad=-4)
        else:
            light_bar(axes, -11, 7)
    scale = style.add_axes(figure, x + 57.5, y + 4, 1.8, 14)
    bar = figure.colorbar(image, cax=scale)
    bar.outline.set_linewidth(0.4)
    bar.set_ticks([-1.4, 0, 1.4], labels=["-1.4", "0", "1.4"])
    scale.text(
        -0.3,
        1.12,
        "Preference\n(s.d.)",
        transform=scale.transAxes,
        va="bottom",
        fontsize=5.5,
        linespacing=1.05,
    )


def colored_density(density, share_right):
    """RGB image: darker with more trials, purple or gold where right or left trials dominate."""
    left, right, neither = (np.array(to_rgb(c)) for c in (style.LEFT, style.RIGHT, NO_SIDE))
    balance = np.clip((share_right - 0.5) * 2.6, -1, 1)[..., None]
    hue = neither * (1 - np.abs(balance)) + np.where(balance < 0, left, right) * np.abs(balance)
    opacity = 0.95 * (density / density.max(0))[..., None]
    return np.clip(1 - opacity * (1 - hue), 0, 1)


def panel_e(figure, x, y, signal):
    """Distribution of the signal over all single trials."""
    limit = 2.4
    half_bin = (signal["time"][1] - signal["time"][0]) / 2
    for i, (condition, label) in enumerate(CONDITIONS):
        axes = style.add_axes(figure, x, y + 20.5 * i, 35, 17.5)
        times = signal[f"times_shown_{condition}"]
        axes.imshow(
            colored_density(signal[f"density_{condition}"], signal[f"share_right_{condition}"]),
            origin="lower",
            extent=(times[0] - half_bin, times[-1] + half_bin, -limit, limit),
            aspect="auto",
            interpolation="bilinear",
            rasterized=True,
            zorder=0,
        )
        for average, color in zip(signal[f"side_averages_{condition}"], (style.LEFT, style.RIGHT)):
            axes.plot(
                signal["time"], average, color=np.array(to_rgb(color)) * 0.62, lw=0.9, zorder=4
            )
        image_trial_axis(axes, labels=i == 1)
        axes.set_xlim(-1.55, config.DELAY)
        axes.set_ylim(-limit, limit)
        axes.set_yticks([-2, -1, 0, 1, 2], ["-2", "", "0", "", "2"])
        axes.set_ylabel("Signal")
        axes.text(-1.24, 2.32, label, va="top", zorder=6)
        if i == 1:
            light_bar(axes, 2.45, 0.3)


def panel_f(figure, x, y, signal):
    """Average signal as a share of the late control signal."""
    axes = style.add_axes(figure, x, y, 34.5, 38)
    trial_axis(axes)
    axes.axhline(0, color=style.GUIDE, lw=0.4)
    time = signal["window_centers"]
    for condition, color in (("control", style.CONTROL), ("silenced", style.SILENCED)):
        axes.plot(time, signal[f"mice_{condition}"].T, color=color, lw=0.3, alpha=0.2, zorder=2)
        interval = signal[f"interval_{condition}"]
        axes.fill_between(time, *interval, color=color, alpha=0.22, lw=0, zorder=3)
        axes.plot(time, signal[f"average_{condition}"], color=color, lw=1.3, zorder=4)
    axes.set_ylim(-0.35, 1.5)
    axes.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes.set_ylabel("Left/right signal (share of control)")
    axes.text(1.0, 1.2, "Control", ha="right")
    axes.text(1.66, -0.2, "Both silenced", ha="right", va="center")


def panel_g(figure, x, y):
    """Separation of single left and right trials, second group."""
    separation = report.load("separation_over_time", "second")
    windows = {
        "before the light": (-0.3, 0),
        "during the light": (0.2, 0.7),
        "0-0.3 s after": (0.8, 1.1),
        "0.3-0.6 s after": (1.1, 1.4),
        "0.6-0.9 s after": (1.4, 1.7),
    }
    axes = style.add_axes(figure, x, y, 22.5, 33)
    style.trial_time(axes)
    axes.axhline(0.5, color="black", lw=0.5, ls=CHANCE)
    centers = [np.mean(window) for window in windows.values()]
    for condition, color in (("control", style.CONTROL), ("silenced", style.SILENCED)):
        areas = [separation[f"{condition}, {window}"] for window in windows]
        axes.plot(centers, [area["value"] for area in areas], color=color, lw=0.8)
        for center, area in zip(centers, areas):
            style.estimate(axes, center, area, color, size=3, width=0.8)
    axes.set_xlim(-0.4, 1.7)
    axes.set_xticks([0, 0.8, 1.7], ["0", "0.8", "1.7"])
    axes.set_ylim(0.4, 1)
    axes.set_yticks([0.4, 0.6, 0.8, 1])
    axes.set_ylabel("Separation of trials (ROC area)", labelpad=1)


def panel_h(figure, x, y):
    """Decoder trained at one time and tested at another."""
    decoding = report.load_arrays("decoding_over_time", "first")
    time = decoding["time"]
    half_bin = (time[1] - time[0]) / 2
    start, stop = time[0] - half_bin, time[-1] + half_bin
    labels = ["-1.3", "0", "1.7"]
    for i, (condition, label) in enumerate(CONDITIONS):
        axes = style.add_axes(figure, x + 24.6 * i, y, 23, 23)
        image = axes.imshow(
            decoding[condition],
            origin="lower",
            extent=(start, stop, start, stop),
            cmap=style.DENSITY,
            vmin=0.5,
            vmax=0.92,
            interpolation="nearest",
        )
        for edge in (0, config.DELAY):
            axes.axvline(edge, color="black", lw=0.4, ls=DASHED)
            axes.axhline(edge, color="black", lw=0.4, ls=DASHED)
        axes.set_xticks([-1.3, 0, 1.7], labels)
        axes.set_yticks([-1.3, 0, 1.7], labels if i == 0 else [""] * 3)
        axes.set_xlabel("Time tested (s)")
        axes.text(0.5, 1.12, label, transform=axes.transAxes, ha="center", va="center")
        if i == 0:
            axes.set_ylabel("Time trained,\ncontrol trials (s)", labelpad=0)
        else:
            light_bar(axes, stop + 0.12, 0.17)
    scale = style.add_axes(figure, x, y + 31.6, 14, 1.5)
    bar = figure.colorbar(image, cax=scale, orientation="horizontal", ticks=[0.5, 0.7, 0.9])
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=1.2, pad=1)
    scale.text(1.08, 0.4, "ROC area", transform=scale.transAxes, va="center", fontsize=5.5)


def main():
    neurons = report.load_arrays("neuron_preference", "first")
    signal = report.load_arrays("signal_over_time", "first")
    figure = style.new_figure(174, 154)
    for letter, x, y in (
        ("A", 0, 0),
        ("B", 65, 0),
        ("C", 108, 0),
        ("D", 0, 56),
        ("E", 80, 56),
        ("F", 129, 56),
        ("G", 80, 109),
        ("H", 117, 109),
    ):
        style.panel_letter(figure, x, y, letter)
    schematic.draw(figure, 2, 1)
    panel_b(figure, 75, 4)
    panel_c(figure, 119, 4, neurons)
    panel_d(figure, 11, 62, neurons)
    panel_e(figure, 89, 62, signal)
    panel_f(figure, 137.5, 62, signal)
    panel_g(figure, 89, 113)
    panel_h(figure, 126, 116)
    style.save(figure, "figure1")


if __name__ == "__main__":
    main()
