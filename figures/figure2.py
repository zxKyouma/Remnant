"""Figure 2. The returning signal is largely shared between hemispheres."""

import numpy as np
import style
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

from remnant import config, report

MAP_LIMIT = 1.75
DASHED = {"color": "black", "lw": 0.5, "ls": (0, (4, 3)), "zorder": 1}
DELAY_ONSET = {"color": "black", "lw": 0.4, "ls": (0, (3, 2))}

# Panel A: center of each cloud of simulated trials and its share of the trials.
AVERAGE = 0.38
SEPARATE = {(1, 1): 0.476, (1, -1): 0.214, (-1, 1): 0.214, (-1, -1): 0.095}
FULL_WRONG_OR_ABSENT = {(1, 1): 0.5, (0, 0): 0.38, (-1, -1): 0.12}
SIMULATED_TRIALS = 300


def hemisphere_axes(axes, limit, ticks, labels):
    """Signal in the left ALM against signal in the right ALM."""
    axes.set_aspect("equal")
    axes.set_xlim(-limit, limit)
    axes.set_ylim(-limit, limit)
    axes.axhline(0, color=style.GUIDE, lw=0.4, zorder=1)
    axes.axvline(0, color=style.GUIDE, lw=0.4, zorder=1)
    axes.set_xticks(ticks, [str(tick) for tick in ticks])
    axes.set_yticks(ticks, [str(tick) if labels else "" for tick in ticks])
    axes.set_xlabel("Signal in left ALM")
    if labels:
        axes.set_ylabel("Signal in right ALM", labelpad=1)


def simulated_clouds(clouds, rng):
    centers = np.array(list(clouds))
    shares = np.array(list(clouds.values()))
    chosen = rng.choice(len(centers), SIMULATED_TRIALS, p=shares / shares.sum())
    return centers[chosen] + rng.normal(0, 0.16, (SIMULATED_TRIALS, 2))


def simulated_weaker_state(rng):
    state = rng.normal(0, 0.3, SIMULATED_TRIALS)
    return AVERAGE + state[:, None] + rng.normal(0, 0.12, (SIMULATED_TRIALS, 2))


def draw_explanations(figure):
    style.panel_letter(figure, 0, 0, "A")
    rng = np.random.default_rng(3)
    explanations = {
        "Separate": simulated_clouds(SEPARATE, rng),
        "Full, wrong or absent": simulated_clouds(FULL_WRONG_OR_ABSENT, rng),
        "Weaker": simulated_weaker_state(rng),
    }
    for i, (title, trials) in enumerate(explanations.items()):
        axes = style.add_axes(figure, 9 + 31.5 * i, 7, 27.5, 27.5)
        hemisphere_axes(axes, MAP_LIMIT, [-1, 0, 1], labels=i == 0)
        axes.scatter(*trials.T, s=1.8, color="#8f8f8f", lw=0, zorder=2, rasterized=True)
        axes.plot(AVERAGE, AVERAGE, "+", color="black", ms=5.5, mew=1, zorder=6)
        axes.set_title(title)


def draw_density_of_trials(figure):
    style.panel_letter(figure, 107, 0, "B")
    trials = report.load_arrays("single_trial_distribution", "second")
    conditions = (
        ("control", "Control", style.CONTROL, "white"),
        ("silenced", "Both silenced", style.SILENCED, "black"),
    )
    for i, (condition, title, color, cross) in enumerate(conditions):
        axes = style.add_axes(figure, 115 + 31.5 * i, 7, 27.5, 27.5)
        hemisphere_axes(axes, MAP_LIMIT, [-1, 0, 1], labels=i == 0)
        density = trials[f"{condition}_map"]
        image = np.ones((*density.shape, 4))
        image[..., :3] = to_rgb(color)
        image[..., 3] = 0.95 * (density / density.max()) ** 0.75
        axes.imshow(
            image,
            extent=(-MAP_LIMIT, MAP_LIMIT) * 2,
            origin="lower",
            zorder=2,
            interpolation="bilinear",
        )
        axes.plot(*trials[condition].mean(1), "+", color=cross, ms=5, mew=0.9, zorder=6)
        axes.set_title(title)


def draw_example_trials(figure):
    style.panel_letter(figure, 0, 46, "C")
    example = report.load_arrays("example_trials", "first")
    neurons = len(example["in_right_hemisphere"])
    right = int(example["in_right_hemisphere"].sum())
    time = config.FIRST_BIN + config.BIN * (np.arange(example["spikes"].shape[2]) + 0.5)
    for i, title in enumerate(("Control", "Both silenced")):
        axes = style.add_axes(figure, 9 + 42.5 * i, 53, 39.5, 40.5)
        for row, spikes in enumerate(example["spikes"][i]):
            axes.vlines(time[spikes > 0], row + 0.05, row + 0.95, color="black", lw=0.35)
        axes.axhline(right, color="black", lw=0.4)
        axes.set_ylim(0, neurons)
        axes.set_yticks([])
        axes.set_title(title)
        style.trial_time(axes, light=i == 1)
        if i == 0:
            for middle, name in ((right / 2, "Right ALM"), ((right + neurons) / 2, "Left ALM")):
                axes.text(
                    -0.055,
                    middle / neurons,
                    name,
                    transform=axes.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                )


def draw_ordered_trials(figure):
    style.panel_letter(figure, 98, 46, "D")
    trials = report.load_arrays("trials_over_time", "first")
    time = trials["time"]
    half_bin = (time[1] - time[0]) / 2
    colors = LinearSegmentedColormap.from_list("side", [style.LEFT, "#ffffff", style.RIGHT])
    width, height = figure.mm
    for i, (condition, title) in enumerate((("control", "Control"), ("silenced", "Both silenced"))):
        x = 106 + 30 * i
        for j, hemisphere in enumerate(("Left", "Right")):
            axes = style.add_axes(figure, x + 14.2 * j, 56, 13.2, 37.5)
            image = axes.imshow(
                trials[f"{condition}_rows"][j],
                aspect="auto",
                origin="lower",
                cmap=colors,
                vmin=-1.6,
                vmax=1.6,
                extent=(time[0] - half_bin, time[-1] + half_bin, 0, 100),
                interpolation="bilinear",
            )
            axes.axvline(0, **DELAY_ONSET)
            axes.set_xlim(-1.6, 1.7)
            axes.set_xticks([0, 1.7], ["0", "1.7"])
            axes.set_yticks([0, 100] if i + j == 0 else [])
            axes.set_title(hemisphere, pad=2)
            if i + j == 0:
                axes.set_ylabel("Trials, ordered by left ALM (%)", labelpad=-5)
            if condition == "silenced":
                axes.add_patch(
                    Rectangle(
                        (0, -3),
                        config.LIGHT_END,
                        2,
                        fc=style.LIGHT_BAR,
                        ec="none",
                        clip_on=False,
                        zorder=9,
                    )
                )
        for y, text in ((49.5, title), (99.5, "Time (s)")):
            figure.text(
                (x + 13.7) / width, 1 - y / height, text, ha="center", va="center", fontsize=6
            )
    bar_axes = style.add_axes(figure, 166.6, 58, 1.6, 13)
    bar = figure.colorbar(image, cax=bar_axes)
    bar.outline.set_linewidth(0.4)
    bar.set_ticks([-1.6, 0, 1.6], labels=["-1.6", "0", "1.6"])
    bar.ax.tick_params(length=1.2, pad=1)
    bar_axes.text(
        1, 1.1, "Signal", transform=bar_axes.transAxes, ha="center", va="bottom", fontsize=5.5
    )


def draw_example_recordings(figure):
    style.panel_letter(figure, 0, 103, "E")
    trials = report.load_arrays("single_trial_distribution", "second")
    for i in range(3):
        axes = style.add_axes(figure, 9 + 31.5 * i, 109.5, 27.5, 27.5)
        hemisphere_axes(axes, 2.6, [-2, 0, 2], labels=i == 0)
        signal = trials[f"example{i}_signal"]
        light = trials[f"example{i}_light"]
        side = trials[f"example{i}_instructed_right"]
        control = signal[:, light == config.CONTROL]
        axes.scatter(*control, s=1.6, color="#c9c9c9", lw=0, zorder=2, rasterized=True)
        for v, color in ((0, style.LEFT), (1, style.RIGHT)):
            silenced = signal[:, (light == config.BOTH) & (side == v)]
            axes.scatter(*silenced, s=4, color=color, lw=0, zorder=3)
        axes.set_title(f"Recording {i + 1}")


def draw_shared_fraction(figure):
    style.panel_letter(figure, 105, 103, "F")
    axes = style.add_axes(figure, 115, 109.5, 20, 27.5)
    axes.axhline(1, **DASHED)
    for offset, group in ((-0.14, "second"), (0.14, "first")):
        results = report.load("shared_fraction_control", group)
        first = group == "first"
        style.estimate(axes, offset, results["control"], style.CONTROL, hollow=first)
        style.estimate(axes, 1 + offset, results["silenced"], style.SILENCED, hollow=first)
    axes.set_xlim(-0.5, 1.5)
    axes.set_ylim(0, 1.1)
    axes.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes.set_xticks([0, 1], ["Control", "Both"])
    axes.set_ylabel("Proportion shared")


def draw_correlation(figure):
    style.panel_letter(figure, 138, 103, "G")
    axes = style.add_axes(figure, 147, 109.5, 26.5, 27.5)
    axes.axhline(1, **DASHED)
    for offset, group in ((-0.06, "second"), (0.12, "first")):
        results = report.load("hemisphere_agreement", group)
        for x, measure in enumerate(("rank correlation", "without noise")):
            for shift, condition, color in (
                (-0.24, "control", style.CONTROL),
                (0.16, "silenced", style.SILENCED),
            ):
                summary = results[f"{measure}, {condition}"]
                style.estimate(axes, x + shift + offset, summary, color, hollow=group == "first")
    axes.set_xlim(-0.5, 1.5)
    axes.set_ylim(0, 1.8)
    axes.set_yticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"])
    axes.set_xticks([0, 1], ["As\nrecorded", "Noise\nremoved"])
    axes.set_ylabel("Left/right correlation")


def main():
    figure = style.new_figure(174, 147)
    draw_explanations(figure)
    draw_density_of_trials(figure)
    draw_example_trials(figure)
    draw_ordered_trials(figure)
    draw_example_recordings(figure)
    draw_shared_fraction(figure)
    draw_correlation(figure)
    style.save(figure, "figure2")


if __name__ == "__main__":
    main()
