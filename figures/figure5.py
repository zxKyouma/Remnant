"""Figure 5. The previous choice gains influence after bilateral silencing."""

import style
from matplotlib.patches import Rectangle

from remnant import config, report

WIDTH, HEIGHT = 174, 83
ROW, ROW_HEIGHT = 32, 41
DASHED = (0, (2, 2))
ONE_HEMISPHERE = "#efefef"
SIDE_LABEL = "#6e6e6e"
CONDITIONS = (("control", style.CONTROL), ("both silenced", style.SILENCED))


def horizontal_guide(axes, y):
    axes.axhline(y, color="black", lw=0.4, ls=DASHED, zorder=0)


def example_run(figure, run):
    axes = style.add_axes(figure, 19, 3, 154, 20)
    count = len(run["instructed"])
    axes.set_xlim(-1, count)
    axes.set_ylim(-0.9, 6.1)
    axes.axis("off")
    instructed_line, lick_line = 4.4, 1.7
    trials = zip(run["instructed"], run["lick"], run["light"])
    for i, (instructed, lick, light) in enumerate(trials):
        if light != config.CONTROL:
            color = style.LIGHT_AREA if light == config.BOTH else ONE_HEMISPHERE
            axes.add_patch(Rectangle((i - 0.5, 0.35), 1, 5.3, fc=color, ec="none", zorder=0))
        for line, side in ((instructed_line, instructed), (lick_line, lick)):
            if side != 0:
                axes.plot(
                    [i, i],
                    [line, line + 0.95 * side],
                    color="black",
                    lw=1.1,
                    solid_capstyle="butt",
                )
        repeats_previous_lick = i > 0 and lick == run["lick"][i - 1]
        if light == config.BOTH and lick == -instructed and repeats_previous_lick:
            axes.plot(i, 0, "^", ms=2.6, mfc="black", mec="none", clip_on=False)
    for line, name in ((instructed_line, "Instructed"), (lick_line, "Lick")):
        axes.plot([-0.6, count - 0.4], [line, line], color=style.GUIDE, lw=0.4, zorder=1)
        axes.text(-5, line, name, ha="right", va="center")
        for offset, side in ((0.68, "Right"), (-0.68, "Left")):
            axes.text(
                -1.2,
                line + offset,
                side,
                ha="right",
                va="center",
                fontsize=5.5,
                color=SIDE_LABEL,
            )
    axes.plot([count - 10.5, count - 0.5], [-0.55, -0.55], color="black", lw=0.7)
    axes.text(count - 11, -0.55, "10 trials", ha="right", va="center", fontsize=5.5)


def percent_correct(figure, results):
    mouse_colors = (style.CONTROL_MOUSE, style.SILENCED_MOUSE)
    for j, (condition, color) in enumerate(CONDITIONS):
        axes = style.add_axes(figure, 9 + 16.5 * j, ROW, 14.5, ROW_HEIGHT)
        horizontal_guide(axes, 50)
        for mouse in results["percent correct of each mouse"].values():
            axes.plot([0, 1], mouse[j], color=mouse_colors[j], lw=0.45, zorder=1)
        summaries = [
            results[f"percent correct, previous lick to the {side} side, {condition}"]
            for side in ("other", "same")
        ]
        axes.plot([0, 1], [s["value"] for s in summaries], color=color, lw=1, zorder=3)
        for x, summary in enumerate(summaries):
            axes.plot([x, x], [summary["low"], summary["high"]], color=color, lw=0.7, zorder=3)
        axes.set_xlim(-0.3, 1.3)
        axes.set_ylim(20, 102)
        axes.set_yticks([25, 50, 75, 100], ["25", "50", "75", "100"] if j == 0 else [""] * 4)
        axes.set_xticks([0, 1], ["Other", "Same"])
        axes.set_title(condition.capitalize(), color=color)
        if j == 0:
            axes.set_ylabel("Correct (%)", labelpad=0)
    figure.text(
        24.5 / WIDTH,
        1 - (ROW + ROW_HEIGHT + 4.05) / HEIGHT,
        "Side of previous lick",
        ha="center",
        va="top",
        fontsize=6,
    )


def weights_of_licks(figure, results):
    names = (
        "licks 4 to 8 back",
        "lick 3 back",
        "lick 2 back",
        "previous lick",
        "licks 2 to 6 ahead",
    )
    axes = style.add_axes(figure, 51.5, ROW, 31, ROW_HEIGHT)
    horizontal_guide(axes, 0)
    for offset, (condition, color) in zip((-0.09, 0.09), CONDITIONS):
        weights = [results[f"weight of {name}, {condition}"] for name in names]
        earlier = [weight["value"] for weight in weights[:4]]
        axes.plot([i + offset for i in range(4)], earlier, color=color, lw=0.8, zorder=2)
        for i, weight in enumerate(weights):
            style.estimate(axes, i + offset, weight, color)
    axes.set_xlim(-0.4, 4.5)
    axes.set_ylim(-10, 30)
    axes.set_yticks([0, 10, 20, 30])
    axes.set_xticks(range(5), ["-8 to\n-4", "-3", "-2", "-1", "2 to\n6"])
    axes.set_xlabel("Lick, relative to current trial")
    axes.set_ylabel("Weight on choice (points)", labelpad=1)
    axes.text(1.25, 27.5, "Control", ha="left")
    axes.text(1.25, 24.6, "Both silenced", ha="left", color=style.SILENCED)


def weights_of_each_mouse(figure, results):
    panels = (
        ("instructed side", (-8, 92), [0, 40, 80]),
        ("previous lick", (-14, 44), [0, 20, 40]),
    )
    for j, (name, limits, ticks) in enumerate(panels):
        axes = style.add_axes(figure, 94.5, ROW + 24 * j, 17, 17)
        axes.plot(limits, limits, color="black", lw=0.4, ls=DASHED, zorder=0)
        control, silenced = zip(*(mouse[name] for mouse in results["each mouse"].values()))
        axes.plot(control, silenced, "o", ms=2.2, mfc="none", mec="black", mew=0.5, zorder=3)
        axes.plot(
            results[f"weight of {name}, control"]["value"],
            results[f"weight of {name}, both silenced"]["value"],
            "+",
            ms=5,
            color=style.SILENCED,
            mew=1,
            zorder=4,
        )
        axes.set_xlim(limits)
        axes.set_ylim(limits)
        axes.set_xticks(ticks)
        axes.set_yticks(ticks)
        axes.set_title(name.capitalize(), pad=2)
        axes.set_ylabel("Silenced", labelpad=0)
    axes.set_xlabel("Weight, control (points)")


def second_dataset(figure, results):
    axes = style.add_axes(figure, 124.5, ROW, 12, ROW_HEIGHT)
    horizontal_guide(axes, 0)
    control, silenced = results["control weight"], results["silenced weight"]
    axes.plot([0, 1], [control["value"], silenced["value"]], color=style.GUIDE, lw=0.6, zorder=1)
    style.estimate(axes, 0, control, style.CONTROL)
    style.estimate(axes, 1, silenced, style.SILENCED)
    axes.set_xlim(-0.5, 1.5)
    axes.set_ylim(-10, 30)
    axes.set_yticks([0, 10, 20, 30])
    axes.set_xticks([0, 1], ["Control", "Both"])
    axes.set_ylabel("Weight of previous lick (points)", labelpad=1)
    axes.set_title("Second dataset")


def signal_shift(figure, results_of_group):
    for j, (group, results) in enumerate(results_of_group.items()):
        axes = style.add_axes(figure, 150 + 12.5 * j, ROW, 11, ROW_HEIGHT)
        horizontal_guide(axes, 0)
        for offset, (condition, color) in zip((-0.07, 0.07), CONDITIONS):
            leans = [results[f"{time}, previous lick, {condition}"] for time in ("before", "late")]
            values = [lean["value"] for lean in leans]
            axes.plot([offset, 1 + offset], values, color=color, lw=0.8, zorder=2)
            for x, lean in enumerate(leans):
                style.estimate(axes, x + offset, lean, color)
        axes.set_xlim(-0.4, 1.4)
        axes.set_ylim(-0.115, 0.14)
        axes.set_yticks([-0.1, 0, 0.1], ["-0.1", "0", "0.1"] if j == 0 else [""] * 3)
        axes.set_xticks([0, 1], ["Before", "Late"])
        axes.set_title(f"{group.capitalize()}\ngroup", linespacing=1)
        if j == 0:
            axes.set_ylabel("ALM signal toward previous lick", labelpad=0)


def main():
    choices = report.load("previous_choice", "second")
    figure = style.new_figure(WIDTH, HEIGHT)
    letters = (
        ("A", 0, 0),
        ("B", 0, 27),
        ("C", 43, 27),
        ("D", 86, 27),
        ("E", 116, 27),
        ("F", 141, 27),
    )
    for letter, x, y in letters:
        style.panel_letter(figure, x, y, letter)
    example_run(figure, choices["example run"])
    percent_correct(figure, choices)
    weights_of_licks(figure, choices)
    weights_of_each_mouse(figure, choices)
    second_dataset(figure, report.load("second_dataset_choices", "all"))
    shifts = {group: report.load("signal_shift", group) for group in ("second", "first")}
    signal_shift(figure, shifts)
    style.save(figure, "figure5")


if __name__ == "__main__":
    main()
