"""Graphical abstract, 4 x 4 inches.

Top: average paths of the first group. The sheet lies between the left and right control paths and
the tubes are silenced trials. From left to right the left/right signal, in depth time, and in
height the overall activity. Bottom: weights of the instructed side and the previous lick, second
group. Needs population_path of the first group and previous_choice of the second.
"""

import matplotlib.pyplot as plt
import numpy as np
import style
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import CubicSpline

from remnant import config, report

LEFT, RIGHT, NEUTRAL = (np.array(to_rgb(c)) for c in (style.LEFT, style.RIGHT, "#eeeaf0"))
TIME_SCALE = 1.55
SHOWN = (-0.52, 1.72)
FLOOR = 0.2


def smooth_paths():
    """Times and paths (signal, activity x left, right x time) at 260 times of the trial."""
    average = report.load_arrays("population_path", "first")
    shown = (average["time"] > SHOWN[0]) & (average["time"] < SHOWN[1])
    time = average["time"][shown]
    paths = [average[name][..., shown] for name in ("control", "silenced")]
    fine = np.linspace(time[0], time[-1], 260)
    return fine, *(CubicSpline(time, path, axis=-1)(fine) for path in paths)


def draw_sheet(axes, time, control, step=4, columns=40):
    """Surface between the left and right control paths, gold on the left, purple on the right."""
    share = np.linspace(0, 1, columns + 1)
    signal, height = (path[0][:, None] * (1 - share) + path[1][:, None] * share for path in control)
    depth = TIME_SCALE * time
    lamp = np.array([-0.3, 0.5, 0.8])
    lamp /= np.linalg.norm(lamp)
    tiles, colors = [], []
    for i in range(0, len(time) - step, step):
        for j in range(0, columns, 2):
            corners = ((i, j), (i + step, j), (i + step, j + 2), (i, j + 2))
            tiles.append([(signal[a, b], depth[a], height[a, b]) for a, b in corners])
            slope = (height[i + step, j] - height[i, j]) / (depth[i + step] - depth[i])
            normal = np.array([0, -slope, 1]) / np.hypot(slope, 1)
            brightness = 0.72 + 0.34 * np.clip(normal @ lamp, 0, 1)
            middle = np.clip(signal[i : i + step + 1, j : j + 3].mean(), -1, 1)
            strength = abs(middle) ** 0.8
            hue = NEUTRAL * (1 - strength) + strength * (RIGHT if middle > 0 else LEFT)
            colors.append((*np.clip(hue * brightness, 0, 1), 0.86))
    axes.add_collection3d(
        Poly3DCollection(tiles, facecolors=colors, edgecolors=colors, linewidths=0.3, zorder=3)
    )


def draw_tube(axes, path, color, zorder, alpha=1, radius=0.021):
    """Shaded tube along a path (points x 3)."""
    along = np.gradient(path, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    across = np.cross(along, [1.0, 0.2, 0.1])
    across /= np.linalg.norm(across, axis=1)[:, None]
    third = np.cross(along, across)
    angle = np.linspace(0, 2 * np.pi, 17)
    circle = (
        np.cos(angle)[None, :, None] * across[:, None]
        + np.sin(angle)[None, :, None] * third[:, None]
    )
    wall = path[:, None] + radius * circle * [1, 1.1, 0.55]
    tiles, colors = [], []
    for i in range(0, len(path) - 2, 2):
        for j in range(16):
            tiles.append([wall[i, j], wall[i + 2, j], wall[i + 2, j + 1], wall[i, j + 1]])
            normal = np.cos(angle[j] + 0.2) * across[i] + np.sin(angle[j] + 0.2) * third[i]
            brightness = 0.62 + 0.5 * np.clip(normal @ [-0.3, -0.45, 0.84], 0, 1)
            colors.append(np.clip(color * brightness + 0.1 * max(0, brightness - 1), 0, 1))
    axes.add_collection3d(
        Poly3DCollection(
            tiles,
            facecolors=colors,
            edgecolors=colors,
            linewidths=0 if alpha < 1 else 0.1,
            alpha=alpha,
            zorder=zorder,
        )
    )


def draw_silenced_path(axes, time, silenced, control_height, color):
    """The path of silenced trials, faint where it lies behind the sheet."""
    path = np.column_stack([silenced[0], TIME_SCALE * time, silenced[1]])
    below = (path[:, 2] < control_height + 0.012) & (time > -0.02) & (time < 1.15)
    first, last = np.flatnonzero(below)[[0, -1]]
    draw_tube(axes, path[: first + 4], color, zorder=6)
    draw_tube(axes, path[max(first - 2, 0) : last + 3], color, zorder=2)
    draw_tube(axes, path[first + 4 : last - 2], color, zorder=3.5, alpha=0.16)
    draw_tube(axes, path[last - 2 :], color, zorder=6)


def draw_paths(
    figure, position=(-0.185, 0.12, 1.26, 0.94), label_size=10, light_label=(0.03, -0.085)
):
    time, control, silenced = smooth_paths()
    axes = figure.add_axes(position, projection="3d", computed_zorder=False)
    axes.set_proj_type("persp", focal_length=0.75)
    draw_sheet(axes, time, control)
    for side, color in enumerate((LEFT, RIGHT)):
        signal, height = control[:, side]
        axes.plot(signal, TIME_SCALE * time, height, color=color * 0.75, lw=0.9, zorder=4)
        draw_silenced_path(axes, time, silenced[:, side], control[1].mean(0), color)
    light = [(-0.17, 0), (0.17, 0), (0.17, config.LIGHT_END), (-0.17, config.LIGHT_END)]
    corners = [(x, TIME_SCALE * t, FLOOR) for x, t in light]
    axes.add_collection3d(
        Poly3DCollection([corners], facecolors=style.LIGHT_BAR, alpha=0.6, lw=0, zorder=0)
    )
    axes.set_xlim(-1.05, 1.05)
    axes.set_ylim(TIME_SCALE * time[0], TIME_SCALE * time[-1])
    axes.set_zlim(0.15, 1.3)
    axes.set_box_aspect((1.25, 1.9, 0.85))
    axes.view_init(28, -40)
    axes.set_axis_off()
    figure.canvas.draw()

    def label(point, text, shift, color):
        x, y, _ = proj3d.proj_transform(*point, axes.get_proj())
        place = figure.transFigure.inverted().transform(axes.transData.transform((x, y)))
        figure.text(*(place + shift), text, ha="center", color=color, fontsize=label_size)

    end = TIME_SCALE * time[-1]
    label((control[0, 0, -1], end, control[1, 0, -1]), "Left", (-0.055, 0.008), LEFT * 0.8)
    label((control[0, 1, -1], end, control[1, 1, -1]), "Right", (0.02, 0.03), RIGHT)
    middle = (0, TIME_SCALE * config.LIGHT_END / 2, FLOOR)
    label(middle, "Light silences both sides", light_label, style.SILENCED)


def draw_weights(figure):
    """Arrows from the weight on control trials to the weight on silenced trials."""
    results = report.load("previous_choice", "second")
    axes = figure.add_axes([0.36, 0.065, 0.50, 0.15])
    arrow = {
        "arrowstyle": "-|>,head_width=.22,head_length=.42",
        "color": style.SILENCED,
        "lw": 1.6,
        "shrinkA": 3,
        "shrinkB": 0,
    }
    for y, name in ((1, "instructed side"), (0, "previous lick")):
        control, silenced = (
            results[f"weight of {name}, {condition}"]["value"]
            for condition in ("control", "both silenced")
        )
        axes.plot([0, 70], [y, y], color="#ececec", lw=0.8, zorder=0)
        axes.annotate("", (silenced, y), (control, y), arrowprops=arrow)
        axes.plot(control, y, "o", ms=6, color="black", mew=0)
        if y == 1:
            above = {"ha": "center", "va": "bottom", "fontsize": 8.5}
            axes.text(control, 1.38, "normal", **above)
            axes.text(silenced, 1.38, "after silencing", color=style.SILENCED, **above)
    axes.set_xlim(0, 70)
    axes.set_ylim(-0.5, 1.5)
    axes.set_yticks([1, 0], ["Instruction", "Previous choice"], fontsize=10)
    axes.tick_params(length=0)
    axes.set_xticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)


def main():
    figure = plt.figure(figsize=(4, 4))
    draw_paths(figure)
    title = {"ha": "center", "fontsize": 12, "color": "black"}
    figure.text(0.5, 0.955, "The memory returns, but weaker", **title)
    figure.add_artist(plt.Line2D([0.06, 0.94], [0.315, 0.315], color="#d0d0d0", lw=0.8))
    figure.text(0.5, 0.255, "The previous choice gains influence", **title)
    draw_weights(figure)
    style.save(figure, "graphical_abstract")


if __name__ == "__main__":
    main()
