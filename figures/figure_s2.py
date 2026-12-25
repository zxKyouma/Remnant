"""Figure S2. The midbrain keeps part of the left/right signal during bilateral silencing of ALM.

Needs kept_signal of both groups, the recordings of the first 14 mice and the Allen brain surface
(`python -m remnant.download atlas`).
"""

import matplotlib as mpl
import numpy as np
import style
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

from remnant import areas, atlas, report, second_dataset

KEPT = LinearSegmentedColormap.from_list(
    "kept", ["#2b5f9b", "#a99fb0", "#f0a35e", "#c43c2b", "#5a0f1a"]
)
KEPT_LIMIT = 0.45
MIDBRAIN = "#8e1f1f"
MIDBRAIN_MOUSE = "#d8a097"
ORDER = ("Midbrain", "Hindbrain", "Striatum", "Thalamus", "Other frontal", "ALM")
JITTER = 40
"""Standard deviation in um of the random displacement of the neurons."""
CENTER = np.array([6600, 3700, 5700])
"""Center of the view in um: anterior-posterior, dorsal-ventral, left-right."""
WIDTH = 1300


def recorded_neurons():
    positions, groups = [], []
    for path in second_dataset.recordings("first", "units"):
        recording = second_dataset.load(path)
        positions.append(recording.position)
        groups.append(recording.area)
    positions, groups = np.concatenate(positions), np.concatenate(groups)
    return positions[groups != ""].astype(float), groups[groups != ""]


def upright(points):
    """From atlas axes to right, front, up."""
    ap, dv, ml = (points - CENTER).T
    return np.column_stack([ml, -ap, -dv])


def rotation(turn, tilt):
    a, b = np.radians(turn), np.radians(tilt)
    around = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    up = [[1, 0, 0], [0, np.sin(b), np.cos(b)], [0, -np.cos(b), np.sin(b)]]
    return np.array(up) @ np.array(around)


def glass_brain(surface, turned, rng):
    """Image of the surface that is darker where it is seen edge on, and its extent in um."""
    corners, triangles, normals = surface
    points = upright(corners) @ turned.T
    normals = np.column_stack([normals[:, 2], -normals[:, 0], -normals[:, 1]]) @ turned.T
    low, high = points[:, :2].min(0) - 200, points[:, :2].max(0) + 200
    scale = WIDTH / (high - low)[0]
    height = int((high - low)[1] * scale)
    corner = points[triangles]
    area = np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    )
    samples = np.clip((area / 2 * scale * scale * 2.5).astype(int) + 2, 2, 1500)
    triangle = np.repeat(np.arange(len(corner)), samples)
    s, r = np.sqrt(rng.random(len(triangle))), rng.random(len(triangle))
    mix = np.column_stack([1 - s, s * (1 - r), s * r])[:, :, None]
    place = (corner[triangle] * mix).sum(1)
    normal = (normals[triangles][triangle] * mix).sum(1)
    normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-9
    edge = (1 - np.abs(normal[:, 2])) ** 2.2
    column = ((place[:, 0] - low[0]) * scale).astype(int).clip(0, WIDTH - 1)
    row = ((place[:, 1] - low[1]) * scale).astype(int).clip(0, height - 1)
    pixel = row * WIDTH + column
    count = np.bincount(pixel, minlength=height * WIDTH).reshape(height, WIDTH).astype(float)
    total = np.bincount(pixel, edge, minlength=height * WIDTH).reshape(height, WIDTH)
    smooth = gaussian_filter(total, 2.2) / np.maximum(gaussian_filter(count, 2.2), 0.3)
    image = np.zeros((height, WIDTH, 4))
    image[..., :3] = (0.50, 0.52, 0.58)
    image[..., 3] = np.clip(smooth * 1.05, 0, 0.62) + 0.05 * (gaussian_filter(count, 2.8) > 0.4)
    return image, (low[0], high[0], low[1], high[1])


def brain_view(axes, surface, positions, kept, turn, tilt, rng):
    turned = rotation(turn, tilt)
    image, extent = glass_brain(surface, turned, rng)
    neurons = upright(positions) @ turned.T
    order = np.argsort(neurons[:, 2])
    axes.scatter(
        neurons[order, 0],
        neurons[order, 1],
        s=0.7,
        c=kept[order],
        cmap=KEPT,
        vmin=0,
        vmax=KEPT_LIMIT,
        lw=0,
        alpha=0.6,
        zorder=2,
        rasterized=True,
    )
    axes.imshow(image, origin="lower", extent=extent, zorder=3, rasterized=True)
    axes.set_xlim(extent[:2])
    axes.set_ylim(extent[2:])
    axes.set_aspect("equal")
    axes.axis("off")


def color_bar(figure):
    axes = style.add_axes(figure, 160, 22, 2.2, 24)
    scale = mpl.cm.ScalarMappable(mpl.colors.Normalize(0, KEPT_LIMIT), KEPT)
    bar = figure.colorbar(scale, cax=axes, ticks=[0, 0.1, 0.2, 0.3, 0.4])
    bar.outline.set_linewidth(0.4)
    axes.tick_params(width=0.4, length=1.5)
    axes.set_title("Signal kept\nin the light", pad=4)


def share_of_each_area(axes, results):
    axes.axvline(0, color=style.GUIDE, lw=0.4)
    for y, area in enumerate(ORDER):
        share = results[area]["kept share"]
        style.horizontal_estimate(axes, y, share, KEPT(share["value"] / KEPT_LIMIT))
    axes.set_yticks(range(len(ORDER)), ORDER)
    axes.tick_params(axis="y", length=0)
    axes.set_ylim(-0.6, 5.6)
    axes.set_xlim(-0.03, 0.6)
    axes.set_xticks([0, 0.2, 0.4, 0.6])
    axes.set_xlabel("Share of signal kept")


def share_of_each_mouse(axes, results, title):
    alm = results["ALM"]["kept share of each mouse"]
    midbrain = results["Midbrain"]["kept share of each mouse"]
    axes.axhline(0, color=style.GUIDE, lw=0.4)
    for mouse in alm.keys() & midbrain.keys():
        axes.plot([0, 1], [alm[mouse], midbrain[mouse]], color="#c4c4c4", lw=0.5, zorder=1)
    for x, shares, color in ((0, alm, style.SILENCED_MOUSE), (1, midbrain, MIDBRAIN_MOUSE)):
        axes.plot([x] * len(shares), shares.values(), "o", ms=1.8, color=color, mew=0, zorder=2)
    style.estimate(axes, -0.17, results["ALM"]["kept share"], style.SILENCED)
    style.estimate(axes, 1.17, results["Midbrain"]["kept share"], MIDBRAIN)
    axes.set_xlim(-0.45, 1.45)
    axes.set_ylim(-0.7, 1.02)
    axes.set_xticks([0, 1], ["ALM", "Midbrain"])
    axes.set_yticks([-0.5, 0, 0.5, 1])
    axes.set_title(title, pad=3)


def main():
    results = {group: report.load("kept_signal", group) for group in ("first", "second")}
    positions, groups = recorded_neurons()
    share = {area: results["first"][area]["kept share"]["value"] for area in areas.NAMES}
    kept = np.array([share[group] for group in groups])
    rng = np.random.default_rng(0)
    positions += rng.normal(0, JITTER, positions.shape)
    positions = positions[:, ::-1]  # from left-right first to anterior-posterior first
    surface = atlas.load_brain_surface()

    figure = style.new_figure(174, 117)
    style.panel_letter(figure, 0, 0, "A")
    side, top = style.add_axes(figure, 2, 3, 92, 64), style.add_axes(figure, 98, 2, 54, 66)
    brain_view(side, surface, positions, kept, -62, 24, rng)
    brain_view(top, surface, positions, kept, 0, 89.9, rng)
    color_bar(figure)

    style.panel_letter(figure, 0, 71, "B")
    share_of_each_area(style.add_axes(figure, 26, 79, 34, 32), results["first"])

    style.panel_letter(figure, 68, 71, "C")
    for x, group, title in ((82, "first", "First 14 mice"), (130, "second", "Other 14 mice")):
        axes = style.add_axes(figure, x, 79, 38, 32)
        share_of_each_mouse(axes, results[group], title)
        if group == "first":
            axes.set_ylabel("Share of signal kept")
    style.save(figure, "figure_s2")


if __name__ == "__main__":
    main()
