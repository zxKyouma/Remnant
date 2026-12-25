"""Drawing of the task for Figure 1A. Sources and licenses of the images: assets/CREDITS.md."""

import json
from pathlib import Path

import numpy as np
import style
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Outline
from matplotlib.transforms import Affine2D

from remnant import config

HEAD = Path(__file__).parent / "assets" / "mouse_head.json"
BRAIN_IMAGES = config.RESULTS / "brain_images.npz"

INK = "#4a4a4a"
FUR = "#efedec"
EAR = "#e6dcd8"
SPOUT = "#d2d2d2"
HEAD_OUTLINE = "path6619"

# All positions are in mm on the page, measured from the lower left corner of the drawing.
WIDTH, HEIGHT = 68, 36
HEAD_X, HEAD_Y = 17, 0.4
HEAD_HEIGHT = 26.5
SLICE_X, SLICE_Y, SLICE_WIDTH = 39.5, 8.2, 21.5


def draw(figure, x, y):
    """Draws the task with its top left corner at x, y (mm). Needs 68 x 51 mm."""
    axes = style.add_axes(figure, x, y, WIDTH, HEIGHT)
    axes.set_xlim(0, WIDTH)
    axes.set_ylim(0, HEIGHT)
    axes.axis("off")
    outline, brain = draw_head(axes)
    nose = outline[:, 1].max()
    draw_spouts(axes, nose)
    draw_pole(axes, nose)
    if BRAIN_IMAGES.exists():
        with np.load(BRAIN_IMAGES) as images:
            draw_brain(axes, images, brain)
            draw_slice(axes, images)
    else:
        print(
            "Figure 1A is drawn without the brain images. To add them, get the files named in "
            "figures/assets/CREDITS.md and run figures/brain_images.py"
        )
    axes.set_xlim(0, WIDTH)
    axes.set_ylim(0, HEIGHT)
    draw_trial(style.add_axes(figure, x + 4, y + 37.2, 57, 13.5))


def draw_head(axes):
    """Draws the head from above. Returns points along its outline and the corners of the brain."""
    head = json.loads(HEAD.read_text())
    left, bottom, right, _ = head["brain"]
    _, lowest, _, highest = head["box"]
    scale = HEAD_HEIGHT / (highest - lowest)

    def place(points):
        points = np.asarray(points, float) - [(left + right) / 2, lowest]
        return points * scale + [HEAD_X, HEAD_Y]

    brain = place([head["brain"][:2], head["brain"][2:]])
    for shape in head["paths"]:
        path = Outline(place(shape["v"]), shape["c"])
        if shape["id"] == HEAD_OUTLINE:
            outline = np.concatenate([along(p) for p in path.to_polygons(closed_only=False)])
            fill_head(axes, outline, neck=brain[0, 1] + 0.6)
            axes.add_patch(
                PathPatch(
                    path, fc="none", ec=INK, lw=0.7, capstyle="round", joinstyle="round", zorder=3
                )
            )
            continue
        is_eye = shape["stroke"] != "none"
        axes.add_patch(
            PathPatch(
                path,
                fc="#1a1a1a" if shape["fill"] != "none" else "none",
                ec="#1a1a1a" if is_eye else "none",
                lw=0.3,
                alpha=1 if is_eye else 0.75,
                zorder=4,
            )
        )
    return outline, brain


def along(line):
    """Points at short distances along a line."""
    corners = np.arange(len(line))
    fine = np.linspace(0, len(line) - 1, len(line) * 40)
    return np.column_stack([np.interp(fine, corners, line[:, i]) for i in (0, 1)])


def fill_head(axes, outline, neck):
    """Fills the head between its left and right edge, and the two ears."""
    front = outline[outline[:, 1] > outline[:, 1].max() - 14.1]
    left, right = [], []
    for height in np.linspace(front[:, 1].max(), front[:, 1].min(), 60):
        across = front[np.abs(front[:, 1] - height) < 0.2, 0]
        left.append([across.min(), height])
        right.append([across.max(), height])
    back = [
        [HEAD_X - 6.5, 6.6],
        [HEAD_X - 4.4, neck],
        [HEAD_X + 4.4, neck],
        [HEAD_X + 6.5, 6.6],
    ]
    axes.add_patch(Polygon(left + back + right[::-1], fc=FUR, ec="none", zorder=1))
    for side in (-1, 1):
        ear = outline[(side * (outline[:, 0] - HEAD_X) > 6.2) & (outline[:, 1] < 10.4)]
        from_center = ear - ear.mean(0)
        order = np.argsort(np.arctan2(from_center[:, 0], from_center[:, 1]))
        axes.add_patch(Polygon(ear[order], fc=EAR, ec="none", zorder=1))


def draw_spouts(axes, nose):
    for side, color, name in ((-1, style.LEFT, "Left"), (1, style.RIGHT, "Right")):
        turned = Affine2D().rotate_deg(-16 * side).translate(HEAD_X + 1.75 * side, nose + 0.9)
        for length, fill, zorder in ((5.6, SPOUT, 6), (1.9, color, 7)):
            axes.add_patch(
                FancyBboxPatch(
                    (-0.55, 0),
                    1.1,
                    length,
                    boxstyle="round,pad=0,rounding_size=.35",
                    fc=fill,
                    ec=INK,
                    lw=0.4,
                    transform=turned + axes.transData,
                    zorder=zorder,
                )
            )
        align = "right" if side < 0 else "left"
        axes.text(HEAD_X + 4.6 * side, nose + 5.2, name, ha=align, va="center")


def draw_pole(axes, nose):
    x, y = HEAD_X + 7.4, nose - 1.1
    for shift, alpha in ((0, 1), (-3.4, 0.28)):
        axes.add_patch(
            Circle((x, y + shift), 0.85, fc="#7d7d7d", ec=INK, lw=0.4, alpha=alpha, zorder=8)
        )
    arrow = {"arrowstyle": "<|-|>", "lw": 0.5, "color": INK, "mutation_scale": 4}
    axes.annotate(
        "", (x + 1.9, y - 3.6), (x + 1.9, y + 0.3), arrowprops={**arrow, "shrinkA": 0, "shrinkB": 0}
    )
    axes.text(x + 3.1, y - 1.6, "Pole, front\nor back", va="center", linespacing=1.1)


def draw_brain(axes, images, brain):
    """The brain in the head, and a dashed line at the position of the slice."""
    surface = images["surface"]
    bottom, top = brain[:, 1]
    width = (top - bottom) * surface.shape[1] / surface.shape[0]
    left = HEAD_X - width / 2
    place_image(axes, surface, (left, left + width, bottom, top))
    row = images["surface_sites"][:, 1].mean()
    y = top - row / surface.shape[0] * (top - bottom)
    dashes = (0, (3, 2))
    axes.plot([left - 1.2, SLICE_X - 0.6], [y, y], color=INK, lw=0.5, ls=dashes, zorder=9)


def place_image(axes, image, extent):
    axes.imshow(image, extent=extent, zorder=5, interpolation="antialiased", aspect="auto")


def draw_slice(axes, images):
    """The slice through ALM with light and two shanks in each hemisphere, 1 mm deep."""
    section = images["section"]
    rows, columns = section.shape[:2]
    mm = SLICE_WIDTH / (columns * images["section_um_per_pixel"] / 1000)
    height = SLICE_WIDTH * rows / columns
    right = SLICE_X + SLICE_WIDTH
    place_image(axes, section, (SLICE_X, right, SLICE_Y, SLICE_Y + height))
    for column, row in images["section_sites"]:
        x = SLICE_X + column / columns * SLICE_WIDTH
        y = SLICE_Y + height - row / rows * height
        beam = [(-0.5, 1.35), (0.5, 1.35), (0.2, -0.05), (-0.2, -0.05)]
        corners = [(x + across * mm, y + up * mm) for across, up in beam]
        axes.add_patch(Polygon(corners, fc=style.LIGHT_BAR, ec="none", alpha=0.28, zorder=6))
        for shank in (x - 0.13 * mm, x + 0.13 * mm):
            corners = [
                (shank - 0.13, y + 1.15 * mm),
                (shank + 0.13, y + 1.15 * mm),
                (shank + 0.13, y - 0.85 * mm),
                (shank, y - mm),
                (shank - 0.13, y - 0.85 * mm),
            ]
            axes.add_patch(Polygon(corners, fc="#111111", ec="white", lw=0.15, zorder=8))
    middle = SLICE_X + SLICE_WIDTH / 2
    axes.text(middle, SLICE_Y - 1.1, "ALM, both sides", ha="center", va="center")
    scale_bar = [right - mm, right]
    axes.plot(scale_bar, [SLICE_Y + 0.4] * 2, color=INK, lw=0.9, solid_capstyle="butt")
    axes.text(right - 0.5 * mm, SLICE_Y + 1.6, "1 mm", ha="center", va="center", fontsize=5.5)


def draw_trial(axes):
    """Periods of a trial and the light, in seconds from the start of the delay."""
    axes.set_xlim(-1.75, 1.95)
    axes.set_ylim(0, 13.5)
    axes.axis("off")
    for start, stop, name, color in (
        (-1.3, 0, "Sample", "#ececec"),
        (0, config.DELAY, "Delay", "#d9d9d9"),
    ):
        axes.add_patch(Rectangle((start, 8.6), stop - start, 3.2, fc=color, ec="none"))
        axes.text((start + stop) / 2, 10.15, name, ha="center", va="center")
    axes.plot([config.DELAY] * 2, [8.6, 12.9], color=INK, lw=0.8)
    axes.text(1.75, 11.9, "Go", ha="left", va="center")
    ramp = [[0, 4], [0, 6.9], [0.6, 6.9], [config.LIGHT_END, 4]]
    axes.add_patch(Polygon(ramp, fc=style.LIGHT_BAR, ec="none"))
    for off in ((-1.3, 0), (config.LIGHT_END, config.DELAY)):
        axes.plot(off, [4, 4], color=style.LIGHT_BAR, lw=0.7)
    axes.text(-1.38, 5.3, "Light", ha="right", va="center")
    for time, label in ((-1.3, "-1.3"), (0, "0"), (0.8, "0.8"), (1.7, "1.7 s")):
        axes.plot([time, time], [2.6, 3.3], color=INK, lw=0.5)
        axes.text(time, 1.3, label, ha="center", va="center", fontsize=5.5)
