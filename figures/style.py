"""Look of the figures: 174 mm wide, Arial, one meaning per color."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from remnant import config

mpl.use("Agg")

MM = 1 / 25.4
CONTROL = "#000000"
SILENCED = "#2b5f9b"
SILENCED_MOUSE = "#adc1d8"
SILENCED_TRIAL = "#86a6c9"
CONTROL_MOUSE = "#bdbdbd"
LIGHT_BAR = "#7fb2e0"
LIGHT_AREA = "#e3eef9"
FULL_STATE = "#b0482f"
LEFT = "#d99a00"
RIGHT = "#6a3d9a"
GUIDE = "#8a8a8a"
DENSITY = LinearSegmentedColormap.from_list(
    "density", ["#ffffff", "#fbe3c8", "#f0a35e", "#c43c2b", "#4a0d18"]
)

mpl.rcParams.update(
    {
        "font.size": 6,
        "axes.labelsize": 6,
        "axes.titlesize": 6,
        "axes.titlepad": 3,
        "axes.labelpad": 2,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def use_arial():
    """Registers Arial, which matplotlib can miss if it was installed after its list was made."""
    for path in font_manager.findSystemFonts():
        if Path(path).name.lower().startswith("arial"):
            font_manager.fontManager.addfont(path)
    if any(font.name == "Arial" for font in font_manager.fontManager.ttflist):
        mpl.rcParams["font.family"] = "Arial"
    else:
        print("Arial is not installed. The figures are drawn with DejaVu Sans instead.")


use_arial()


def new_figure(width, height):
    """Figure with its size in mm."""
    figure = plt.figure(figsize=(width * MM, height * MM))
    figure.mm = (width, height)
    return figure


def add_axes(figure, x, y, width, height, **kwargs):
    """Axes with the top left corner at x, y, all in mm."""
    w, h = figure.mm
    return figure.add_axes([x / w, 1 - (y + height) / h, width / w, height / h], **kwargs)


def panel_letter(figure, x, y, letter):
    w, h = figure.mm
    figure.text(x / w, 1 - y / h, letter, fontsize=9, fontweight="bold", va="top", ha="left")


def estimate(axes, x, summary, color, size=2.6, hollow=False, width=0.7):
    """Point with a vertical 95% interval, from a dict with value, low and high."""
    axes.plot(
        [x, x],
        [summary["low"], summary["high"]],
        color=color,
        lw=width,
        zorder=3,
        solid_capstyle="butt",
    )
    axes.plot(
        x,
        summary["value"],
        "o",
        ms=size,
        mfc="white" if hollow else color,
        mec=color,
        mew=0.6 if hollow else 0,
        zorder=4,
    )


def horizontal_estimate(axes, y, summary, color, hollow=False):
    axes.plot(
        [summary["low"], summary["high"]],
        [y, y],
        color=color,
        lw=0.7,
        zorder=3,
        solid_capstyle="butt",
    )
    axes.plot(
        summary["value"],
        y,
        "o",
        ms=2.6,
        mfc="white" if hollow else color,
        mec=color,
        mew=0.6 if hollow else 0,
        zorder=4,
    )


def trial_time(axes, light=True, labels=True):
    """Time axis of one trial with the light period shaded and delay onset marked."""
    if light:
        axes.axvspan(0, config.LIGHT_END, color=LIGHT_AREA, lw=0, zorder=0)
    axes.axvline(0, color=GUIDE, lw=0.4, ls=(0, (3, 2)), zorder=1)
    axes.set_xlim(-1.6, 1.7)
    axes.set_xticks([-1.3, 0, 0.8, 1.7], ["-1.3", "0", "0.8", "1.7"] if labels else [])
    if labels:
        axes.set_xlabel("Time from start of delay (s)")


def save(figure, name):
    folder = config.RESULTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.pdf")
    figure.savefig(folder / f"{name}.png", dpi=600)
    plt.close(figure)
    print(folder / f"{name}.pdf")
