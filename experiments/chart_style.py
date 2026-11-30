"""Shared look of the README charts: Cmpnd fonts and colors, drawn with matplotlib.

Text is drawn as paths, so the SVGs need no fonts. Archivo stands in for the brand sans and IBM Plex
Mono for the numbers, from assets/fonts.
"""

import os
import tempfile

import matplotlib
from matplotlib.font_manager import FontProperties

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(ROOT, "assets", "fonts")
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["svg.hashsalt"] = "dspy-side-questions"  # stable element ids across runs


def archivo(weight):
    """A static instance of the variable Archivo font; matplotlib otherwise uses its default weight, 600."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    path = os.path.join(tempfile.mkdtemp(), f"Archivo-{weight}.ttf")
    instantiateVariableFont(TTFont(os.path.join(FONTS, "Archivo-Variable.ttf")), {"wght": weight, "wdth": 100}).save(path)
    return FontProperties(fname=path)


SANS = archivo(400)
SANS_MEDIUM = archivo(500)
MONO = FontProperties(fname=os.path.join(FONTS, "IBMPlexMono-Regular.ttf"))
MONO_MEDIUM = FontProperties(fname=os.path.join(FONTS, "IBMPlexMono-Medium.ttf"))

THEMES = {
    "light": dict(bg="#FFFFFF", ink="#1F1B18", label="#4F4742", muted="#67605B", rule="#E4E1DE", axis="#67605B",
                  base="#B7B1AD", ours="#025428", other="#164885"),
    "dark": dict(bg="#1F1B18", ink="#F2F4F6", label="#D1CDCA", muted="#9C9591", rule="#3A3532", axis="#9C9591",
                 base="#67605B", ours="#2E9E5E", other="#5B8BD6"),
}


def canvas(theme: str, width: float, height: float, side: float = 0.0):
    """A figure whose axes are in inches from the top left. `side` inches are cropped from each side,
    so content drawn from x = side to width - side fills the figure."""
    t = THEMES[theme]
    fig = plt.figure(figsize=(width - 2 * side, height), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(side, width - side)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax, t


def save(fig, path):
    metadata = {"Date": None} if path.endswith(".svg") else None  # no timestamp, so reruns diff clean
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata=metadata)
    plt.close(fig)


def write_all(draw, name):
    """assets/<name>.png and assets/<name>-{light,dark}.svg."""
    out = os.path.join(ROOT, "assets")
    draw("light", os.path.join(out, f"{name}.png"))
    draw("light", os.path.join(out, f"{name}-light.svg"))
    draw("dark", os.path.join(out, f"{name}-dark.svg"))
