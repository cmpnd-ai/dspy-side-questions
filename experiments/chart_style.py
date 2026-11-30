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


def grouped(groups, title, columns, footnote, theme, path, percent=False):
    """Horizontal bars in labeled groups, with a value, its gain over the group's first row, and text columns.

    groups: (title, subtitle or None, metric name, rows); rows: (label, color, value, {column: text}).
    columns: the text column names, drawn right of the gain. Values run from 0 to 1, shown as scores
    or, with percent, as percentages."""
    fmt = (lambda v: f"{v:.1%}") if percent else (lambda v: f"{v:.3f}")
    gain_fmt = (lambda d: f"{d * 100:+.1f}") if percent else (lambda d: f"{d:+.3f}")
    tick_fmt = (lambda v: f"{v:.0%}") if percent else (lambda v: f"{v:.1f}")
    left, x0, right = 0.42, 3.3, 11.58        # label column, bar origin, right edge
    gain_x = right - 1.0 * len(columns)
    val_x = gain_x - 0.85
    scale = val_x - x0 - 0.85                 # inches for a score of 1
    col_x = [right - (len(columns) - 1 - i) * 1.0 for i in range(len(columns))]
    head_h, sub_h, row_h, bar_h, gap = 0.42, 0.28, 0.315, 0.205, 0.3
    top = 0.7
    H = top + sum(head_h + (sub_h if sub else 0) + len(rows) * row_h + gap for _, sub, _, rows in groups) + 1.05
    fig, ax, t = canvas(theme, 12.0, H, side=left - 0.02)

    ax.text(left, 0.42, title, fontproperties=SANS_MEDIUM, fontsize=14.5, color=t["ink"], va="center")
    y = top
    for name, sub, metric, rows in groups:
        ax.text(left, y + head_h * 0.55, name, fontproperties=SANS_MEDIUM, fontsize=12.5, color=t["ink"], va="center")
        for x, h in [(val_x, metric), (gain_x, "gain")] + list(zip(col_x, columns)):
            ax.text(x, y + head_h * 0.6, h, fontproperties=MONO, fontsize=10, color=t["muted"], ha="right", va="center")
        y += head_h
        if sub:
            ax.text(left, y + sub_h * 0.4, sub, fontproperties=SANS, fontsize=11, color=t["label"], va="center")
            y += sub_h
        ax.plot([left, right], [y, y], color=t["rule"], lw=1.2)
        group_top = y
        base = rows[0][2]
        for i, (label, color, value, texts) in enumerate(rows):
            mid = y + row_h / 2
            ax.text(left, mid, label, fontproperties=SANS, fontsize=12, color=t["label"], va="center")
            ax.add_patch(plt.Rectangle((x0, mid - bar_h / 2), max(value, 0) * scale, bar_h, color=t[color], lw=0))
            ax.text(val_x, mid, fmt(value), fontproperties=MONO_MEDIUM, fontsize=12, color=t["ink"], ha="right",
                    va="center")
            if i:
                ax.text(gain_x, mid, gain_fmt(value - base),
                        fontproperties=MONO, fontsize=12, color=t["muted"], ha="right", va="center")
            for x, c in zip(col_x, columns):
                ax.text(x, mid, texts.get(c, ""), fontproperties=MONO, fontsize=12, color=t["muted"], ha="right",
                        va="center")
            y += row_h
            ax.plot([left, right], [y, y], color=t["rule"], lw=1.2)
        ax.plot([x0, x0], [group_top, y], color=t["axis"], lw=1.4)
        y += gap

    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        ax.text(x0 + v * scale, y - gap + 0.22, tick_fmt(v), fontproperties=MONO,
                fontsize=10, color=t["muted"], ha="center", va="center")
    for i, line in enumerate(footnote):
        ax.text(left, H - 0.72 + i * 0.2, line, fontproperties=MONO, fontsize=10, color=t["muted"], va="center")
    save(fig, path)
