"""Shared chart style (reference palette, validated: first three categorical slots)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CRITICAL, GOOD = "#dc3c3d", "#0aac23"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA]


def setup():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False, "text.color": TEXT,
        "axes.titlelocation": "left",
    })


def end_label(ax, x, y, text, color=TEXT):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=color)


def mm(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"${v / 1e6:,.0f}mm" if abs(v) >= 1e6 or v == 0 else f"${v / 1e3:,.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)
