"""Shared figure style; `import style` applies it. Palette = dataviz-skill reference instance,
checked with its validate_palette.js (light mode). Print figures: vector PDF, sized in inches."""
import matplotlib as mpl
from cycler import cycler

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"  # text, secondary text, grid, baseline
# Categorical, fixed slot order (never cycle past 8). Slots 2-5 are < 3:1 on white: direct-label them.
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Sequential blue, steps 100..700 (magnitude, e.g. heatmaps).
BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
        "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SPLIT = {"train": "#84b9f3", "val": "#257de0", "test": "#0f4a96"}  # ordinal in time: blue 250/450/650
STAGE = ["#ff9464", "#de5e13", "#a74201", "#6c2800"]  # ordinal pipeline stages: orange at blue 250/400/550/700 L
FULL, HALF = 6.5, 3.2  # figure widths (in): text width of a 1in-margin article / side-by-side

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.titlelocation": "left",
    "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": INK2,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.major.size": 3, "ytick.major.size": 0, "xtick.major.width": 0.6,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.prop_cycle": cycler(color=CAT), "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "patch.linewidth": 0,
    "legend.frameon": False, "legend.handlelength": 1.0, "legend.handleheight": 1.0,
    "figure.constrained_layout.use": True, "pdf.fonttype": 42,
})
