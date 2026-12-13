"""
fig_common.py  --  shared style and layout checks for the publication figures
============================================================================
Every figure script (f1_*.py ... f5_*.py) imports this module.  It uses plain
matplotlib only, so the figures can be rebuilt on any machine.

What it fixes for every figure
  * Width: J R Soc Interface allows 84 mm (one column) or 175 mm (two columns),
    at most 250 mm tall.  Figures are drawn at their final width and saved with
    the 'standard' bounding box, so the file is exactly that wide: nothing is
    rescaled later and the font sizes below are the printed sizes.
  * Fonts: Times New Roman, as the Royal Society asks (9 pt preferred, never below
    7.5 pt).  Where Times New Roman is not installed (Linux), Liberation Serif is used:
    it has the same character widths, so the layout is the same.  Two sizes: 9 pt for
    titles, axis labels and series names; 7.5 pt for tick labels, legends and notes.
  * Colours: one colour per estimator, used in every figure:
        <lambda> (the published proxy)   dark blue
        <I>      (mean incidence)        ochre
        G_hat    (growth term)           purple
        m_c      (corrected multiplier)  grey
    All reach at least 3:1 contrast on white and stay distinct for red-green
    colour blindness; each estimator also has its own marker shape.

check_and_save(fig, path, width_in, height_in, data_axes)
  Saves the PNG at 400 dpi and stops with a clear error if
    L1 the saved image is not exactly width_in x height_in;
    L2 any text is smaller than 7.5 pt (the journal's minimum);
    L3 any text runs outside the canvas;
    L4 two pieces of text overlap (titles, labels, ticks, notes, legends);
    L5 a legend or a note inside an axes covers plotted data (markers, line
       vertices, and points sampled along every drawn line segment);
    L6 the height exceeds the journal's 250 mm.
"""
import sys
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from PIL import Image

MM = 1 / 25.4
W_ONE, W_TWO, H_MAX = 84 * MM, 175 * MM, 250 * MM
DPI = 400
BASE, SMALL = 9, 7.5

COL = {"lam_mean": "#1F4E99", "mean_I": "#A8650F", "G_hat": "#6A3D9A", "m_c": "#6B6B6B"}
MARK = {"lam_mean": "o", "mean_I": "s", "G_hat": "D", "m_c": "^"}
NAME = {"lam_mean": r"$\langle\hat\lambda\rangle$", "mean_I": r"$\langle I\rangle$",
        "G_hat": r"$\hat G$", "m_c": r"$\hat m_c$"}
GREY = "#6B6B6B"


def _times_like():
    """First installed font of: Times New Roman, Liberation Serif, TeX Gyre Termes."""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"]:
        if name in have:
            return name
    return "serif"


def apply_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [_times_like()], "font.size": BASE,
        "mathtext.fontset": "stix",
        "axes.titlesize": BASE, "axes.labelsize": BASE, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.fontsize": SMALL, "legend.frameon": False, "lines.linewidth": 1.0,
        "savefig.dpi": DPI, "savefig.bbox": "standard", "pdf.fonttype": 42,
        "figure.dpi": 100})


def panel_letter(ax, letter, dx=-0.10, dy=1.02):
    """Bold lower-case panel letter just outside the axes' top-left corner (dx in axes units)."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold",
            ha="right", va="bottom")


def _texts(fig, r):
    """All visible, non-empty text artists.  Tick labels count only if their tick
    sits inside the axes' span (matplotlib does not draw the others)."""
    out, tick_ids = [], set()
    for ax in fig.axes:
        bb = ax.get_window_extent(r)
        for axis, horizontal in [(ax.xaxis, True), (ax.yaxis, False)]:
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    tick_ids.add(id(lab))
                    if not (lab.get_visible() and lab.get_text().strip()):
                        continue
                    e = lab.get_window_extent(r)
                    c = (e.x0 + e.x1) / 2 if horizontal else (e.y0 + e.y1) / 2
                    lo, hi = (bb.x0, bb.x1) if horizontal else (bb.y0, bb.y1)
                    if lo - 1 <= c <= hi + 1:
                        out.append(lab)
    for t in fig.findobj(Text):
        if id(t) in tick_ids or not t.get_visible() or not t.get_text().strip():
            continue
        out.append(t)
    return out


def check_and_save(fig, path, width_in, height_in, data_axes=None):
    if height_in > H_MAX + 1e-9:
        sys.exit(f"STOP L6: {path} is {height_in / MM:.0f} mm tall (max 250)")
    fig.savefig(path, dpi=DPI)
    im = Image.open(path)
    if abs(im.size[0] - round(width_in * DPI)) > 1 or abs(im.size[1] - round(height_in * DPI)) > 1:
        sys.exit(f"STOP L1: {path} is {im.size} px, expected {round(width_in*DPI)} x {round(height_in*DPI)}")
    fig.canvas.draw()                      # re-render at screen dpi before measuring
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = _texts(fig, r)
    boxes = []
    for t in texts:
        if t.get_fontsize() < SMALL - 1e-6:
            sys.exit(f"STOP L2: text '{t.get_text()}' is {t.get_fontsize()} pt (< 7.5)")
        bb = t.get_window_extent(r)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            sys.exit(f"STOP L3: text {t.get_text()!r} runs outside the figure (box {bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f}; figure {W:.0f} x {H:.0f} px at 100 dpi)")
        boxes.append((t.get_text(), bb))
    for (a, ba), (b, bb_) in itertools.combinations(boxes, 2):
        if ba.overlaps(bb_) and ba.width > 0 and bb_.width > 0:
            ov = min(ba.x1, bb_.x1) - max(ba.x0, bb_.x0), min(ba.y1, bb_.y1) - max(ba.y0, bb_.y0)
            if ov[0] > 0.5 and ov[1] > 0.5:
                sys.exit(f"STOP L4: texts overlap: '{a}' and '{b}'")
    for ax in (data_axes if data_axes is not None else fig.axes):
        pts = []
        for ln in ax.get_lines():
            if ln.get_visible() and len(ln.get_xdata()):
                xy = ln.get_xydata()           # unit-converted (dates become floats)
                d = ln.get_transform().transform(np.asarray(xy, float))
                d = d[np.isfinite(d).all(axis=1)]
                pts.append(d)
                if ln.get_linestyle() not in ("None", "none", "", " ") and len(d) > 1:
                    # sample along each segment (every ~2 px), so a line that only
                    # passes through a box, with no vertex inside it, is caught too
                    for p0, p1 in zip(d[:-1], d[1:]):
                        k = int(min(400, max(2, np.hypot(*(p1 - p0)) / 2)))
                        pts.append(p0 + np.linspace(0, 1, k)[:, None] * (p1 - p0))
        for col in ax.collections:
            off = col.get_offsets()
            if len(off) and col.get_visible():
                pts.append(col.get_offset_transform().transform(off))
        if not pts:
            continue
        P = np.vstack(pts)
        P = P[np.isfinite(P).all(axis=1)]
        covers = [("legend", ax.get_legend().get_window_extent(r))] if ax.get_legend() else []
        covers += [(f"note '{t.get_text()}'", t.get_window_extent(r)) for t in ax.texts
                   if t.get_visible() and t.get_text().strip()]
        for what, lb in covers:
            inside = (P[:, 0] > lb.x0) & (P[:, 0] < lb.x1) & (P[:, 1] > lb.y0) & (P[:, 1] < lb.y1)
            if inside.any():
                sys.exit(f"STOP L5: a {what} covers {int(inside.sum())} data point(s) in {path}")
    plt.close(fig)
    return im.size
