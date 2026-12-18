"""
fs2_causal_diagram.py  --  Figure S2: what the testing adjustment assumes, and what it cannot do
==============================================================================================
An acyclic diagram that separates the unobserved quantities (susceptible pool, true pre-season and
in-season infections, the surveillance trend) from the observed ones (pre-season tests B,
pre-season counts from which the proxy and mean incidence are computed, observed season size,
outcome-period tests T).
  - The unmeasured surveillance trend U opens a path  counts <- U -> size  that can produce a
    correlation without the pool.  B is a measured descendant of U, so adjusting for B only
    partly accounts for that path; it does not block it, and it cannot identify U as the cause.
  - Pre-season testing also responds to the influenza already circulating (true infections ->
    B), so adjusting for B can remove some real signal of the pool.
  - T responds to the epidemic being predicted (in-season infections -> T -> observed size), so
    adjusting for T would remove part of the outcome; T is only a sensitivity adjustment.
An earlier version drew B as blocking the trend path and an arrow from the counts back to B,
which made a cycle; both are corrected here (fifth review).
No data are used; the figure is a schematic.
Writes: images/figS2_causal.png
Checks: layout checks L1-L6 of fig_common (no text outside the canvas, no overlapping text), and
        G1 the drawn graph is acyclic.
Run from the project root:  python scripts/fs2_causal_diagram.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as fc
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "images")
fc.apply_style()

W, H = 7.2, 3.6
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, 116)
ax.set_ylim(0, 58)
ax.axis("off")

# node: name -> (x centre, y centre, label, edge colour); axis units, aspect not fixed
NODES = {
    "U": (55, 52, "Surveillance trend $U$\n(not measured)", "#333333"),
    "B": (12, 31, "Pre-season tests $B$\n(adjusted for)", "#1F4E99"),
    "X": (44, 31, "Pre-season counts:\n" + r"$\langle\hat\lambda\rangle$, $\langle I\rangle$", "#333333"),
    "Y": (76, 31, "Observed\nseason size", "#333333"),
    "T": (105, 31, "Outcome tests $T$\n(sensitivity only)", "#6B6B6B"),
    "XI": (28, 10, "Pre-season\ninfections", "#A8650F"),
    "S": (55, 10, "Susceptible pool $S$\n(not observed)", "#A8650F"),
    "YI": (82, 10, "In-season\ninfections", "#A8650F"),
}
BW, BH = 19, 8
for k, (x, y, lab, col) in NODES.items():
    ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="white", ec=col, lw=1.1, zorder=2))
    ax.text(x, y, lab, ha="center", va="center", fontsize=7.5, color="black", zorder=3)


def border(c, d, pad=1.2):
    """Point where the ray from box centre c towards d leaves the box (plus a small gap)."""
    dx, dy = d[0] - c[0], d[1] - c[1]
    t = min((BW / 2 + pad) / abs(dx) if dx else 1e9, (BH / 2 + pad) / abs(dy) if dy else 1e9)
    return c[0] + t * dx, c[1] + t * dy


EDGES = []


def edge(a, b, style="-", col="#333333", rad=0.0):
    """Arrow from the border of box a to the border of box b."""
    EDGES.append((a, b))
    ca, cb = NODES[a][:2], NODES[b][:2]
    arr = FancyArrowPatch(border(ca, cb), border(cb, ca), arrowstyle="-|>", mutation_scale=9, lw=1.0,
                          color=col, linestyle=style, connectionstyle=f"arc3,rad={rad}", zorder=1)
    ax.add_patch(arr)


edge("U", "B"); edge("U", "X"); edge("U", "Y"); edge("U", "T")
edge("B", "X")
edge("S", "XI", col="#A8650F"); edge("S", "YI", col="#A8650F")
edge("XI", "X", col="#A8650F"); edge("YI", "Y", col="#A8650F")
edge("XI", "B", col="#6B6B6B", style="--")          # testing responds to circulating influenza
edge("YI", "T", col="#6B6B6B", style="--")          # testing responds to the epidemic
edge("T", "Y", col="#6B6B6B")
ax.text(9, 16.5, "testing responds to\ncirculating influenza", fontsize=7.5, color="#6B6B6B", ha="center", va="center")
ax.text(107, 16.5, "testing responds\nto the epidemic", fontsize=7.5, color="#6B6B6B", ha="center", va="center")

# G1: the drawn graph must be acyclic (depth-first search for a back edge)
succ = {}
for a_, b_ in EDGES:
    succ.setdefault(a_, []).append(b_)
state = {}


def has_cycle(v):
    state[v] = 1
    for w in succ.get(v, []):
        if state.get(w) == 1 or (state.get(w) is None and has_cycle(w)):
            return True
    state[v] = 2
    return False


if any(state.get(v) is None and has_cycle(v) for v in NODES):
    sys.exit("STOP G1: the causal diagram has a cycle")
print("G1 passed: the diagram is acyclic")

fc.check_and_save(fig, os.path.join(IMG, "figS2_causal.png"), W, H)
print("ALL CHECKS PASSED")
