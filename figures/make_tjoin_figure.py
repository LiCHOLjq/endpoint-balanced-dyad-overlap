"""Render a two-event example with one compulsory bridge and a three-edge T-join."""

from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


TEAL, GRAY, RUST, INK = "#16536c", "#58636a", "#93451e", "#253238"
EDGES = (
    ("u1", "v1"), ("u1", "v2"), ("u1", "v3"),
    ("u2", "v1"), ("u2", "v2"), ("u2", "v3"), ("u2", "v4"),
)
FOLD_A = (0, 1, 2, 2, 1, 0, 1)
BRIDGE = ("u2", "v4")
JOIN = {("u1", "v2"), ("u2", "v2"), BRIDGE}
ODD = {"u1", "v4"}
POSITION = {
    "u1": (0, 0), "u2": (2.04, 0), "v4": (3.31, 0),
    "v1": (1.02, .87), "v2": (1.02, 0), "v3": (1.02, -.87),
}


def verify():
    degree = Counter(node for edge in EDGES for node in edge)
    assert {node for node, d in degree.items() if d % 2} == ODD
    feasible = []
    for counts in product(range(3), repeat=len(EDGES)):
        fold_degree = Counter()
        for (u, v), count in zip(EDGES, counts):
            fold_degree[u] += count
            fold_degree[v] += count
        # A vertex with d incident two-event dyads has exactly d events in A.
        if sum(counts) == len(EDGES) and fold_degree == degree:
            feasible.append(counts)
    split_sets = [{e for e, x in zip(EDGES, counts) if x == 1} for counts in feasible]
    assert FOLD_A in feasible
    assert {e for e, x in zip(EDGES, FOLD_A) if x == 1} == JOIN
    assert set.intersection(*split_sets) == {BRIDGE}
    assert min(map(len, split_sets)) == len(JOIN) == 3
    print(f"Checked {3**len(EDGES)} allocations, including {len(feasible)} admissible folds.")


def draw(ax, allocation):
    for edge, count in zip(EDGES, FOLD_A):
        u, v = edge
        (x0, y0), (x1, y1) = POSITION[u], POSITION[v]
        highlighted = edge in JOIN if allocation else edge == BRIDGE
        color = (TEAL if allocation else RUST) if highlighted else GRAY
        style = (0, (3.2, 1.65)) if edge == BRIDGE and not allocation else "-"
        ax.plot([x0, x1], [y0, y1], color=color, ls=style,
                lw=2.35 if highlighted else 1.15, solid_capstyle="round", zorder=1)
        if allocation or edge == BRIDGE:
            label = str(count) if allocation else "bridge"
            midx, midy = (x0+x1)/2, (y0+y1)/2
            if y1:
                midx += -.10 if x0 < x1 else .10
                midy += .11 if y1 > 0 else -.11
            else:
                midy += .17
            ax.text(midx, midy, label, ha="center", va="center", color=color,
                    fontsize=9 if allocation else 8.5,
                    fontweight="bold" if allocation and highlighted else "normal")
    for node, (x, y) in POSITION.items():
        odd = node in ODD
        ax.scatter(x, y, s=235, marker="o" if node.startswith("u") else "s",
                   facecolors=TEAL if odd else "white",
                   edgecolors=TEAL if odd else INK, linewidths=1.1, zorder=3)
        ax.text(x, y, "$"+node[0]+"_"+node[1]+"$", color="white" if odd else INK,
                ha="center", va="center", fontsize=9, zorder=4)
    ax.set(xlim=(-.28, 3.60), ylim=(-1.16, 1.16), aspect="equal")
    ax.set_axis_off()


def main():
    verify()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "text.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.28, 2.18))
    fig.subplots_adjust(left=.015, right=.99, bottom=.19, top=.83, wspace=.10)
    for ax, allocation, title, note in zip(
        axes, [False, True],
        [r"(a) Compulsory dyads  $|F|=1$", r"(b) Optimal fold A allocation  $K=3$"],
        ["Filled nodes have odd support degree.", "Labels count fold A events on each edge."],
    ):
        draw(ax, allocation)
        ax.set_title(title, loc="left", fontsize=9.4, fontweight="semibold", pad=7)
        ax.text(.5, -.09, note, transform=ax.transAxes, ha="center", va="top", fontsize=8.4)
    fig.savefig(Path(__file__).with_name("tjoin_example.pdf"), bbox_inches="tight",
                pad_inches=.045, metadata={"Title": "Compulsory bridge and minimum T-join",
                                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
