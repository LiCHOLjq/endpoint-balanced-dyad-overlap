"""Draw the augmented network and a sharp single-dyad cut certificate."""
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


INK = "#253238"
BLUE = "#195771"
GOLD = "#926628"
GRAY = "#707b80"

# Group vertices by side of the cut. Each side contains both original roles.
POSITION = {
    "s": (.6, 1.86), "t": (3.0, 1.86),
    "u_1": (.6, 1.02), "v_1": (3.0, 1.02),
    "v_2": (.6, .18), "u_2": (3.0, .18),
}
EDGES = [
    ("u_1", "v_1", 5), ("u_1", "v_2", 4), ("v_1", "u_2", 4),
    ("u_1", "s", 1), ("s", "t", 1), ("t", "v_1", 1),
]


def verify_example():
    feasible = []
    for target, upper_right, lower_left in product(range(6), range(5), range(5)):
        counts = (target, upper_right, lower_left)
        if sum(counts) != 6:
            continue
        role_totals = (target + upper_right, lower_left,
                       target + lower_left, upper_right)
        if all(abs(2*x - d) <= 1 for x, d in zip(role_totals, (9, 4, 9, 4))):
            feasible.append(counts)
    assert feasible == [(2, 2, 2)]


def draw_panel(ax, deleted):
    for u, v, capacity in EDGES:
        target = (u, v) == ("u_1", "v_1")
        if target and deleted:
            continue
        route = capacity == 1 and deleted
        color = BLUE if target or route else GRAY
        x0, y0 = POSITION[u]
        x1, y1 = POSITION[v]
        ax.plot((x0, x1), (y0, y1), color=color,
                linewidth=2.3 if target or route else 1.25,
                solid_capstyle="round", zorder=2)
        if route:
            arrow_start = (x0 + .39*(x1-x0), y0 + .39*(y1-y0))
            arrow_end = (x0 + .60*(x1-x0), y0 + .60*(y1-y0))
            ax.add_patch(FancyArrowPatch(arrow_start, arrow_end, arrowstyle="-|>",
                                         color=color, mutation_scale=10, lw=1, zorder=3))
        midx, midy = (x0+x1)/2, (y0+y1)/2
        if y0 == y1:
            label = r"$e,\ w_e=5$" if target else "1"
            pos = (midx if target or not deleted else midx+.32, midy+.16)
        else:
            label = str(capacity)
            pos = (midx + (.22 if x0 < 1 else -.22), midy)
        ax.text(*pos, label, ha="center", va="center", fontsize=9, color=color)
    for name, (x, y) in POSITION.items():
        terminal = name in {"s", "t"}
        marker = "D" if terminal else ("o" if name.startswith("u") else "s")
        ax.scatter(x, y, s=155 if terminal else 225, marker=marker, color="white",
                   edgecolors=INK, linewidths=1.0, zorder=4)
        ax.text(x, y, "$"+name+"$", ha="center", va="center", fontsize=9, color=INK, zorder=5)
    if deleted:
        ax.plot([1.8, 1.8], [-.02, 2.12], dashes=(3, 2.8), lw=1.25, color=GOLD, zorder=1)
        ax.text(1.91, .65, "cut", va="center", color=GOLD, fontsize=9)
    ax.set(xlim=(.22, 3.38), ylim=(-.04, 2.17), aspect="equal")
    ax.set_axis_off()


def main():
    verify_example()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "pdf.use14corefonts": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.30))
    fig.subplots_adjust(left=.01, right=.99, top=.82, bottom=.07, wspace=.19)
    for ax, deleted, title in zip(axes, (False, True),
                                  ("(a) Augmented network", "(b) Return path after removing $e$")):
        draw_panel(ax, deleted)
        ax.set_title(title, loc="left", fontsize=10, pad=7, color=INK)
    fig.savefig(Path(__file__).with_name("cut_certificate.pdf"), bbox_inches="tight", pad_inches=.04,
                metadata={"Title": "A cut certificate for a five-event dyad",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
