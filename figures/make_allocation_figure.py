"""Draw the two admissible splits of the six-event example in Section 2."""
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np


COUNTS = np.array([[1, 2], [2, 1]])
FOLDS = [np.array([[1, 0], [1, 1]]), np.array([[1, 1], [0, 1]])]
TEAL, GRAY, RUST = "#16536c", "#58636a", "#93451e"


def check_example():
    """Verify feasibility, joint optimum, and intersection of shared identities."""
    shared_sets = []
    for vec in product(*(range(w + 1) for w in COUNTS.flat)):
        x = np.reshape(vec, COUNTS.shape)
        valid = x.sum() == 3 and all(
            (np.abs(2*x.sum(axis=k) - COUNTS.sum(axis=k)) <= 1).all() for k in (0, 1)
        )
        if valid:
            shared_sets.append(set(zip(*np.where((x > 0) & (x < COUNTS)))))
    assert min(map(len, shared_sets)) == 1 and not set.intersection(*shared_sets)
    for x in FOLDS:
        assert x.sum() == 3 and np.all((x >= 0) & (x <= COUNTS))
        assert all((np.abs(2*x.sum(k) - COUNTS.sum(k)) <= 1).all() for k in (0, 1))


def panel(ax, allocation, title):
    ax.set(xlim=(-.5, 2.65), ylim=(-.63, 2.72), aspect="equal")
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=9, fontweight="semibold", pad=0)
    displayed = COUNTS if allocation is None else allocation
    for j, name in enumerate([r"$v_1$", r"$v_2$", r"$\Sigma$"]):
        ax.text(j+.5 if j < 2 else 2.36, 2.25, name, ha="center", va="center")
    for i, name in enumerate([r"$u_1$", r"$u_2$", r"$\Sigma$"]):
        ax.text(-.22, 1.5-i if i < 2 else -.28, name, ha="center", va="center")
    for i, j in np.ndindex(COUNTS.shape):
        y = 1-i
        ax.add_patch(Rectangle((j,y),1,1, facecolor="white", edgecolor="#aeb7bc", lw=.65))
        if allocation is None:
            ax.text(j+.5, y+.5, str(COUNTS[i,j]), ha="center", va="center", fontsize=11)
            continue
        w, a = COUNTS[i,j], allocation[i,j]
        if 0 < a < w:
            ax.add_patch(Rectangle((j+.045,y+.045),.91,.91, fill=False,
                                   lw=1.15, edgecolor=RUST, linestyle=(0,(3,1.5))))
        for h in range(w):
            center = j+.5+(h-(w-1)/2)*.34
            ax.scatter(center,y+.5,s=34,facecolor=TEAL if h<a else "white",
                       edgecolor=TEAL if h<a else GRAY,lw=1.1,zorder=3)
    for i, count in enumerate(displayed.sum(axis=1)):
        ax.text(2.36,1.5-i,str(count),ha="center",va="center",color=GRAY)
    for j, count in enumerate(displayed.sum(axis=0)):
        ax.text(j+.5,-.28,str(count),ha="center",va="center",color=GRAY)
    ax.text(2.36,-.28,str(displayed.sum()),ha="center",va="center",fontweight="bold")


def main():
    check_example()
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,"pdf.fonttype":42})
    fig, axes = plt.subplots(1,3,figsize=(6.2,2.19))
    fig.subplots_adjust(left=.02,right=.99,bottom=.20,top=.86,wspace=.15)
    for ax, data, title in zip(axes, [None,*FOLDS],
                               ["(a)  Event counts","(b)  Balanced split 1","(c)  Balanced split 2"]):
        panel(ax, data, title)
    marks = [
        Line2D([],[],ls="",marker="o",ms=5.5,mfc=TEAL,mec=TEAL,label="Fold A event"),
        Line2D([],[],ls="",marker="o",ms=5.5,mfc="white",mec=GRAY,label="Fold B event"),
        Rectangle((0,0),1,1,fill=False,ls=(0,(3,1.5)),ec=RUST,label="Shared dyad")
    ]
    fig.legend(handles=marks,loc="lower center",ncol=3,frameon=False,
               fontsize=8,handlelength=1.7,columnspacing=2)
    fig.savefig(Path(__file__).with_name("allocation_example.pdf"),
                bbox_inches="tight",pad_inches=.045)
    plt.close(fig)


if __name__ == "__main__":
    main()
