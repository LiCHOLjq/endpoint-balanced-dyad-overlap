"""Render three discrete balanced-fold designs at their measured overlap."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "artifact" / "review_prediction" / "results"
COHORTS = [
    ("CollegeMsg", "CollegeMsg"),
    ("email-Eu-core-temporal", "EU email"),
    ("sx-mathoverflow-a2q", "MathOverflow"),
    ("jodie-mooc", "MOOC"),
]
DESIGNS = ("minimum", "midpoint", "complete")
TEAL, GOLD, INK = "#126175", "#946521", "#252d32"

# Both flat faces are on the true x coordinate, from y-1 to y+1.
# The different silhouettes remain distinguishable in monochrome when
# both predictors have identical or nearly identical scores.
LEFT = MarkerPath([ (0, 1), (-.552285, 1), (-1, .552285), (-1, 0),
                    (-1, -.552285), (-.552285, -1), (0, -1), (0, 1) ],
                  [MarkerPath.MOVETO, *([MarkerPath.CURVE4]*6), MarkerPath.CLOSEPOLY])
RIGHT = MarkerPath([(0, -1), (1, 0), (0, 1), (0, -1)],
                   [MarkerPath.MOVETO, MarkerPath.LINETO, MarkerPath.LINETO,
                    MarkerPath.CLOSEPOLY])


def measurements(name):
    report = json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))
    assert report["dataset"] == name
    dyads = report["cohort_dyads"]
    x, pair, walk = [], [], []
    for design in DESIGNS:
        row = report["measures"][design]
        total = row["test_events"]
        assert total == 2*dyads and row["fold_a_events"] == dyads
        assert row["unbalanced_senders"] == row["unbalanced_recipients"] == 0
        assert row["seen_test_events"] == 2*row["shared"]
        x.append(100*row["shared"]/dyads)
        pair.append(100*row["pair_hits"]/total)
        walk.append(100*row["walk_hits"]/total)
    assert 0 <= x[0] < x[1] < x[2] == 100
    return x, pair, walk


def symbol(marker, color):
    return {"marker": marker, "color": color, "markersize": 10,
            "markeredgewidth": 0, "linestyle": "none"}


def main():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": INK,
        "axes.edgecolor": "#748086", "text.color": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.linewidth": .6, "pdf.fonttype": 42,
    })
    fig, panels = plt.subplots(2, 2, sharex=True, sharey=True,
                               figsize=(160/25.4, 102/25.4))
    fig.subplots_adjust(left=.110, right=.984, bottom=.145, top=.811,
                        wspace=.175, hspace=.47)
    shapes = [symbol(LEFT, TEAL), symbol(RIGHT, GOLD)]
    for ax, (name, label) in zip(panels.flat, COHORTS):
        x, pair, walk = measurements(name)
        ax.set_title(label, loc="left", fontsize=10, pad=4)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#dce1e3", linewidth=.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlim=(-.8,105.5), ylim=(-1.5,100), xticks=[0,25,50,75,100],
               yticks=[0,25,50,75,100])
        ax.tick_params(length=2, width=.5, pad=2.5)
        for y, shape in zip((pair, walk), shapes):
            ax.plot(x, y, **shape)
    handles = [Line2D([], [], **shape) for shape in shapes]
    fig.legend(handles, ["Training pair frequency", "Three-step walk"],
               loc="upper center", bbox_to_anchor=(.53, .986), ncol=2,
               frameon=False, handlelength=1.05, columnspacing=2.7,
               handletextpad=.4, borderpad=0)
    fig.text(.53, .891, "Left, middle and right mark minimum, midpoint and complete sharing",
             ha="center", fontsize=8.3)
    fig.supylabel("Positive-event Hits@10 (%)", x=.012, y=.475, fontsize=9)
    fig.supxlabel("Shared dyads / cohort dyads (%)", x=.55, y=.025, fontsize=9)
    fig.savefig(HERE/"sensitivity.pdf",
                metadata={"Title": "Recipient prediction across three balanced fold designs",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
