"""Render the two manuscript result figures from the independently audited logs."""
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FOLDER = Path(__file__).resolve().parent
RESULTS = FOLDER.parent / "artifact" / "results"
LOGS = {
    "CollegeMsg": "CollegeMsg",
    "email-Eu-core-temporal": "EU email",
    "sx-mathoverflow-a2q": "MathOverflow",
    "jodie-mooc": "MOOC",
}
TEAL = "#126175"
PALE = "#d6b77b"
GOLD = "#946521"
GRAY = "#66717a"
INK = "#252d32"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_results():
    records = []
    structural = read_json(RESULTS.parent / "review_bounds" / "structure.json")["datasets"]
    for name, label in LOGS.items():
        full = read_json(RESULTS / f"{name}.json")
        repair = read_json(RESULTS / "posthoc" / f"{name}.json")
        audit = read_json(RESULTS / f"audit_{name}.json")
        rows = read_json(RESULTS / "prediction" / f"{name}.json")
        exact, = [r for r in rows if r["method"] == "minimum_overlap"]
        baselines = [r for r in rows if r["method"] == "balanced_random_cost"]
        cohort = full["twice"]
        original_lower, initial = audit["joint_bounds"]
        upper = audit["repair_witnesses"][f"{name}.csv.gz"]["split"]
        pooled = 2 * cohort["dyads"]
        scores = [r["pair_hits"] for r in baselines]
        assert (original_lower, initial) == (full["full_lower"], full["full_upper"])
        assert (original_lower, initial, upper) == (repair["lower"], repair["initial_upper"],
                                                    repair["repaired_upper"])
        bound = structural[name]
        assert (bound["old_lower"], bound["final_upper"]) == (original_lower, upper)
        assert bound["witness_sha256"] == repair["witness_sha256"]
        lower = bound["final_lower"]
        assert original_lower <= lower <= upper <= initial
        assert (cohort["bridges"], cohort["optimum"]) == (audit["twice"]["bridge_count"],
                                                          audit["twice"]["checked_witness"])
        assert sorted(r["seed"] for r in baselines) == [171, 392, 814]
        assert all(r["test_events_pooled"] == pooled for r in rows)
        assert all(r["popular_hits"] == audit["prediction"]["checked_popularity_hits"] for r in rows)
        assert exact["pair_hits"] == audit["prediction"]["checked_minimum_witness_hits"]
        assert [min(scores), max(scores)] == audit["prediction"]["reported_baseline_range"]
        assert median(scores) == audit["prediction"]["reported_baseline_median"]
        records.append(dict(label=label, repeated=full["repeated"], lower=lower,
                            initial=initial, upper=upper, cohort=cohort,
                            deltas=[100*(exact["pair_hits"]-h)/pooled for h in scores]))
    return records


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e5e7", linewidth=.5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#8a9297")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2.4, width=.55)
    ax.set_ylim(3.55, -.55)


def save(fig, name):
    fig.savefig(FOLDER / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def full_bounds(records):
    fig, ax = plt.subplots(figsize=(6.30, 2.55))
    fig.subplots_adjust(left=.155, right=.81, top=.78, bottom=.22)
    style_axes(ax)
    ax.set_yticks(range(4), [r["label"] for r in records])
    ax.set(xscale="log", xlim=(.55, 65), xlabel="Shared dyads per 1,000 repeated dyads (log scale)")
    ticks = [0.7, 1, 2, 5, 10, 20, 50]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.text(1.06, 1.04, "Remaining gap\n(dyads)", ha="left", va="bottom",
            transform=ax.transAxes, fontsize=7.7, linespacing=1.15)
    for i, row in enumerate(records):
        scale = 1000 / row["repeated"]
        lower, initial, final = [scale * row[k] for k in ("lower", "initial", "upper")]
        ax.plot([lower, initial], [i-.13]*2, color=GRAY, lw=1, ls=(0, (2, 1)))
        ax.plot([lower, final], [i+.13]*2, color=TEAL, lw=2)
        ax.plot([lower, lower], [i-.23, i+.23], color=INK, lw=1.3, zorder=3)
        ax.plot(initial, i-.13, marker="s", ms=4.2, mfc="white", mec=GRAY, mew=1)
        ax.plot(final, i+.13, marker="o", ms=4.4, color=TEAL, zorder=4)
        gap = row["upper"]-row["lower"]
        ax.text(1.06, i, f"{gap:,}" if gap else "0 (exact)", transform=ax.get_yaxis_transform(),
                va="center", ha="left", color=TEAL if not gap else INK,
                weight="bold" if not gap else "normal", fontsize=8.4)
    handles = [
        Line2D([], [], linestyle="none", marker="|", markersize=10, markeredgewidth=1.3,
               color=INK, label="Certified lower bound"),
        Line2D([], [], color=GRAY, ls="--", linewidth=1, marker="s", markersize=4,
               markerfacecolor="white", label="Initial feasible count"),
        Line2D([], [], color=TEAL, linewidth=2, marker="o", markersize=4,
               label="Repaired feasible count"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.14,1),
               ncol=3, columnspacing=1.4, handlelength=1.5, frameon=False, fontsize=7.7)
    save(fig, "full_log_bounds.pdf")


def cohort_figure(records):
    fig, (struct, score) = plt.subplots(1, 2, sharey=True, figsize=(6.30, 2.95),
                                         gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=.155, right=.92, bottom=.27, top=.81, wspace=.36)
    for ax in (struct, score):
        style_axes(ax)
    struct.set_yticks(range(4), [r["label"] for r in records])
    struct.set_title("(a)  Minimum shared pairs", loc="left", fontsize=9.5, pad=12)
    score.set_title("(b)  Change in Hits@10", loc="left", fontsize=9.5, pad=12)
    struct.set(xlim=(0,42), xlabel="Share of cohort dyads (%)")
    struct.set_xticks([0,10,20,30,40])
    score.set(xlim=(-5.7,.60), xlabel="Difference (percentage points)")
    score.set_xticks([-5,-4,-3,-2,-1,0])
    score.axvline(0, color=INK, linestyle=(0,(2,2)), linewidth=.9)
    for i, row in enumerate(records):
        cohort = row["cohort"]
        scale = 100 / cohort["dyads"]
        compulsory = scale * cohort["bridges"]
        extra = scale * (cohort["optimum"] - cohort["bridges"])
        struct.barh(i, compulsory, height=.44, color=TEAL)
        struct.barh(i, extra, left=compulsory, height=.44, color=PALE,
                    edgecolor=GOLD, linewidth=.4, hatch="///")
        diffs = row["deltas"]
        mid = median(diffs)
        score.hlines(i, min(mid,0), max(mid,0), color="#d9dfe1", linewidth=1.3)
        score.errorbar(mid, i, xerr=[[mid-min(diffs)], [max(diffs)-mid]],
                       fmt="o", ms=4.3, mfc=TEAL, mec=TEAL, capsize=3.5,
                       color=TEAL, elinewidth=1.25, capthick=1.1)
        score.text(1.01, i, f"{mid:+.2f}".replace("-", "−"), va="center", ha="left",
                   transform=score.get_yaxis_transform(), color=INK, fontsize=8.2)
    struct.legend(handles=[Patch(facecolor=TEAL, label="Compulsory identities"),
                           Patch(facecolor=PALE, edgecolor=GOLD, hatch="///",
                                 label="Additional pairs required")],
                  loc="upper left", bbox_to_anchor=(-.03,-.30), handlelength=1.5,
                  frameon=False, fontsize=7.6, borderpad=0, labelspacing=.16)
    score.legend(handles=[Line2D([],[],color=TEAL, lw=1.25, marker="o", ms=4,
                                 label="Median and three-seed range"),
                          Line2D([],[],color=INK, lw=.9, ls="--", label="No change")],
                 loc="upper left", bbox_to_anchor=(-.03,-.30), handlelength=1.5,
                 frameon=False, fontsize=7.6, borderpad=0, labelspacing=.16)
    save(fig, "fold_results.pdf")


if __name__ == "__main__":
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.1, "axes.labelsize": 8.1,
                         "axes.labelcolor": INK, "axes.titlesize": 9.5, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                         "axes.linewidth": .6})
    data = load_results()
    full_bounds(data)
    cohort_figure(data)
