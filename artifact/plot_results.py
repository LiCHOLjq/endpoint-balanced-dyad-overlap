"""Rebuild the paper figure from server counts, with all four corpora retained."""
from pathlib import Path
from statistics import median
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    results = root / "results"
    stems = ["CollegeMsg","email-Eu-core-temporal","sx-mathoverflow-a2q","jodie-mooc"]
    names = ["CollegeMsg","EU email","MathOverflow","MOOC"]
    rows = [json.loads((results/(s+".json")).read_text())["twice"] for s in stems]
    scores = [json.loads((results/"prediction"/(s+".json")).read_text()) for s in stems]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1,2,figsize=(9,3.5), layout="constrained")
    for ax in axes:
        ax.set_yticks(y,names)
        ax.set_ylim(3.65,-0.65)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dddddd",linewidth=0.7)
    ax=axes[0]
    forced = np.array([100*r["bridges"]/r["dyads"] for r in rows])
    minimum = np.array([100*r["optimum"]/r["dyads"] for r in rows])
    ax.barh(y,forced,color="#255b78",height=.43,label="Identities forced in every split")
    ax.barh(y,minimum-forced,left=forced,color="#e3ac66",edgecolor="#604824",linewidth=.3,
            hatch="///",height=.43,label="Additional pairs required")
    ax.set_xlim(0,max(minimum)*1.16)
    ax.set_xlabel("Share of two-event pairs (%)")
    ax.set_title("A   Minimum cross-fold overlap",loc="left",size=11,weight="bold")
    ax.legend(loc="upper left",bbox_to_anchor=(0,-.22),frameon=False,fontsize=8)
    ax=axes[1]
    popular, optimal, ordinary=[],[],[]
    for rows in scores:
        def pct(r,k):return 100*r[k]/r["test_events_pooled"]
        popular.append(pct(rows[0],"popular_hits"))
        optimal.append(pct(rows[0],"pair_hits"))
        ordinary.append(median(pct(r,"pair_hits") for r in rows[1:]))
    for i in y:
        ax.plot([optimal[i],ordinary[i]],[i,i],c="#777777",lw=1.2)
    ax.scatter(ordinary,y,facecolors="none",edgecolors="#255b78",s=67,label="Pair counts, ordinary flow (median)",zorder=4)
    ax.scatter(optimal,y,c="#255b78",s=27,label="Pair counts, minimum overlap",zorder=3)
    ax.scatter(popular,y,marker="|",s=96,c="#755626",label="Global popularity, both designs",zorder=3)
    ax.set_xlim(0,max(ordinary+optimal+popular)*1.13)
    ax.set_xlabel("Correct recipient in first 10 (%)")
    ax.set_title("B   Retrospective recipient prediction",loc="left",size=11,weight="bold")
    ax.legend(loc="upper left",bbox_to_anchor=(0,-.22),frameon=False,fontsize=8)
    fig.savefig(root/"fold_results.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()

