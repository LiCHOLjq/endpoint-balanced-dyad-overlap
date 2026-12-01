"""Build descriptive seed quantiles and paired contrasts from verified raw numerators."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


LOGS=("CollegeMsg","email-Eu-core-temporal","sx-mathoverflow-a2q","jodie-mooc")
HITS=("pair_hits","walk_hits","popular_hits")


def distribution(x):
    values=np.asarray(x)
    q=np.quantile(values,[.05,.50,.95],method="linear")
    return dict(min=float(values.min()),q05=float(q[0]),median=float(q[1]),q95=float(q[2]),
                max=float(values.max()))


def summarize(folder, inputs, stem):
    with (folder/f"{stem}_balanced.csv").open() as f:
        rows=list(csv.DictReader(f))
    groups={k:[r for r in rows if r["method"]==k] for k in dict.fromkeys(r["method"] for r in rows)}
    base=json.loads((inputs/f"{stem}.json").read_text())["measures"]["minimum"]
    n=base["test_events"]
    stats={}
    for name,records in groups.items():
        hits={k:distribution([100*int(r[k])/n for r in records]) for k in HITS}
        stats[name]=dict(shared=distribution([int(r["shared"]) for r in records]),
                         replaced=distribution([int(r["changed_shared_memberships"])/2 for r in records]),
                         distinct_shared_sets=len({r["shared_sha256"] for r in records}),
                         distinct_allocations=len({r["allocation_sha256"] for r in records}),
                         score_percent=hits)
    zero_seed=groups["cost"]
    groups["archive"]=[dict(**base,seed=r["seed"]) for r in zero_seed]
    contrasts={}
    for a,b in (("archive","cost"),("min_orient","cost_orient"),("cost_orient","cost"),
                ("min_exchange","min_orient"),("mid_exchange","mid_orient"),
                ("mid_orient","min_orient"),("mid_exchange","min_exchange"),
                ("min_exchange","cost_orient")):
        pairs=list(zip(groups[a],groups[b],strict=True))
        assert all(i["seed"]==j["seed"] for i,j in pairs)
        diff={}
        for k in HITS:
            delta=np.asarray([int(i[k])-int(j[k]) for i,j in pairs])
            diff[k]=dict(**distribution(100*delta/n),negative=int((delta<0).sum()),
                         zero=int((delta==0).sum()),positive=int((delta>0).sum()))
        contrasts[a+" - "+b]=diff
    return dict(test_events=n,policies=stats,paired_percentage_point_differences=contrasts)


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=here.parent/"review_prediction"/"results")
    p.add_argument("--results",type=Path,default=here/"results")
    args=p.parse_args()
    result={s:summarize(args.results,args.inputs,s) for s in LOGS}
    (args.results/"distributions.json").write_text(json.dumps(result,indent=2)+"\n")
