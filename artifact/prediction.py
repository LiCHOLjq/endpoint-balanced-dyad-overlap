"""Retrospective closed-catalog recipient prediction on the natural two-event stratum."""
from pathlib import Path
import argparse
import csv
import gzip
import json
import numpy as np
from experiment import SEEDS, flow


def hits(u,v,x,general):
    # 2-x is exactly the number of held-out observations for this pair.
    truth = 2-x
    global_count = np.bincount(v,weights=x,minlength=v.max()+1).astype(int)
    popular = np.lexsort((np.arange(len(global_count)), -global_count))
    first = set(popular[:10])
    if general:
        return int(sum(n for dst,n in zip(v,truth) if dst in first))
    hits_count=0
    order = np.argsort(u,kind="stable")
    for ids in np.split(order,np.flatnonzero(np.diff(u[order]))+1):
        seen = ids[x[ids]>0]
        candidates = v[seen[np.lexsort((v[seen],-global_count[v[seen]],-x[seen]))[:10]]]
        top=set(candidates)
        for dst in popular:
            if len(top)>=10: break
            top.add(dst)
        hits_count+=sum(truth[j] for j in ids if v[j] in top)
    return int(hits_count)


def evaluate(path):
    with gzip.open(path,"rt") as f:
        data=[(int(row["sender"]),int(row["recipient"]),int(row["twice_A"]))
              for row in csv.DictReader(f) if row["twice_A"]!=""]
    s,t,exact=map(np.asarray,zip(*data))
    _,u=np.unique(s,return_inverse=True)
    _,v=np.unique(t,return_inverse=True)
    double=np.full(len(u),2,dtype=int)
    rows=[]
    def score(method,seed,x):
        if not np.array_equal(np.bincount(v,weights=x),np.bincount(v)):
            raise ValueError("Imbalanced recipient marginals")
        if not np.array_equal(np.bincount(u,weights=x),np.bincount(u)):
            raise ValueError("Imbalanced sender marginals")
        rows.append(dict(method=method,seed=seed,shared=int((x==1).sum()),
                         test_events_pooled=2*len(u),
                         pair_hits=int(hits(u,v,x,False)+hits(u,v,2-x,False)),
                         popular_hits=int(hits(u,v,x,True)+hits(u,v,2-x,True))))
    score("minimum_overlap",None,exact)
    for seed in SEEDS:
        score("balanced_random_cost",seed,flow(u,v,double,np.random.default_rng(seed).integers(-999,1000,len(u))))
    if len({row["popular_hits"] for row in rows})!=1:raise ValueError("Failed invariance control")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("witness",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.witness),indent=2)+"\n")
