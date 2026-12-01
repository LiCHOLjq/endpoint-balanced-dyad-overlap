"""Verify complete stored assignment vectors using the earlier independent predictor."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DATASETS = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")
SEEDS = (171,392,814,*range(1000,1061))
POLICIES = ("min_orient","min_exchange","mid_orient","mid_exchange","cost","cost_orient")


def check(job):
    stem, group, indices, inputs, results, evaluator = job
    sys.path.insert(0, str(evaluator))
    from verify import score_once
    with gzip.open(inputs/f"{stem}_allocations.csv.gz", "rt") as f:
        data=list(csv.DictReader(f))
    left, right = np.asarray([(int(r["sender"]),int(r["recipient"])) for r in data]).T
    u=np.unique(left,return_inverse=True)[1].ravel()
    v=np.unique(right,return_inverse=True)[1].ravel()
    orig=json.loads((inputs/f"{stem}.json").read_text())["measures"]
    m=len(data)
    with (results/f"{stem}_{group}.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert [(r["method"],int(r["seed"])) for r in rows] == (
        [("whole",s) for s in SEEDS[:3]] if group=="whole" else [(t,s) for s in SEEDS for t in POLICIES])
    with np.load(results/f"{stem}_{group}.npz") as archive:
        xvecs=archive["x"]
    assert xvecs.shape==(len(rows),m) and np.all(xvecs<=2)
    for i in indices:
        r=rows[i]
        x=xvecs[i].astype(np.int64)
        t=2-x
        assert r["allocation_sha256"]==hashlib.sha256(xvecs[i].tobytes()).hexdigest()
        assert r["shared_sha256"]==hashlib.sha256((x==1).astype(np.uint8).tobytes()).hexdigest()
        assert int((t[x>0]).sum()+(x[t>0]).sum())==int(r["seen_events"])
        assert int(np.sum(x==1))==int(r["shared"])
        assert x.sum()==int(r["fold_a_events"]) and int(r["test_events"])==x.sum()+t.sum()==2*m
        first=score_once(u,v,x,t)
        total=first+score_once(u,v,t,x)
        assert list(total)==[int(r[k]) for k in ("pair_hits","walk_hits","popular_hits")]
        bias=[int(np.count_nonzero(np.bincount(c,weights=x-1))) for c in (u,v)]
        assert bias==[int(r[k]) for k in ("unbalanced_senders","unbalanced_recipients")]
        method,seed=r["method"],int(r["seed"])
        if group=="whole":
            j=np.zeros(m,dtype=int)
            j[np.random.default_rng(seed).permutation(m)[:m//2]]=2
            assert np.array_equal(x,j) and not (x==1).any()
            if seed==171:
                assert list(total)==[orig["whole_dyads"][k] for k in ("pair_hits","walk_hits","popular_hits")]
            continue
        assert bias==[0,0] and x.sum()==m and total[2]==orig["minimum"]["popular_hits"]
        if method.startswith(("min_","mid_")):
            anchor="minimum" if method.startswith("min_") else "midpoint"
            shared=np.asarray([int(r[anchor])==1 for r in data])
            assert shared.sum()==(x==1).sum()==orig[anchor]["shared"]
            assert int(r["changed_shared_memberships"])==np.count_nonzero(shared!=(x==1))
            if method.endswith("orient"):
                assert np.array_equal(shared,x==1)
        elif method=="cost_orient":
            assert rows[i-1]["method"]=="cost" and np.array_equal(x==1,xvecs[i-1]==1)
        elif seed in SEEDS[:3]:
            assert np.array_equal(x,np.asarray([int(r[f"random_{seed}"]) for r in data]))
    return len(indices)


def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=here.parent/"review_prediction"/"results")
    p.add_argument("--evaluator",type=Path,default=here.parent/"review_prediction")
    p.add_argument("--results",type=Path,default=here/"results")
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    tasks=[]
    for stem in DATASETS:
        tasks.append((stem,"whole",range(3),a.inputs,a.results,a.evaluator))
    for block in range(0,len(SEEDS)*len(POLICIES),24):
        for stem in DATASETS:
            tasks.append((stem,"balanced",range(block,block+24),a.inputs,a.results,a.evaluator))
    count=0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for n in ex.map(check,tasks):
            count+=n
    summary=dict(dataset_count=len(DATASETS),balanced=len(SEEDS)*len(POLICIES)*len(DATASETS),
                 whole_dyad=3*len(DATASETS),allocation_vectors_checked=count,
                 independent_pooled_numerators_checked=3*count,all_checks_passed=True)
    (a.results/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
