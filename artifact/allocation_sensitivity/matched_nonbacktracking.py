"""Score the 64 archived common-orientation MOOC contrasts in both fold directions.

From the artifact directory:
    python allocation_sensitivity/matched_nonbacktracking.py --workers 8
The stored ordinary-walk scores are reused. Every new direction is checked by an
independent weighted, non-backtracking matrix factorization and ranking.
"""
import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix


POLICIES = ("min_orient", "cost_orient")
SEEDS = (171, 392, 814, *range(1000,1061))


def factorized_scores(a):
    """Sum middle-recipient transitions, subtracting paths returning via the start."""
    sender = a.sum(axis=1, keepdims=True)
    recipient = a.sum(axis=0, keepdims=True)
    f_den = sender * (recipient-a)
    f = np.divide(a, f_den, out=np.zeros(a.shape), where=f_den>0)
    g = np.divide(a, sender-a, out=np.zeros(a.shape), where=sender>a)
    # Middle paths i -> v -> j carrying mass through all training senders v.
    middle = (csr_matrix(g).T @ csr_matrix(a)).toarray()
    np.fill_diagonal(middle,0)
    # Remove paths whose middle sender repeats the start, with i != j.
    self_weight = f*g
    correction = a*(self_weight.sum(axis=1, keepdims=True)-self_weight)
    return csr_matrix(f) @ middle - correction


def checked_direction(train, test):
    from nonbacktracking import nonbacktracking, hits
    reference_scores = factorized_scores(train)
    standard_scores = nonbacktracking(train)
    assert np.allclose(standard_scores,reference_scores,rtol=1e-12,atol=1e-14)
    # Independent lexicographic ordering, with one score vector for each sender.
    ids = np.broadcast_to(np.arange(train.shape[1]),train.shape)
    popularity = np.broadcast_to(train.sum(axis=0),train.shape)
    best = np.lexsort((ids,-popularity,-np.round(reference_scores,12)),axis=1)[:,:10]
    checked = int(np.take_along_axis(test,best,axis=1).sum())
    raw = hits(train,test)
    assert raw == checked
    return raw


def run_batch(job):
    args, seeds = job
    sys.path.insert(0,str(args.scorer.resolve()))
    with gzip.open(args.cohort,"rt") as f:
        subject = list(csv.DictReader(f))
    pairs = np.array([(int(r["sender"]),int(r["recipient"])) for r in subject])
    assert np.array_equal(pairs,np.unique(pairs,axis=0))
    u=np.unique(pairs[:,0],return_inverse=True)[1].ravel()
    v=np.unique(pairs[:,1],return_inverse=True)[1].ravel()
    m=len(pairs)
    with (args.results/"jodie-mooc_balanced.csv").open() as f:
        rows=list(csv.DictReader(f))
    with np.load(args.results/"jodie-mooc_balanced.npz") as data:
        vectors=data["x"]
    out={s:dict(seed=s,test_events=2*m) for s in seeds}
    for record,x in zip(rows,vectors,strict=True):
        seed=int(record["seed"])
        policy=record["method"]
        if seed not in out or policy not in POLICIES:
            continue
        assert hashlib.sha256(x.tobytes()).hexdigest()==record["allocation_sha256"]
        assert np.all(x<=2) and np.sum(x==1)==int(record["shared"])
        assert all(np.array_equal(np.bincount(c,weights=x),np.bincount(c)) for c in (u,v))
        a=np.zeros((int(u.max()+1),int(v.max()+1)),dtype=np.int64)
        b=np.zeros_like(a)
        a[u,v]=x
        b[u,v]=2-x
        assert a.sum()==b.sum()==m and 2*m==int(record["test_events"])
        # A->B trains on A, B->A trains on B.
        ab=checked_direction(a,b)
        ba=checked_direction(b,a)
        row=out[seed]
        row[policy+"_allocation_sha256"]=record["allocation_sha256"]
        row[policy+"_shared"]=int(record["shared"])
        row[policy+"_ordinary"]=int(record["walk_hits"])
        row[policy+"_nb_train_a"]=ab
        row[policy+"_nb_train_b"]=ba
        row[policy+"_nb"]=ab+ba
        row[policy+"_gain"]=ab+ba-int(record["walk_hits"])
    for row in out.values():
        for kind in ("ordinary","nb","gain"):
            row["difference_"+kind]=row["min_orient_"+kind]-row["cost_orient_"+kind]
        assert row["difference_gain"]==row["difference_nb"]-row["difference_ordinary"]
    return list(out.values())


def describe(values):
    x=np.asarray(values)
    return dict(min=float(x.min()),q05=float(np.quantile(x,.05)),median=float(np.median(x)),
                q95=float(np.quantile(x,.95)),max=float(x.max()),
                negative=int((x<0).sum()),zero=int((x==0).sum()),positive=int((x>0).sum()))


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=here/"results")
    parser.add_argument("--cohort",type=Path,default=here.parent/"review_prediction/results/jodie-mooc_allocations.csv.gz")
    parser.add_argument("--scorer",type=Path,default=here.parent/"review_prediction")
    parser.add_argument("--output",type=Path,default=here/"results")
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    sys.path.insert(0,str(args.scorer.resolve()))
    from nonbacktracking import direct
    rng=np.random.default_rng(2836106)
    for _ in range(32):
        tiny=rng.integers(0,4,(7,9))
        tiny[0,:]=tiny[:,0]=0
        assert np.allclose(factorized_scores(tiny),direct(tiny),rtol=1e-12,atol=1e-14)
    jobs=[(args,SEEDS[i:i+4]) for i in range(0,len(SEEDS),4)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows=[row for batch in ex.map(run_batch,jobs) for row in batch]
    assert [r["seed"] for r in rows]==list(SEEDS)
    denominators={r["test_events"] for r in rows}
    assert denominators=={88120}
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"matched_nonbacktracking.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metrics=("min_orient_ordinary","cost_orient_ordinary","min_orient_nb","cost_orient_nb",
             "min_orient_gain","cost_orient_gain","difference_ordinary","difference_nb","difference_gain")
    table={}
    for label in metrics:
        counts=np.array([r[label] for r in rows])
        table[label]=dict(hits=describe(counts),percent_or_percentage_points=describe(100*counts/88120))
    report=dict(seeds=64,events_per_direction=44060,pooled_events_per_allocation=88120,
                scored_allocations=128,tiny_direct_enumeration_checks=32,independent_direction_checks=256,
                checked_against="weighted sparse factorization and independent lexicographic top-10",
                percentiles="empirical linear interpolation across the same 64 seeds",
                input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (args.cohort,args.results/"jodie-mooc_balanced.csv",
                                        args.results/"jodie-mooc_balanced.npz")},
                measures=table)
    (args.output/"matched_nonbacktracking.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:table[k]["percent_or_percentage_points"] for k in metrics[-3:]}))


if __name__=="__main__":
    main()
