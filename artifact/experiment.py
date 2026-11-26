"""Run a balanced-fold audit on a whitespace-delimited (sender, recipient, ...) event log."""
from pathlib import Path
from itertools import chain
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import time

import numpy as np
from ortools.graph.python.min_cost_flow import SimpleMinCostFlow

from certify import certify, check_assignment
from twice import solve_twice

SEEDS = [171, 392, 814]


def read_events(path):
    with gzip.open(path, "rt") as stream:
        return np.asarray([tuple(map(int, row.split()[:2])) for row in stream
                           if row.strip() and not row.startswith("#")], dtype=np.int64)


def aggregate(events):
    pairs, w = np.unique(events, axis=0, return_counts=True)
    _, u = np.unique(pairs[:, 0], return_inverse=True)
    _, v = np.unique(pairs[:, 1], return_inverse=True)
    return pairs, u, v, w


def degrees(labels, weight):
    return np.bincount(labels, weights=weight).astype(np.int64)


def flow(u, v, w, costs):
    # Eliminate each lower bound by charging its endpoints the mandatory flow.
    left, right = degrees(u, w), degrees(v, w)
    r = len(left)
    source, sink = r + len(right), r + len(right) + 1
    solver = SimpleMinCostFlow()
    arcs = solver.add_arcs_with_capacity_and_unit_cost(u, r + v, w, costs)
    L, R = np.arange(r), r + np.arange(len(right))
    solver.add_arcs_with_capacity_and_unit_cost(np.full(r, source), L, left % 2, np.zeros(r, dtype=int))
    solver.add_arcs_with_capacity_and_unit_cost(R, np.full(len(R), sink), right % 2, np.zeros(len(R), dtype=int))
    half = w.sum() // 2
    supplies = np.r_[left // 2, -(right // 2), half - (left // 2).sum(), (right // 2).sum() - half]
    solver.set_nodes_supplies(np.arange(len(supplies)), supplies)
    if solver.solve() != solver.OPTIMAL:
        raise ValueError("Balanced flow failed")
    return solver.flows(arcs)


def overlap(x, w):
    return int(((x > 0) & (x < w)).sum())


def methods(u, v, w, seed):
    rng = np.random.default_rng(seed)
    event_a = rng.multivariate_hypergeometric(w, int(w.sum() // 2), method="marginals")
    yield "random_events", event_a
    # Place each entire dyad in the currently smaller fold, largest first.
    order = np.lexsort((rng.random(len(w)), -w))
    group = np.zeros_like(w)
    sizes = [0, 0]
    for i in order:
        side = int(rng.integers(2)) if sizes[0] == sizes[1] else int(sizes[1] < sizes[0])
        sizes[side] += int(w[i])
        if side == 0:
            group[i] = w[i]
    if sizes[0] > sizes[1]:
        group = w - group
    yield "whole_dyads", group
    x = flow(u, v, w, rng.integers(-999, 1000, len(w)))
    yield "balanced_flow", x
    # Pin endpoint preferences softly. Prefer the nearer boundary for interior
    # dyads; use jitter to explore tied assignments. Retain the best witness.
    best = x.copy()
    for iteration in range(8):
        signs = np.sign(w - 2*x)
        tie = signs == 0
        signs[tie] = rng.choice([-1, 1], size=int(tie.sum()))
        # Zero cost for unit dyads: they cannot incur an overlap charge.
        c = np.rint(signs * 10000 / np.maximum(1, np.minimum(x, w-x))).astype(int)
        c += rng.integers(-1500, 1501, len(w))
        c[w == 1] = 0
        x = flow(u, v, w, c)
        if overlap(x, w) < overlap(best, w):
            best = x.copy()
    yield "refined_flow", best


def mask_query(u, v, w):
    text = "\n".join(chain([f"{max(u)+1} {max(v)+1} {len(w)}"],
                            (f"{a} {b} {c}" for a,b,c in zip(u, v, w))))
    result = subprocess.run(["./forced","--minority"],input=text,text=True,capture_output=True,check=True)
    values = np.fromstring(result.stdout, sep=" ", dtype=int)
    if len(values) != len(w) or np.any(values<0) or np.any(values>w//2):
        raise ValueError("Unexpected certificate output")
    return values


def audited(u, v, w, x):
    audit = check_assignment(u, v, w, x)
    test = w-x
    audit["test_events"] = int(test.sum())
    audit["seen_test_events"] = int(test[x>0].sum())
    audit["test_seen_fraction"] = audit["seen_test_events"]/audit["test_events"]
    return audit


def save_witness(out, pairs, w, minority, best, double_counts):
    with gzip.open(out, "wt",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sender","recipient","events","min_minority","full_A","twice_A"])
        twice = iter(double_counts)
        for (s,t),c,b,x in zip(pairs,w,minority,best):
            writer.writerow([s,t,c,b,x,next(twice) if c==2 else ""])


def run(path, output):
    start = time.perf_counter()
    events = read_events(path)
    pairs, u, v, w = aggregate(events)
    out = {"input":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
           "events":len(events),"dyads":len(w),"repeated":int((w>1).sum()),"senders":int(max(u))+1,"recipients":int(max(v))+1}
    out["certificates"] = certify(u,v,w)
    t = time.perf_counter()
    minority = mask_query(u,v,w)
    out.update(forced=int((minority>0).sum()),minority_sum=int(minority.sum()),cut_seconds=time.perf_counter()-t)
    out["full_lower"] = max(out["forced"],out["certificates"]["lower_bound"])
    results = []
    best = None
    for seed in SEEDS:
        for method,x in methods(u,v,w,seed):
            info = audited(u,v,w,x)
            if method in ("balanced_flow","refined_flow"):
                if not info["feasible"] or info["split_count"] < out["full_lower"] or np.any(np.minimum(x,w-x)<minority):
                    raise AssertionError("Invalid flow or certificate")
                if best is None or overlap(x,w)<overlap(best,w):
                    best = x.copy()
            results.append(dict(seed=seed,method=method,**info))
    out["methods"] = results
    out["full_upper"] = overlap(best,w)
    sub = w==2
    t = time.perf_counter()
    double_counts,out["twice"] = solve_twice(u[sub],v[sub])
    out["twice"]["seconds"] = time.perf_counter()-t
    # A role-local lower bound and equal-feasibility comparator in this stratum.
    _, du = np.unique(u[sub],return_inverse=True)
    _, dv = np.unique(v[sub],return_inverse=True)
    double = w[sub]
    out["twice"]["random_cost_flow_splits"] = [
        overlap(flow(du,dv,double,np.random.default_rng(seed).integers(-999,1000,len(double))),double)
        for seed in SEEDS]
    if (mask_query(du,dv,double)>0).sum()!=out["twice"]["bridges"]:
        raise AssertionError("Bridge and min-cut classifications disagree in count")
    save_witness(output.with_suffix(".csv.gz"), pairs, w, minority, best, double_counts)
    samples = []
    for i in range(10):
        pos = i*len(events)//10
        _, su, sv, sw = aggregate(events[pos:pos+96])
        cert = certify(su,sv,sw,exact=True,time_limit=10)
        individual = mask_query(su,sv,sw)
        sample = {k:value for k,value in cert.items() if k!="exact_counts"}
        sample.update(start=pos,dyads=len(sw),forced=int((individual>0).sum()))
        if cert.get("exact_counts") is not None:
            if np.any(individual > np.minimum(cert["exact_counts"],sw-cert["exact_counts"])):
                raise AssertionError("Witness invalidates individual lower bound")
        samples.append(sample)
    out["windows"] = samples
    out["seconds"] = time.perf_counter()-start
    output.write_text(json.dumps(out, indent=2,default=int)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.input,args.output)
