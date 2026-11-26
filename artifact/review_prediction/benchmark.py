"""Review experiment on the four archived exactly-twice cohorts."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.sparse import csr_matrix


SEEDS = (171, 392, 814)


def row_transition(matrix):
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    factor = np.divide(1., degree, out=np.zeros_like(degree, dtype=float), where=degree > 0)
    return matrix.multiply(factor[:, None]).tocsr()


def walk_scores(matrix):
    forward = row_transition(matrix)
    backward = row_transition(matrix.T.tocsr())
    if matrix.shape[1] <= matrix.shape[0]:
        scores = forward @ (backward @ forward)
    else:
        scores = (forward @ backward) @ forward
    return scores.tocsr()


def totals(u, v, train, test):
    shape = (int(u.max())+1, int(v.max())+1)
    matrix = csr_matrix((train, (u, v)), shape=shape)
    matrix.eliminate_zeros()
    truth = csr_matrix((test, (u, v)), shape=shape)
    truth.eliminate_zeros()
    walk = walk_scores(matrix)
    pop = np.asarray(matrix.sum(axis=0)).ravel()
    # Original recipient IDs were compacted in ascending order.
    ids = np.arange(shape[1])
    ranking = np.lexsort((ids, -pop))[:10]
    hits = {"popular_hits": int(truth[:, ranking].sum()), "pair_hits": 0, "walk_hits": 0}
    for s in np.flatnonzero(np.diff(truth.indptr)):
        held = truth[s:s+1].toarray().ravel()
        for key, values in [("pair_hits", matrix[s:s+1].toarray().ravel()),
                            ("walk_hits", walk[s:s+1].toarray().ravel().round(12))]:
            best = np.lexsort((ids, -pop, -values))[:10]
            hits[key] += int(held[best].sum())
    hits.update(test_events=int(test.sum()), seen_test_events=int(test[train > 0].sum()),
                train_absent_sender_events=int(test[np.bincount(u, weights=train)[u] == 0].sum()),
                train_absent_recipient_events=int(test[pop[v] == 0].sum()))
    return hits


def midpoint(u, v, initial):
    m, n = len(initial), int(u.max())+1
    neighbor = v+n
    tail = np.where(initial == 2, u, neighbor)
    head = np.where(initial == 2, neighbor, u)
    adjacency = [[] for _ in range(int(neighbor.max())+1)]
    for i in np.flatnonzero(initial != 1):
        adjacency[tail[i]].append(i)
    cycles = []
    for root in range(len(adjacency)):
        path_nodes, path_edges, active = [root], [], {root: 0}
        while adjacency[path_nodes[-1]]:
            e = adjacency[path_nodes[-1]].pop()
            nxt = head[e]
            path_edges.append(e)
            if nxt in active:
                at = active[nxt]
                cycles.append(path_edges[at:])
                for vertex in path_nodes[at+1:]:
                    del active[vertex]
                del path_nodes[at+1:]
                del path_edges[at:]
            else:
                active[nxt] = len(path_nodes)
                path_nodes.append(nxt)
        assert not path_edges and path_nodes == [root]
    intact = int(np.count_nonzero(initial != 1))
    lengths = np.cumsum([0] + [len(c) for c in cycles])
    assert lengths[-1] == intact
    take = int(np.argmin(np.abs(2*lengths - intact)))
    out = initial.copy()
    for c in cycles[:take]:
        out[c] = 1
    return out


def cohort(path, stem):
    with gzip.open(path/"results"/f"{stem}.csv.gz", "rt") as f:
        rows = [(int(r["sender"]), int(r["recipient"]), int(r["twice_A"]))
                for r in csv.DictReader(f) if r["twice_A"]]
    assert rows and rows == sorted(rows)
    s, t, minimum = np.asarray(rows).T
    prev = json.loads((path/"results"/"prediction"/f"{stem}.json").read_text())
    with gzip.open(path/"results"/"prediction"/f"{stem}.csv.gz", "rt") as f:
        base = list(csv.DictReader(f))
    assert [(int(r["sender"]), int(r["recipient"])) for r in base] == list(zip(s,t))
    randoms = [np.array([int(r[str(seed)]) for r in base]) for seed in SEEDS]
    return s, t, minimum, randoms, prev


def chronological(artifact, stem, s, t, sidecar):
    index = {(a,b): i for i,(a,b) in enumerate(zip(s,t))}
    event_indices, times = [], []
    extra = None
    if stem == "jodie-mooc":
        with gzip.open(sidecar, "rt") as f:
            extra = iter(f.read().splitlines())
    with gzip.open(artifact/"inputs"/f"{stem}.txt.gz", "rt") as f:
        for line in f:
            fields = line.split()
            if not fields or line.startswith("#"):
                continue
            stamp = float(fields[2] if extra is None else next(extra))
            i = index.get((int(fields[0]), int(fields[1])))
            if i is not None:
                times.append(stamp)
                event_indices.append(i)
    assert extra is None or next(extra, None) is None
    assert np.all(np.bincount(event_indices, minlength=len(s)) == 2)
    times, event_indices = np.asarray(times), np.asarray(event_indices)
    unique, freq = np.unique(times, return_counts=True)
    boundary = int(np.argmin(np.abs(np.cumsum(freq)[:-1] - len(s))))
    last_train, first_test = unique[boundary:boundary+2]
    earlier = times <= last_train
    x = np.bincount(event_indices[earlier], minlength=len(s))
    return x, {"last_train_time": float(last_train), "first_test_time": float(first_test)}


def evaluate(artifact, stem, output, sidecar):
    s, t, minimum, randoms, old = cohort(artifact, stem)
    _, u = np.unique(s, return_inverse=True)
    _, v = np.unique(t, return_inverse=True)
    m = len(s)
    whole = np.zeros(m, dtype=int)
    whole[np.random.default_rng(171).permutation(m)[:m//2]] = 2
    temporal, stamps = chronological(artifact, stem, s, t, sidecar)
    allocations = {"minimum": minimum, **{f"random_{seed}": a for seed, a in zip(SEEDS,randoms)},
                   "midpoint": midpoint(u,v,minimum), "complete": np.ones_like(minimum),
                   "whole_dyads": whole, "temporal": temporal}
    assert np.all(allocations["midpoint"][minimum == 1] == 1)
    measures = {}
    for key, x in allocations.items():
        assert ((0 <= x) & (x <= 2)).all()
        balanced_roles = [int(np.count_nonzero(np.bincount(c, weights=x) != np.bincount(c)))
                          for c in (u,v)]
        if key not in ("whole_dyads","temporal"):
            assert not any(balanced_roles) and x.sum() == m
        directions = [totals(u,v,x,2-x)]
        if key != "temporal":
            directions.append(totals(u,v,2-x,x))
        measure = dict(shared=int((x == 1).sum()), fold_a_events=int(x.sum()),
                       unbalanced_senders=balanced_roles[0], unbalanced_recipients=balanced_roles[1],
                       **{entry:sum(d[entry] for d in directions) for entry in directions[0]})
        assert measure["seen_test_events"] == (1 if key == "temporal" else 2)*measure["shared"]
        assert measure["test_events"] == (2*m-int(x.sum()) if key == "temporal" else 2*m)
        for entry in ("pair_hits", "walk_hits", "popular_hits"):
            assert measure[entry] <= measure["test_events"]
        if key == "temporal":
            measure.update(stamps)
        measures[key] = measure
    for stored, key in zip(old, ["minimum", *(f"random_{seed}" for seed in SEEDS)], strict=True):
        for metric in ["shared","pair_hits","popular_hits"]:
            assert measures[key][metric] == stored[metric]
    for key in ("midpoint","complete"):
        assert measures[key]["popular_hits"] == measures["minimum"]["popular_hits"]
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output/f"{stem}_allocations.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sender","recipient",*allocations])
        writer.writerows(zip(s,t,*allocations.values(),strict=True))
    result = dict(dataset=stem, cohort_dyads=m, senders=int(u.max())+1, recipients=int(v.max())+1,
                  numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                  source_sha256=hashlib.sha256((artifact/"inputs"/f"{stem}.txt.gz").read_bytes()).hexdigest(),
                  measures=measures)
    if stem == "jodie-mooc":
        result["timestamp_sidecar_sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    (output/f"{stem}.json").write_text(json.dumps(result,indent=2)+"\n")


def verify_walk():
    rng = np.random.default_rng(1749)
    for _ in range(24):
        matrix = rng.integers(0,3,(rng.integers(3,9),rng.integers(3,9)))
        matrix[0,:] = 0
        matrix[:,1] = 0
        scores = np.zeros_like(matrix,dtype=float)
        for a, b in np.argwhere(matrix):
            for c in np.flatnonzero(matrix[:,b]):
                for z in np.flatnonzero(matrix[c]):
                    scores[a,z] += (matrix[a,b]/matrix[a].sum()
                                    * matrix[c,b]/matrix[:,b].sum()
                                    * matrix[c,z]/matrix[c].sum())
        assert np.allclose(scores,walk_scores(csr_matrix(matrix)).toarray(),rtol=1e-12,atol=1e-15)
    print("Training-only walk verified against 24 direct enumerations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--sidecar",type=Path,default=Path(__file__).with_name("mooc_timestamps.txt.gz"))
    args = parser.parse_args()
    verify_walk()
    for stem in ("CollegeMsg","email-Eu-core-temporal","sx-mathoverflow-a2q","jodie-mooc"):
        evaluate(args.artifact, stem, args.out, args.sidecar)
        print(stem, "complete", flush=True)
