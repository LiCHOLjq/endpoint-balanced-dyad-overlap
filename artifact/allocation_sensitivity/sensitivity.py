"""Allocation sensitivity on original-ID-sorted exactly-twice cohorts."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import csr_matrix, diags

STEMS = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")
SEEDS = (171, 392, 814, *range(1000, 1061))
METHODS = ("min_orient", "min_exchange", "mid_orient", "mid_exchange", "cost", "cost_orient")
ANCHOR = ("minimum", "midpoint")


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.uint8)).hexdigest()


def load_cohort(folder, stem):
    with gzip.open(folder / f"{stem}_allocations.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    ids = np.asarray([(int(r["sender"]), int(r["recipient"])) for r in rows])
    assert np.array_equal(np.unique(ids, axis=0), ids)
    u = np.unique(ids[:, 0], return_inverse=True)[1].ravel()
    v = np.unique(ids[:, 1], return_inverse=True)[1].ravel()
    return u, v, {k: np.asarray([int(r[k]) for r in rows], dtype=np.uint8)
                  for k in (*ANCHOR, "whole_dyads", "random_171", "random_392", "random_814")}


def circulation(j, u, v, permutation):
    # Orient each maximal unused trail. Even residual degrees close every trail.
    n = int(v.max()) + 1
    graph = [[] for _ in range(n)]
    for e in permutation:
        if not j[e]:
            graph[u[e]].append(e)
            graph[v[e]].append(e)
    x = np.ones(len(j), dtype=np.uint8)
    for root, edges in enumerate(graph):
        while edges:
            cur = root
            while graph[cur]:
                i = graph[cur].pop()
                if x[i] != 1:
                    continue
                if u[i] == cur:
                    x[i], cur = 2, v[i]
                else:
                    x[i], cur = 0, u[i]
            assert cur == root
    return x


def cycle_pool(u, v):
    # Simple fundamental cycles of six seeded BFS forests. A cycle toggle
    # preserves all degree parities, hence balanced orientability.
    n = int(v.max()) + 1
    pool = {}
    for forest in range(6):
        rng = np.random.default_rng(59011 + forest)
        graph = [[] for _ in range(n)]
        for e in rng.permutation(len(u)).tolist():
            graph[u[e]].append((v[e], e))
            graph[v[e]].append((u[e], e))
        parent, edge, depth = [-1]*n, [-1]*n, [0]*n
        tree = set()
        for root in rng.permutation(n).tolist():
            if parent[root] != -1:
                continue
            parent[root] = root
            todo = deque([root])
            while todo:
                here = todo.popleft()
                for nxt, i in graph[here]:
                    if parent[nxt] == -1:
                        parent[nxt], edge[nxt], depth[nxt] = here, i, depth[here] + 1
                        tree.add(i)
                        todo.append(nxt)
        chords = [e for e in range(len(u)) if e not in tree]
        if len(chords) > 10000:
            chords = rng.choice(chords, size=10000, replace=False)
        for e in chords:
            a, b = u[e], v[e]
            cycle = [int(e)]
            while a != b:
                if depth[a] >= depth[b]:
                    cycle.append(edge[a])
                    a = parent[a]
                else:
                    cycle.append(edge[b])
                    b = parent[b]
            # Sorted IDs suffice because the operation is symmetric difference.
            key = tuple(sorted(cycle))
            if key not in pool:
                pool[key] = np.asarray(key, dtype=np.int32)
    return tuple(pool.values())


def shuffled_set(anchor, pool, rng):
    j = anchor.copy()
    accepted = 0
    if pool:
        for i in rng.integers(0, len(pool), size=8192):
            cycle = pool[i]
            old = j[cycle]
            if 2 * int(old.sum()) == len(cycle):
                j[cycle] = ~old
                accepted += 1
    return j, accepted


def score_dir(u, v, x):
    x = x.astype(float)
    train = csr_matrix((x, (u, v)))
    train.eliminate_zeros()
    truth = csr_matrix((2-x, (u, v)), shape=train.shape)
    ds = np.bincount(u, weights=x)
    dr = np.bincount(v, weights=x)
    forward = diags(1 / np.maximum(ds, 1)) @ train
    backward = diags(1 / np.maximum(dr, 1)) @ train.T
    walk = ((forward @ backward) @ forward if len(ds) < len(dr)
            else forward @ (backward @ forward))
    # First put recipients in popularity/ID order, which stable sorting preserves.
    order = np.argsort(-dr, kind="stable")
    counts = [0, 0, int(truth[:, order[:10]].sum())]
    for start in range(0, len(ds), 128):
        block = slice(start, start+128)
        target = truth[block].toarray()[:, order]
        for k, matrix in enumerate((train, walk)):
            scores = matrix[block].toarray()[:, order]
            if k:
                scores = scores.round(12)
            indices = np.argsort(-scores, axis=1, kind="stable")[:, :10]
            counts[k] += int(np.take_along_axis(target, indices, axis=1).sum())
    return counts


def measure(u, v, x, anchor):
    m = len(x)
    shared = x == 1
    assert np.all(x <= 2)
    hits = np.asarray(score_dir(u, v, x)) + score_dir(u, v, 2-x)
    return dict(fold_a_events=int(x.sum()), shared=int(shared.sum()), test_events=2*m,
                seen_events=2*int(shared.sum()), pair_hits=int(hits[0]),
                walk_hits=int(hits[1]), popular_hits=int(hits[2]),
                unbalanced_senders=int(np.count_nonzero(np.bincount(u, weights=x)-np.bincount(u))),
                unbalanced_recipients=int(np.count_nonzero(np.bincount(v, weights=x)-np.bincount(v))),
                changed_shared_memberships=int(np.count_nonzero(shared != anchor)),
                shared_sha256=digest(shared), allocation_sha256=digest(x))


def run_part(task):
    stem, seeds, args = task
    sys.path.insert(0, str(args.artifact))
    from experiment import flow
    u, v, old = load_cohort(args.inputs, stem)
    m = len(u)
    lu = u.tolist()
    rv = (v + int(u.max()) + 1).tolist()
    # cycle/trail routines use Python integer endpoints to avoid scalar conversion cost
    right = np.asarray(rv)
    pool = cycle_pool(lu, right) if not args.whole_only else ()
    rows, vectors = [], []
    for seed in seeds:
        if args.whole_only:
            x = np.zeros(m, dtype=np.uint8)
            x[np.random.default_rng(seed).permutation(m)[:m//2]] = 2
            if seed == 171:
                assert np.array_equal(x, old["whole_dyads"])
            out = measure(u,v,x,x==1)
            assert out["shared"] == 0
            rows.append(dict(dataset=stem, method="whole", seed=seed, accepted=0, **out))
            vectors.append(x)
            continue
        for idx, name in enumerate(ANCHOR):
            j = old[name] == 1
            order = np.random.default_rng(np.random.SeedSequence([seed, 41])).permutation(m).tolist()
            swapped, accepted = shuffled_set(j, pool, np.random.default_rng(np.random.SeedSequence([seed, 83])))
            for mode, s, moves in (("orient",j,0), ("exchange",swapped,accepted)):
                x = circulation(s,lu,right,order)
                assert np.array_equal(s, x==1) and int(s.sum())==int(j.sum())
                out = measure(u,v,x,j)
                rows.append(dict(dataset=stem,method=("min","mid")[idx]+"_"+mode,seed=seed,accepted=moves,**out))
                vectors.append(x)
        costs = np.random.default_rng(seed).integers(-999,1000,m)
        z = flow(u,v,np.full(m,2,dtype=int),costs).astype(np.uint8)
        if seed in (171,392,814):
            assert np.array_equal(z,old[f"random_{seed}"])
        for label,x in (("cost",z),("cost_orient",circulation(z==1,lu,right,order))):
            assert np.array_equal(x==1,z==1)
            out = measure(u,v,x,z==1)
            rows.append(dict(dataset=stem,method=label,seed=seed,accepted=0,**out))
            vectors.append(x)
    if not args.whole_only:
        assert all(r["unbalanced_senders"]==r["unbalanced_recipients"]==0 and r["fold_a_events"]==m for r in rows)
        assert len(set(r["popular_hits"] for r in rows))==1
    return stem, rows, np.asarray(vectors), len(pool)


def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=here.parent/"review_prediction"/"results")
    p.add_argument("--artifact",type=Path,default=here.parent)
    p.add_argument("--out",type=Path,default=here/"results")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--whole-only",action="store_true")
    p.add_argument("--seed-count",type=int,default=len(SEEDS))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    seeds=(171,392,814) if args.whole_only else SEEDS[:args.seed_count]
    chunks=[seeds[i:i+4] for i in range(0,len(seeds),4)]
    tasks=[(stem,chunk,args) for chunk in chunks for stem in STEMS]
    collected={stem:[] for stem in STEMS}
    pool_sizes={}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for stem,rows,vectors,size in ex.map(run_part,tasks):
            collected[stem].append((rows,vectors))
            pool_sizes[stem]=size
            print(stem,rows[0]["seed"],rows[-1]["seed"],flush=True)
    prefix="whole" if args.whole_only else "balanced"
    for stem, parts in collected.items():
        rows=[r for rr,_ in parts for r in rr]
        xs=np.concatenate([x for _,x in parts])
        with (args.out/f"{stem}_{prefix}.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(args.out/f"{stem}_{prefix}.npz",x=xs)
    import ortools
    environment=dict(seeds=seeds,python=platform.python_version(),numpy=np.__version__,
                     scipy=scipy.__version__,ortools=ortools.__version__,cycle_pool_sizes=pool_sizes)
    (args.out/f"{prefix}_environment.json").write_text(json.dumps(environment,indent=2)+"\n")


if __name__ == "__main__":
    main()
