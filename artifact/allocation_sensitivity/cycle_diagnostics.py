"""Replay MOOC proposals and certify an additional MathOverflow minimum shared set."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

from sensitivity import SEEDS, circulation, cycle_pool, digest, load_cohort


def records(results, name):
    with (results / (name + "_balanced.csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def binary_rank(cycles, edge_count):
    # Put scarce edges in the high positions to reduce intermediate row fill.
    frequency = np.bincount(np.concatenate(cycles), minlength=edge_count)
    positions = np.argsort(np.argsort(-frequency, kind="stable")).tolist()
    pivots = {}
    for cycle in cycles:
        row = sum(1 << positions[e] for e in cycle)
        while row:
            pivot = row.bit_length()-1
            if pivot not in pivots:
                pivots[pivot] = row
                break
            row ^= pivots[pivot]
    return len(pivots)


def mooc(inputs, results):
    name = "jodie-mooc"
    u, v, original = load_cohort(inputs, name)
    right = v + u.max() + 1
    graph = nx.Graph()
    graph.add_edges_from(zip(u.tolist(), right.tolist()))
    components = nx.number_connected_components(graph)
    dimension = graph.number_of_edges() - len(graph) + components
    pool = cycle_pool(u.tolist(), right)
    env = json.loads((results / "balanced_environment.json").read_text())
    assert len(pool) == env["cycle_pool_sizes"][name]
    anchored = dict(min_exchange=original["minimum"] == 1,
                    mid_exchange=original["midpoint"] == 1)
    found = {(r["method"], int(r["seed"])): r for r in records(results, name)}
    proposals = {seed: np.random.default_rng(np.random.SeedSequence([seed, 83]))
                 .integers(0, len(pool), size=8192) for seed in SEEDS}
    levels = {}
    for method, anchor in anchored.items():
        counts, moved = [], []
        initial_admissible = sum(2*int(anchor[c].sum()) == len(c) for c in pool)
        for seed, proposal in proposals.items():
            mask = anchor.copy()
            accepted = 0
            for idx in proposal:
                c = pool[idx]
                if 2*int(mask[c].sum()) == len(c):
                    mask[c] = ~mask[c]
                    accepted += 1
            archived = found[method, seed]
            replaced = int((anchor & ~mask).sum())
            assert int(mask.sum()) == int(anchor.sum()) == int(archived["shared"])
            assert int(archived["changed_shared_memberships"]) == 2*replaced
            assert digest(mask) == archived["shared_sha256"]
            assert accepted == int(archived["accepted"])
            counts.append(accepted)
            moved.append(replaced)
        levels[method] = dict(initial_shared=int(anchor.sum()),
                              eligible_at_anchor=initial_admissible,
                              proposals=sum(map(len, proposals.values())),
                              accepted=sum(counts), acceptance_percent=100*sum(counts)/(64*8192),
                              median_replaced=float(np.median(moved)),
                              minimum_replaced=min(moved), maximum_replaced=max(moved))
    rank = binary_rank(pool, graph.number_of_edges())
    assert rank <= dimension
    return dict(edges=graph.number_of_edges(), vertices=len(graph), components=components,
                cycle_space_dimension=dimension, forests=6,
                chords_per_forest=min(10000, dimension), distinct_pool_cycles=len(pool),
                pool_binary_rank=rank,
                distinct_proposals_across_seeds=len(np.unique(np.concatenate(list(proposals.values())))),
                levels=levels)


def rectangular_exchange(u, v, anchor, observed):
    """Try a simple four-cycle outside the sampled sets."""
    adjacent = defaultdict(list)
    for e, (s,t) in enumerate(zip(u.tolist(), v.tolist())):
        adjacent[s].append((t, e))
    prior = defaultdict(list)
    for neighbors in adjacent.values():
        for (a,i), (b,j) in combinations(neighbors, 2):
            for h,k in prior[a,b]:
                indices = [h,k,i,j]
                if anchor[indices].sum() == 2:
                    mask = anchor.copy()
                    mask[indices] = ~mask[indices]
                    if digest(mask) not in observed:
                        return mask
            prior[a,b].append((i,j))
    return None


def mathoverflow(inputs, results):
    name = "sx-mathoverflow-a2q"
    u, v, original = load_cohort(inputs, name)
    right = v + u.max() + 1
    anchor = original["minimum"] == 1
    observed = {r["shared_sha256"] for r in records(results, name) if r["method"]=="min_exchange"}
    assert len(observed) == 4
    mask = rectangular_exchange(u, v, anchor, observed)
    assert mask is not None and digest(mask) not in observed
    x = circulation(mask, u.tolist(), right, list(range(len(u))))
    assert int(mask.sum()) == int(anchor.sum()) == 2573
    assert np.array_equal(x == 1, mask) and x.sum() == len(u)
    for side in (u, v):
        assert np.array_equal(np.bincount(side, weights=x), np.bincount(side))
    with gzip.open(inputs/(name + "_allocations.csv.gz"), "rt") as stream:
        ids = [(int(r["sender"]),int(r["recipient"])) for r in csv.DictReader(stream)]
    return dict(observed_optimal_set_digests=sorted(observed), anchor_sha256=digest(anchor),
                new_set_sha256=digest(mask), construction="anchored four-cycle",
                removed=[ids[i] for i in np.flatnonzero(anchor & ~mask)],
                added=[ids[i] for i in np.flatnonzero(mask & ~anchor)],
                shared=int(mask.sum()), fold_a_events=int(x.sum()),
                quotas_verified=True, allocation_sha256=digest(x))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=here.parent/"review_prediction"/"results")
    parser.add_argument("--results", type=Path, default=here/"results")
    parser.add_argument("--dataset", choices=["mooc","mathoverflow"], required=True)
    args = parser.parse_args()
    run = {"mooc": mooc, "mathoverflow": mathoverflow}[args.dataset]
    print(json.dumps(run(args.inputs, args.results), indent=2))
