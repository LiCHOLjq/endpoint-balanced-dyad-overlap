"""Score a non-backtracking three-step walk on the four original balanced MOOC splits."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def nonbacktracking(train):
    sender_degree = train.sum(axis=1)
    scores = np.zeros_like(train, dtype=float)
    for first in range(train.shape[1]):
        users = np.flatnonzero(train[:, first])
        weight = train[users, first]
        onward = sender_degree[users] - weight
        # Aggregate all middle senders' continuations out of the first recipient.
        factor = np.divide(weight, onward, out=np.zeros(len(users)), where=onward > 0)
        contribution = factor[:, None] * train[users]
        contribution[:, first] = 0
        other_users = weight.sum() - weight
        scale = np.divide(weight, sender_degree[users] * other_users,
                          out=np.zeros(len(users)), where=other_users > 0)
        # The starting sender is ineligible as the middle sender.
        scores[users] += scale[:, None] * (contribution.sum(axis=0) - contribution)
    return scores


def direct(train):
    out = np.zeros_like(train, dtype=float)
    for u, i in zip(*np.nonzero(train)):
        for v in np.flatnonzero(train[:, i]):
            if v == u:
                continue
            for j in np.flatnonzero(train[v]):
                if j == i:
                    continue
                out[u, j] += (train[u, i] / train[u].sum()
                              * train[v, i] / (train[:, i].sum() - train[u, i])
                              * train[v, j] / (train[v].sum() - train[v, i]))
    return out


def hits(train, test):
    scores = nonbacktracking(train)
    pop = np.argsort(-train.sum(axis=0), kind="stable")
    top = pop[np.argsort(-scores[:, pop].round(12), axis=1, kind="stable")[:, :10]]
    return int(np.take_along_axis(test, top, axis=1).sum())


def run(path):
    random = np.random.default_rng(125)
    for _ in range(32):
        tiny = random.integers(0, 4, size=(5, 7))
        tiny[0, :] = tiny[:, 0] = 0
        assert np.allclose(nonbacktracking(tiny), direct(tiny), rtol=1e-12, atol=1e-14)
    with gzip.open(path, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    _, u = np.unique([int(r["sender"]) for r in rows], return_inverse=True)
    _, v = np.unique([int(r["recipient"]) for r in rows], return_inverse=True)
    results = {}
    for policy in ("minimum", "random_171", "random_392", "random_814"):
        x = np.array([int(r[policy]) for r in rows])
        a = np.zeros((int(u.max())+1, int(v.max())+1), dtype=int)
        b = np.zeros_like(a)
        a[u, v], b[u, v] = x, 2-x
        assert a.sum() == b.sum() == len(rows)
        results[policy] = [hits(a, b), hits(b, a)]
    return {"events_per_direction": len(rows), "hits_by_test_direction": results,
            "tiny_direct_checks": 32}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocations", type=Path)
    print(json.dumps(run(parser.parse_args().allocations), indent=2))
