"""Replay archived repair searches with a fixed number of residual-flow trials."""
import csv
import gzip
import hashlib
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from certify import check_assignment
from repair import Residual


ROOT = Path(__file__).resolve().parent
LOGS = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")


def candidate_moves(i, target, tier, u, v, w, x, incident):
    move = [(i, target)]
    if tier == 0:
        yield move
        return
    sides = []
    delta = target - x[i]
    for endpoint in (u[i], v[i]):
        neighbors = [j for j in incident[endpoint] if j != i and x[j] in (0, w[j])
                     and (w[j] - 2 * x[j]) * delta < 0]
        neighbors.sort(key=lambda j: (abs(w[j] - abs(delta)), j))
        sides.append(neighbors[:8])
    if tier == 1:
        for side in sides:
            for j in side:
                yield move + [(j, w[j] - x[j])]
    else:
        for a in sides[0][:4]:
            for b in sides[1][:4]:
                yield move + [(a, w[a] - x[a]), (b, w[b] - x[b])]


def next_trials(u, v, w, q, x, incident):
    candidates = np.flatnonzero((q == 0) & (0 < x) & (x < w))
    candidates = sorted(candidates, key=lambda i: (min(x[i], w[i] - x[i]), i))
    for tier in range(3):
        for i in candidates:
            for target in sorted((0, w[i]), key=lambda t: abs(t - x[i])):
                for moves in candidate_moves(i, target, tier, u, v, w, x, incident):
                    yield tier, moves


def fixed_search(u, v, w, q, x, lower, limit):
    attempts, accepted = [0, 0, 0], [0, 0, 0]
    incident = defaultdict(list)
    for i in np.flatnonzero((w > 1) & (q == 0)):
        incident[u[i]].append(i)
        incident[v[i]].append(i)
    count = np.count_nonzero((0 < x) & (x < w))
    used = 0
    while count > lower and used < limit:
        residual = Residual(u, v, w, q, x)
        for tier, moves in next_trials(u, v, w, q, x, incident):
            if used == limit:
                return x, attempts, accepted
            used += 1
            attempts[tier] += 1
            proposal = residual.trial(moves)
            if proposal is not None:
                improved = np.count_nonzero((0 < proposal) & (proposal < w))
                if improved >= count:
                    raise AssertionError("A successful move must reduce shared dyads")
                x, count = proposal, improved
                accepted[tier] += 1
                break
        else:
            break
    return x, attempts, accepted


def replay(name):
    directory = ROOT / "results"
    initial_file = directory / f"{name}.csv.gz"
    witness_file = directory / "posthoc" / f"{name}.csv.gz"
    archive = json.loads((directory / "posthoc" / f"{name}.json").read_text())
    for f, field in [(initial_file, "original_witness_sha256"), (witness_file, "witness_sha256")]:
        if hashlib.sha256(f.read_bytes()).hexdigest() != archive[field]:
            raise ValueError(f"Archived witness hash mismatch for {f.name}")
    with gzip.open(initial_file, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    src, dst, w, q, x = (np.array([int(r[k]) for r in rows], dtype=np.int64)
                         for k in ("sender", "recipient", "events", "min_minority", "full_A"))
    _, u = np.unique(src, return_inverse=True)
    _, v = np.unique(dst, return_inverse=True)
    v += u.max() + 1
    limit = sum(archive["attempts_by_flipped_neighbors"])
    final, attempts, accepted = fixed_search(u, v, w, q, x, archive["lower"], limit)
    audit = check_assignment(src, dst, w, final)
    with gzip.open(witness_file, "rt", newline="") as f:
        witness = np.array([int(r["repair_A"]) for r in csv.DictReader(f)])
    if (not np.array_equal(final, witness) or audit != archive["audit"]
        or attempts != archive["attempts_by_flipped_neighbors"]
        or accepted != archive["accepted_by_flipped_neighbors"]):
        raise AssertionError(f"Discrete replay diverged for {name}")
    return dict(trial_budget=limit, attempts_by_tier=attempts, accepted_by_tier=accepted,
                verified_dyad_counts=len(w), shared_dyads=audit["split_count"],
                matches_witness=True)


if __name__ == "__main__":
    report = {"python": platform.python_version(), "ortools": version("ortools"),
              "numpy": version("numpy"), "logs": {name: replay(name) for name in LOGS}}
    print(json.dumps(report, indent=2))
