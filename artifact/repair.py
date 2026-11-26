"""Post-hoc monotone repair of a stored balanced fold using integral flows."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from ortools.graph.python.max_flow import SimpleMaxFlow

from certify import check_assignment


class Residual:
    """Reroute unchanged dyads to compensate a list of forced whole-dyad moves."""
    def __init__(self, u, v, w, q, x):
        self.u, self.v, self.w, self.x = u, v, w, x
        self.active = np.flatnonzero((w == 1) | ((0 < x) & (x < w)))
        index = self.active
        self.position = np.full(len(w), -1, dtype=int)
        self.position[index] = np.arange(len(index))
        left_size = int(u.max()) + 1
        order = int(v.max()) + 1
        self.super_source, self.super_sink = order + 2, order + 3
        # Two augmented stars allow each odd role to choose either rounded
        # count. Each star conserves flow, preserving the global fold size.
        role = np.r_[u, v]
        degree = np.bincount(role, weights=np.tile(w, 2)).astype(np.int64)
        assigned = np.bincount(role, weights=np.tile(x, 2)).astype(np.int64)
        odd = np.flatnonzero(degree % 2)
        send = odd < left_size
        tail = np.r_[u[index], np.where(send, order, odd)]
        head = np.r_[v[index], np.where(send, odd, order + 1)]
        self.up = np.r_[w[index] - q[index] - x[index],
                        (degree[odd] + 1)//2 - assigned[odd]]
        self.down = np.r_[x[index] - q[index], assigned[odd] - degree[odd]//2]
        self.net = SimpleMaxFlow()
        self.forward = self.net.add_arcs_with_capacity(tail, head, self.up)
        self.reverse = self.net.add_arcs_with_capacity(head, tail, self.down)

    def trial(self, moves):
        balances = defaultdict(int)
        restore = []
        extras = []
        for i, to in moves:
            change = int(to - self.x[i])
            balances[int(self.v[i])] += change
            balances[int(self.u[i])] -= change
            j = self.position[i]
            if j >= 0:
                for arc, old in [(self.forward[j], self.up[j]), (self.reverse[j], self.down[j])]:
                    self.net.set_arc_capacity(int(arc), 0)
                    restore.append((int(arc), int(old)))
        need = 0
        for node, bal in balances.items():
            if bal > 0:
                need += bal
                extras.append(self.net.add_arc_with_capacity(self.super_source, node, bal))
            elif bal < 0:
                extras.append(self.net.add_arc_with_capacity(node, self.super_sink, -bal))
        solution = None
        if not need:
            solution = self.x.copy()
        elif self.net.solve(self.super_source, self.super_sink) == self.net.OPTIMAL:
            if self.net.optimal_flow() == need:
                k = len(self.active)
                solution = self.x.copy()
                solution[self.active] += (self.net.flows(self.forward[:k])
                                          - self.net.flows(self.reverse[:k]))
        if solution is not None:
            for i, to in moves:
                solution[i] = to
        for arc, old in restore:
            self.net.set_arc_capacity(arc, old)
        for arc in extras:
            self.net.set_arc_capacity(arc, 0)
        return solution


def repair(u, v, w, q, x, lower, seconds):
    deadline = time.monotonic() + seconds
    attempts = [0, 0, 0]
    improvements = [0, 0, 0]
    initial = int(np.count_nonzero((0 < x) & (x < w)))
    incident = defaultdict(list)
    for i in np.flatnonzero((w > 1) & (q == 0)):
        incident[u[i]].append(i)
        incident[v[i]].append(i)
    current = initial
    timeout = False
    while current > lower and not timeout:
        net = Residual(u, v, w, q, x)
        extra = np.flatnonzero((q == 0) & (0 < x) & (x < w))
        extra = sorted(extra, key=lambda i: (min(x[i], w[i]-x[i]), i))
        accepted = False
        for tier in range(3):
            for i in extra:
                if time.monotonic() >= deadline:
                    timeout = True
                    break
                for target in sorted((0, w[i]), key=lambda t: abs(t-x[i])):
                    moves = [(i, target)]
                    groups = [[]]
                    if tier:
                        delta = target-x[i]
                        sides = []
                        for endpoint in (u[i], v[i]):
                            near = [j for j in incident[endpoint] if j != i
                                    and x[j] in (0, w[j]) and (w[j]-2*x[j])*delta < 0]
                            near.sort(key=lambda j: (abs(w[j]-abs(delta)), j))
                            sides.append(near[:8])
                        if tier == 1:
                            groups = [[j] for side in sides for j in side]
                        else:
                            groups = [[a, b] for a in sides[0][:4] for b in sides[1][:4]]
                    for group in groups:
                        if time.monotonic() >= deadline:
                            timeout = True
                            break
                        attempts[tier] += 1
                        trial = net.trial(moves + [(j, w[j]-x[j]) for j in group])
                        if trial is None:
                            continue
                        value = int(np.count_nonzero((0 < trial) & (trial < w)))
                        if value >= current:
                            raise AssertionError("Pinned trial failed to decrease overlap")
                        improvements[tier] += 1
                        x, current, accepted = trial, value, True
                        break
                    if accepted or timeout:
                        break
                if accepted or timeout:
                    break
            if accepted or timeout:
                break
        if not accepted:
            break
    return x, {"initial_upper": initial, "repaired_upper": current, "lower": lower,
               "attempts_by_flipped_neighbors": attempts, "accepted_by_flipped_neighbors": improvements,
               "stop": "met_lower" if current == lower else ("budget" if timeout else "local_exhaustion")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path)
    parser.add_argument("out_prefix", type=Path)
    parser.add_argument("--seconds", type=float, default=45.0)
    args = parser.parse_args()
    prefix = str(args.out_prefix)
    out_csv, out_json = Path(prefix+".csv.gz"), Path(prefix+".json")
    if out_csv.exists() or out_json.exists() or args.seconds < 0:
        parser.error("Use a new output prefix and nonnegative search budget")
    with gzip.open(args.witness, "rt", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames
        rows = list(reader)
    u_raw, v_raw, w, q, x = [np.array([int(row[k]) for row in rows], dtype=np.int64)
                              for k in ("sender", "recipient", "events", "min_minority", "full_A")]
    _, u = np.unique(u_raw, return_inverse=True)
    _, v = np.unique(v_raw, return_inverse=True)
    v += int(u.max()) + 1
    initial_audit = check_assignment(u, v, w, x)
    if not initial_audit["feasible"] or np.any(np.minimum(x,w-x) < q):
        raise ValueError("Invalid initial certificate or assignment")
    lower = int(np.count_nonzero(q))
    companion = args.witness.with_suffix("").with_suffix(".json")
    if companion.exists():
        previous = json.loads(companion.read_text())
        if previous["full_upper"] != initial_audit["split_count"] or previous["dyads"] != len(w):
            raise ValueError("Input witness differs from its reported totals")
        lower = max(lower, previous["full_lower"])
    start = time.monotonic()
    best, result = repair(u, v, w, q, x, lower, args.seconds)
    result["search_seconds"] = time.monotonic()-start
    audit = check_assignment(u, v, w, best)
    if (not audit["feasible"] or audit["split_count"] != result["repaired_upper"]
            or np.any(np.minimum(best, w-best) < q) or audit["split_count"] < lower):
        raise AssertionError("Post-repair independent verification failed")
    result.update(audit=audit, budget_seconds=args.seconds,
                  original_witness_sha256=hashlib.sha256(args.witness.read_bytes()).hexdigest())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_csv, "xt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*names, "repair_A"])
        writer.writeheader()
        for row, value in zip(rows, best):
            writer.writerow(dict(row, repair_A=int(value)))
    result["witness_sha256"] = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    with out_json.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
