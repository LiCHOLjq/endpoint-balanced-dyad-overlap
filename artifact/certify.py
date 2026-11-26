"""Independent certificates for balanced event folds on a directed dyad table.

Each row is a unique ordered pair with positive integer multiplicity. Sender and
recipient copies are distinct, including for self-loops. Fold A has floor(W/2)
events, and each role-specific total in A is floor(d/2) or ceil(d/2).
"""
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from operator import index

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def _table(src, dst, weights):
    src, dst, weights = list(src), list(dst), list(map(index, weights))
    if len(src) != len(dst) or len(src) != len(weights):
        raise ValueError("src, dst and weights must have equal length")
    if any(w <= 0 for w in weights):
        raise ValueError("Every dyad needs a positive integer multiplicity")
    if len(set(zip(src, dst))) != len(src):
        raise ValueError("Aggregate repeated ordered pairs into one row per dyad")
    return src, dst, weights


def check_assignment(src, dst, weights, counts):
    """Check every defining constraint. Returns a JSON-serializable audit."""
    src, dst, weights = _table(src, dst, weights)
    counts = list(map(index, counts))
    if len(counts) != len(weights):
        raise ValueError("Supply one integer fold-A count per dyad")
    role_violations = []
    for labels in (src, dst):
        totals, assigned = Counter(), Counter()
        for v, w, x in zip(labels, weights, counts):
            totals[v] += w
            assigned[v] += x
        role_violations.append(sum(abs(2 * assigned[v] - d) > 1
                                   for v, d in totals.items()))
    out_of_range = sum(x < 0 or x > w for x, w in zip(counts, weights))
    global_ok = sum(counts) == sum(weights) // 2
    return {
        "feasible": bool(global_ok and not out_of_range and not any(role_violations)),
        "global_ok": global_ok,
        "invalid_counts": out_of_range,
        "sender_violations": role_violations[0],
        "recipient_violations": role_violations[1],
        "split_count": sum(0 < x < w for x, w in zip(counts, weights)),
    }


def _requires_split(weights):
    # Complement symmetry makes floor(d/2) sufficient even for odd d.
    degree = sum(weights)
    target = degree // 2
    if target == 0:
        return False
    multiplicities = Counter(weights)
    divisor = reduce(gcd, multiplicities)
    if target % divisor:
        # For odd d, ceil(d/2) cannot be reachable either: its complement is floor.
        return True
    target //= divisor
    covered = 0
    for w, count in sorted(multiplicities.items()):
        w //= divisor
        if w > covered + 1:
            break
        covered += w * count
        if covered >= target:
            return False
    # A capped search can only weaken the certificate. Never interpret a
    # resource cap as proof that a subset is missing.
    if target > 150_000 or len(multiplicities) * target > 48_000_000:
        return False
    bits = 1
    mask = (1 << (target + 1)) - 1
    for w, count in multiplicities.items():
        w //= divisor
        block = 1
        while count and w <= target:
            n = min(block, count)
            if n * w <= target:
                bits |= (bits << (n * w)) & mask
            count -= n
            block *= 2
        if bits.bit_length() == target + 1:
            return False
    return True


def _analytic(src, dst, weights):
    groups = [defaultdict(list), defaultdict(list)]
    mandatory = set()
    required = [set(), set()]
    for axis, labels in enumerate((src, dst)):
        for i, v in enumerate(labels):
            groups[axis][v].append(i)
        for v, indices in groups[axis].items():
            incident = [weights[i] for i in indices]
            capacity = (sum(incident) + 1) // 2
            # A dyad larger than both fold capacities must cross folds.
            forced = [i for i in indices if weights[i] > capacity]
            if forced:
                mandatory.update(forced)
            elif _requires_split(incident):
                required[axis].add(v)
    for i in mandatory:
        required[0].discard(src[i])
        required[1].discard(dst[i])

    # Cover all still-required roles by edges. Only non-singleton dyads can
    # cover two roles at once. Maximum matching gives the greatest possible
    # saving over assigning one separate dyad to each required role.
    left, right = ({v: j for j, v in enumerate(side)} for side in required)
    rows, cols = [], []
    for s, t, w in zip(src, dst, weights):
        if w > 1 and s in left and t in right:
            rows.append(left[s])
            cols.append(right[t])
    matching_size = 0
    if rows:
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                           shape=(len(left), len(right)))
        matching_size = int((maximum_bipartite_matching(graph) >= 0).sum())
    local_bound = len(mandatory) + len(left) + len(right) - matching_size
    global_bound = int(_requires_split(weights)) if weights else 0
    return {
        "lower_bound": max(local_bound, global_bound),
        "analytic_lower_bound": max(local_bound, global_bound),
        "mandatory_dyads": len(mandatory),
        "uncovered_required_senders": len(left),
        "uncovered_required_recipients": len(right),
        "required_matching_size": matching_size,
        "global_subset_bound": global_bound,
    }


def _exact(src, dst, weights, time_limit):
    from scipy.optimize import Bounds, LinearConstraint, milp

    m = len(weights)
    if not m:
        return {"exact_status": "optimal", "exact_optimum": 0, "exact_counts": []}
    # Variables x, b, z are respectively A's count, all-in-A indicator and
    # split indicator. A singleton explicitly has z=0.
    w = np.asarray(weights, dtype=float)
    rows, columns, data, lb, ub = [], [], [], [], []

    def constraint(indices, coefficients, lo, hi):
        j = len(lb)
        indices = list(indices)
        rows.extend([j] * len(indices))
        columns.extend(indices)
        data.extend(coefficients)
        lb.append(lo)
        ub.append(hi)

    for labels in (src, dst):
        groups = defaultdict(list)
        for i, v in enumerate(labels):
            groups[v].append(i)
        for indices in groups.values():
            d = sum(weights[i] for i in indices)
            constraint(indices, [1] * len(indices), d // 2, (d + 1) // 2)
    half = sum(weights) // 2
    constraint(range(m), [1] * m, half, half)
    for i, wi in enumerate(weights):
        constraint([i, m+i, 2*m+i], [1, -wi, -1], 0, np.inf)
        constraint([i, m+i, 2*m+i], [1, -wi, -(wi-1)], -np.inf, 0)
        constraint([m+i, 2*m+i], [1, 1], -np.inf, 1)
    matrix = coo_matrix((data, (rows, columns)), shape=(len(lb), 3*m)).tocsc()
    res = milp(np.r_[np.zeros(2*m), np.ones(m)], integrality=np.ones(3*m),
               bounds=Bounds(np.zeros(3*m), np.r_[w, np.ones(m), (w > 1)]),
               constraints=LinearConstraint(matrix, lb, ub),
               options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    statuses = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded"}
    out = {"exact_status": statuses.get(res.status, "solver_error"),
           "exact_optimum": None, "solver_lower_bound": None}
    dual = getattr(res, "mip_dual_bound", None)
    if dual is not None and np.isfinite(dual):
        out["solver_lower_bound"] = int(np.ceil(dual - 1e-6))
    if res.x is not None:
        counts = np.rint(res.x[:m]).astype(int).tolist()
        audit = check_assignment(src, dst, weights, counts)
        if not audit["feasible"] or abs(audit["split_count"] - res.fun) > 1e-5:
            raise RuntimeError("Optimizer returned an inconsistent fold assignment")
        out.update(exact_counts=counts, solver_incumbent=audit["split_count"])
        if res.status == 0:
            out["exact_optimum"] = audit["split_count"]
    return out


def certify(src, dst, weights, *, exact=False, time_limit=10.0):
    """Return analytic lower bound, optionally tightened by a HiGHS MILP."""
    src, dst, weights = _table(src, dst, weights)
    out = _analytic(src, dst, weights)
    if exact:
        out.update(_exact(src, dst, weights, time_limit))
        out["lower_bound"] = max(out["lower_bound"], out.get("solver_lower_bound") or 0)
        if out["exact_optimum"] is not None and out["lower_bound"] > out["exact_optimum"]:
            raise RuntimeError("Lower bound exceeds exact optimum")
    return out
