"""Finite checks of the two-copy hypergraph reduction. Outputs JSON on stdout."""
import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def build_table(triples):
    degrees = Counter(v for triple in triples for v in triple)
    n = len(degrees)
    rows = []
    for c, triple in enumerate(triples):
        for v in triple:
            rows.extend([(2*v, 2*c, 1), (2*v+1, 2*c+1, 1)])
    for v, degree in sorted(degrees.items()):
        h = 2*len(triples) + v
        rows.extend([(2*v, h, degree), (2*v+1, h, degree)])
    return rows, 2*n, 2*len(triples) + n


def make_witness(triples, rows, pins):
    # Occurrences of unpinned variables may differ between clauses.
    counts = []
    for triple in triples:
        for triple_bits in product((0, 1), repeat=3):
            if sum(triple_bits) not in (1, 2):
                continue
            if all(v not in pins or bit == pins[v] for v, bit in zip(triple, triple_bits)):
                for bit in triple_bits:
                    counts.extend((bit, 1-bit))
                break
        else:
            return None
    used = Counter()
    for (s, _, _), x in zip(rows, counts):
        used[s] += x
    for s, _, w in rows[len(counts):]:
        counts.append(w - used[s])
    return counts


def validate(rows, counts):
    assert len(rows) == len(counts)
    assert sum(counts) == sum(w for _, _, w in rows)//2
    assert all(int(x) == x and 0 <= x <= w for (_, _, w), x in zip(rows, counts))
    for axis in (0, 1):
        imbalance = Counter()
        for row, x in zip(rows, counts):
            imbalance[row[axis]] += 2*x-row[2]
        assert all(abs(delta) <= 1 for delta in imbalance.values())
    return sum(0 < x < w for (_, _, w), x in zip(rows, counts))


def solve_milp(rows, ns, nr):
    # x gives original cell counts. For each repeated cell, binary flags pay
    # separately for each nonempty side. Subtract one unavoidable flag per cell.
    repeated = [i for i, (_, _, w) in enumerate(rows) if w > 1]
    m = len(rows)
    nvars = m + 2*len(repeated)
    matrix = np.zeros((ns + nr + 1 + 2*len(repeated), nvars))
    lo = np.zeros(matrix.shape[0])
    hi = np.zeros_like(lo)
    weights = np.array([w for s, r, w in rows])
    for i, (s, r, w) in enumerate(rows):
        matrix[[s, ns+r, ns+nr], i] = 1
    totals = matrix[:ns+nr+1, :m] @ weights
    lo[:ns+nr+1] = np.floor(totals / 2)
    hi[:ns+nr+1] = np.ceil(totals / 2)
    hi[ns+nr] = lo[ns+nr]
    for j, i in enumerate(repeated):
        w = weights[i]
        row = ns + nr + 1 + 2*j
        matrix[row, [i, m+2*j]] = [1, -w]
        matrix[row+1, [i, m+2*j+1]] = [-1, -w]
        lo[row:row+2] = -np.inf
        hi[row:row+2] = [0, -w]
    cost = np.r_[np.zeros(m), np.ones(2*len(repeated))]
    result = milp(cost, integrality=np.ones(nvars),
                  bounds=Bounds(np.zeros(nvars), np.r_[weights, np.ones(2*len(repeated))]),
                  constraints=LinearConstraint(matrix, lo, hi), options={"mip_rel_gap": 0})
    assert result.success and result.mip_gap == 0, result.message
    optimum = int(round(result.fun)) - len(repeated)
    counts = np.rint(result.x[:m]).astype(int).tolist()
    assert validate(rows, counts) == optimum
    return optimum


def evaluate(triples, binary):
    rows, ns, nr = build_table(triples)
    n = ns//2
    vertices = list(range(n))
    colorings = sum(all(0 < sum(bits[v] for v in triple) < 3 for triple in triples)
                    for bits in product((0, 1), repeat=n))
    for k in range(n+1):
        best = None
        for deleted in combinations(vertices, k):
            kept = [v for v in vertices if v not in deleted]
            for bits in product((0, 1), repeat=len(kept)):
                pins = dict(zip(kept, bits))
                best = make_witness(triples, rows, pins)
                if best is not None:
                    break
            if best is not None:
                break
        if best is not None:
            break
    assert validate(rows, best) == 2*k
    independently_solved = solve_milp(rows, ns, nr)
    assert independently_solved == 2*k
    intact = set()
    for v in vertices:
        for bit in (0, 1):
            counts = make_witness(triples, rows, {v: bit})
            validate(rows, counts)
            intact.update(i for i, ((_, _, w), x) in enumerate(zip(rows, counts)) if x in (0, w))
    assert len(intact) == len(rows)
    result = {
        "hypergraph_vertices": n, "triples": len(triples), "proper_colorings": colorings,
        "vertex_deletion_number": k, "events": sum(w for _, _, w in rows),
        "dyads": len(rows), "individually_forced": len(rows)-len(intact),
        "tested_pin_witnesses": 2*n, "optimum_verified_by_milp": independently_solved,
    }
    if binary:
        lines = [f"{ns} {nr} {len(rows)}"] + [f"{s} {r} {w}" for s, r, w in rows]
        process = subprocess.run([str(binary.resolve())], input="\n".join(lines)+"\n",
                                 text=True, capture_output=True, check=True)
        flags = [int(x) for x in process.stdout.split()]
        assert flags == [0]*len(rows)
        result["verified_cut_labels"] = len(flags)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuts", type=Path, help="compiled forced.cpp binary")
    args = parser.parse_args()
    all_triples = list(combinations(range(5), 3))
    fano = [tuple(sorted((i, (i+1)%7, (i+3)%7))) for i in range(7)]
    cases = {"one_missing_triple": all_triples[:-1], "all_triples_on_five": all_triples,
             "fano_plane": fano}
    print(json.dumps({name: evaluate(triples, args.cuts) for name, triples in cases.items()}, indent=2))
