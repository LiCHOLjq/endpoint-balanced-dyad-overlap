"""Exact two-fold overlap on unique ordered dyads of multiplicity two.

Install numpy, networkx and pymatching (tested with pymatching 2.4.0).
Run this file directly to cross-check all 512 labeled 3-by-3 support graphs.
"""
from itertools import product
import json

import networkx as nx
import numpy as np
from pymatching import Matching


def solve_twice(src, dst):
    """Return fold-A counts in input order and statistics for this support."""
    src, dst = list(src), list(dst)
    if len(src) != len(dst) or len(set(zip(src, dst))) != len(src):
        raise ValueError("Supply one sender and recipient per distinct dyad")
    senders = {value: i for i, value in enumerate(dict.fromkeys(src))}
    recipients = {value: len(senders) + i for i, value in enumerate(dict.fromkeys(dst))}
    left = np.array([senders[s] for s in src], dtype=int)
    right = np.array([recipients[d] for d in dst], dtype=int)
    graph = nx.Graph()
    decoder = Matching()
    for i, (u, v) in enumerate(zip(left.tolist(), right.tolist())):
        graph.add_edge(u, v, index=i)
        decoder.add_edge(u, v, fault_ids=i, weight=1)
    degree = np.bincount(np.concatenate((left, right)), minlength=len(graph))
    parity = (degree % 2).astype(np.uint8)
    # One distinct fault ID per edge returns the actual minimum T-join.
    split = decoder.decode(parity) if parity.any() else np.zeros(len(src), dtype=np.uint8)
    counts = np.ones(len(src), dtype=np.int8)
    residual = graph.copy()
    residual.remove_edges_from(zip(left[split.astype(bool)], right[split.astype(bool)]))
    for nodes in nx.connected_components(residual):
        if len(nodes) == 1:
            continue
        component = residual.subgraph(nodes)
        for j, (u, v) in enumerate(nx.eulerian_circuit(component)):
            counts[component[u][v]["index"]] = 2 * (j % 2)

    observed = np.zeros(len(graph), dtype=int)
    np.add.at(observed, left, counts)
    np.add.at(observed, right, counts)
    discrepancies = observed != degree
    global_ok = int(counts.sum()) == len(src)
    optimum = int(np.count_nonzero(split))
    bridges = list(nx.bridges(graph))
    if any(counts[graph[u][v]["index"]] != 1 for u, v in bridges):
        raise AssertionError("Bridge escaped its mandatory split")
    if discrepancies.any() or not global_ok or int((counts == 1).sum()) != optimum:
        raise AssertionError("Invalid T-join witness")
    return counts, {
        "dyads": len(src), "senders": len(senders), "recipients": len(recipients),
        "odd_vertices": int(parity.sum()), "bridges": len(bridges),
        "optimum": optimum, "feasible": True, "global_ok": global_ok,
        "sender_violations": int(discrepancies[:len(senders)].sum()),
        "recipient_violations": int(discrepancies[len(senders):].sum()),
    }


def check_small():
    """Verify optimum and bridge identities against every feasible fold assignment."""
    possible = list(product(range(3), repeat=2))
    assignments = 0
    feasible_assignments = 0
    for mask in range(1 << len(possible)):
        edges = [e for i, e in enumerate(possible) if mask & (1 << i)]
        src = [s for s, _ in edges]
        dst = [d for _, d in edges]
        _, stats = solve_twice(src, dst)
        best = len(edges)
        forced = set(range(len(edges)))
        degree_s = [src.count(i) for i in range(3)]
        degree_d = [dst.count(i) for i in range(3)]
        for counts in product(range(3), repeat=len(edges)):
            assignments += 1
            if sum(counts) != len(edges):
                continue
            folded_s, folded_d = [0] * 3, [0] * 3
            for (u, v), x in zip(edges, counts):
                folded_s[u] += x
                folded_d[v] += x
            if folded_s != degree_s or folded_d != degree_d:
                continue
            feasible_assignments += 1
            cut = {i for i, x in enumerate(counts) if x == 1}
            forced.intersection_update(cut)
            best = min(best, len(cut))
        if stats["optimum"] != best or stats["bridges"] != len(forced):
            raise AssertionError(f"Mismatch for support {edges}")
    return {"labeled_supports": 512, "integer_assignments": assignments,
            "feasible_assignments": feasible_assignments, "errors": 0}


if __name__ == "__main__":
    print(json.dumps(check_small()))
