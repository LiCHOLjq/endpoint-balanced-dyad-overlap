"""Exact T-join certificates for uniform multiplicity two in bipartite supports."""
from collections import defaultdict, deque
import random

import networkx as nx
import numpy as np


def _choose_edges(component, dominant, rng):
    """Pick one neighbor for each dominant odd vertex; restore opposite parity."""
    opposite = set(component) - set(dominant)
    target = {v for v in opposite if component.degree(v) % 2}
    choices = {u: list(component[u]) for u in dominant if component.degree(u) % 2}
    chosen = {u: rng.choice(nbrs) for u, nbrs in choices.items()}
    group = defaultdict(set)
    for u, v in chosen.items():
        group[v].add(u)
    wrong = target ^ {v for v in opposite if len(group[v]) % 2}
    while wrong:
        path = None
        for start in sorted(wrong, key=lambda v: -len(group[v])):
            parent = {start: None}
            queue = deque([start])
            while queue and path is None:
                node = queue.popleft()
                for u in group[node]:
                    for nxt in choices[u]:
                        if nxt in parent:
                            continue
                        parent[nxt] = (node, u)
                        if nxt in wrong:
                            path = (start, nxt, parent)
                            break
                        queue.append(nxt)
                    if path is not None:
                        break
            if path is not None:
                break
        if path is None:
            return None
        start, end, parent = path
        current = end
        while current != start:
            prev, u = parent[current]
            group[prev].remove(u)
            group[current].add(u)
            chosen[u] = current
            current = prev
        wrong.difference_update((start, end))
    return [component[u][v]["index"] for u, v in chosen.items()]


def _exact_fallback(component, lower):
    """Sparse Blossom on small components, time-limited CP-SAT on larger ones."""
    edges = list(component.edges)
    if len(edges) < 5000:
        from pymatching import Matching
        match = Matching()
        nodes = {v: i for i, v in enumerate(component)}
        for j, (u, v) in enumerate(edges):
            match.add_edge(nodes[u], nodes[v], fault_ids=j, weight=1)
        bits = match.decode([component.degree(v) % 2 for v in nodes])
        return [component[u][v]["index"] for (u, v), b in zip(edges, bits) if b], "matching"
    from ortools.sat.python import cp_model
    model = cp_model.CpModel()
    take = []
    incident = defaultdict(list)
    for u, v in edges:
        x = model.NewBoolVar("")
        take.append(x)
        incident[u].append(x)
        incident[v].append(x)
    for v, vs in incident.items():
        even = model.NewIntVar(0, len(vs)//2, "")
        model.Add(sum(vs) == 2*even + (len(vs) % 2))
    model.Add(sum(take) >= lower)
    model.Minimize(sum(take))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 45
    solver.parameters.num_search_workers = 4
    status = solver.Solve(model)
    if status != cp_model.OPTIMAL and not (
        status == cp_model.FEASIBLE and solver.ObjectiveValue() == lower
    ):
        raise RuntimeError("Could not certify the parity optimum within 45 seconds")
    return [component[u][v]["index"] for (u, v), x in zip(edges, take)
            if solver.Value(x)], "cp_sat"


def solve_twice(src, dst):
    """Return fold-A counts in input order and an exact optimality certificate."""
    src, dst = list(src), list(dst)
    if len(src) != len(dst) or len(set(zip(src, dst))) != len(src):
        raise ValueError("Supply one sender and recipient per distinct dyad")
    send = {s: i for i, s in enumerate(dict.fromkeys(src))}
    recv = {d: i+len(send) for i, d in enumerate(dict.fromkeys(dst))}
    pairs = [(send[s], recv[d]) for s, d in zip(src, dst)]
    graph = nx.Graph()
    for j, (u, v) in enumerate(pairs):
        graph.add_edge(u, v, index=j)
    deg = dict(graph.degree)
    bridges = list(nx.bridges(graph))
    split = {graph[u][v]["index"] for u, v in bridges}
    graph.remove_edges_from(bridges)
    lower = len(split)
    methods = defaultdict(int)
    rng = random.Random(342980)
    for nodes in nx.connected_components(graph):
        if len(nodes) == 1:
            continue
        component = graph.subgraph(nodes)
        left = [v for v in nodes if v < len(send)]
        right = [v for v in nodes if v >= len(send)]
        odd_l = sum(component.degree(v) % 2 for v in left)
        odd_r = sum(component.degree(v) % 2 for v in right)
        bound = max(odd_l, odd_r)
        lower += bound
        if not bound:
            continue
        dominant = left if odd_l >= odd_r else right
        selected = None
        for _ in range(4):
            selected = _choose_edges(component, dominant, rng)
            if selected is not None:
                if len(selected) != bound:
                    raise AssertionError("Odd-side certificate has incorrect size")
                methods["odd_side_bound"] += 1
                break
        if selected is None:
            selected, name = _exact_fallback(component, bound)
            methods[name] += 1
        split.update(selected)

    # Each even residual component has an even-length Euler tour. Hierholzer's
    # pop order is a reverse tour; alternating that order halves every degree.
    leftover = [[] for _ in deg]
    for j, (u, v) in enumerate(pairs):
        if j not in split:
            leftover[u].append((j, v))
            leftover[v].append((j, u))
    if any(len(adj) % 2 for adj in leftover):
        raise AssertionError("T-join did not cover the required parities")
    used = bytearray(len(pairs))
    counts = np.ones(len(pairs), dtype=np.int8)
    for start, adj in enumerate(leftover):
        if not adj:
            continue
        stack = [(start, -1)]
        turn = 0
        while stack:
            v, incoming = stack[-1]
            if leftover[v]:
                edge, neighbor = leftover[v].pop()
                if not used[edge]:
                    used[edge] = 1
                    stack.append((neighbor, edge))
            else:
                stack.pop()
                if incoming >= 0:
                    counts[incoming] = turn
                    turn = 2 - turn
        if turn:
            raise AssertionError("Residual tour has odd length")
    observed = [0]*len(deg)
    for (u, v), x in zip(pairs, counts.tolist()):
        observed[u] += x
        observed[v] += x
    if any(observed[v] != d for v, d in deg.items()) or int(counts.sum()) != len(pairs):
        raise AssertionError("Fold allocation violates a balance constraint")
    if int((counts == 1).sum()) != len(split):
        raise AssertionError("Split identities do not agree with witness")
    return counts, {"dyads": len(pairs), "senders": len(send), "recipients": len(recv),
                    "odd_vertices": sum(v % 2 for v in deg.values()), "bridges": len(bridges),
                    "component_lower": lower, "optimum": len(split), "feasible": True,
                    "global_ok": True, "sender_violations": 0, "recipient_violations": 0,
                    "component_methods": dict(methods)}
