"""Report original budget skips and decompose archived cohort optima by component.

Run from the artifact directory: python review_bounds/audit_diagnostics.py
"""
import ast
import csv
import gzip
import inspect
import json
from pathlib import Path
import sys

import networkx as nx

ARTIFACT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ARTIFACT))
import certify


def original_budget_skips(senders, recipients, weights, reference):
    # Distinguish the cap's conservative False from all the normal returns.
    lines, first_line = inspect.getsourcelines(certify._requires_split)
    nodes = ast.walk(ast.parse("".join(lines)))
    cap, = [n for n in nodes if isinstance(n, ast.If) and "150000" in ast.unparse(n.test)]
    cap_return = cap.body[0]
    assert isinstance(cap_return, ast.Return)
    cap_line = first_line + cap_return.lineno - 1
    skipped = {"senders": [], "recipients": [], "global": False}

    def count_return(frame, event, arg):
        if event == "line" and frame.f_lineno == cap_line:
            caller = frame.f_back
            assert caller.f_code is certify._analytic.__code__
            if frame.f_locals["weights"] is weights:
                skipped["global"] = True
            else:
                role = ("senders", "recipients")[caller.f_locals["axis"]]
                skipped[role].append(caller.f_locals["v"])
        return count_return

    def trace_calls(frame, event, arg):
        if frame.f_code is certify._requires_split.__code__:
            return count_return
        return None

    prior = sys.gettrace()
    try:
        sys.settrace(trace_calls)
        observed = certify._analytic(senders, recipients, weights)
    finally:
        sys.settrace(prior)
    assert observed == reference
    return skipped


def component_gaps(graph):
    bridges = list(nx.bridges(graph))
    assert all(graph[u][v]["fold_a"] == 1 for u, v in bridges)
    graph.remove_edges_from(bridges)
    records = []
    for vertices in nx.connected_components(graph):
        if len(vertices) == 1:
            continue
        component = graph.subgraph(vertices)
        odd = [0, 0]
        for (side, _), degree in component.degree:
            odd[side] += degree % 2
        selected = sum(x == 1 for _, _, x in component.edges.data("fold_a"))
        records.append(dict(vertices=len(component), edges=component.number_of_edges(),
                            odd_senders=odd[0], odd_recipients=odd[1],
                            parity_floor=max(odd), witness_join=selected,
                            excess=selected-max(odd)))
    return len(bridges), records


def verify(name):
    results = ARTIFACT / "results"
    summary = json.loads((results / (name+".json")).read_text())
    u, v, weights = [], [], []
    graph = nx.Graph()
    with gzip.open(results / (name+".csv.gz"), "rt") as stream:
        for row in csv.DictReader(stream):
            s, t, w = (int(row[k]) for k in ("sender", "recipient", "events"))
            u.append(s)
            v.append(t)
            weights.append(w)
            if w == 2:
                graph.add_edge((0,s), (1,t), fold_a=int(row["twice_A"]))
    assert len(weights) == summary["dyads"] and sum(weights) == summary["events"]
    skipped = original_budget_skips(u, v, weights, summary["certificates"])
    bridges, components = component_gaps(graph)
    assert bridges == summary["twice"]["bridges"]
    cohort_optimum = bridges + sum(c["witness_join"] for c in components)
    assert cohort_optimum == summary["twice"]["optimum"]
    return dict(senders=len(set(u)), recipients=len(set(v)), original_cap_skips=skipped,
                cohort_bridges=bridges, nontrivial_bridge_free_components=components,
                parity_bound=bridges+sum(c["parity_floor"] for c in components),
                cohort_optimum=cohort_optimum)


if __name__ == "__main__":
    names = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")
    print(json.dumps({name: verify(name) for name in names}, indent=2))
