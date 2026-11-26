"""Independently audit server witnesses using counters, directed residual flows and bridge parity.

Run from any directory: python audit_results.py [--replay-seeds] [dataset-stem ...]
Dependencies: scipy, networkx. Replaying seeds needs the server version of OR-Tools.
No imports from the experiment implementation.
"""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def balanced(rows):
    totals, chosen = Counter(), Counter()
    for s, t, w, x in rows:
        assert 0 <= x <= w
        for vertex in [(0, s), (1, t)]:
            totals[vertex] += w
            chosen[vertex] += x
    assert all(abs(totals[v] - 2 * chosen[v]) <= 1 for v in totals)
    assert sum(x for _, _, _, x in rows) == sum(w for _, _, w, _ in rows) // 2
    return totals, chosen


def subset_half(weights):
    target = sum(weights) // 2
    mask = (1 << (target + 1)) - 1
    reach = 1
    for size, number in sorted(Counter(weights).items()):
        n = 1
        while number:
            block = min(n, number)
            reach |= (reach << (block * size)) & mask
            number -= block
            n *= 2
            if reach >> target:
                return True
    return False


def local_bounds(rows, totals):
    groups = defaultdict(list)
    dominant = set()
    for s, t, w, _ in rows:
        for role in [(0, s), (1, t)]:
            groups[role].append(w)
            if w > (totals[role] + 1) // 2:
                dominant.add((s, t))
    covered = {(role, key[role]) for key in dominant for role in (0, 1)}
    required = {role for role in groups if role not in covered and not subset_half(groups[role])}
    g = nx.Graph()
    g.add_nodes_from(required)
    g.add_edges_from(((0, s), (1, t)) for s, t, w, _ in rows
                     if w >= 2 and (0, s) in required and (1, t) in required)
    senders = {v for v in required if v[0] == 0}
    matching = nx.bipartite.maximum_matching(g, top_nodes=senders)
    global_bound = int(not subset_half([w for _, _, w, _ in rows]))
    return dict(mandatory_dyads=len(dominant), uncovered_required_senders=len(senders),
                uncovered_required_recipients=len(required)-len(senders),
                required_matching_size=len(matching)//2, global_subset_bound=global_bound,
                lower_bound=max(global_bound,len(dominant)+len(required)-len(matching)//2))


def all_minority(rows, minima, totals, chosen):
    # Hold the SMALLER fold's total fixed. Its source/row and column/sink
    # arcs have marginal floor/ceiling bounds. Its known feasible witness
    # gives asymmetric forward/backward residual capacities on every arc.
    ids = {v: i for i, v in enumerate(totals)}
    src = len(ids)
    dst = src + 1
    arcs = []

    def arc(a, b, lo, hi, flow):
        if hi > flow:
            arcs.append((a, b, hi-flow))
        if flow > lo:
            arcs.append((b, a, flow-lo))

    for v, d in totals.items():
        a, b = (src, ids[v]) if v[0] == 0 else (ids[v], dst)
        arc(a,b,d//2,(d+1)//2,chosen[v])
    for s, t, w, x in rows:
        arc(ids[0,s],ids[1,t],0,w,x)
    starts, ends, cap = zip(*arcs)
    residual = csr_matrix((cap,(starts,ends)), shape=(dst+1,dst+1), dtype="int64")
    queries = checks = 0
    for (s,t,w,x), reported in zip(rows,minima):
        lower = max(0, w - min((totals[0,s]+1)//2, (totals[1,t]+1)//2))
        upper = min(x, w-x)
        if lower != upper:
            checks += 1
            # Sending around a residual cycle gives the maximum change on
            # this dyad. The direct reverse arc carries x in the first flow;
            # that capacity is automatically canceled in the formula below.
            u, v = ids[0,s], ids[1,t]
            directions = [(v,u),(u,v)] if w-x <= x else [(u,v),(v,u)]
            min_mass = upper
            for a, b in directions:
                queries += 1
                f = int(maximum_flow(residual,a,b).flow_value)
                min_mass = min(min_mass, max(0,w-f))
                if min_mass == lower:
                    break
        else:
            min_mass = lower
        assert reported == min_mass, (s,t,reported,min_mass,x,w)
    return dict(checked=len(rows), witnesses_plus_degree_bounds=len(rows)-checks,
                residual_cases=checks, directed_max_flows=queries)


def twice_audit(rows, stats):
    totals, _ = balanced(rows)
    graph = nx.Graph()
    graph.add_edges_from(((0,s),(1,t)) for s,t,_,_ in rows)
    # Independent bridge detection via DFS lowlink could also be used;
    # once bridges are removed, endpoint parity gives an optimum lower bound.
    bridges = list(nx.bridges(graph))
    split = {frozenset(((0,s),(1,t))) for s,t,_,x in rows if x == 1}
    assert all(frozenset(edge) in split for edge in bridges)
    assert len(split) == stats["optimum"] and len(bridges) == stats["bridges"]
    assert sum((w//2)%2 for w in totals.values()) == stats["odd_vertices"]
    graph.remove_edges_from(bridges)
    floor = len(bridges)
    for component in nx.connected_components(graph):
        odd = Counter(v[0] for v in component if graph.degree(v) % 2)
        floor += max(odd[0],odd[1])
    assert len(bridges) <= floor <= len(split)
    return dict(bridge_count=len(bridges), bridge_plus_residual_parity_lower=floor,
                checked_witness=len(split), separable_without_matching=floor>len(bridges),
                median_random_flow=median(stats["random_cost_flow_splits"]))


def prediction_hits(rows):
    popular_count = Counter(t for s,t,_,_ in rows)
    # A recipient receives exactly one training event per incident dyad in
    # either fold by its quota. This order therefore holds in both directions.
    popular = sorted(popular_count,key=lambda t:(-popular_count[t],t))[:10]
    groups = defaultdict(dict)
    for s,t,_,x in rows:
        groups[s][t] = x
    hits = 0
    for reverse in (False,True):
        for train in groups.values():
            def count(t):
                if t not in train:
                    return 0
                return 2-train[t] if reverse else train[t]
            candidates = set(popular) | set(train)
            top = sorted(candidates,key=lambda t:(-count(t),-popular_count[t],t))[:10]
            hits += sum(2-count(t) for t in top if t in train)
    popular_hits = 2*sum(popular_count[t] for t in popular)
    return hits,popular_hits


def seeded_witness(rows, seed):
    # Replay the published linear-objective generator with the server solver.
    # Zero-capacity sentinel arcs retain its arc insertion and tie-breaking order.
    import numpy as np
    from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
    left = {s:i for i,s in enumerate(sorted({s for s,_,_,_ in rows}))}
    right = {t:len(left)+i for i,t in enumerate(sorted({t for _,t,_,_ in rows}))}
    degrees = Counter()
    sentinel = len(left)+len(right)
    solver = SimpleMinCostFlow()
    costs = np.random.default_rng(seed).integers(-999,1000,len(rows))
    for (s,t,_,_), c in zip(rows,costs):
        solver.add_arc_with_capacity_and_unit_cost(left[s],right[t],2,int(c))
        degrees[left[s]] += 1
        degrees[right[t]] -= 1
    for i in sorted(left.values()):
        solver.add_arc_with_capacity_and_unit_cost(sentinel,i,0,0)
    for i in sorted(right.values()):
        solver.add_arc_with_capacity_and_unit_cost(i,sentinel+1,0,0)
    for i in range(sentinel+2):
        solver.set_node_supply(i,degrees[i])
    assert solver.solve() == solver.OPTIMAL
    return [(s,t,w,solver.flow(i)) for i,(s,t,w,_) in enumerate(rows)]


def prediction_audit(stem, rows, replay):
    result = json.loads((RESULTS/"prediction"/(stem+".json")).read_text(encoding="utf8"))
    hits,popular_hits = prediction_hits(rows)
    minimum = next(r for r in result if r["method"]=="minimum_overlap")
    assert hits == minimum["pair_hits"]
    assert all(r["popular_hits"]==popular_hits and r["test_events_pooled"]==2*len(rows)
               for r in result)
    baseline = [r["pair_hits"] for r in result if r["method"]=="balanced_random_cost"]
    exported = RESULTS/"prediction"/(stem+".csv.gz")
    if exported.is_file():
        with gzip.open(exported,"rt") as f:
            published = list(csv.DictReader(f))
        assert len(published)==len(rows)
        assert all((s,t)==(int(r["sender"]),int(r["recipient"]))
                   for (s,t,_,_),r in zip(rows,published))
    if replay:
        for record in result:
            if record["seed"] is None:
                continue
            alternate = seeded_witness(rows,record["seed"])
            balanced(alternate)
            if exported.is_file():
                assert all(x==int(row[str(record["seed"])]) for (*_,x),row in zip(alternate,published))
            assert sum(x==1 for _,_,_,x in alternate) == record["shared"]
            assert prediction_hits(alternate) == (record["pair_hits"],record["popular_hits"])
    return dict(checked_minimum_witness_hits=hits,checked_popularity_hits=popular_hits,
                pooled=2*len(rows),reported_baseline_median=median(baseline),
                reported_baseline_range=[min(baseline),max(baseline)],seeded_baselines_replayed=replay,
                baseline_witness_columns_checked=replay and exported.is_file())


def window_audit(raw,windows):
    from ortools.sat.python import cp_model
    with gzip.open(raw,"rt") as f:
        events = [tuple(map(int,line.split()[:2])) for line in f if line.strip() and line[0]!="#"]
    verified = []
    for window in windows:
        start = window["start"]
        edges = Counter(events[start:start+96])
        assert len(edges)==window["dyads"]
        model = cp_model.CpModel()
        terms, cost = defaultdict(list), []
        for (s,t), w in edges.items():
            x = model.new_int_var(0,w,"")
            for k in [(0,s),(1,t),(2,0)]:
                terms[k].append((x,w))
            if w>1:
                shared = model.new_bool_var("")
                # Table membership enforces the objective on integer counts.
                model.add_allowed_assignments([x,shared],[(i,int(0<i<w)) for i in range(w+1)])
                cost.append(shared)
        for (role,_), pairs in terms.items():
            total = sum(w for _,w in pairs)
            model.add_linear_constraint(sum(x for x,_ in pairs),total//2,(total+int(role<2))//2)
        model.minimize(sum(cost))
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = 15
        assert solver.solve(model)==cp_model.OPTIMAL
        optimum = int(round(solver.objective_value))
        assert window["exact_optimum"]==optimum
        verified.append(optimum)
    return verified


def run(stem, replay=False):
    stats = json.loads((RESULTS / (stem + ".json")).read_text(encoding="utf8"))
    raw_paths = [ROOT/"inputs"/stats["input"],
                 ROOT.parent/"research_neighbor_coupling_20261123"/"inputs"/stats["input"]]
    raw = next(p for p in raw_paths if p.is_file())
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == stats["sha256"]
    with gzip.open(raw, "rt") as f:
        observed = Counter(tuple(map(int,line.split()[:2])) for line in f if line.strip() and line[0]!="#")
    with gzip.open(RESULTS/(stem+".csv.gz"), "rt") as f:
        rows = []
        sub = []
        minima = []
        visited = set()
        for row in csv.DictReader(f):
            s,t,w,b,x = [int(row[k]) for k in ("sender","recipient","events","min_minority","full_A")]
            assert (s,t) not in visited and observed[s,t] == w
            visited.add((s,t))
            rows.append((s,t,w,x))
            minima.append(b)
            if w == 2:
                sub.append((s,t,w,int(row["twice_A"])))
            else:
                assert row["twice_A"] == ""
    assert set(observed)==visited
    totals, chosen = balanced(rows)
    assert sum(observed.values()) == stats["events"] and len(rows) == stats["dyads"]
    assert sum(int(w>1) for w in observed.values()) == stats["repeated"]
    assert [sum(v[0]==i for v in totals) for i in (0,1)] == [stats["senders"],stats["recipients"]]
    cert = local_bounds(rows,totals)
    for k,value in cert.items():
        assert value == stats["certificates"][k], (k,value,stats["certificates"][k])
    assert sum(b>0 for b in minima) == stats["forced"] and sum(minima) == stats["minority_sum"]
    assert stats["full_lower"] == max(cert["lower_bound"],stats["forced"])
    split = sum(0<x<w for s,t,w,x in rows)
    assert split == stats["full_upper"] and split >= stats["full_lower"]
    seen = sum(w-x for _,_,w,x in rows if x)
    test = sum(w-x for _,_,w,x in rows)
    assert any(m["feasible"] and m["split_count"]==split and m["seen_test_events"]==seen
               and m["test_events"]==test for m in stats["methods"])
    assert sum(minima)<=seen
    medians = {kind:median(m["split_count"] for m in stats["methods"] if m["method"]==kind)
               for kind in ("balanced_flow","refined_flow")}
    assert all(m["feasible"]==(m["global_ok"] and not (m["sender_violations"] or m["recipient_violations"]
                                                      or m["invalid_counts"])) for m in stats["methods"])
    checks = dict(dataset=stem, events=sum(observed.values()), dyads=len(rows),
                minority=all_minority(rows,minima,totals,chosen), forced=sum(b>0 for b in minima),
                minority_sum=sum(minima), analytical=cert,
                joint_bounds=[stats["full_lower"],split], seen_holdout_events=seen,
                holdout_events=test, feasible_baseline_medians=medians,
                twice=twice_audit(sub,stats["twice"]), prediction=prediction_audit(stem,sub,replay))
    if replay:
        checks["independent_window_optima"] = window_audit(raw,stats["windows"])
    repaired = [p for p in (RESULTS/"posthoc").glob("*.csv.gz") if p.name==stem+".csv.gz"]
    for path in repaired:
        info = json.loads(path.with_suffix("").with_suffix(".json").read_text(encoding="utf8"))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info["witness_sha256"]
        assert hashlib.sha256((RESULTS/(stem+".csv.gz")).read_bytes()).hexdigest()==info["original_witness_sha256"]
        with gzip.open(path, "rt") as f:
            fixed = []
            for record in csv.DictReader(f):
                i = len(fixed)
                s,t,w,x,c = [int(record[k]) for k in ("sender","recipient","events","full_A","repair_A")]
                assert (s,t,w,x)==rows[i] and int(record["min_minority"])==minima[i]
                assert min(c,w-c)>=minima[i]
                fixed.append((s,t,w,c))
        assert len(fixed)==len(rows)
        balanced(fixed)
        count = sum(0<x<w for s,t,w,x in fixed)
        assert stats["full_lower"] <= count <= split and count==info["repaired_upper"]
        checks.setdefault("repair_witnesses",{})[path.name] = dict(
            split=count,seen_test_events=sum(w-x for _,_,w,x in fixed if x))
    return checks


if __name__ == "__main__":
    replay = "--replay-seeds" in sys.argv[1:]
    stems = [s for s in sys.argv[1:] if s!="--replay-seeds"] or ["CollegeMsg","email-Eu-core-temporal","sx-mathoverflow-a2q","jodie-mooc"]
    for stem in stems:
        result = run(stem,replay)
        (RESULTS/("audit_"+stem+".json")).write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
        print(json.dumps(result),flush=True)
