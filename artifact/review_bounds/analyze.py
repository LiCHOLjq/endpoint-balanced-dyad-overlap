"""Recompute endpoint certificates and witness structure directly from the release."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import csv
import gzip
import hashlib
import json


HERE = Path(__file__).resolve().parent
ARTIFACT = HERE.parent
DATASETS = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")


def possible_whole_sums(weights):
    """Bit j represents a subset of intact dyads with exactly j events."""
    bits = 1
    for w, count in sorted(Counter(weights).items()):
        block = 1
        while count:
            take = min(block, count)
            bits |= bits << (take*w)
            count -= take
            block *= 2
    return bits


def endpoint_test(incident, use_minima):
    """Allow independent integer flow within each compulsory range."""
    target = sum(w for w, _ in incident)//2
    must_lo = sum(q for _, q in incident) if use_minima else 0
    must_hi = sum(w-q for w, q in incident if q) if use_minima else 0
    lo, hi = max(0, target-must_hi), target-must_lo
    assert hi >= 0
    if lo == 0:
        return False
    bits = possible_whole_sums(w for w, q in incident if not use_minima or not q)
    return (bits >> lo) & ((1 << (hi-lo+1)) - 1) == 0


def cover(needed, edges, compulsory):
    """Savings through distinct pairings of required sender and recipient stars."""
    neighbours = defaultdict(list)
    for i, (s, r, w, _) in enumerate(edges):
        if i not in compulsory and w > 1 and (0,s) in needed and (1,r) in needed:
            neighbours[s].append(r)
    matched = {}

    def augment(s, seen):
        for r in sorted(neighbours[s]):
            if r in seen:
                continue
            seen.add(r)
            if r not in matched or augment(matched[r], seen):
                matched[r] = s
                return True
        return False

    for s in sorted(neighbours):
        augment(s, set())
    return {
        "sender_ids": sorted(v for side,v in needed if side == 0),
        "recipient_ids": sorted(v for side,v in needed if side == 1),
        "eligible_pairs": sorted([s,r] for s,rs in neighbours.items() for r in rs),
        "maximum_matching": sorted([s,r] for r,s in matched.items()),
        "matching_size": len(matched),
        "additional": len(needed)-len(matched),
    }


def certificates(edges):
    groups = defaultdict(list)
    for i, (s, r, _, _) in enumerate(edges):
        groups[0,s].append(i)
        groups[1,r].append(i)
    compulsory = {i for i, (_,_,_,q) in enumerate(edges) if q > 0}
    dominant = set()
    whole_fails = set()
    needed = set()
    for z, indices in groups.items():
        inc = [(edges[i][2], edges[i][3]) for i in indices]
        d = sum(w for w,_ in inc)
        dominant.update(i for i in indices if edges[i][2] > (d+1)//2)
        if endpoint_test(inc, False):
            whole_fails.add(z)
        if endpoint_test(inc, True):
            needed.add(z)
    assert dominant <= compulsory
    old_uncovered = whole_fails - {(side,edges[i][side]) for i in dominant for side in (0,1)}
    original = cover(old_uncovered, edges, dominant)
    revised = cover(needed, edges, compulsory)
    old_bound = max(len(compulsory), len(dominant) + original["additional"])
    bound = max(old_bound, len(compulsory) + revised["additional"])
    return old_bound, bound, len(dominant), len(compulsory), original, revised, needed


def check_witness(edges, counts):
    totals = defaultdict(int)
    assigned = defaultdict(int)
    for (s, r, w, q), x in zip(edges, counts, strict=True):
        assert 0 <= q <= min(x, w-x)
        for z in ((0,s), (1,r)):
            totals[z] += w
            assigned[z] += x
    assert sum(counts) == sum(w for _,_,w,_ in edges)//2
    assert all(abs(2*assigned[z]-d) <= 1 for z,d in totals.items())
    return sum(0 < x < w for (_,_,w,_),x in zip(edges, counts))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(name):
    source = ARTIFACT/"inputs"/(name+".txt.gz")
    results = ARTIFACT/"results"
    witness = results/"posthoc"/(name+".csv.gz")
    archived = json.loads((results/(name+".json")).read_text())
    repair = json.loads((results/"posthoc"/(name+".json")).read_text())
    with gzip.open(source,"rt") as f:
        event_counts = Counter(tuple(map(int,line.split()[:2])) for line in f
                               if line.strip() and not line.startswith("#"))
    with gzip.open(witness,"rt") as f:
        rows = [[int(r[k]) for k in ("sender","recipient","events","min_minority","full_A","repair_A")]
                for r in csv.DictReader(f)]
    assert len(rows) == len(event_counts)
    edges = [row[:4] for row in rows]
    assert event_counts == {(s,r):w for s,r,w,_ in edges}
    assert sha(source) == archived["sha256"] and sha(witness) == repair["witness_sha256"]
    before = check_witness(edges, [r[4] for r in rows])
    after = check_witness(edges, [r[5] for r in rows])
    old, lower, D, F, baseline, improved, needed = certificates(edges)
    assert archived["certificates"]["global_subset_bound"] == 0
    assert (old,F,before,after) == (archived["full_lower"],archived["forced"],
                                    repair["initial_upper"],repair["repaired_upper"])
    assert D == archived["certificates"]["mandatory_dyads"] and lower <= after
    assert baseline["matching_size"] == archived["certificates"]["required_matching_size"]
    assert len(baseline["sender_ids"]) == archived["certificates"]["uncovered_required_senders"]
    assert len(baseline["recipient_ids"]) == archived["certificates"]["uncovered_required_recipients"]
    incidence = Counter()
    for s,r,w,q,_,a in rows:
        if q == 0 and 0 < a < w:
            incidence[int((0,s) in needed)+int((1,r) in needed)] += 1
    assert sum(incidence.values()) == after-F
    extra_details = []
    for side, v in sorted(needed):
        incident = [(row[2],row[3]) for row in rows if row[side] == v]
        if any(q for w,q in incident):
            extra_details.append(dict(role=("sender","recipient")[side], id=v,
                                      whole_weight_histogram=sorted(Counter(w for w,q in incident if not q).items()),
                                      compulsory_weight_minority=sorted([w,q] for w,q in incident if q)))
    return {"input_sha256": archived["sha256"], "witness_sha256": repair["witness_sha256"],
            "dominant": D, "individual": F, "old_lower": old, "final_lower": lower,
            "initial_upper": before, "final_upper": after, "unresolved_width": after-lower,
            "original_endpoint_cover": baseline, "minority_endpoint_cover": improved,
            "obstructed_roles_incident_to_compulsory": extra_details,
            "witness_noncompulsory_splits_by_number_of_obstructed_endpoints":
                {str(k):incidence[k] for k in range(3)},
            "repair_attempts_by_flipped_intact_neighbors": repair["attempts_by_flipped_neighbors"],
            "repair_accepts_by_flipped_intact_neighbors": repair["accepted_by_flipped_neighbors"],
            "repair_stop": repair["stop"]}


def small_check():
    cells = list(product(range(2),repeat=2))
    checked = 0
    for weights in product(range(5), repeat=4):
        d = [weights[0]+weights[1], weights[2]+weights[3],
             weights[0]+weights[2], weights[1]+weights[3]]
        feasible = []
        for x in product(*(range(w+1) for w in weights)):
            if sum(x) != sum(weights)//2:
                continue
            a = [x[0]+x[1],x[2]+x[3],x[0]+x[2],x[1]+x[3]]
            if all(abs(2*j-i)<=1 for i,j in zip(d,a)):
                feasible.append(x)
        assert feasible
        edges = [(s,r,w,min(min(x[i],w-x[i]) for x in feasible))
                 for i,((s,r),w) in enumerate(zip(cells,weights)) if w]
        old,new,*_ = certificates(edges)
        optimal = min(sum(0<x[i]<w for i,w in enumerate(weights)) for x in feasible)
        assert old <= new <= optimal
        checked += 1
    return checked


if __name__ == "__main__":
    report = {"small_tables_exhaustively_checked": small_check(),
              "datasets": {name: analyze(name) for name in DATASETS}}
    (HERE/"structure.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
