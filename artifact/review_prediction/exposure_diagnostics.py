"""Recalculate the exposure comparisons in Tables S4 and S7 and the MOOC hit decomposition.

Run from any directory with Python 3.9+ and redirect stdout to a JSON file.
Only archived counts and fold assignments are read. No solver is required.
"""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
STEMS = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")
SEEDS = (171, 392, 814)


def exposure(test_events, seen):
    return {"test_events": test_events, "exposed_events": seen, "percent": 100 * seen / test_events}


def cohort_contrasts(stem, reversal):
    data = json.loads((RESULTS / f"{stem}.json").read_text(encoding="utf-8"))["measures"]
    original = data["minimum"]
    by_policy = {}
    for policy, row in data.items():
        expected = row["shared"] if policy == "temporal" else 2 * row["shared"]
        assert expected == row["seen_test_events"]
        if policy != "whole_dyads":
            by_policy[policy] = exposure(row["test_events"], expected)
    by_policy["cycle_reversal"] = exposure(reversal["tests"], 2 * reversal["shared"])
    shuffled_file = HERE.parent / "allocation_sensitivity" / "results" / f"{stem}_whole.csv"
    with shuffled_file.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            assert int(row["seen_events"]) == int(row["shared"]) == 0
            by_policy["shuffle_" + row["seed"]] = exposure(int(row["test_events"]), 0)

    scores = {}
    for model in ("pair_hits", "walk_hits"):
        hits = {s: data[f"random_{s}"][model] for s in SEEDS}
        middle = median(hits.values())
        tied = [s for s in SEEDS if hits[s] == middle]
        seed = min(tied)
        counts = data[f"random_{seed}"]
        removed = counts["seen_test_events"] - original["seen_test_events"]
        delta = original[model] - middle
        tests = original["test_events"]
        scores[model] = {
            "median_seed": seed, "tied_median_seeds": tied, "median_hits": middle,
            "minimum_minus_median_hits": delta, "removed_exposed_events": removed,
            "change_pp": 100 * delta / tests, "exposure_reduction_pp": 100 * removed / tests,
            "score_change_per_exposure_reduction": delta / removed,
            "three_seed_range_pp": 100 * (max(hits.values()) - min(hits.values())) / tests,
            "seedwise_change_pp": {s: 100 * (original[model] - hits[s]) / tests for s in SEEDS},
        }
    return {"exposure_by_policy": by_policy, "predictor_contrasts": scores}


def mooc_groups():
    """Compute pooled frequency hits on four fixed sets of dyads under two allocations."""
    senders = defaultdict(list)
    catalog = set()
    with gzip.open(RESULTS / "jodie-mooc_allocations.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            recipient = int(row["recipient"])
            minimum, random = int(row["minimum"]), int(row["random_814"])
            group = {
                (True, True): "shared_both", (True, False): "minimum_only",
                (False, True): "seed_814_only", (False, False): "intact_both",
            }[minimum == 1, random == 1]
            senders[int(row["sender"])].append((recipient, minimum, random, group))
            catalog.add(recipient)
    counts = Counter(row[3] for partners in senders.values() for row in partners)
    groups = {g: {"dyads": n} for g, n in counts.items()}
    for model, column in (("minimum_hits", 1), ("seed_814_hits", 2)):
        hits = Counter()
        for train_a in (True, False):
            pop = Counter()
            for partners in senders.values():
                for row in partners:
                    pop[row[0]] += row[column] if train_a else 2 - row[column]
            for partners in senders.values():
                train = {r[0]: r[column] if train_a else 2 - r[column] for r in partners}
                top = set(sorted(catalog, key=lambda v: (-train.get(v, 0), -pop[v], v))[:10])
                for recipient, _, _, group in partners:
                    if recipient in top:
                        hits[group] += 2 - train[recipient]
        for group in groups:
            groups[group][model] = hits[group]
    data = json.loads((RESULTS / "jodie-mooc.json").read_text(encoding="utf-8"))["measures"]
    for key, policy in (("minimum_hits", "minimum"), ("seed_814_hits", "random_814")):
        assert sum(v[key] for v in groups.values()) == data[policy]["pair_hits"]
    return groups


if __name__ == "__main__":
    archived = json.loads((RESULTS / "allocation_comparisons.json").read_text(encoding="utf-8"))
    result = {s: cohort_contrasts(s, archived[s]["twice_observed"]) for s in STEMS}
    result["jodie-mooc"]["shared_set_comparison"] = mooc_groups()
    print(json.dumps(result, indent=2, ensure_ascii=False))
