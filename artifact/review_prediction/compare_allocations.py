"""Recompute the event bounds, frequency control and fixed-overlap comparisons."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import SEEDS, totals
from verify import score_once


HERE = Path(__file__).resolve().parent
DATASETS = ("CollegeMsg", "email-Eu-core-temporal", "sx-mathoverflow-a2q", "jodie-mooc")
SCORES = ("pair_hits", "walk_hits", "popular_hits")


def event_bounds(path):
    senders, recipients = Counter(), Counter()
    rows = []
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            sender, recipient = row["sender"], row["recipient"]
            weight, minority = int(row["events"]), int(row["min_minority"])
            senders[sender] += weight
            recipients[recipient] += weight
            rows.append((sender, recipient, weight, minority))

    endpoint_total = cut_total = stronger = newly_compulsory = 0
    for sender, recipient, weight, minority in rows:
        larger_quota = (min(senders[sender], recipients[recipient]) + 1) // 2
        endpoint = max(0, weight - larger_quota)
        assert endpoint <= minority <= weight // 2
        endpoint_total += endpoint
        cut_total += minority
        stronger += minority > endpoint
        newly_compulsory += endpoint == 0 and minority > 0
    return dict(dyads=len(rows), endpoint_sum=endpoint_total, cut_sum=cut_total,
                strengthened_dyads=stronger, newly_compulsory_dyads=newly_compulsory)


def fixed_overlap(stem, measures):
    path = HERE / "results" / f"{stem}_allocations.csv.gz"
    with gzip.open(path, "rt", newline="") as stream:
        rows = [(int(r["sender"]), int(r["recipient"]), int(r["minimum"]), int(r["midpoint"]))
                for r in csv.DictReader(stream)]
    senders, recipients, original, midpoint = np.array(rows).T
    _, u, degree = np.unique(senders, return_inverse=True, return_counts=True)
    _, v = np.unique(recipients, return_inverse=True)
    control = 2 * int(np.minimum(10, degree).sum())
    assert control == measures["complete"]["pair_hits"]

    # The midpoint makes a fixed prefix of intact directed cycles shared.
    # Reverse those cycles instead. The same dyads as in the optimum remain shared.
    changed = midpoint != original
    assert np.all(midpoint[changed] == 1) and np.all(original[changed] != 1)
    flipped = np.where(changed, 2 - original, original)
    assert np.array_equal(flipped == 1, original == 1)
    assert int(flipped.sum()) == len(original)
    for role in (u, v):
        assert np.array_equal(np.bincount(role, weights=flipped), np.bincount(role))

    forward = totals(u, v, flipped, 2 - flipped)
    backward = totals(u, v, 2 - flipped, flipped)
    pooled = {key: forward[key] + backward[key] for key in SCORES}
    independent = score_once(u, v, flipped, 2 - flipped) + score_once(u, v, 2 - flipped, flipped)
    assert independent.tolist() == [pooled[key] for key in SCORES]
    assert pooled["popular_hits"] == measures["minimum"]["popular_hits"]
    assert forward["test_events"] + backward["test_events"] == 2 * len(original)
    return dict(tests=2 * len(original), shared=int(np.count_nonzero(flipped == 1)),
                reversed_dyads=int(changed.sum()), fully_shared_pair_hits=control,
                original={k: measures["minimum"][k] for k in SCORES}, reversed=pooled)


def mooc_comparators(measures):
    optimum = measures["minimum"]
    result = {}
    for key in ("pair_hits", "walk_hits"):
        hits = {seed: measures[f"random_{seed}"][key] for seed in SEEDS}
        median_seed = sorted(SEEDS, key=hits.get)[1]
        paired = {seed: optimum[key] - value for seed, value in hits.items()}
        result[key] = dict(median_seed=median_seed, median_hits=hits[median_seed],
                           minimum_minus_random_hits=paired, test_events=optimum["test_events"])
    return result


if __name__ == "__main__":
    comparisons = {}
    for stem in DATASETS:
        data = json.loads((HERE / "results" / f"{stem}.json").read_text(encoding="utf-8"))
        measures = data["measures"]
        comparisons[stem] = dict(
            full_log=event_bounds(HERE.parent / "results" / f"{stem}.csv.gz"),
            twice_observed=fixed_overlap(stem, measures),
        )
        if stem == "jodie-mooc":
            comparisons[stem]["comparators"] = mooc_comparators(measures)
    print(json.dumps(comparisons, indent=2))
