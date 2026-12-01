"""Recalculate the normalized paired contrasts in Tables S9 and S10 from hit counts."""
import csv
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
SEEDS = (171, 392, 814, *range(1000, 1061))
METHODS = ("cost", "cost_orient", "min_orient", "min_exchange", "mid_orient", "mid_exchange")


def ratio_summary(numerators, denominators):
    """Both summaries use unrounded counts. A zero denominator gives no seedwise ratio."""
    assert len(numerators) == len(denominators) and min(denominators) >= 0
    ratios = [n / d for n, d in zip(numerators, denominators) if d > 0]
    middle = median(denominators)
    return {
        "defined_seed_ratios": len(ratios),
        "median_of_seed_ratios": median(ratios) if ratios else None,
        "ratio_of_medians": median(numerators) / middle if middle else None,
    }


def coverage(rows):
    sizes = {int(row["shared"]) for row in rows}
    assert len(sizes) == 1
    size = sizes.pop()
    changed = [int(row["changed_shared_memberships"]) for row in rows]
    assert all(x % 2 == 0 for x in changed)
    replaced = median(x // 2 for x in changed)
    return {
        "shared_dyads": size,
        "median_dyads_replaced": replaced,
        "median_percent_replaced": 100 * replaced / size,
        "distinct_sets_observed": len({row["shared_sha256"] for row in rows}),
    }


def summarize(path):
    stem = path.stem.removesuffix("_balanced")
    with path.open(encoding="utf-8", newline="") as stream:
        index = {}
        for row in csv.DictReader(stream):
            key = row["method"], int(row["seed"])
            assert row["dataset"] == stem and key not in index
            index[key] = row
    assert set(index) == {(method, seed) for method in METHODS for seed in SEEDS}
    archive_file = HERE.parent / "review_prediction" / "results" / f"{stem}.json"
    optimum = json.loads(archive_file.read_text(encoding="utf-8"))["measures"]["minimum"]
    tests, shared_min = optimum["test_events"], optimum["shared"]
    assert all(int(row["test_events"]) == tests for row in index.values())
    for seed in SEEDS:
        cost, reoriented = (index[method, seed] for method in ("cost", "cost_orient"))
        assert cost["shared_sha256"] == reoriented["shared_sha256"]
        assert int(index["min_orient", seed]["shared"]) == int(index["min_exchange", seed]["shared"]) == shared_min
        assert index["mid_orient", seed]["shared"] == index["mid_exchange", seed]["shared"]

    def counts(method, field):
        return [int(index[method, seed][field]) for seed in SEEDS]

    exposure_gap = [2 * (s - shared_min) for s in counts("cost", "shared")]
    result = {
        "seeds": len(SEEDS),
        "pooled_test_events": tests,
        "exposure_reduction_events": {
            "minimum": min(exposure_gap), "median": median(exposure_gap), "maximum": max(exposure_gap),
        },
        "exchange_coverage": {
            stage: coverage([index[stage + "_exchange", seed] for seed in SEEDS])
            for stage in ("min", "mid")
        },
        "predictors": {},
    }
    for predictor in ("pair_hits", "walk_hits"):
        original = [optimum[predictor] - h for h in counts("cost", predictor)]
        low, high = counts("min_orient", predictor), counts("mid_orient", predictor)
        common = [h - c for h, c in zip(low, counts("cost_orient", predictor))]
        level = [h - l for h, l in zip(high, low)]
        shift = [x - r for x, r in zip(counts("mid_exchange", predictor), high)]
        low_shift = [x - r for x, r in zip(counts("min_exchange", predictor), low)]
        interaction = [h - l for h, l in zip(shift, low_shift)]
        result["predictors"][predictor] = {
            "original_R": ratio_summary(original, exposure_gap),
            "common_orientation_R": ratio_summary(common, exposure_gap),
            "retained_set_level_pp": 100 * median(level) / tests,
            "minimum_exchange_shift_pp": 100 * median(low_shift) / tests,
            "midpoint_exchange_shift_pp": 100 * median(shift) / tests,
            "midpoint_shift_over_level": ratio_summary(shift, level),
            "change_in_level_contrast_pp": 100 * median(interaction) / tests,
        }
    return result


if __name__ == "__main__":
    files = sorted((HERE / "results").glob("*_balanced.csv"))
    if not files:
        raise FileNotFoundError("No archived balanced allocation CSVs in results/")
    output = {p.stem.removesuffix("_balanced"): summarize(p) for p in files}
    print(json.dumps(output, indent=2, allow_nan=False))
