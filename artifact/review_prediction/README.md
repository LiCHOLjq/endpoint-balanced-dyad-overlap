# Recipient prediction under retrospective and temporal holdouts

This review-stage experiment used the four saved exactly-twice cohorts, their optimal assignments, and their three archived random-cost assignments. The Linux experiment server ran Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1. The additional experiments followed the [study design](design.md). A separate implementation replayed every saved allocation locally.

## Reproduction

From this directory, use the Python environment recorded in [the base experiment](../results/packages.txt). Choose a fresh output directory to preserve the server files.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark.py --artifact .. --out replay
python verify.py --artifact .. --results replay
~~~

The three SNAP archives already contain event times. The bundled MOOC timestamp column is aligned to all 411,749 rows of the archived two-ID projection. To rebuild it, download the publisher's source CSV and run the command below. The script verifies SHA-256 `5e29679063c6e416c2ae741d94a8f2b8e996f21e7cbf278488687fb6cb1df15a` for the complete CSV and checks both endpoint IDs on every row before exporting times. [JODIE MOOC source](https://snap.stanford.edu/jodie/mooc.csv)

~~~sh
python prepare_mooc.py mooc.csv ../inputs/jodie-mooc.txt.gz mooc_timestamps.txt.gz
~~~

### Fixed-overlap comparison

Run `python compare_allocations.py` in this directory to reproduce the additional comparisons in Supplementary Tables S1 and S7. For each exactly-twice cohort, start from the archived minimum-overlap allocation. For each intact dyad that becomes shared at the midpoint, move both of its events to the opposite fold in the minimum allocation. These dyads form a union of directed cycles. The script checks the resulting allocations against all endpoint quotas and the original shared identities, then computes the three pooled hit counts with two scoring implementations. Its JSON output also compares the two full-log event bounds, checks the frequency score at complete sharing, and reports the three MOOC seed comparisons. [Script](compare_allocations.py) · [Saved comparisons](results/allocation_comparisons.json)

## Saved measurements

Each of the four dataset JSON files in [results](results) contains eight evaluations. `minimum` uses the stored minimum-overlap assignment. `random_171`, `random_392` and `random_814` use the stored random-cost assignments. `midpoint` follows an ordered sequence of intact directed cycles from the optimum towards complete sharing. On each cycle all dyads are changed to share equally. `complete` puts one event of every dyad in each fold. The whole-dyad baseline randomly partitions dyads without any sharing. All seven of these evaluations pool both training directions. `temporal` trains on all events up to `last_train_time` and tests only on events at or after `first_test_time`. Those are consecutive distinct cohort timestamps. The catalog and the exactly-twice membership are known retrospectively for every policy.

The raw numerators `pair_hits`, `walk_hits` and `popular_hits` count correct top-ten predictions for the corresponding model. Divide each by `test_events` in its own record. The pooled and forward-only denominators differ. `seen_test_events` counts held-out events whose sender–recipient pair occurs in training. `shared` counts distinct pairs crossing folds. Imbalance counts give the number of roles that violate their cohort half-total in fold A. A companion compressed CSV identifies each dyad by its original sender and recipient IDs and stores its fold-A count under all eight policies. Fold B always gets the remaining `2 - x` events. The temporal split also records the first test and last training timestamps in source units.

`benchmark.py` checks all 16 previously recorded frequency and popularity results, the requested endpoint constraints and exposure counts. It verifies training-walk probabilities by direct enumeration on 24 synthetic tiny matrices. `verify.py` starts from the event archives, extracts the cohorts independently, recovers cutoffs from entire timestamp groups, then rebuilds all three rankings. It uses a recipient–recipient affinity matrix and stable sorting over a popularity-ordered catalog. All 32 allocations, all four time boundaries and all 96 hit numerators matched in the [verification record](results/verification.json). The walk predictor adapts three-step bipartite recommendation to allow recurrent items. [Cooper et al.](https://doi.org/10.1145/2567948.2579244) [Zhou et al.](https://doi.org/10.1103/PhysRevE.76.046115)
