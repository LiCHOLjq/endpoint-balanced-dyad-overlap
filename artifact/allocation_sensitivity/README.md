# Allocation sensitivity on the exactly-twice cohorts

The unit of randomization is an allocation of the observed event table. Each endpoint-balanced policy places exactly one half of every sender and recipient's cohort events in each fold. Closed-catalog retrospective Hits@10 is pooled over both directions. The four denominators in CollegeMsg, EU email, MathOverflow, MOOC order are 7,924, 7,684, 13,206, and 88,120. Every shared dyad generates exactly two seen test events in this evaluation.

## Allocations

Each of the four logs uses the same 64 seed labels, 171, 392, 814, followed by the integers 1000 through 1060. Every seed and level begins from its prescribed input. There is no carry-over between seed runs. Shared-set exchanges, orientations and flow costs use separate streams. A common seed couples the orientations and exchange proposals across levels.

| CSV method | Generation | Role totals and identities |
|---|---|---|
| `cost` | Original minimum-cost flow with independent discrete uniform integer costs from −999 through 999 | Exact quotas. Shared count and identities vary with seed. |
| `cost_orient` | Keep that seed's cost-flow shared set, recompute the orientation of intact edges | Same role totals and **same shared identities** as the corresponding cost allocation. |
| `min_orient` | Keep the shared set of the archived optimum and reorient intact edges | Exact quotas and exact minimum shared count. All seeds retain the same shared identities. |
| `min_exchange` | Exchange shared and intact edges along eligible cycles starting at that optimum, then reorient | Same role totals and minimum shared count. Identities can vary. |
| `mid_orient` | Keep the archived intermediate shared set and reorient intact edges | Same role totals. All seeds retain the archived shared identities at that intermediate level. |
| `mid_exchange` | Exchange identities at the archived intermediate level, then reorient | Same role totals and intermediate shared count. Identities can vary. |
| `whole` | Allocate a uniform random permutation of complete dyads, placing its first floor(m/2) dyads in fold A | Zero overlap, endpoint quotas relaxed. Seeds 171, 392 and 814. |

The minimum counts are 966, 572, 2,573 and 3,404. The fixed intermediate counts are 2,470, 2,228, 4,579 and 23,734. A fair comparison of two predictors at a given allocation uses exactly the same test events. Comparing allocations on a log retains the pooled event catalog but changes training neighborhoods and potentially the direction in which an event is tested.

A shared set is feasible if each remaining intact degree is even. On each support we construct a cycle pool using six breadth-first spanning forests. Across the forests, 12,011, 14,163, 17,041 and 59,987 distinct fundamental cycles were retained, respectively. Each seed proposes 8,192 independent, uniformly sampled elements of this fixed pool, with replacement. Toggling a candidate with an equal number of shared and intact edges preserves the cardinality of the shared set and every role parity. Proposals use `SeedSequence([seed,83])`. Given a shared set, we independently order the edges using `SeedSequence([seed,41])` and repeatedly orient a maximal unused trail in its traversal direction. Every such trail closes. Assigning intact dyads by orientation then produces exact role totals. Different methods at one seed use the same orientation permutation. No predictor outcome enters either construction. Sampling is conditional on these specific kernels, and does not provide a uniform distribution over feasible assignments.

## Replay

Use the Python packages pinned in the parent artifact. From the parent artifact directory run the following commands. A smaller positive worker count gives the same allocations and counts. Set BLAS and OpenMP threads to one per worker.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python allocation_sensitivity/sensitivity.py --workers 12
python allocation_sensitivity/sensitivity.py --workers 4 --whole-only
python allocation_sensitivity/verify_results.py --workers 12
python allocation_sensitivity/summarize.py
```

The six-policy run uses 64 seed values and the earlier, original-ID-sorted `review_prediction/results/*_allocations.csv.gz` files. The first three flow vectors and the seed-171 whole-dyad vector must reproduce the earlier archived vectors exactly. These commands write to `allocation_sensitivity/results` by default. For a separate replay, pass the same new directory as `--out` to both generation commands and as `--results` to verification and summarization.

## Outputs and checks

- Each `*_balanced.csv` has 384 allocation records. Each `*_whole.csv` has three. The corresponding compressed NumPy archive contains the matrix `x` in the same row order. Its columns follow the original archive's sorted sender--recipient dyads, and its entries specify fold-A event counts. Digests use SHA-256 over uint8 bytes in original dyad order, including 0/1 bytes for shared memberships.
- The CSV gives the fold size, shared count, total and previously seen pooled test events, conditional-frequency hits (`pair_hits`), three-step walk hits, popularity hits, and numbers of imbalanced sender and recipient roles. The absolute shared-set symmetric difference is `changed_shared_memberships`. For fixed-cardinality comparisons, half of that number counts previously shared dyads that have become intact.
- `distributions.json` reports score percentages and paired differences in percentage points. Percentiles use linear interpolation at positions `(n-1)p` in the zero-indexed sorted observations. Limits at 5% and 95% describe the 64 generator draws on a fixed log. A paired contrast first subtracts the two numerators for a seed and divides by that log's common denominator, then summarizes the resulting 64 differences.
- The independent replay uses the earlier `review_prediction/verify.py` predictor, which constructs a recipient affinity matrix for the walk. It verified the 1,548 stored vectors and all 4,644 pooled model numerators, including the three-seed whole-dyad runs. `verification.json` records the result. The generation environment is recorded separately for each run.
- The fixed-cardinality exchange process reached 15, 14, 4 and 64 distinct optimum shared sets and 64 distinct midpoint sets per log. Each of the six endpoint-balanced procedures generated 64 distinct complete allocations on every log. These counts describe the sampled support. The small number of MathOverflow optimum sets is especially relevant when interpreting changes attributed to shared identity.

## Additional paired analyses

From the parent artifact directory, the following commands reproduce the new comparisons. The paired summary reads the four balanced CSVs. The matched-walk and cycle controls also use the archived allocations.

```sh
python allocation_sensitivity/paired_diagnostics.py > allocation_sensitivity/results/paired_diagnostics.json
python allocation_sensitivity/matched_nonbacktracking.py --workers 8
python allocation_sensitivity/cycle_diagnostics.py --dataset mathoverflow > allocation_sensitivity/results/cycle_diagnostics_mathoverflow.json
python allocation_sensitivity/cycle_diagnostics.py --dataset mooc > allocation_sensitivity/results/cycle_diagnostics_mooc.json
```

- [Paired diagnostics](results/paired_diagnostics.json) gives the two exposure-normalized estimates in Table S9, the midpoint identity contrasts in Table S10 and the proportions of shared dyads replaced at each level. Midpoint shifts use the same seed for exchange and retention.
- [MOOC matched walks](results/matched_nonbacktracking.csv) gives directional hit counts and the change in the minimum-minus-cost contrast at each seed. The [summary](results/matched_nonbacktracking.json) includes input digests and the independent checks of all 256 directional counts.
- The [MathOverflow witness](results/cycle_diagnostics_mathoverflow.json) lists a four-cycle that yields a fifth minimum shared set outside the four sampled sets. The [MOOC cycle diagnostics](results/cycle_diagnostics_mooc.json) give the rank of the proposed cycle pool and the number of accepted proposals at each level.

The matched-walk and cycle experiments ran on the project's designated Linux experiment server.
