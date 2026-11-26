# Independent checks of the published fold assignments

The audit starts from each compressed event log, verifies its SHA-256 digest, reconstructs the ordered-pair counts and checks the stored fold allocations row by row. Senders and recipients retain separate identities. Both the original and repaired full-log witnesses must satisfy the global quota and every endpoint quota. Rows and hashes link each repair to its original witness. The complete checks are reproducible with `python audit_results.py --replay-seeds` from this directory using the server version of OR-Tools, SciPy and NetworkX. [Audit code](audit_results.py) · [Package versions](results/packages.txt)

## Checking sharp minority counts independently

For an edge with multiplicity *w*, the smaller fold contains *x* events in the published witness. An endpoint of degree *d* allows at most ceil(*d*/2) in either fold. If this local lower bound on minority events equals min(*x*, *w* − *x*), the label is sharp. In the remaining cases the audit constructs the **directed residual network of the published assignment**, fixes the smaller fold's size and calculates the attainable range with SciPy max flow. This construction permits different forward and reverse capacities. The production program instead starts from the real-valued half assignment and uses a symmetric augmented graph.

Specifically, let *F* be the maximum flow from the recipient back to the sender in the residual network, including the direct reverse arc of capacity *x*. The largest attainable fold count is min(*w*, *F*). In the opposite direction, a maximum flow of *G* gives the smallest attainable count max(0, *w* − *G*). The smaller of the two distances to the cell boundaries is the sharp minority count. A query can terminate after one direction when its answer meets the endpoint lower bound.

## Checking joint overlap and prediction scores

On twice-observed pairs the audit checks every allocation and every mandatory bridge. An independent lower bound isolates bridges, then counts odd vertices after deleting them. For each residual component with *a* odd senders and *b* odd recipients, at least max(*a*, *b*) further edges must split to make the remaining degrees even. Adding those lower bounds to the bridge count certifies that the joint optimum exceeds the number of compulsory identities whenever any residual odd count is positive. The separation holds on all four logs by this bound alone. For MOOC the lower bound equals the witness, independently certifying its exact joint optimum. For the other three logs the exact values use the reported minimum T-join solver.

For the small 96-event windows an independent CP-SAT model maps each integer cell count to a binary shared-dyad indicator with a two-column table constraint. It checks the exact optima reported by the server's HiGHS solver. For prediction, an independent scoring implementation uses original recipient IDs for tie-breaking, reconstructs the three seeded OR-Tools baseline allocations, pools hits in both directions and checks the invariant popularity control. [Per-dataset audit records](results/)

Across 911,499 events, the audit reproduced the sharp minority counts for all 314,157 distinct ordered pairs. Witnesses and endpoint bounds sufficed for 313,053 pairs. The remaining 1,104 pairs required 1,116 directed residual max-flow evaluations. All 40 window optima, all 12 seeded baseline allocation columns and their pooled prediction counts matched.

| Log | Sharp minority labels checked | Mandatory bridges in twice-observed stratum | Joint lower bound from bridges and residual parity | Feasible joint witness in that stratum |
| --- | ---: | ---: | ---: | ---: |
| CollegeMsg | 20,296 | 659 | 924 | 966 |
| EU email | 24,929 | 266 | 530 | 572 |
| MathOverflow | 90,489 | 2,193 | 2,529 | 2,573 |
| MOOC | 178,443 | 901 | 3,404 | 3,404 |

All four post hoc full-log assignments also passed. The first-round audit bounded the minimum number of shared dyads by [295, 342] for CollegeMsg, [345, 767] for EU email, [315, 315] for MathOverflow and [67, 122] for MOOC. A witness for MOOC's upper limit exposes 516 of the 205,875 test events to a previously seen pair.

The subsequent structural check raised the CollegeMsg lower bound to 300 and the EU email lower bound to 348. Supplementary Table S1 reports the final intervals [300, 342], [348, 767], [315, 315] and [67, 122], respectively. The certificate for each log records the earlier lower bound, the strengthened lower bound and the count in the feasible repaired allocation. [Final certificates](review_bounds/structure.json) · [Derivation of the bounds](review_bounds/README.md)

## Interpreting the comparison

The three-seed median describes the selected random-linear-cost heuristic. Its three values measure algorithmic variation on one fixed log. A minimum-overlap assignment also chooses particular identities for the test fold. The experiment does not identify the change in expected accuracy per additional shared dyad or the range of scores across all minimum-overlap assignments. In the heterogeneous full logs a feasible post hoc witness proves an upper bound and the independent certificates prove a lower bound. Equality certifies optimality. A surviving gap leaves the minimum undetermined. The evidence supports reporting what each evaluation policy exposes, and the observed score sensitivity of this specific frequency model.
