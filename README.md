# Endpoint-balanced splits of interaction logs

Research code and data for *Unavoidable Dyad Overlap in Endpoint-Balanced Splits of Interaction Logs*. The audit identifies sender–recipient pairs shared by every admissible split and bounds the minimum shared in one balanced allocation.

Start with the [reproduction instructions](artifact/REPRODUCE.md). They describe the original data sources and SHA-256 checks, the pinned environment and the commands used to generate and verify the experiments.

| Directory | Contents |
| --- | --- |
| [Inputs](artifact/inputs) | CollegeMsg, EU email, MathOverflow answers and JODIE MOOC event records, with MOOC projection provenance |
| [Results](artifact/results) | Full-log and cohort certificates, feasible allocations, scores and independent audits |
| [Bounds](artifact/review_bounds) | Structural diagnostics and improved lower bounds for heterogeneous logs |
| [Prediction](artifact/review_prediction) | Split definitions, timeline data, raw scores, allocations and independent replay |
| [Figures](figures) | Python scripts to regenerate the six manuscript figures |

The four datasets retain their original source attribution. Their publication links are listed in the reproduction instructions.
