# Reproducing the interaction-fold experiments

The four full-log measurements, constructed folds, prediction scores, bounded repairs and exhaustive checks were run through SSH on the designated experimental server. It reported Linux x86-64, an Intel Xeon w9-3475X with 72 logical CPUs, Python 3.12.3 and GCC 13.3. The four logs were processed as independent jobs. Local verification used a separate implementation. [Host record](results/environment.txt) · [Exact Python dependencies](results/packages.txt) · [Verification methods](audit.md)

## Inputs

Three SNAP archives are identical to the published inputs previously stored in this workspace. The fourth file is a lossless projection of the sender/item IDs from the JODIE MOOC CSV. It keeps every row in original file order, omits the header and uses the first two comma-separated integers. The source CSV SHA-256 is 5e29679063c6e416c2ae741d94a8f2b8e996f21e7cbf278488687fb6cb1df15a. Its 411,749 events agree with the publisher count. Features, time and dropout labels are unnecessary for this question. The compressed byte hashes refer to the bundled files. Recompressing equivalent text can change those bytes. [Source and projection record](inputs/mooc_provenance.json) · [SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) · [SNAP EU email](https://snap.stanford.edu/data/email-Eu-core-temporal.html) · [SNAP MathOverflow](https://snap.stanford.edu/data/sx-mathoverflow.html) · [JODIE](https://snap.stanford.edu/jodie/)

## Clean replay on Linux

Start in the `artifact/` directory containing this guide. The shell commands create a fresh working directory so the supplied evidence remains available for comparison. The commands run sequentially for ease of checking. The original full-log solver used Sparse Blossom on three inputs. On the hub-heavy MOOC stratum, the initial solver was stopped after profiling located a long-running matching call. The alternate implementation reached an independent lower bound with a checked integer assignment. Both backends solve the same objective. Dataset counts and model scores can be checked from the witnesses. Wall-clock limits on the post hoc search can yield different upper bounds, and an optimal split need not be unique.

```bash
set -euo pipefail
src=$(pwd)
sha256sum -c results/manifest.sha256
sha256sum -c results/followup_sources.sha256
sha256sum -c results/hardness_source.sha256
work=$(mktemp -d)
cp ./*.py ./*.cpp "$work"/
cp -R inputs "$work"/
cd "$work"
mkdir -p results/prediction results/posthoc
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r "$src/results/packages.txt"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 forced.cpp -o forced
python verify_forced.py ./forced > results/verify_forced.json
python twice.py > results/verify_twice.json
python verify_hardness.py --cuts ./forced > results/hardness.json
for name in CollegeMsg email-Eu-core-temporal sx-mathoverflow-a2q jodie-mooc; do
    program=experiment.py
    if [[ "$name" == jodie-mooc ]]; then program=run_certified.py; fi
    python "$program" "inputs/$name.txt.gz" "results/$name.json"
    python prediction.py "results/$name.csv.gz" "results/prediction/$name.json"
    python export_baselines.py "results/$name.csv.gz" "results/prediction/$name.csv.gz"
    python repair.py "results/$name.csv.gz" "results/posthoc/$name" --seconds 45
done
python audit_results.py --replay-seeds
python plot_results.py
```

## Reading the saved outputs

### Additions made during peer review

The revised manuscript uses stronger bounds for two complete logs and adds two holdout policies, controlled overlap comparisons, and a training-graph walk predictor. In the same shell, the first command below returns to the artifact directory saved before the clean replay. To run this block on its own, start in `artifact/` with the pinned Python environment active. The discrete repair replay compares every dyad count with the archived repaired allocation using the recorded trial budget.

```bash
cd "${src:-.}"
python review_repair.py
python review_bounds/analyze.py
review_run=$(mktemp -d)
python review_prediction/benchmark.py --out "$review_run"
python review_prediction/verify.py --results "$review_run"
python review_prediction/compare_allocations.py
```

Supplementary Table S1 and main-text Figure 4 use the `final_lower` and `final_upper` fields for each log in the structural report. In that report, `old_lower` records the first-round certificate for comparison. [Final bound certificates](review_bounds/structure.json) · [Fixed-count repair replay](review_repair.json)

The predictor verification checks hit numerators and time boundaries using a second scoring implementation. The final comparison command reads the archived dyad counts and allocations and prints JSON to standard output. It reproduces the endpoint and cut bounds in Supplementary Table S1, the fully shared conditional-frequency hit counts and the MOOC comparator differences. For each of the four cohorts, it also scores a second optimal allocation obtained by reversing intact cycles while preserving all shared dyad identities. Two independent scoring implementations agree on all 12 pooled hit numerators for those allocations, one per cohort and predictor. [Prediction design, inputs and replay options](review_prediction/README.md) · [Comparison code](review_prediction/compare_allocations.py) · [Allocation comparisons](review_prediction/results/allocation_comparisons.json)

### Additional allocation comparisons

From this directory, run `python review_bounds/audit_diagnostics.py` to check the subset-sum resource limits against the original certificates and decompose the parity gaps on the exactly-twice supports. [Diagnostic results](review_bounds/diagnostics.json)

The later allocation-sensitivity experiment uses 64 seeds on each exactly-twice cohort. Its saved fold vectors, hit numerators, experimental design and replay commands are in the [allocation-sensitivity directory](allocation_sensitivity/README.md). From the artifact directory, `python review_prediction/exposure_diagnostics.py` recomputes the policy exposure shares and the normalized contrasts. The separate MOOC backtracking control can be replayed with `python review_prediction/nonbacktracking.py review_prediction/results/jodie-mooc_allocations.csv.gz`. Its two columns of counts correspond to the two test directions. [Non-backtracking results](review_prediction/results/mooc_nonbacktracking.json)

### Original runs

For each input, the main JSON file contains event and dyad denominators, all three seeds, a feasible upper bound, combinatorial lower bounds, twice-cohort statistics and ten small-window MILP results. A companion gzipped CSV records the original IDs, event multiplicity, exact individually unavoidable minority count, assigned fold-A count and, for twice-observed pairs, the separate allocation under the cohort-only quotas. The complementary count is the multiplicity minus A's count. These allocations can be realized on event rows by taking the indicated number of events of each dyad. All reported outcomes depend only on counts.

The prediction directory contains all four pooled Hit@10 numerators and denominators per dataset and the three baseline witnesses. The posthoc directory adds a repaired fold-A count per dyad. The repair JSON records the original and updated witness hashes, lower bound, stopping reason and all margin checks. The audit JSON files were produced locally from downloaded data and witnesses. The figure was plotted from those archived server measurements. [Server results](results) · [Compiled-source and input hashes](results/manifest.sha256) · [Follow-up source hashes](results/followup_sources.sha256)
