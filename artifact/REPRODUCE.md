# Reproducing the interaction-fold experiments

The four full-log measurements, constructed folds, prediction scores, bounded repairs and exhaustive checks were run through SSH on the designated experimental server. It reported Linux x86-64, an Intel Xeon w9-3475X with 72 logical CPUs, Python 3.12.3 and GCC 13.3. The four logs were processed as independent jobs. Local verification used a separate implementation. [Host record](results/environment.txt) · [Exact Python dependencies](results/packages.txt) · [Verification methods](audit.md)

## Inputs

Three SNAP archives are identical to the published inputs previously stored in this workspace. The fourth file is a lossless projection of the sender/item IDs from the JODIE MOOC CSV. It keeps every row in original file order, omits the header and uses the first two comma-separated integers. The source CSV SHA-256 is 5e29679063c6e416c2ae741d94a8f2b8e996f21e7cbf278488687fb6cb1df15a. Its 411,749 events agree with the publisher count. Features, time and dropout labels are unnecessary for this question. The compressed byte hashes refer to the bundled files. Recompressing equivalent text can change those bytes. [Source and projection record](inputs/mooc_provenance.json) · [SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) · [SNAP EU email](https://snap.stanford.edu/data/email-Eu-core-temporal.html) · [SNAP MathOverflow](https://snap.stanford.edu/data/sx-mathoverflow.html) · [JODIE](https://snap.stanford.edu/jodie/)

## Clean replay on Linux

Start in this research directory. The shell commands create a fresh working directory so the supplied evidence remains available for comparison. The commands run sequentially for ease of checking. The original full-log solver used Sparse Blossom on three inputs. On the hub-heavy MOOC stratum, the initial solver was stopped after profiling located a long-running matching call. The alternate implementation reached an independent lower bound with a checked integer assignment. Both backends solve the same objective. Dataset counts and model scores can be checked from the witnesses. Wall-clock limits on the post hoc search can yield different upper bounds, and an optimal split need not be unique.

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

The revised manuscript uses stronger bounds for two complete logs and adds two holdout policies, two controlled overlap levels, and a training-graph walk predictor. From this artifact directory, run the following commands with the pinned research environment. The discrete repair replay reads the starting witnesses and trial budgets and compares the resulting count for every dyad with the archived repaired allocation. Its JSON report is written to standard output.

```bash
python review_repair.py
python review_bounds/analyze.py
review_run=$(mktemp -d)
python review_prediction/benchmark.py --out "$review_run"
python review_prediction/verify.py --results "$review_run"
```

The original server result files retain the first lower bounds. The new structural report supplies the stronger ones in Table 1 and Figure 4. The predictor verification checks positive-event hit numerators and time boundaries using a second scoring implementation. The new prediction scores include a forward-only temporal holdout. [Final bound certificates](review_bounds/structure.json) · [Fixed-count replay](review_repair.json) · [Prediction design, inputs and replay options](review_prediction/README.md)

### Original runs

For each input, the main JSON file contains event and dyad denominators, all three seeds, a feasible upper bound, combinatorial lower bounds, twice-cohort statistics and ten small-window MILP results. A companion gzipped CSV records the original IDs, event multiplicity, exact individually unavoidable minority count, assigned fold-A count and, for twice-observed pairs, the separate allocation under the cohort-only quotas. The complementary count is the multiplicity minus A's count. These allocations can be realized on event rows by taking the indicated number of events of each dyad. All reported outcomes depend only on counts.

The prediction directory contains all four pooled Hit@10 numerators and denominators per dataset and the three baseline witnesses. The posthoc directory adds a repaired fold-A count per dyad. The repair JSON records the original and updated witness hashes, lower bound, stopping reason and all margin checks. The audit JSON files were produced locally from downloaded data and witnesses. The figure was plotted from those archived server measurements. [Server results](results) · [Compiled-source and input hashes](results/manifest.sha256) · [Follow-up source hashes](results/followup_sources.sha256)
