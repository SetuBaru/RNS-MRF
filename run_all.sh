#!/usr/bin/env bash
# Usage: bash run_all.sh <data-dir>   (about 11 hours on 2 CPU cores)
# features.pt is needed in <data-dir> for features828.py, combined_experiment.py and paper_checks.py rns788.
set -euo pipefail
DATA="${1:-data}"
python replicate_all.py --data-dir "$DATA" --out-dir results
python graph_models.py --data-dir "$DATA" --out graph_models_per_split.csv
python compare_results.py --graph graph_models_per_split.csv --replication results/results_per_split.csv
python paper_checks.py all --data-dir "$DATA" --out-dir paper_checks \
       --graph graph_models_per_split.csv --replication results/results_per_split.csv
python features828.py --data-dir "$DATA" --out features828_per_split.csv
python combined_experiment.py --data-dir "$DATA"
