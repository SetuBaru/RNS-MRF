# MGTAB bot detection with network features: code for every result in the paper

Code for "Relation-Aware Neighbour Summaries for Network-Only Social Bot Detection" (RNS-MRF). Every table, figure and test in the paper comes from one of the scripts below.

This folder reproduces every result in our comparison: the original models (Logistic Regression, Random Forest, XGBoost, MRF alone, ICA, GCN, Random Forest + MRF), the graph baselines (GraphSAGE, R-GCN, GAT, GPR-GNN, Correct and Smooth) and our two extensions (RF + per-relation neighbour summaries, with and without the MRF; MRF with a coupling strength per relation).

All models use the same 40 network features, the same five stratified 60/20/20 splits (seeds 42 to 46) and a 0.5 threshold.

## Files

| File | What it does | Paper | Time (2 CPU cores) |
| --- | --- | --- | --- |
| `replicate_all.py` | Builds the 40 network features and runs Logistic Regression, Random Forest, XGBoost, MRF alone, ICA, GCN and Random Forest + MRF; seven built-in self-tests (`--self-test`). | Tables 2, 3; Appendix A | ~30 min |
| `graph_models.py` | GraphSAGE, R-GCN, GAT, GPR-GNN, Correct and Smooth, RNS, RNS-MRF and the per-relation-coupling MRF, with RF and RF + MRF re-run as references. | Tables 3, 4; Appendix B | ~3 hours |
| `compare_results.py` | Merges the two runs above into one comparison table and report. | Table 3 | seconds |
| `paper_checks.py` | The extra analyses: label mixing and compatibilities, significance tests, threshold check, RNS parts, belief-propagation convergence, feature-group ablation, RNS-MRF on 7:2:1 splits, RNS on the 788 features. One sub-command each (see below). | Section 3; Tables 4, 5, 7; Figure 2; Sections 4.4, 6.1, 6.2 | ~1 hour in all |
| `features828.py` | Random Forest (788 and 828 features), RNS, RNS-MRF, ICA and GraphSAGE on MGTAB's 788 profile/text features + our 40, on 60/20/20 and 70/20/10 splits. Needs `features.pt`. | Table 7 | ~4.5 hours |
| `combined_experiment.py` | Random Forest and XGBoost, with and without the MRF, on the 40, the 788 and the 788 + 40 features, both split ratios. Needs `features.pt`. | Tables 6, 7 (XGBoost and MRF rows) | ~1.5 hours |
| `run_all.sh` | Runs everything in order. | | ~11 hours |
| `requirements.txt` | Pinned package versions. | | |
| `results_reference/` | Our own outputs for every script, to compare yours against. | | |

### `paper_checks.py` sub-commands

| Sub-command | What it reproduces |
| --- | --- |
| `mixing` | Section 3 label mixing (bot shares, observed/expected ratios, edge homophily, assortativity) and Table 5 (compatibilities on all five splits, with the bot-bot training links behind each). |
| `significance` | Section 6.1: paired corrected resampled t-test (Nadeau & Bengio 2003) of RNS-MRF against every other model, on bot F1, macro F1 and average precision. Reads the per-split files of the first two scripts. |
| `threshold` | Section 6.2: bot F1 at 0.5 and with the threshold tuned on validation, for RF, RF + MRF, RNS and RNS-MRF; average precision. |
| `rns_parts` | Table 4: RNS without the label shares and without the neighbour feature means. |
| `bp` | Section 4.4: rounds belief propagation needs to converge at the coupling RNS-MRF chooses. |
| `groups` | Figure 2: bot F1 of six models as the feature groups are added in order. |
| `rns721` | Table 7: RNS-MRF on the 40 network features with 7:2:1 splits. |
| `rns788` | Table 7: RNS and RNS-MRF on MGTAB's 788 features alone (needs `features.pt`). |

## Data

Download the MGTAB files (`edge_index.pt`, `edge_type.pt`, `edge_weight.pt`, `labels_bot.pt`, and `features.pt` for the profile-and-text experiments) from the [MGTAB repository](https://github.com/GraphDetec/MGTAB) or our project repository, and put them in a folder called `data/`. MGTAB is licensed CC BY-NC-ND 4.0, so the data is not included here. `replicate_all.py` checks their SHA-256 checksums in its report.

## Run

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash run_all.sh data          # about 2 hours on 8 CPU cores
```

Or step by step:

```bash
python replicate_all.py --data-dir data --out-dir results                     # ~10 min
python graph_models.py --data-dir data --out graph_models_per_split.csv       # ~1 hour
python compare_results.py --graph graph_models_per_split.csv --replication results/results_per_split.csv
python paper_checks.py all --data-dir data --out-dir paper_checks              # ~15 minutes
python features828.py --data-dir data --out features828_per_split.csv          # ~1.25 hours
python combined_experiment.py --data-dir data                                  # ~30 minutes
```

Quick checks that everything is installed (minutes, numbers not meaningful):

```bash
python replicate_all.py --self-test
python graph_models.py --data-dir data --seeds 42 --epochs 3 --out smoke.csv
python paper_checks.py threshold --data-dir data --seeds 42 --out-dir smoke
```

## Expected results (bot F1, mean of 5 test splits)

| Model | Bot F1 | Macro F1 |
| --- | --- | --- |
| RF + neighbour summaries + MRF | 0.753 | 0.829 |
| RF + neighbour summaries | 0.748 | 0.829 |
| GraphSAGE (6 relations) | 0.745 | 0.812 |
| Random Forest + MRF | 0.740 | 0.815 |
| R-GCN (6 relations) | 0.738 | 0.808 |
| Random Forest | 0.724 | 0.808 |
| GAT (follow) | 0.662 | 0.734 |

The tree models and the MRF reproduce exactly with the pinned versions. The neural networks (GraphSAGE, R-GCN, GAT, GPR-GNN) are seeded but can differ slightly (about ±0.005) across machines and PyTorch builds.

## Settings

- **RF + neighbour summaries:** the 40 features plus, for each of the six relations (follow, mention, reply, quote, shared URL, shared hashtag), the mean of the neighbours' log features, the number of neighbours, and the bot share among neighbours that are training accounts. An account's own label is never used. Random Forest: 250 trees, min 3 per leaf, classes balanced within each tree's bootstrap sample.
- **MRF:** compatibility table per relation learned from links between training accounts (add-one smoothing); training accounts get node potentials of 0.999/0.001; loopy belief propagation (damping 0.5, up to 30 rounds, tolerance 1e-4); coupling strength chosen on validation from {0.05, 0.1, 0.25, 0.5, 1}.
- **GNNs:** 2 layers, 64 hidden units, dropout 0.5, Adam (lr 0.01, weight decay 5e-4), class-weighted loss, early stopping on validation loss (patience 50, max 400 epochs). GAT: 4 heads of 16. GPR-GNN: 10 hops, PPR initialisation. R-GCN: one weight matrix per relation plus a self weight. No tuning.
- **Correct and Smooth:** 50 correction and 50 smoothing steps; strengths chosen on validation from {0.2, 0.5, 0.8}.

## Notes on reproducing the paper's numbers

- The feature-group run (`paper_checks.py groups`) stores log(1 + x) in float64, while `graph_models.py` uses float32, so its final RNS and RNS-MRF values differ from Table 3 by about 0.001 (as the Figure 2 caption says). All other models match Table 3 exactly.
- `significance` uses the five 60/20/20 test splits (n_train = 6,119, n_test = 2,040) in the variance correction.
- The tuned-threshold check picks the threshold from 0.05 to 0.95 in steps of 0.01 that maximises validation bot F1; test accounts are never used to choose it.
