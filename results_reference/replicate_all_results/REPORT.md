# MGTAB bot detection: replication report

## Summary

Random Forest + MRF has the highest mean bot F1 (0.740) across 5 test set(s). Feature-based models (LR, RF, XGBoost, ICA, RF + MRF, GCN) use the same 40 SNA features; MRF alone uses only the network links and training labels. All share the same stratified 60/20/20 splits (seeds 42, 43, 44, 45, 46) and a fixed 0.5 decision threshold.

## Results (mean over test sets)

Bot = positive class. Macro F1 averages the human and bot F1, as in the MGTAB paper.

| Model | Bot precision | Bot recall | Bot F1 (± SD) | ROC-AUC | Avg. precision | Accuracy | Macro F1 |
|---|---|---|---|---|---|---|---|
| Random Forest + MRF | 0.678 | 0.814 | 0.740 ± 0.008 | 0.916 | 0.741 | 0.846 | 0.815 |
| XGBoost | 0.616 | 0.885 | 0.727 ± 0.007 | 0.921 | 0.808 | 0.820 | 0.796 |
| Random Forest | 0.696 | 0.754 | 0.724 ± 0.013 | 0.917 | 0.798 | 0.845 | 0.808 |
| ICA | 0.789 | 0.645 | 0.710 ± 0.012 | 0.923 | 0.819 | 0.858 | 0.808 |
| Logistic Regression | 0.576 | 0.876 | 0.695 ± 0.005 | 0.896 | 0.728 | 0.793 | 0.769 |
| GCN (follow only) | 0.555 | 0.870 | 0.677 ± 0.006 | 0.887 | 0.718 | 0.777 | 0.753 |
| GCN (all 6 relations) | 0.589 | 0.791 | 0.675 ± 0.012 | 0.875 | 0.730 | 0.795 | 0.762 |
| MRF (all 6 relations) | 0.433 | 0.889 | 0.582 ± 0.007 | 0.800 | 0.535 | 0.656 | 0.645 |
| MRF (follow only) | 0.456 | 0.763 | 0.570 ± 0.020 | 0.777 | 0.492 | 0.690 | 0.663 |
| Majority baseline | 0.000 | 0.000 | 0.000 ± 0.000 | 0.500 | 0.269 | 0.731 | 0.422 |

![Bot F1 by model](f1_by_model.png)

## Bot F1 on each test split

| Model | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| Random Forest + MRF | 0.747 | 0.733 | 0.748 | 0.731 | 0.740 |
| XGBoost | 0.727 | 0.730 | 0.726 | 0.716 | 0.734 |
| Random Forest | 0.740 | 0.711 | 0.721 | 0.714 | 0.734 |
| ICA | 0.727 | 0.702 | 0.697 | 0.711 | 0.711 |
| Logistic Regression | 0.689 | 0.700 | 0.695 | 0.692 | 0.700 |
| GCN (follow only) | 0.676 | 0.669 | 0.686 | 0.679 | 0.677 |
| GCN (all 6 relations) | 0.681 | 0.656 | 0.690 | 0.673 | 0.675 |
| MRF (all 6 relations) | 0.586 | 0.581 | 0.574 | 0.577 | 0.592 |
| MRF (follow only) | 0.559 | 0.541 | 0.587 | 0.576 | 0.587 |
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Replication check

Compares this run with the original run. Differences within ±0.0015 count as reproduced; larger ones usually mean different package versions.

| Model | This run (mean F1) | Original run | Difference | Reproduced? |
|---|---|---|---|---|
| Random Forest + MRF | 0.7396 | 0.7396 | +0.0000 | yes |
| XGBoost | 0.7265 | 0.7265 | +0.0000 | yes |
| Random Forest | 0.7238 | 0.7238 | +0.0000 | yes |
| ICA | 0.7097 | 0.7097 | +0.0000 | yes |
| Logistic Regression | 0.6950 | 0.6950 | +0.0000 | yes |
| GCN (follow only) | 0.6773 | 0.6773 | +0.0000 | yes |
| GCN (all 6 relations) | 0.6749 | 0.6749 | -0.0000 | yes |
| MRF (all 6 relations) | 0.5820 | 0.5820 | -0.0000 | yes |
| MRF (follow only) | 0.5702 | 0.5702 | -0.0000 | yes |
| Majority baseline | 0.0000 | 0.0000 | +0.0000 | yes |

## Random Forest vs Random Forest + MRF

Change in test metrics when the MRF step is added.

| Seed | RF F1 | RF + MRF F1 | F1 change | Recall change | Precision change |
|---|---|---|---|---|---|
| 42 | 0.740 | 0.747 | +0.007 | +0.066 | -0.036 |
| 43 | 0.711 | 0.733 | +0.022 | +0.055 | -0.005 |
| 44 | 0.721 | 0.748 | +0.027 | +0.084 | -0.017 |
| 45 | 0.714 | 0.731 | +0.017 | +0.045 | -0.004 |
| 46 | 0.734 | 0.740 | +0.006 | +0.047 | -0.027 |

## Models and settings

All settings fixed in advance; bots (27%) up-weighted about 2.7x from training labels only. Validation labels are used only to choose the MRF coupling strength and to early-stop the GCN; test labels only for scoring.

| Model | Settings |
|---|---|
| Random Forest + MRF | Random Forest probability = node potential; MRF over all 6 relations adjusts it using neighbours. |
| XGBoost | 250 trees, depth 3, learning rate 0.05, 80% row/column sampling, scale_pos_weight = humans/bots. |
| Random Forest | 250 trees, min 3 accounts per leaf, sqrt(features) per split, balanced class weights. |
| ICA | Local RF (300 trees) + relational RF on 28 neighbour-label features (7 relations); OOF training; 0.5/0.5 blend; up to 20 rounds. |
| Logistic Regression | log(1+x), standardised; C = 1; balanced class weights. |
| GCN (follow only) | 2 layers, 64 hidden units, dropout 0.5; log(1+x) standardised; Adam lr 0.01, weight decay 5e-4; class-weighted loss; early stop on validation loss. |
| GCN (all 6 relations) | Same GCN; graph = follow + mention + reply + quote + URL + hashtag links merged (unweighted). |
| MRF (all 6 relations) | One learned edge potential per relation (follow, mention, reply, quote, URL, hashtag); otherwise as above. |
| MRF (follow only) | Learned 2x2 edge potential on the follow network; loopy BP (30 iterations, damping 0.5); beta chosen on validation. |
| Majority baseline | Always predicts "human". |

## Learned MRF edge potentials (seed 42, all 6 relations)

psi(a, b) = P(a, b) / (P(a) P(b)) from links between training accounts. Below 1 = linked less often than chance.

| Relation | human-human | human-bot | bot-bot |
|---|---|---|---|
| follow | 0.996 | 1.057 | 0.135 |
| mention | 0.995 | 1.071 | 0.069 |
| reply | 1.000 | 1.008 | 0.565 |
| quoted | 0.997 | 1.049 | 0.066 |
| url | 1.028 | 0.893 | 1.410 |
| hashtag | 1.040 | 0.895 | 1.277 |

## MRF coupling strength chosen on validation

| Model | Seed | beta |
|---|---|---|
| MRF (follow only) | 42 | 0.1 |
| MRF (all 6 relations) | 42 | 0.05 |
| Random Forest + MRF | 42 | 0.1 |
| GCN (follow only) | 42 | nan |
| GCN (all 6 relations) | 42 | nan |
| MRF (follow only) | 43 | 0.05 |
| MRF (all 6 relations) | 43 | 0.05 |
| Random Forest + MRF | 43 | 0.05 |
| GCN (follow only) | 43 | nan |
| GCN (all 6 relations) | 43 | nan |
| MRF (follow only) | 44 | 0.05 |
| MRF (all 6 relations) | 44 | 0.05 |
| Random Forest + MRF | 44 | 0.1 |
| GCN (follow only) | 44 | nan |
| GCN (all 6 relations) | 44 | nan |
| MRF (follow only) | 45 | 0.1 |
| MRF (all 6 relations) | 45 | 0.05 |
| Random Forest + MRF | 45 | 0.05 |
| GCN (follow only) | 45 | nan |
| GCN (all 6 relations) | 45 | nan |
| MRF (follow only) | 46 | 0.05 |
| MRF (all 6 relations) | 46 | 0.05 |
| Random Forest + MRF | 46 | 0.1 |
| GCN (follow only) | 46 | nan |
| GCN (all 6 relations) | 46 | nan |

## ICA iterations

| Seed | Rounds | Converged |
|---|---|---|
| 42 | 20.0 | no (1.0 account(s) still flipping) |
| 43 | 20.0 | no (9.0 account(s) still flipping) |
| 44 | 20.0 | no (2.0 account(s) still flipping) |
| 45 | 20.0 | no (2.0 account(s) still flipping) |
| 46 | 20.0 | no (2.0 account(s) still flipping) |

## GCN early stopping

Epoch with the lowest validation loss (weights from that epoch are used).

| Model | Seed | Best epoch |
|---|---|---|
| GCN (follow only) | 42 | 261 |
| GCN (all 6 relations) | 42 | 355 |
| GCN (follow only) | 43 | 284 |
| GCN (all 6 relations) | 43 | 393 |
| GCN (follow only) | 44 | 308 |
| GCN (all 6 relations) | 44 | 341 |
| GCN (follow only) | 45 | 201 |
| GCN (all 6 relations) | 45 | 339 |
| GCN (follow only) | 46 | 175 |
| GCN (all 6 relations) | 46 | 304 |

## Data

10199 accounts, 2748 bots (26.9%). 1700108 relation records across 7 relation types. SHA-256 checksums of the input files:

| File | SHA-256 |
|---|---|
| edge_index.pt | 240f9115552a2a49bbebb3994df5b4a64b7155af29c7541be337e6368e84d79f |
| edge_type.pt | b8500d7db72fe5168d9df0cc24af926065b664d5ea9cc3d93cee0f137b5d03b2 |
| edge_weight.pt | 8ffa602fbd57c3313eed678af345ab4cd23761f81522979f26b023f013ea4160 |
| labels_bot.pt | 99dedfd68f36d484746a5c6f10436fe6a6fc46595c6c9a8e6ee81d7f3365e145 |

## Environment

Command: python replicate_all.py --data-dir /home/claude/mgtab_data/proj --out-dir results_v2 --report-only

Run finished 2026-11-27 21:39.

| Item | Value |
|---|---|
| python | 3.13.18 |
| platform | Linux-6.18.44-fc-v880-x86_64-with-glibc2.39 |
| cpus | 2 |
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scipy | 1.17.0 |
| scikit-learn | 1.8.0 |
| xgboost | 3.4.1 |
| igraph | 1.0.0 |
| torch | 2.14.1 |

## Run time

| Step | Time |
|---|---|
| total | not recorded (report rebuilt with --report-only) |

## Output files

results_summary.csv, results_per_split.csv, features.csv, splits.csv, model_details.json, f1_by_model.png
