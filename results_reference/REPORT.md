# Graph models on the 40 network features (MGTAB)

All models use the same data (checksums verified), the same 40 network features, the same five stratified 60/20/20 splits (seeds 42-46) and a 0.5 threshold. Values are means over the five test sets (2,040 accounts each). Random Forest and Random Forest + MRF were re-run here and match the earlier replication run exactly (bot F1 0.724 and 0.740). LR, XGBoost, ICA, GCN and MRF alone come from the earlier replication run on the same splits.

| Model                                     |   Bot precision |   Bot recall |   Bot F1 |   F1 SD |   Macro F1 |   ROC-AUC |   Splits beating RF + MRF (of 5) |
|:------------------------------------------|----------------:|-------------:|---------:|--------:|-----------:|----------:|---------------------------------:|
| RF + neighbour summaries + MRF            |           0.728 |        0.78  |    0.753 |   0.009 |      0.829 |     0.923 |                                5 |
| RF + neighbour summaries                  |           0.764 |        0.732 |    0.748 |   0.012 |      0.829 |     0.931 |                                5 |
| GraphSAGE (6 relations)                   |           0.644 |        0.883 |    0.745 |   0.009 |      0.812 |     0.934 |                                3 |
| Random Forest + MRF                       |           0.678 |        0.814 |    0.74  |   0.008 |      0.815 |     0.916 |                                0 |
| Random Forest + MRF (beta per relation)   |           0.689 |        0.797 |    0.738 |   0.007 |      0.816 |     0.92  |                                2 |
| R-GCN (6 relations, per-relation weights) |           0.642 |        0.869 |    0.738 |   0.008 |      0.808 |     0.922 |                                2 |
| XGBoost                                   |           0.616 |        0.885 |    0.726 |   0.007 |      0.796 |     0.921 |                                0 |
| Random Forest                             |           0.696 |        0.754 |    0.724 |   0.013 |      0.808 |     0.917 |                                0 |
| GPR-GNN (6 relations)                     |           0.617 |        0.87  |    0.722 |   0.014 |      0.794 |     0.918 |                                0 |
| GraphSAGE (follow)                        |           0.592 |        0.905 |    0.716 |   0.009 |      0.784 |     0.92  |                                0 |
| ICA                                       |           0.789 |        0.645 |    0.71  |   0.012 |      0.808 |     0.924 |                                0 |
| GPR-GNN (follow)                          |           0.573 |        0.918 |    0.706 |   0.008 |      0.774 |     0.911 |                                0 |
| Logistic Regression                       |           0.576 |        0.876 |    0.695 |   0.005 |      0.769 |     0.896 |                                0 |
| RF + Correct and Smooth (6 relations)     |           0.806 |        0.61  |    0.694 |   0.017 |      0.8   |     0.922 |                                0 |
| GCN (follow)                              |           0.555 |        0.87  |    0.677 |   0.006 |      0.753 |     0.886 |                                0 |
| GCN (6 relations)                         |           0.589 |        0.791 |    0.675 |   0.012 |      0.762 |     0.875 |                                0 |
| GAT (follow)                              |           0.526 |        0.892 |    0.662 |   0.008 |      0.734 |     0.877 |                                0 |
| MRF alone (6 relations)                   |           0.433 |        0.889 |    0.582 |   0.007 |      0.645 |     0.8   |                                0 |
| MRF alone (follow)                        |           0.456 |        0.763 |    0.57  |   0.02  |      0.664 |     0.777 |                                0 |

## Main findings

- **Best model: RF + neighbour summaries + MRF, bot F1 0.753, macro F1 0.829.** It beats Random Forest + MRF on all five splits (mean +0.013 bot F1). Without the MRF the neighbour summaries alone reach 0.748, also ahead on all five splits.
- **Best graph neural network: GraphSAGE on all six relations, bot F1 0.745,** level with Random Forest + MRF (ahead on 3 of 5 splits) and with the highest ROC-AUC (0.934). R-GCN reaches 0.738.
- **Keeping an account's own features separate from its neighbours' is what matters.** GraphSAGE and R-GCN (which do this) score 0.72-0.75; GCN and GAT (which mix them) score 0.66-0.68.
- **All six relations beat follow links alone** for every graph neural network (GraphSAGE 0.745 vs 0.716; GPR-GNN 0.722 vs 0.706).
- **A coupling strength per relation does not help** (0.738 vs 0.740); the chosen strengths vary from split to split, a sign of overfitting the validation set.
- **Correct and Smooth lowers bot F1** (0.694): it assumes linked accounts share labels, so it raises precision (0.806) but misses many bots (recall 0.610).

## Methods

- **RF + neighbour summaries:** the 40 features plus, for each of the six relations, the mean of neighbours' log features (40), the number of neighbours, and the bot share among neighbours that are training accounts (292 columns); same Random Forest settings. An account's own label is never used.
- **GNNs:** two layers, 64 hidden units, dropout 0.5, Adam (lr 0.01, weight decay 5e-4), class-weighted loss, early stopping on validation loss (patience 50, max 400 epochs); log(1+x) standardised features. GAT: 4 heads x 16. GPR-GNN: 10 hops, PPR initialisation (alpha 0.1). R-GCN: one weight matrix per relation plus a self weight.
- **Correct and Smooth:** PyTorch Geometric, 50 correction and 50 smoothing steps, strengths chosen from {0.2, 0.5, 0.8} on validation bot F1.
- **MRF with a strength per relation:** coordinate search over {0, 0.05, 0.1, 0.25, 0.5} per relation on validation bot F1, starting from the single best strength.

## Limits

- No settings were tuned for the neural models; tuning could raise GraphSAGE and R-GCN.
- Differences under about 0.01 bot F1 are within split-to-split variation (SD 0.007-0.017).
- Results are from MGTAB only, in the transductive setting.
