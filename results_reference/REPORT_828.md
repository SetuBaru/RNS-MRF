# RNS-MRF, ICA and GraphSAGE on all 828 features (MGTAB's 788 + our 40 network features)

All models use the same stratified splits (seeds 42-46) and a 0.5 threshold; values are means over the five test sets. "Random Forest (788)" uses MGTAB's profile and text features only; every other row uses all 828.

## 60/20/20 splits (as in our paper)

| Model                        |   Accuracy |   Bot precision |   Bot recall |   Bot F1 |   Macro F1 |   Macro F1 SD |   ROC-AUC |   Splits beating RF (828), of 5 |
|:-----------------------------|-----------:|----------------:|-------------:|---------:|-----------:|--------------:|----------:|--------------------------------:|
| Random Forest (828)          |      0.92  |           0.847 |        0.86  |    0.853 |      0.899 |         0.007 |     0.968 |                               0 |
| RNS (828)                    |      0.912 |           0.854 |        0.812 |    0.832 |      0.886 |         0.002 |     0.969 |                               0 |
| Random Forest (788)          |      0.909 |           0.842 |        0.815 |    0.828 |      0.883 |         0.005 |     0.96  |                               0 |
| GraphSAGE (828, 6 relations) |      0.9   |           0.759 |        0.922 |    0.833 |      0.881 |         0.007 |     0.968 |                               0 |
| RNS-MRF (828)                |      0.905 |           0.81  |        0.844 |    0.826 |      0.88  |         0.004 |     0.958 |                               0 |
| ICA (828)                    |      0.899 |           0.882 |        0.721 |    0.793 |      0.863 |         0.007 |     0.964 |                               0 |

## 70/20/10 splits (the MGTAB paper's 7:2:1 ratio)

| Model                        |   Accuracy |   Bot precision |   Bot recall |   Bot F1 |   Macro F1 |   Macro F1 SD |   ROC-AUC |   Splits beating RF (828), of 5 |
|:-----------------------------|-----------:|----------------:|-------------:|---------:|-----------:|--------------:|----------:|--------------------------------:|
| Random Forest (828)          |      0.914 |           0.836 |        0.849 |    0.842 |      0.892 |         0.01  |     0.964 |                               0 |
| RNS (828)                    |      0.907 |           0.843 |        0.806 |    0.824 |      0.881 |         0.009 |     0.967 |                               0 |
| GraphSAGE (828, 6 relations) |      0.896 |           0.749 |        0.924 |    0.827 |      0.876 |         0.007 |     0.964 |                               0 |
| Random Forest (788)          |      0.903 |           0.829 |        0.807 |    0.818 |      0.876 |         0.016 |     0.955 |                               0 |
| RNS-MRF (828)                |      0.897 |           0.794 |        0.836 |    0.814 |      0.872 |         0.007 |     0.955 |                               0 |
| ICA (828)                    |      0.897 |           0.873 |        0.723 |    0.79  |      0.861 |         0.016 |     0.961 |                               0 |

## Reference points

| Model | Inputs | Split | Accuracy | Macro F1 | Source |
| --- | --- | --- | --- | --- | --- |
| RGT (best in MGTAB paper) | 788 + graph | 7:2:1 | 0.921 | 0.904 ("F1") | Shi et al. 2023 |
| Random Forest | 788 | 7:2:1 | 0.895 | 0.868 ("F1") | Shi et al. 2023 |
| XGBoost | 788 + 40 | 70/20/10 | 0.919 | 0.903 | our earlier combined run, same splits |
| XGBoost | 788 + 40 | 60/20/20 | 0.924 | 0.908 | our earlier combined run, same splits |

The MGTAB paper does not state whether its F1 is macro or bot F1, and its exact split is not published, so its numbers are a reference, not a head-to-head comparison.

## Findings

- **Adding our 40 network features to MGTAB's 788 helps on every split:** Random Forest macro F1 rises by +0.016 on average on both schemes (+0.007 to +0.028 per split, 10 of 10 splits).
- **The plain Random Forest on 828 features is the best of the six models** on both schemes (macro F1 0.899 and 0.892). No graph method beat it on any split.
- **RNS, RNS-MRF, GraphSAGE and ICA all fall below it** once profile and text features are present (by 0.011 to 0.036 macro F1). Averaging 828 neighbour features adds noise, and the MRF's neighbour evidence is weak next to strong own-account evidence, the same pattern we saw for the MRF on top of profile features before.
- **GraphSAGE has the highest bot recall (0.92)** but flags many more humans (bot precision 0.75 to 0.76).
- **ICA is the most precise (0.87 to 0.88)** but misses about 28% of bots.
- **None of these models reaches RGT's reported 0.904.** The closest from our runs is XGBoost on 788 + 40 features (earlier run), at 0.903 to 0.908.

## Implication for the paper

The network-only result (RNS-MRF, macro F1 0.829 with no profile or text) and this result are complementary: our relation-aware graph methods help when an account's own evidence is weak, and add little once rich profile and text features are available, where the network features are best used directly as extra columns.
