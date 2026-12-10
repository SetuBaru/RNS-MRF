"""Combine graph_models.py results with replicate_all.py results into one comparison table and report.

Usage:
  python compare_results.py --graph graph_models_per_split.csv --replication results/results_per_split.csv
Writes graph_models_comparison.csv and REPORT.md (to --out-dir, default the current folder).
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--graph', default='graph_models_per_split.csv', help='per-split CSV from graph_models.py')
ap.add_argument('--replication', default='results/results_per_split.csv',
                help='results_per_split.csv from replicate_all.py (adds LR, XGBoost, ICA, GCN, MRF alone)')
ap.add_argument('--out-dir', default='.')
args = ap.parse_args()

cols = ['seed', 'model', 'precision', 'recall', 'f1', 'macro_f1', 'roc_auc', 'accuracy']
new = pd.read_csv(args.graph)[cols].assign(source='graph_models.py')
frames = [new]
if os.path.exists(args.replication):
    old = pd.read_csv(args.replication)
    old = old[old.split == 'test']
    rename = {'Logistic Regression': 'Logistic Regression', 'XGBoost': 'XGBoost', 'ICA': 'ICA',
              'GCN (follow only)': 'GCN (follow)', 'GCN (all 6 relations)': 'GCN (6 relations)',
              'MRF (all 6 relations)': 'MRF alone (6 relations)', 'MRF (follow only)': 'MRF alone (follow)'}
    old = old[old.model.isin(rename)].assign(model=lambda d: d.model.map(rename))
    frames.append(old[cols].assign(source='replicate_all.py'))
else:
    print(f'note: {args.replication} not found; table holds only the graph_models.py results')
res = pd.concat(frames)

ref = res[res.model == 'Random Forest + MRF'].set_index('seed').f1
rows = []
for (model, source), g in res.groupby(['model', 'source']):
    diff = g.set_index('seed').f1 - ref.reindex(g.seed).values
    rows.append({'model': model, 'source': source,
                 **g[['precision', 'recall', 'f1', 'macro_f1', 'roc_auc', 'accuracy']].mean().to_dict(),
                 'f1_sd': g.f1.std(), 'f1_min': g.f1.min(), 'f1_max': g.f1.max(),
                 'splits_beating_rf_mrf': int((diff > 0).sum()), 'mean_diff_vs_rf_mrf': diff.mean()})
s = pd.DataFrame(rows).sort_values('f1', ascending=False)
s.round(4).to_csv(os.path.join(args.out_dir, 'graph_models_comparison.csv'), index=False)

t = s[['model', 'precision', 'recall', 'f1', 'f1_sd', 'macro_f1', 'roc_auc', 'splits_beating_rf_mrf']].copy()
t.columns = ['Model', 'Bot precision', 'Bot recall', 'Bot F1', 'F1 SD', 'Macro F1', 'ROC-AUC',
             f'Splits beating RF + MRF (of {ref.size})']
table = t.round(3).to_markdown(index=False)
with open(os.path.join(args.out_dir, 'REPORT.md'), 'w') as f:
    f.write('# Graph models on the 40 network features (MGTAB)\n\n'
            'Means over the test sets of the stratified 60/20/20 splits; bot = positive class; threshold 0.5.\n\n'
            + table + '\n')
print(table)
