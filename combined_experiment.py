"""Combined experiment: MGTAB's 788 profile/text features + our 40 network features, with and without the MRF.
Two split schemes: our stratified 60/20/20 (seeds 42-46) and the MGTAB paper's 7:2:1 (stratified, seeds 42-46).
Produces the XGBoost and MRF rows of Table 7. Needs features.pt (MGTAB's 788 features) in --data-dir.
Usage: python combined_experiment.py --data-dir data      (about 1.5 hours on 2 CPU cores)"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument('--data-dir', default='data'); args = ap.parse_args()
import replicate_all as R

def split_721(labels, seed):
    train, rest = train_test_split(np.arange(len(labels)), test_size=0.3, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=1/3, stratify=labels[rest], random_state=seed)
    return train, val, test

t0 = time.time()
edges, types, weights, labels = R.load_data(args.data_dir)
net = R.build_features(edges, types, weights, labels)                       # 40 network features
prof = pd.DataFrame(torch.load(os.path.join(args.data_dir, 'features.pt')).numpy(), columns=[f'mgtab_{i}' for i in range(788)])
sets = {'788 profile+text': prof, '40 network': net, '788 + 40 combined': pd.concat([prof, net], axis=1)}
pairs = {r: R.undirected_pairs(edges, types, r) for r in R.MRF_RELATIONS}
MRF_ON = {('Random Forest', '788 profile+text'), ('Random Forest', '40 network'), ('Random Forest', '788 + 40 combined'),
          ('XGBoost', '788 + 40 combined')}
rows = []
for scheme, splitter in [('60/20/20', R.make_split), ('70/20/10 (MGTAB paper)', split_721)]:
    for seed in R.SEEDS:
        train, val, test = splitter(labels, seed)
        for fs, X in sets.items():
            for model in ['Random Forest', 'XGBoost']:
                m = R.feature_model(model, seed, labels[train]).fit(X.iloc[train], labels[train])
                p = m.predict_proba(X)[:, 1]
                rows.append({'scheme': scheme, 'seed': seed, 'features': fs, 'model': model, **R.metrics(labels[test], p[test])})
                if (model, fs) in MRF_ON:
                    post, info = R.run_mrf(labels, pairs, list(R.MRF_RELATIONS), train, val, p)
                    rows.append({'scheme': scheme, 'seed': seed, 'features': fs, 'model': model + ' + MRF',
                                 'beta': info['beta'], **R.metrics(labels[test], post[test])})
                print(f'{scheme} {seed} {fs:20s} {model:14s} macroF1={rows[-1]["macro_f1"]:.3f}', flush=True)
        pd.DataFrame(rows).to_csv('combined_per_split.csv', index=False)
d = pd.DataFrame(rows)
s = (d.groupby(['scheme', 'features', 'model'], sort=False)[['accuracy', 'precision', 'recall', 'f1', 'macro_f1', 'roc_auc']]
       .agg(['mean', 'std']))
s.columns = ['_'.join(c) for c in s.columns]
s.reset_index().to_csv('combined_summary.csv', index=False)
print(f'done in {(time.time()-t0)/60:.1f} min')
