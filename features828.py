"""RNS-MRF, ICA and GraphSAGE on all 828 features: MGTAB's 788 profile/text features + our 40 network features.

Reference models on the same splits: Random Forest on 788 features and on 828 features.
Split schemes: stratified 60/20/20 (our paper) and stratified 70/20/10 (MGTAB paper's 7:2:1), seeds 42-46.

Usage:
  python features828.py --data-dir data --out features828_per_split.csv
  python features828.py --data-dir data --schemes 60/20/20 --seeds 42 --epochs 3 --out smoke.csv   # smoke test
Needs replicate_all.py in the same folder and features.pt (MGTAB's 788 features) in --data-dir.
"""
import os, sys, time, argparse
import numpy as np, pandas as pd, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.nn import SAGEConv

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data-dir', required=True)
ap.add_argument('--out', default='features828_per_split.csv')
ap.add_argument('--seeds', default='42,43,44,45,46')
ap.add_argument('--schemes', default='60/20/20,70/20/10')
ap.add_argument('--epochs', type=int, default=400)
ap.add_argument('--threads', type=int, default=2)
args, _ = ap.parse_known_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import replicate_all as R
torch.set_num_threads(args.threads)
SEEDS = [int(s) for s in args.seeds.split(',')]
RELS = list(R.MRF_RELATIONS)

edges, types, weights, labels = R.load_data(args.data_dir)
n = len(labels)
net = R.build_features(edges, types, weights, labels)                                  # our 40 features
prof = torch.load(os.path.join(args.data_dir, 'features.pt')).numpy().astype(np.float32)  # MGTAB's 788
assert prof.shape == (n, 788) and net.shape == (n, 40)
X828 = np.hstack([prof, net.values.astype(np.float32)])
X788 = prof
# a scale-safe copy for averaging and for the neural network: MGTAB's 788 as given (they include negative
# embedding values), our 40 counts as log(1 + x)
Z = np.hstack([prof, np.log1p(np.clip(net.values, 0, None)).astype(np.float32)])
pairs = {r: R.undirected_pairs(edges, types, r) for r in RELS}
adj = {}
for r in RELS:
    p = pairs[r]
    a = sp.coo_matrix((np.ones(2 * len(p), np.float32), (np.concatenate([p[:, 0], p[:, 1]]), np.concatenate([p[:, 1], p[:, 0]]))), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    adj[r] = a
deg = {r: np.asarray(adj[r].sum(1)).ravel() for r in RELS}
nbmean = {r: (adj[r] @ Z) / np.maximum(deg[r], 1)[:, None] for r in RELS}        # split-independent
nb_ica = R.ica_neighbors(edges, types, n)
ei_all = torch.tensor(np.concatenate([np.unique(np.concatenate([pairs[r] for r in RELS]), axis=0)[:, ::-1],
                                      np.unique(np.concatenate([pairs[r] for r in RELS]), axis=0)]).T.copy(), dtype=torch.long)
print('features', X828.shape, 'nb-mean blocks', len(nbmean), 'edges all6 (both directions)', ei_all.shape[1], flush=True)


def split_721(labels, seed):
    tr, rest = train_test_split(np.arange(len(labels)), test_size=0.3, stratify=labels, random_state=seed)
    va, te = train_test_split(rest, test_size=1 / 3, stratify=labels[rest], random_state=seed)
    return tr, va, te


def rns_matrix(train):
    """Own 828 features + for each relation: neighbours' mean of all 828, neighbour count, bot share of
    neighbours that are training accounts (-1 when none). An account's own label is never used."""
    y_tr = np.zeros(n, np.float32); y_tr[train] = labels[train]
    is_tr = np.zeros(n, np.float32); is_tr[train] = 1
    blocks = [X828]
    for r in RELS:
        kn = adj[r] @ is_tr; kb = adj[r] @ y_tr
        share = np.where(kn > 0, kb / np.maximum(kn, 1), -1.0).astype(np.float32)
        blocks += [nbmean[r].astype(np.float32), deg[r][:, None].astype(np.float32), share[:, None]]
    return np.hstack(blocks)


class SAGE(nn.Module):
    def __init__(s, d):
        super().__init__(); s.c1, s.c2 = SAGEConv(d, 64), SAGEConv(64, 2)
    def forward(s, x, g):
        x = F.dropout(x, 0.5, s.training); x = F.relu(s.c1(x, g)); x = F.dropout(x, 0.5, s.training)
        return s.c2(x, g)


def train_gnn(model, x, g, train, val, epochs, patience=50, lr=0.01, wd=5e-4):
    y = torch.tensor(labels, dtype=torch.long); tr, va = torch.tensor(train), torch.tensor(val)
    w = torch.tensor([1.0, float((labels[train] == 0).sum() / (labels[train] == 1).sum())])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, state, wait, be = np.inf, None, 0, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad(); F.cross_entropy(model(x, g)[tr], y[tr], weight=w).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(x, g)[va], y[va], weight=w).item()
        if vl < best - 1e-4:
            best, state, wait, be = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0, ep
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return torch.softmax(model(x, g), 1)[:, 1].numpy(), be


rows = []
t0 = time.time()
def record(scheme, seed, model, prob, test, **info):
    rows.append({'scheme': scheme, 'seed': seed, 'model': model, **R.metrics(labels[test], prob[test]), **info})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'{scheme} {seed} {model:38s} macroF1={rows[-1]["macro_f1"]:.3f} botF1={rows[-1]["f1"]:.3f} ({time.time() - t0:.0f}s)', flush=True)


splitters = {'60/20/20': R.make_split, '70/20/10': split_721}
for scheme in args.schemes.split(','):
    for seed in SEEDS:
        train, val, test = splitters[scheme](labels, seed)
        rf = R.feature_model('Random Forest', seed, labels[train]).fit(X788[train], labels[train])
        record(scheme, seed, 'Random Forest (788)', rf.predict_proba(X788)[:, 1], test)
        rf = R.feature_model('Random Forest', seed, labels[train]).fit(X828[train], labels[train])
        record(scheme, seed, 'Random Forest (828)', rf.predict_proba(X828)[:, 1], test)

        Xr = rns_matrix(train)
        rns = R.feature_model('Random Forest', seed, labels[train]).fit(Xr[train], labels[train])
        p_rns = rns.predict_proba(Xr)[:, 1]; record(scheme, seed, 'RNS (828)', p_rns, test)
        post, info = R.run_mrf(labels, pairs, RELS, train, val, p_rns)
        record(scheme, seed, 'RNS-MRF (828)', post, test, beta=info['beta'])
        del Xr

        prob, info = R.run_ica(X828, labels, nb_ica, train, val, test, seed)
        record(scheme, seed, 'ICA (828)', prob, test, ica_rounds=info['iterations'])

        mu, sd = Z[train].mean(0), Z[train].std(0) + 1e-6
        torch.manual_seed(seed)
        prob, be = train_gnn(SAGE(Z.shape[1]), torch.tensor((Z - mu) / sd, dtype=torch.float32), ei_all, train, val, args.epochs)
        record(scheme, seed, 'GraphSAGE (828, 6 relations)', prob, test, best_epoch=be)
print(f'done in {(time.time() - t0) / 60:.1f} min')
