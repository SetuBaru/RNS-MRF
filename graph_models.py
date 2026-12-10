"""Graph models on the 40 network features of MGTAB.

Runs, on the same data, 40 features, five stratified 60/20/20 splits (seeds 42-46) and 0.5 threshold as
replicate_all.py:
  Random Forest, Random Forest + MRF                      (re-run as the reference)
  Random Forest + MRF with a coupling strength per relation
  RF + per-relation neighbour summaries, with and without the MRF   (our best model)
  RF + Correct and Smooth (6 relations)
  GraphSAGE (follow; 6 relations), R-GCN (6 relations), GAT (follow), GPR-GNN (follow; 6 relations)

Usage:
  python graph_models.py --data-dir data --out graph_models_per_split.csv
  python graph_models.py --data-dir data --seeds 42 --epochs 3      # quick smoke test (minutes)
Needs replicate_all.py in the same folder. The full run takes about 3 hours on 2 CPU cores.
"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.nn import SAGEConv, RGCNConv, GATConv
from torch_geometric.nn.models import CorrectAndSmooth

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data-dir', required=True, help='folder with edge_index.pt, edge_type.pt, edge_weight.pt, labels_bot.pt')
ap.add_argument('--out', default='graph_models_per_split.csv', help='per-split results CSV')
ap.add_argument('--seeds', default='42,43,44,45,46', help='comma-separated split seeds')
ap.add_argument('--epochs', type=int, default=400, help='max GNN epochs (use a small value only for a smoke test)')
ap.add_argument('--threads', type=int, default=2)
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replicate_all as R
torch.set_num_threads(args.threads)
OUT = args.out
SEEDS = [int(s) for s in args.seeds.split(',')]

edges, types, weights, labels = R.load_data(args.data_dir)
n = len(labels)
X = R.build_features(edges, types, weights, labels)
x_log = np.log1p(np.clip(X.values, 0, None)).astype(np.float32)
pairs = {r: R.undirected_pairs(edges, types, r) for r in R.MRF_RELATIONS}
RELS = list(R.MRF_RELATIONS)


def both(p):
    return torch.tensor(np.concatenate([p, p[:, ::-1]]).T.copy(), dtype=torch.long)


ei_follow = both(pairs['follow'])
ei_all = both(np.unique(np.concatenate([pairs[r] for r in RELS]), axis=0))
ei_rel = torch.cat([both(pairs[r]) for r in RELS], 1)
et_rel = torch.cat([torch.full((2 * len(pairs[r]),), k, dtype=torch.long) for k, r in enumerate(RELS)])
print('edges follow', ei_follow.shape[1], 'all6', ei_all.shape[1], 'rel', ei_rel.shape[1], flush=True)


class SAGE(nn.Module):
    def __init__(s, d):
        super().__init__(); s.c1, s.c2 = SAGEConv(d, 64), SAGEConv(64, 2)
    def forward(s, x, g):
        x = F.dropout(x, 0.5, s.training); x = F.relu(s.c1(x, g)); x = F.dropout(x, 0.5, s.training)
        return s.c2(x, g)


class RGCN(nn.Module):
    def __init__(s, d):
        super().__init__(); s.c1, s.c2 = RGCNConv(d, 64, len(RELS)), RGCNConv(64, 2, len(RELS))
    def forward(s, x, g):
        ei, et = g
        x = F.dropout(x, 0.5, s.training); x = F.relu(s.c1(x, ei, et)); x = F.dropout(x, 0.5, s.training)
        return s.c2(x, ei, et)


class GAT(nn.Module):
    def __init__(s, d):
        super().__init__(); s.c1, s.c2 = GATConv(d, 16, heads=4, dropout=0.5), GATConv(64, 2, heads=1, dropout=0.5)
    def forward(s, x, g):
        x = F.dropout(x, 0.5, s.training); x = F.elu(s.c1(x, g)); x = F.dropout(x, 0.5, s.training)
        return s.c2(x, g)


class GPRGNN(nn.Module):
    """Chien et al. 2021: MLP then sum_k gamma_k A_hat^k H, gamma learned (PPR init, alpha 0.1), K = 10."""
    def __init__(s, d, K=10, alpha=0.1):
        super().__init__(); s.l1, s.l2 = nn.Linear(d, 64), nn.Linear(64, 2)
        g = alpha * (1 - alpha) ** np.arange(K + 1); g[-1] = (1 - alpha) ** K
        s.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32)); s.K = K
    def forward(s, x, adj):
        x = F.dropout(x, 0.5, s.training); x = F.relu(s.l1(x)); x = F.dropout(x, 0.5, s.training)
        h = s.l2(x); out = s.gamma[0] * h
        for k in range(1, s.K + 1):
            h = torch.sparse.mm(adj, h); out = out + s.gamma[k] * h
        return out


def train_gnn(model, x, g, train, val, seed, epochs=None, patience=50, lr=0.01, wd=5e-4):
    epochs = epochs or args.epochs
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


def neighbour_summaries(train):
    """Per relation: mean of neighbours' log features (40), number of neighbours, and the bot share among
    neighbours that are training accounts (their true labels; an account's own label is never used)."""
    is_tr = np.zeros(n, bool); is_tr[train] = True
    cols = []
    for r in RELS:
        p = pairs[r]; a = np.concatenate([p[:, 0], p[:, 1]]); b = np.concatenate([p[:, 1], p[:, 0]])
        deg = np.bincount(a, minlength=n).astype(float)
        s = np.zeros((n, x_log.shape[1])); np.add.at(s, a, x_log[b])
        mean = s / np.maximum(deg, 1)[:, None]
        lab = is_tr[b]
        kn = np.bincount(a[lab], minlength=n); kb = np.bincount(a[lab], weights=labels[b[lab]], minlength=n)
        share = np.where(kn > 0, kb / np.maximum(kn, 1), -1.0)
        cols.append(pd.DataFrame(np.column_stack([mean, deg, share]),
                                 columns=[f'{r}_nbmean_{c}' for c in X.columns] + [f'{r}_n', f'{r}_botshare']))
    return pd.concat([X.reset_index(drop=True)] + cols, axis=1)


def mrf_per_relation(prior_prob, train, val, start_beta):
    """Coordinate search: start every relation at the single best beta, then for each relation in turn
    try {0, 0.05, 0.1, 0.25, 0.5} with the others fixed; keep a change only if validation bot F1 rises."""
    logpsi = {r: R.compatibility(pairs[r], labels, train) for r in RELS}
    p = np.clip(np.asarray(prior_prob, float), 0.01, 0.99); p[train] = np.where(labels[train] == 1, 0.999, 0.001)
    lp = np.log(np.stack([1 - p, p], 1))
    def run(betas):
        post = R.loopy_bp(n, [(pairs[r], betas[r] * logpsi[r]) for r in RELS if betas[r] > 0], lp, 1.0)
        return post, f1_score(labels[val], post[val] >= R.THRESHOLD, zero_division=0)
    betas = {r: start_beta for r in RELS}; post, best = run(betas)
    for r in RELS:
        for b in [0, 0.05, 0.1, 0.25, 0.5]:
            if b == betas[r]:
                continue
            trial = dict(betas); trial[r] = b; pp, f = run(trial)
            if f > best + 1e-9:
                best, betas, post = f, trial, pp
    return post, betas


rows = []
def record(seed, model, prob, test, **info):
    rows.append({'seed': seed, 'model': model, **R.metrics(labels[test], prob[test]), **info})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f'{seed} {model:45s} F1={rows[-1]["f1"]:.3f}  ({time.time() - t0:.0f}s)', flush=True)


t0 = time.time()
for seed in SEEDS:
    train, val, test = R.make_split(labels, seed)
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = x_log[train].mean(0), x_log[train].std(0) + 1e-6
    xt = torch.tensor((x_log - mu) / sd, dtype=torch.float32)
    adj_f, adj_a = R.normalized_adjacency(pairs['follow'], n), R.normalized_adjacency(np.concatenate([pairs[r] for r in RELS]), n)

    # baselines from replicate_all (same code, recomputed so every row comes from this run)
    rf = R.feature_model('Random Forest', seed, labels[train]).fit(X.iloc[train], labels[train])
    p_rf = rf.predict_proba(X)[:, 1]; record(seed, 'Random Forest', p_rf, test)
    post, info = R.run_mrf(labels, pairs, RELS, train, val, p_rf); record(seed, 'Random Forest + MRF', post, test, beta=info['beta'])

    # option 2: MRF with a coupling strength per relation
    post2, betas = mrf_per_relation(p_rf, train, val, info['beta'])
    record(seed, 'Random Forest + MRF (beta per relation)', post2, test, beta=json.dumps(betas))

    # option 1: RF on features + per-relation neighbour summaries, with and without the MRF
    Xn = neighbour_summaries(train)
    rfn = R.feature_model('Random Forest', seed, labels[train]).fit(Xn.iloc[train], labels[train])
    p_rfn = rfn.predict_proba(Xn)[:, 1]; record(seed, 'RF + neighbour summaries', p_rfn, test)
    postn, infon = R.run_mrf(labels, pairs, RELS, train, val, p_rfn); record(seed, 'RF + neighbour summaries + MRF', postn, test, beta=infon['beta'])

    # Correct and Smooth on the RF probabilities, all 6 relations merged; alphas chosen on validation
    y_soft = torch.tensor(np.stack([1 - p_rf, p_rf], 1), dtype=torch.float32)
    y_tr = torch.tensor(labels[train], dtype=torch.long).view(-1, 1); mask = torch.tensor(train)
    best = None
    for ca in [0.2, 0.5, 0.8]:
        for sa in [0.2, 0.5, 0.8]:
            cs = CorrectAndSmooth(50, ca, 50, sa, autoscale=True)
            out = cs.smooth(cs.correct(y_soft, y_tr, mask, ei_all), y_tr, mask, ei_all)
            pc = (out[:, 1] / out.sum(1).clamp_min(1e-9)).numpy()
            f = f1_score(labels[val], pc[val] >= 0.5, zero_division=0)
            if best is None or f > best[0]:
                best = (f, ca, sa, pc)
    record(seed, 'RF + Correct and Smooth (6 relations)', best[3], test, beta=f'correct {best[1]}, smooth {best[2]}')

    # graph neural networks on the 40 features
    for name, model, g in [('GraphSAGE (follow)', SAGE(40), ei_follow), ('GraphSAGE (6 relations)', SAGE(40), ei_all),
                           ('R-GCN (6 relations, per-relation weights)', RGCN(40), (ei_rel, et_rel)),
                           ('GAT (follow)', GAT(40), ei_follow),
                           ('GPR-GNN (follow)', GPRGNN(40), adj_f), ('GPR-GNN (6 relations)', GPRGNN(40), adj_a)]:
        torch.manual_seed(seed)
        prob, be = train_gnn(model, xt, g, train, val, seed)
        record(seed, name, prob, test, best_epoch=be)
print(f'done in {(time.time() - t0) / 60:.1f} min')
