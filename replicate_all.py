#!/usr/bin/env python3
"""
Social bot detection on MGTAB using 40 social-network-analysis (SNA) features.
One script that runs every algorithm and writes a replication report.

Algorithms (all on the same 40 features and the same 5 stratified 60/20/20 splits, seeds 42-46):
  1. Majority baseline           always predicts "human"
  2. Logistic Regression
  3. Random Forest
  4. XGBoost
  5. MRF alone                   Markov Random Field + loopy belief propagation, network links only
                                 (two setups: follow network only; all 6 relations)
  6. Random Forest + MRF         Random Forest probabilities as the MRF's starting point
  7. ICA                         Iterative Classification Algorithm (the team's run_ica.py, unchanged logic)
  8. GCN                         Graph Convolutional Network (2 layers, Kipf & Welling 2017) on the 40 features
                                 (two setups: follow network only; all 6 relations merged into one graph)

Usage
  python replicate_all.py --data-dir /path/to/mgtab_data --out-dir results
  python replicate_all.py --data-dir /path/to/mgtab_data --out-dir results --quick   # seed 42 only (~5 min)
  python replicate_all.py --self-test                                                  # unit checks only
  python replicate_all.py --data-dir ... --out-dir results --report-only               # rebuild report from saved CSVs

The data folder needs MGTAB's edge_index.pt, edge_type.pt, edge_weight.pt and labels_bot.pt
(https://github.com/GraphDetec/MGTAB). Outputs in --out-dir:
  REPORT.html, REPORT.md        the replication report
  results_summary.csv           every model: mean and SD over the test sets
  results_per_split.csv         every model, split and seed (validation and test)
  features.csv, splits.csv      the 40 features and the 5 splits
  f1_by_model.png               chart used in the report
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import argparse
import base64
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import random
import sys
import time

import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

SEEDS = [42, 43, 44, 45, 46]
THRESHOLD = 0.5

# Mean test bot F1 from the original run (5 seeds), used by the report's replication check.
REFERENCE_F1 = {
    'Majority baseline': 0.0000, 'Logistic Regression': 0.6950, 'Random Forest': 0.7238, 'XGBoost': 0.7265,
    'MRF (follow only)': 0.5702, 'MRF (all 6 relations)': 0.5820, 'Random Forest + MRF': 0.7396, 'ICA': 0.7097,
    'GCN (follow only)': 0.6773, 'GCN (all 6 relations)': 0.6749,
}

# =============================================================================================
# 1. THE 40 FEATURES
# =============================================================================================

FOLLOW_FEATURES = [
    'in_degree', 'out_degree', 'in_out_ratio',                       # degree
    'pagerank', 'betweenness',                                       # centrality
    'clustering', 'reciprocity', 'core_number',                      # local structure
    'community_size', 'within_in_degree', 'within_out_degree',       # community (Louvain)
    'within_fraction', 'external_communities', 'participation', 'community_density',
]
INTERACTION_TYPES = {2: 'mention', 3: 'reply', 4: 'quoted'}           # unit weights; repeats and self-loops present
SHARED_TYPES = {5: 'url', 6: 'hashtag'}                               # weighted; no repeats or self-loops
INTERACTION_FEATURES = (
    [f'{r}_{k}' for r in INTERACTION_TYPES.values() for k in ['in', 'out', 'out_total', 'self', 'pagerank']]
    + [f'{r}_{k}' for r in SHARED_TYPES.values() for k in ['in', 'out', 'win', 'wout', 'pagerank']])
FEATURES = FOLLOW_FEATURES + INTERACTION_FEATURES                     # 15 + 25 = 40


def load_data(data_dir):
    """MGTAB tensors: edge_index (2 x E), edge_type (E), edge_weight (E), labels_bot (N; 1 = bot)."""
    load = lambda n: torch.load(Path(data_dir) / f'{n}.pt', map_location='cpu', weights_only=True).numpy()
    edges, types, weights, labels = (load('edge_index'), load('edge_type').reshape(-1),
                                     load('edge_weight').reshape(-1), load('labels_bot').reshape(-1))
    assert edges.shape == (2, len(types)) == (2, len(weights)), 'edge tensors do not match'
    assert edges.min() >= 0 and edges.max() < len(labels) and set(np.unique(labels)) == {0, 1}
    return edges, types, weights, labels


def follow_pairs(edges, types):
    """Directed follow links A -> B ("A follows B"). MGTAB: follower(A, B) means B follows A (reversed);
    friend(A, B) means A follows B (kept). Self-loops and duplicates removed."""
    pairs = np.concatenate([edges[::-1, types == 0].T, edges[:, types == 1].T])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return np.unique(pairs, axis=0)


def follow_features(pairs, n, betweenness_sources=256, seed=42):
    """15 follow-network features. Labels are never used."""
    g = ig.Graph(n=n, edges=pairs.tolist(), directed=True)
    u = g.as_undirected(mode='collapse')
    incoming = [set(g.neighbors(i, mode='in')) for i in range(n)]
    outgoing = [set(g.neighbors(i, mode='out')) for i in range(n)]
    indeg, outdeg = np.array(g.indegree()), np.array(g.outdegree())
    rng = np.random.default_rng(seed)
    sources = sorted(rng.choice(n, min(betweenness_sources, n), replace=False).tolist())
    btw = np.array(g.betweenness(directed=True, sources=sources)) * n / len(sources) / max((n - 1) * (n - 2), 1)
    ig.set_random_number_generator(random.Random(seed))
    membership = np.array(u.community_multilevel().membership)
    sizes = np.bincount(membership)
    internal = Counter(membership[a] for a, b in u.get_edgelist() if membership[a] == membership[b])
    rows = []
    for i in range(n):
        nb = incoming[i] | outgoing[i]
        win = sum(membership[j] == membership[i] for j in incoming[i])
        wout = sum(membership[j] == membership[i] for j in outgoing[i])
        counts = Counter(membership[j] for j in nb)
        size = int(sizes[membership[i]])
        rows.append({
            'reciprocity': 2 * len(incoming[i] & outgoing[i]) / max(indeg[i] + outdeg[i], 1),
            'community_size': size, 'within_in_degree': win, 'within_out_degree': wout,
            'within_fraction': (win + wout) / max(indeg[i] + outdeg[i], 1),
            'external_communities': len(set(counts) - {membership[i]}),
            'participation': 1 - sum((c / len(nb)) ** 2 for c in counts.values()) if nb else 0,
            'community_density': 2 * internal[membership[i]] / (size * (size - 1)) if size > 1 else 0,
        })
    f = pd.DataFrame(rows)
    f['in_degree'], f['out_degree'] = indeg, outdeg
    f['in_out_ratio'] = (indeg + 1) / (outdeg + 1)
    f['pagerank'] = g.pagerank(damping=0.85, directed=True)
    f['betweenness'] = btw
    f['clustering'] = u.transitivity_local_undirected(mode='zero')
    f['core_number'] = u.coreness()
    return f[FOLLOW_FEATURES]


def interaction_features(edges, types, weights, n):
    """25 interaction features (5 per relation), edges read as stored (source -> target)."""
    cols = {}
    for t, name in {**INTERACTION_TYPES, **SHARED_TYPES}.items():
        m = types == t
        src, dst, w = edges[0, m], edges[1, m], weights[m]
        loop = src == dst
        pairs = np.unique(np.stack([src[~loop], dst[~loop]], 1), axis=0)
        cols[f'{name}_in'] = np.bincount(pairs[:, 1], minlength=n)           # distinct accounts towards you
        cols[f'{name}_out'] = np.bincount(pairs[:, 0], minlength=n)          # distinct accounts you reach
        if t in INTERACTION_TYPES:
            cols[f'{name}_out_total'] = np.bincount(src[~loop], minlength=n) # all records to others
            cols[f'{name}_self'] = np.bincount(src[loop], minlength=n)       # self-interactions (threads)
        else:
            cols[f'{name}_win'] = np.bincount(dst, weights=w, minlength=n)   # summed MGTAB weights in
            cols[f'{name}_wout'] = np.bincount(src, weights=w, minlength=n)  # summed MGTAB weights out
        cols[f'{name}_pagerank'] = ig.Graph(n=n, edges=pairs.tolist(), directed=True).pagerank(damping=0.85, directed=True)
    return pd.DataFrame(cols)[INTERACTION_FEATURES]


def build_features(edges, types, weights, labels):
    n = len(labels)
    f = pd.concat([follow_features(follow_pairs(edges, types), n), interaction_features(edges, types, weights, n)], axis=1)[FEATURES]
    assert f.shape == (n, 40) and np.isfinite(f.to_numpy()).all()
    return f


# =============================================================================================
# 2. SPLITS, METRICS, FEATURE-BASED MODELS
# =============================================================================================

def make_split(labels, seed):
    """Stratified 60% train / 20% validation / 20% test."""
    train, rest = train_test_split(np.arange(len(labels)), test_size=0.4, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=labels[rest], random_state=seed)
    return train, val, test


def metrics(y, prob):
    pred = (prob >= THRESHOLD).astype(int)
    return {'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
            'f1': f1_score(y, pred, zero_division=0), 'roc_auc': roc_auc_score(y, prob),
            'average_precision': average_precision_score(y, prob), 'accuracy': accuracy_score(y, pred),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'macro_precision': precision_score(y, pred, average='macro', zero_division=0),
            'macro_recall': recall_score(y, pred, average='macro', zero_division=0),
            'macro_f1': f1_score(y, pred, average='macro', zero_division=0)}


def feature_model(name, seed, y_train):
    """Fixed settings, chosen in advance; bots up-weighted from training labels only."""
    if name == 'Majority baseline':
        return DummyClassifier(strategy='most_frequent')
    if name == 'Logistic Regression':
        return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced', random_state=seed))
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=250, min_samples_leaf=3, max_features='sqrt',
                                      class_weight='balanced_subsample', n_jobs=2, random_state=seed)
    if name == 'XGBoost':
        return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()),
                             eval_metric='logloss', tree_method='hist', n_jobs=2, random_state=seed)
    raise ValueError(name)


# =============================================================================================
# 3. MARKOV RANDOM FIELD (loopy belief propagation)
# =============================================================================================
# Each account is a binary variable (human / bot). Node potential = the account's own evidence
# (0.5 when nothing is known, or a Random Forest probability); training accounts are clamped to
# their label. Edge potential, one 2x2 table per relation, learned from links between training
# accounts: psi(a, b) = P(a, b) / (P(a) P(b)). In MGTAB bots almost never link to bots, so psi is
# learned rather than assuming "neighbours share labels". Coupling strength beta (psi ** beta) is
# chosen on the validation set.

MRF_RELATIONS = {'follow': None, 'mention': 2, 'reply': 3, 'quoted': 4, 'url': 5, 'hashtag': 6}
MRF_BETAS = [0.05, 0.1, 0.25, 0.5, 1.0]


def undirected_pairs(edges, types, relation):
    pairs = follow_pairs(edges, types) if relation == 'follow' else edges[:, types == MRF_RELATIONS[relation]].T
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return np.unique(np.sort(pairs, axis=1), axis=0)


def compatibility(pairs, labels, train):
    is_train = np.zeros(len(labels), bool); is_train[train] = True
    p = pairs[is_train[pairs[:, 0]] & is_train[pairs[:, 1]]]
    a, b = labels[p[:, 0]], labels[p[:, 1]]
    counts = np.ones((2, 2))                         # +1 smoothing
    np.add.at(counts, (a, b), 1); np.add.at(counts, (b, a), 1)
    joint = counts / counts.sum()
    marg = joint.sum(1)
    return np.log(joint / np.outer(marg, marg))


def loopy_bp(n, relation_edges, log_prior, beta, iters=30, damping=0.5, tol=1e-4):
    """Sum-product loopy BP in the log domain; returns P(bot) per account."""
    src, dst, pot, rev, start = [], [], [], [], 0
    for pairs, logpsi in relation_edges:
        m = len(pairs)
        src += [pairs[:, 0], pairs[:, 1]]; dst += [pairs[:, 1], pairs[:, 0]]
        pot.append(np.broadcast_to(beta * logpsi, (2 * m, 2, 2)))
        idx = np.arange(2 * m); rev.append(start + np.where(idx < m, idx + m, idx - m)); start += 2 * m
    src, dst, pot, rev = np.concatenate(src), np.concatenate(dst), np.concatenate(pot), np.concatenate(rev)

    def beliefs(msg):
        b = log_prior.copy()
        for c in (0, 1):
            b[:, c] += np.bincount(dst, weights=msg[:, c], minlength=n)
        return b

    msg = np.zeros((len(src), 2))
    for _ in range(iters):
        cavity = beliefs(msg)[src] - msg[rev]
        new = np.logaddexp(cavity[:, [0]] + pot[:, 0, :], cavity[:, [1]] + pot[:, 1, :])
        new -= np.logaddexp(new[:, [0]], new[:, [1]])
        new = damping * msg + (1 - damping) * new
        delta = np.abs(new - msg).max(); msg = new
        if delta < tol:
            break
    b = beliefs(msg)
    return np.exp(b[:, 1] - np.logaddexp(b[:, 0], b[:, 1]))


def run_mrf(labels, pairs_by_rel, relations, train, val, prior_prob):
    rel_edges = [(pairs_by_rel[r], compatibility(pairs_by_rel[r], labels, train)) for r in relations]
    p = np.clip(np.asarray(prior_prob, float), 0.01, 0.99)
    p[train] = np.where(labels[train] == 1, 0.999, 0.001)
    log_prior = np.log(np.stack([1 - p, p], 1))
    best = None
    for beta in MRF_BETAS:
        post = loopy_bp(len(labels), rel_edges, log_prior, beta)
        f1 = f1_score(labels[val], post[val] >= THRESHOLD, zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, beta, post)
    return best[2], {'beta': best[1], 'psi': {r: np.exp(e[1]).round(3).tolist() for r, e in zip(relations, rel_edges)}}


# =============================================================================================
# 4. ICA (Iterative Classification Algorithm) - same logic and settings as the team's run_ica.py
# =============================================================================================
# Local Random Forest on the account's features + relational Random Forest on 28 features (for
# each of the 7 MGTAB relations as stored: in/out neighbour counts and share of bots among in/out
# neighbours). The relational model is trained on out-of-fold labels (no leakage). Each round:
# P(bot) = 0.5 x local + 0.5 x relational, until no prediction changes or 20 rounds.

ICA_RELATIONS = list(range(7))


def ica_model(seed):
    return RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                                  class_weight='balanced', random_state=seed, n_jobs=-1)


def ica_neighbors(edges, types, n):
    sets = {r: {'in': [set() for _ in range(n)], 'out': [set() for _ in range(n)]} for r in ICA_RELATIONS}
    for s, d, r in zip(edges[0], edges[1], types):
        if s != d:
            sets[r]['out'][s].add(d); sets[r]['in'][d].add(s)
    return {r: {k: [sorted(x) for x in sets[r][k]] for k in ('in', 'out')} for r in ICA_RELATIONS}


def ica_relational_features(nb, current, known, nodes):
    out = np.zeros((len(nodes), len(ICA_RELATIONS) * 4), dtype=np.float32)
    for row, node in enumerate(nodes):
        for k, r in enumerate(ICA_RELATIONS):
            nin, nout = nb[r]['in'][node], nb[r]['out'][node]
            kin = [v for v in nin if known[v]]; kout = [v for v in nout if known[v]]
            out[row, 4 * k:4 * k + 4] = [len(nin), len(nout),
                                         np.mean(current[kin]) if kin else 0.0, np.mean(current[kout]) if kout else 0.0]
    return out


def run_ica(X, labels, nb, train, val, test, seed, folds=5, max_iter=20, w_local=0.5):
    n = len(labels); y_train = labels[train]; unlabeled = np.concatenate([val, test])
    oof = np.zeros((len(train), len(ICA_RELATIONS) * 4), dtype=np.float32)
    for fold, (fit_idx, held_idx) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, y_train), 1):
        fit, held = train[fit_idx], train[held_idx]
        m = ica_model(seed + fold).fit(X[fit], labels[fit])
        cur = np.zeros(n, np.int8); cur[fit] = labels[fit]
        cur[held] = (m.predict_proba(X[held])[:, 1] >= 0.5).astype(np.int8)
        known = np.zeros(n, bool); known[fit] = True; known[held] = True
        oof[held_idx] = ica_relational_features(nb, cur, known, held)
    relational = ica_model(seed + 100).fit(oof, y_train)
    local = ica_model(seed).fit(X[train], y_train).predict_proba(X[unlabeled])[:, 1].astype(np.float32)
    cur = np.zeros(n, np.int8); cur[train] = y_train; cur[unlabeled] = (local >= 0.5).astype(np.int8)
    known = np.ones(n, bool)
    prev, combined, it, changed = cur[unlabeled].copy(), local, 0, -1
    for it in range(1, max_iter + 1):
        rel = relational.predict_proba(ica_relational_features(nb, cur, known, unlabeled))[:, 1]
        combined = w_local * local + (1 - w_local) * rel
        new = (combined >= 0.5).astype(np.int8)
        changed = int((new != prev).sum()); cur[unlabeled] = new
        if changed == 0:
            break
        prev = new.copy()
    prob = labels.astype(float).copy(); prob[unlabeled] = combined
    return prob, {'iterations': it, 'converged': changed == 0, 'changed_last_round': changed}


# =============================================================================================
# 4b. GRAPH CONVOLUTIONAL NETWORK
# =============================================================================================
# Each layer replaces an account's representation with the degree-normalised average of itself and
# its neighbours, then applies a learned linear map: H' = A_hat H W, with A_hat = D^-1/2 (A + I) D^-1/2.
# Two layers -> each prediction mixes information from accounts up to 2 links away. Full-batch,
# transductive: every account's features and links are seen; only training labels enter the loss.

def normalized_adjacency(pairs, n):
    a = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    a = ((a + a.T) > 0).astype(np.float32) + sp.eye(n, dtype=np.float32)
    d = np.asarray(a.sum(1)).ravel() ** -0.5
    a = (sp.diags(d) @ a @ sp.diags(d)).tocoo()
    return torch.sparse_coo_tensor(np.vstack([a.row, a.col]), a.data.astype(np.float32), (n, n),
                                   check_invariants=False).coalesce()


class GCN(nn.Module):
    def __init__(self, d_in, hidden=64, dropout=0.5):
        super().__init__()
        self.l1, self.l2, self.dropout = nn.Linear(d_in, hidden), nn.Linear(hidden, 2), dropout

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(torch.sparse.mm(adj, self.l1(x)))
        x = F.dropout(x, self.dropout, self.training)
        return torch.sparse.mm(adj, self.l2(x))


def run_gcn(x, labels, adj, train, val, seed, epochs=400, patience=50, lr=0.01, weight_decay=5e-4):
    """Class-weighted cross-entropy, Adam, early stopping on validation loss (patience 50).
    Features: log(1+x), standardised with training-set statistics only."""
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-6
    xt = torch.tensor((x - mu) / sd, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    tr, va = torch.tensor(train), torch.tensor(val)
    w = torch.tensor([1.0, float((labels[train] == 0).sum() / (labels[train] == 1).sum())])
    model = GCN(xt.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, wait, best_epoch = np.inf, None, 0, 0
    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(xt, adj)[tr], y[tr], weight=w).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vloss = F.cross_entropy(model(xt, adj)[va], y[va], weight=w).item()
        if vloss < best - 1e-4:
            best, best_state, wait, best_epoch = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0, epoch
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(xt, adj), 1)[:, 1].numpy()
    return prob, {'best_epoch': best_epoch, 'validation_loss': best}


# =============================================================================================
# 5. EXPERIMENT
# =============================================================================================

def run_experiment(data_dir, out_dir, seeds):
    torch.set_num_threads(2)
    t0 = time.perf_counter(); timings = {}
    edges, types, weights, labels = load_data(data_dir)
    n = len(labels)
    print(f'Loaded MGTAB: {n} accounts, {labels.sum()} bots. Building the 40 features...', flush=True)
    t = time.perf_counter(); feats = build_features(edges, types, weights, labels); timings['features'] = time.perf_counter() - t
    feats.to_csv(out_dir / 'features.csv', index_label='node_id')
    X = feats.to_numpy(); X32 = feats.to_numpy(np.float32)
    pairs = {r: undirected_pairs(edges, types, r) for r in MRF_RELATIONS}
    nb = ica_neighbors(edges, types, n)
    x_log = np.log1p(np.clip(X, 0, None)).astype(np.float32)
    adj_follow = normalized_adjacency(pairs['follow'], n)
    adj_all = normalized_adjacency(np.concatenate([pairs[r] for r in MRF_RELATIONS]), n)
    records, details, split_rows = [], [], []

    def score(seed, model, prob, val, test):
        for split, ids in [('validation', val), ('test', test)]:
            records.append({'seed': seed, 'model': model, 'split': split, **metrics(labels[ids], prob[ids])})
        print(f'  seed {seed}  {model:24s} test bot F1 = {records[-1]["f1"]:.3f}', flush=True)

    for seed in seeds:
        random.seed(seed); np.random.seed(seed)
        train, val, test = make_split(labels, seed)
        for name, ids in [('train', train), ('validation', val), ('test', test)]:
            split_rows += [{'seed': seed, 'node_id': int(i), 'split': name} for i in ids]
        print(f'Split seed {seed}: {len(train)} train / {len(val)} validation / {len(test)} test', flush=True)
        t = time.perf_counter()
        for name in ['Majority baseline', 'Logistic Regression', 'Random Forest', 'XGBoost']:
            m = feature_model(name, seed, labels[train]).fit(feats.iloc[train], labels[train])
            prob = m.predict_proba(feats)[:, 1]
            score(seed, name, prob, val, test)
            if name == 'Random Forest':
                rf_prob = prob
        timings['feature models'] = timings.get('feature models', 0) + time.perf_counter() - t
        t = time.perf_counter()
        for model, rels in [('MRF (follow only)', ['follow']), ('MRF (all 6 relations)', list(MRF_RELATIONS))]:
            prob, info = run_mrf(labels, pairs, rels, train, val, np.full(n, 0.5))
            score(seed, model, prob, val, test); details.append({'seed': seed, 'model': model, **info})
        prob, info = run_mrf(labels, pairs, list(MRF_RELATIONS), train, val, rf_prob)
        score(seed, 'Random Forest + MRF', prob, val, test); details.append({'seed': seed, 'model': 'Random Forest + MRF', **info})
        timings['MRF models'] = timings.get('MRF models', 0) + time.perf_counter() - t
        t = time.perf_counter()
        prob, info = run_ica(X32, labels, nb, train, val, test, seed)
        score(seed, 'ICA', prob, val, test); details.append({'seed': seed, 'model': 'ICA', **info})
        timings['ICA'] = timings.get('ICA', 0) + time.perf_counter() - t
        t = time.perf_counter()
        for model, adj in [('GCN (follow only)', adj_follow), ('GCN (all 6 relations)', adj_all)]:
            prob, info = run_gcn(x_log, labels, adj, train, val, seed)
            score(seed, model, prob, val, test); details.append({'seed': seed, 'model': model, **info})
        timings['GCN'] = timings.get('GCN', 0) + time.perf_counter() - t
    timings['total'] = time.perf_counter() - t0
    pd.DataFrame(split_rows).to_csv(out_dir / 'splits.csv', index=False)
    per = pd.DataFrame(records); per.to_csv(out_dir / 'results_per_split.csv', index=False)
    cols = [c for c in per.columns if c not in ('seed', 'model', 'split')]
    summ = per[per.split == 'test'].groupby('model', sort=False)[cols].agg(['mean', 'std'])
    summ.columns = ['_'.join(c) for c in summ.columns]
    summ = summ.reset_index().sort_values('f1_mean', ascending=False)
    summ.to_csv(out_dir / 'results_summary.csv', index=False)
    (out_dir / 'model_details.json').write_text(json.dumps(details, indent=1, default=float))
    (out_dir / 'timings.json').write_text(json.dumps(timings, indent=1))
    return per, summ, details, timings, (edges, types, labels)


# =============================================================================================
# 6. REPORT
# =============================================================================================

MODEL_NOTES = {
    'Majority baseline': 'Always predicts "human".',
    'Logistic Regression': 'log(1+x), standardised; C = 1; balanced class weights.',
    'Random Forest': '250 trees, min 3 accounts per leaf, sqrt(features) per split, balanced class weights.',
    'XGBoost': '250 trees, depth 3, learning rate 0.05, 80% row/column sampling, scale_pos_weight = humans/bots.',
    'MRF (follow only)': 'Learned 2x2 edge potential on the follow network; loopy BP (30 iterations, damping 0.5); beta chosen on validation.',
    'MRF (all 6 relations)': 'One learned edge potential per relation (follow, mention, reply, quote, URL, hashtag); otherwise as above.',
    'Random Forest + MRF': 'Random Forest probability = node potential; MRF over all 6 relations adjusts it using neighbours.',
    'GCN (follow only)': '2 layers, 64 hidden units, dropout 0.5; log(1+x) standardised; Adam lr 0.01, weight decay 5e-4; class-weighted loss; early stop on validation loss.',
    'GCN (all 6 relations)': 'Same GCN; graph = follow + mention + reply + quote + URL + hashtag links merged (unweighted).',
    'ICA': 'Local RF (300 trees) + relational RF on 28 neighbour-label features (7 relations); OOF training; 0.5/0.5 blend; up to 20 rounds.',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def environment():
    pk = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'igraph', 'torch']
    v = {}
    for p in pk:
        try:
            v[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            v[p] = 'not found'
    return {'python': platform.python_version(), 'platform': platform.platform(), 'cpus': os.cpu_count(), **v}


def make_chart(summ, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s = summ.sort_values('f1_mean')
    s = s[s.model != 'Majority baseline']
    best = summ.iloc[0].model
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.2), dpi=150)
    colors = ['#2a6fdb' if m == best else '#9aa5b4' for m in s.model]
    sd = s.f1_std.fillna(0)                    # one split (--quick) has no SD
    ax.barh(s.model, s.f1_mean, xerr=sd, color=colors, height=0.6, error_kw={'elinewidth': 1, 'ecolor': '#444'})
    for y, (v, e) in enumerate(zip(s.f1_mean, sd)):
        ax.text(v + e + 0.01, y, f'{v:.3f}', va='center', fontsize=9, color='#222')
    ax.set_xlim(0, max(0.9, s.f1_mean.max() + 0.12))
    ax.set_xlabel('Bot F1 on test sets (mean ± SD across splits)')
    ax.set_title(f'{best} has the highest bot F1', loc='left', fontsize=11, fontweight='bold')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def write_report(out_dir, data_dir, seeds, per, summ, details, timings, data_info, command):
    edges, types, labels = data_info
    env = environment()
    files = {f: sha256(Path(data_dir) / f) for f in ['edge_index.pt', 'edge_type.pt', 'edge_weight.pt', 'labels_bot.pt']}
    make_chart(summ, out_dir / 'f1_by_model.png')
    test = per[per.split == 'test']
    f1_wide = test.pivot(index='model', columns='seed', values='f1').reindex(summ.model)
    full = len(seeds) == 5 and seeds == SEEDS

    def fmt(v):
        return f'{v:.3f}'

    main_rows = [[r.model, fmt(r.precision_mean), fmt(r.recall_mean), f'{fmt(r.f1_mean)} ± {fmt(r.f1_std)}', fmt(r.roc_auc_mean),
                  fmt(r.average_precision_mean), fmt(r.accuracy_mean), fmt(r.macro_f1_mean)] for r in summ.itertuples()]
    main_head = ['Model', 'Bot precision', 'Bot recall', 'Bot F1 (± SD)', 'ROC-AUC', 'Avg. precision', 'Accuracy', 'Macro F1']
    seed_head = ['Model'] + [f'Seed {s}' for s in f1_wide.columns]
    seed_rows = [[m] + [fmt(v) for v in row] for m, row in zip(f1_wide.index, f1_wide.to_numpy())]
    rep_head = ['Model', 'This run (mean F1)', 'Original run', 'Difference', 'Reproduced?']
    rep_rows = []
    for r in summ.itertuples():
        ref = REFERENCE_F1.get(r.model)
        if ref is None:
            rep_rows.append([r.model, f'{r.f1_mean:.4f}', 'n/a', 'n/a', 'n/a (no reference)'])
            continue
        diff = r.f1_mean - ref
        ok = 'yes' if abs(diff) <= 0.0015 else 'no (check versions)'
        rep_rows.append([r.model, f'{r.f1_mean:.4f}', f'{ref:.4f}', f'{diff:+.4f}', ok if full else 'n/a (not all 5 seeds)'])
    rf = test[test.model == 'Random Forest'].set_index('seed'); rfm = test[test.model == 'Random Forest + MRF'].set_index('seed')
    delta_rows = [[str(s), fmt(rf.f1[s]), fmt(rfm.f1[s]), f'{rfm.f1[s] - rf.f1[s]:+.3f}',
                   f'{rfm.recall[s] - rf.recall[s]:+.3f}', f'{rfm.precision[s] - rf.precision[s]:+.3f}'] for s in rf.index]
    det = pd.DataFrame(details)
    beta_rows = [[r.model, str(r.seed), str(r.beta)] for r in det[det.model != 'ICA'].itertuples()]
    ica_rows = [[str(r.seed), str(r.iterations), 'yes' if r.converged else f'no ({r.changed_last_round} account(s) still flipping)']
                for r in det[det.model == 'ICA'].itertuples()]
    psi = det[(det.model == 'MRF (all 6 relations)')].iloc[0].psi
    psi_rows = [[rel, f'{v[0][0]:.3f}', f'{v[0][1]:.3f}', f'{v[1][1]:.3f}'] for rel, v in psi.items()]
    env_rows = [[k, str(v)] for k, v in env.items()]
    file_rows = [[f, h] for f, h in files.items()]
    time_rows = [[k, f'{v / 60:.1f} min' if v == v else 'not recorded (report rebuilt with --report-only)'] for k, v in timings.items()]
    model_rows = [[m, MODEL_NOTES[m]] for m in summ.model]
    gcn_rows = [[r.model, str(r.seed), str(int(r.best_epoch))] for r in det[det.model.str.startswith('GCN')].itertuples()]
    best = summ.iloc[0]

    sections = [
        ('Summary', [f'{best.model} has the highest mean bot F1 ({best.f1_mean:.3f}) across {len(seeds)} test set(s). '
                     f'Feature-based models (LR, RF, XGBoost, ICA, RF + MRF, GCN) use the same 40 SNA features; MRF alone uses only the network links and training labels. All share the same stratified 60/20/20 splits (seeds {", ".join(map(str, seeds))}) '
                     f'and a fixed 0.5 decision threshold.'], None),
        ('Results (mean over test sets)', ['Bot = positive class. Macro F1 averages the human and bot F1, as in the MGTAB paper.'],
         (main_head, main_rows)),
        ('CHART', [], None),
        ('Bot F1 on each test split', [], (seed_head, seed_rows)),
        ('Replication check', ['Compares this run with the original run. Differences within ±0.0015 count as reproduced; '
                               'larger ones usually mean different package versions.'], (rep_head, rep_rows)),
        ('Random Forest vs Random Forest + MRF', ['Change in test metrics when the MRF step is added.'],
         (['Seed', 'RF F1', 'RF + MRF F1', 'F1 change', 'Recall change', 'Precision change'], delta_rows)),
        ('Models and settings', ['All settings fixed in advance; bots (27%) up-weighted about 2.7x from training labels only. '
                                 'Validation labels are used only to choose the MRF coupling strength and to early-stop the GCN; test labels only for scoring.'],
         (['Model', 'Settings'], model_rows)),
        ('Learned MRF edge potentials (seed {}, all 6 relations)'.format(det.iloc[0].seed),
         ['psi(a, b) = P(a, b) / (P(a) P(b)) from links between training accounts. Below 1 = linked less often than chance.'],
         (['Relation', 'human-human', 'human-bot', 'bot-bot'], psi_rows)),
        ('MRF coupling strength chosen on validation', [], (['Model', 'Seed', 'beta'], beta_rows)),
        ('ICA iterations', [], (['Seed', 'Rounds', 'Converged'], ica_rows)),
        ('GCN early stopping', ['Epoch with the lowest validation loss (weights from that epoch are used).'], (['Model', 'Seed', 'Best epoch'], gcn_rows)),
        ('Data', [f'{len(labels)} accounts, {int(labels.sum())} bots ({labels.mean():.1%}). '
                  f'{len(types)} relation records across 7 relation types. SHA-256 checksums of the input files:'],
         (['File', 'SHA-256'], file_rows)),
        ('Environment', [f'Command: {command}', f'Run finished {datetime.now().strftime("%Y-%m-%d %H:%M")}.'],
         (['Item', 'Value'], env_rows)),
        ('Run time', [], (['Step', 'Time'], time_rows)),
        ('Output files', ['results_summary.csv, results_per_split.csv, features.csv, splits.csv, model_details.json, f1_by_model.png'], None),
    ]

    # ---- Markdown
    md = ['# MGTAB bot detection: replication report', '']
    for title, paras, table in sections:
        if title == 'CHART':
            md += ['![Bot F1 by model](f1_by_model.png)', '']
            continue
        md += [f'## {title}', ''] + [p + '\n' for p in paras]
        if table:
            head, rows = table
            md += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in rows] + ['']
    (out_dir / 'REPORT.md').write_text('\n'.join(md))

    # ---- HTML (self-contained; chart embedded)
    esc = lambda s: str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    img = base64.b64encode((out_dir / 'f1_by_model.png').read_bytes()).decode()
    h = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
         '<title>MGTAB replication report</title><style>',
         'body{font-family:system-ui,Arial,sans-serif;color:#1b1f24;background:#fff;max-width:1000px;margin:32px auto;padding:0 16px;line-height:1.5}',
         'h1{font-size:26px}h2{font-size:19px;margin-top:32px;border-bottom:1px solid #e3e6ea;padding-bottom:4px}',
         'table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}th,td{border-bottom:1px solid #e3e6ea;padding:6px 8px;text-align:left}',
         'th{background:#f5f7f9}td:not(:first-child){font-variant-numeric:tabular-nums}img{max-width:100%}code{font-size:13px}',
         '</style></head><body><h1>MGTAB bot detection: replication report</h1>']
    for title, paras, table in sections:
        if title == 'CHART':
            h.append(f'<img alt="Bot F1 by model, mean and SD across test splits" src="data:image/png;base64,{img}">')
            continue
        h.append(f'<h2>{esc(title)}</h2>')
        h += [f'<p>{esc(p)}</p>' for p in paras]
        if table:
            head, rows = table
            h.append('<table><tr>' + ''.join(f'<th>{esc(c)}</th>' for c in head) + '</tr>')
            h += ['<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in r) + '</tr>' for r in rows]
            h.append('</table>')
    h.append('</body></html>')
    (out_dir / 'REPORT.html').write_text('\n'.join(h))


# =============================================================================================
# 7. SELF-TEST
# =============================================================================================

def self_test():
    # follow direction: follower(1,0) means 0 follows 1; duplicates merged
    assert follow_pairs(np.array([[1, 0, 2, 3], [0, 1, 2, 0]]), np.array([0, 1, 1, 2])).tolist() == [[0, 1]]
    # interaction features separate distinct accounts, volume and self-loops
    f = interaction_features(np.array([[0, 0, 0, 2, 1], [1, 1, 0, 1, 2]]), np.array([3, 3, 3, 3, 6]),
                             np.array([1, 1, 1, 1, 0.5]), 3)
    assert f.reply_out.tolist() == [1, 0, 1] and f.reply_out_total.tolist() == [2, 0, 1] and f.reply_self.tolist() == [1, 0, 0]
    # loopy BP is exact on a tree
    pairs = np.array([[0, 1], [1, 2], [2, 3], [1, 4]]); logpsi = np.log(np.array([[1.2, 0.8], [0.8, 0.3]]))
    prior = np.array([0.9, 0.5, 0.3, 0.6, 0.2])
    bp = loopy_bp(5, [(pairs, logpsi)], np.log(np.stack([1 - prior, prior], 1)), 1.0, iters=50, damping=0.0)
    exact, tot = np.zeros(5), 0.0
    for x in itertools.product([0, 1], repeat=5):
        w = np.prod([prior[i] if x[i] else 1 - prior[i] for i in range(5)]) * np.prod([np.exp(logpsi[x[a], x[b]]) for a, b in pairs])
        tot += w; exact += w * np.array(x)
    assert np.allclose(bp, exact / tot, atol=1e-6)
    # ICA relational features
    nb = ica_neighbors(np.array([[1, 2, 0, 1], [0, 0, 0, 0]]), np.array([0, 0, 0, 0]), 3)
    r = ica_relational_features(nb, np.array([0, 1, 0], np.int8), np.array([True, True, False]), np.array([0]))
    assert r[0, :4].tolist() == [2, 0, 1.0, 0.0]
    # split sizes and stratification
    tr, va, te = make_split(np.array([0] * 73 + [1] * 27), 42)
    assert (len(tr), len(va), len(te)) == (60, 20, 20)
    assert len(FEATURES) == 40
    # GCN normalised adjacency: symmetric, self-loops, rows of a 2-node graph = 0.5
    a = normalized_adjacency(np.array([[0, 1]]), 3).to_dense().numpy()
    assert np.allclose(a, a.T) and np.allclose(a[:2, :2], 0.5) and a[2, 2] == 1.0
    print('Self-test passed (7 checks).')


# =============================================================================================

def main():
    ap = argparse.ArgumentParser(description='Run every bot-detection model on MGTAB and write a replication report.')
    ap.add_argument('--data-dir', type=Path, help='folder with edge_index.pt, edge_type.pt, edge_weight.pt, labels_bot.pt')
    ap.add_argument('--out-dir', type=Path, default=Path('results'))
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--quick', action='store_true', help='seed 42 only')
    ap.add_argument('--self-test', action='store_true', help='run unit checks and exit')
    ap.add_argument('--report-only', action='store_true', help='rebuild the report from results already in --out-dir')
    args = ap.parse_args()
    self_test()
    if args.self_test:
        return
    if not args.data_dir:
        ap.error('--data-dir is required')
    seeds = [42] if args.quick else args.seeds
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        per = pd.read_csv(args.out_dir / 'results_per_split.csv')
        summ = pd.read_csv(args.out_dir / 'results_summary.csv')
        details = json.loads((args.out_dir / 'model_details.json').read_text())
        tp = args.out_dir / 'timings.json'
        timings = json.loads(tp.read_text()) if tp.exists() else {'total': float('nan')}
        seeds = sorted(per.seed.unique().tolist())
        edges, types, _, labels = load_data(args.data_dir)
        data_info = (edges, types, labels)
    else:
        per, summ, details, timings, data_info = run_experiment(args.data_dir, args.out_dir, seeds)
    write_report(args.out_dir, args.data_dir, seeds, per, summ, details, timings, data_info, 'python ' + ' '.join(sys.argv))
    print('\nResults (mean over test sets):')
    print(summ[['model', 'precision_mean', 'recall_mean', 'f1_mean', 'roc_auc_mean']].round(3).to_string(index=False))
    print(f'\nReport: {args.out_dir / "REPORT.html"} and {args.out_dir / "REPORT.md"}')


if __name__ == '__main__':
    main()
