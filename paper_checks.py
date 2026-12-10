"""Additional analyses reported in the paper, on the 40 network features (and MGTAB's 788 where stated).

Each analysis is a sub-command; `all` runs them in order. Results go to --out-dir as CSV files.

  mixing       Section 3 and Table 5: label mixing per relation (bot shares, observed/expected ratios,
               edge homophily, assortativity) and the learned compatibilities psi_r on all five splits,
               with the number of bot-bot training links behind each.                       (~1 min)
  significance Section 6.1: paired corrected resampled t-test (Nadeau & Bengio 2003) between RNS-MRF and
               the other models, on bot F1, macro F1 and average precision. Reads the per-split
               results written by graph_models.py and replicate_all.py.                     (seconds)
  threshold    Section 6.2: bot F1 at 0.5 and with a threshold tuned on validation, for Random Forest,
               RF + MRF, RNS and RNS-MRF (coupling and threshold tuned together).            (~12 min)
  rns_parts    Table 4: RNS without the label shares and without the neighbour feature means. (~3 min)
  bp           Section 4.4: rounds belief propagation needs to reach its tolerance at the coupling
               chosen for RNS-MRF, and whether the 30-round cap changes any prediction.       (~2 min)
  groups       Figure 2: feature-group ablation (degree, + centrality, + local structure, + community,
               + interactions) for LR, XGBoost, RF, RF + MRF, RNS and RNS-MRF.               (~28 min)
  rns721       Table 7: RNS and RNS-MRF on the 40 network features with 7:2:1 splits.         (~5 min)
  rns788       Table 7: RNS and RNS-MRF on MGTAB's 788 features alone, both split ratios.
               Needs features.pt in --data-dir.                                             (~9 min)

Usage:
  python paper_checks.py all --data-dir data --out-dir paper_checks
  python paper_checks.py threshold --data-dir data --out-dir paper_checks
  python paper_checks.py significance --graph graph_models_per_split.csv \
         --replication results/results_per_split.csv --out-dir paper_checks

Needs replicate_all.py in the same folder. Seeds, splits and model settings are the ones in replicate_all.py.
"""
import os, sys, time, argparse
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, average_precision_score, accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replicate_all as R

RELS = list(R.MRF_RELATIONS)
GROUPS = [('Degree', ['in_degree', 'out_degree', 'in_out_ratio']),
          ('+ Centrality', ['pagerank', 'betweenness']),
          ('+ Local structure', ['clustering', 'reciprocity', 'core_number']),
          ('+ Community', ['community_size', 'within_in_degree', 'within_out_degree', 'within_fraction',
                           'external_communities', 'participation', 'community_density']),
          ('+ Interactions', list(R.INTERACTION_FEATURES))]
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)


# ----------------------------------------------------------------------------------------------- shared
class Data:
    """Loads MGTAB once; the 40 features are cached in the output folder after the first build."""
    def __init__(self, data_dir, out_dir):
        self.edges, self.types, self.weights, self.labels = R.load_data(data_dir)
        self.n = len(self.labels)
        self.pairs = {r: R.undirected_pairs(self.edges, self.types, r) for r in RELS}
        cache = os.path.join(out_dir, 'features40.pkl')
        if os.path.exists(cache):
            self.X = pd.read_pickle(cache)
        else:
            self.X = R.build_features(self.edges, self.types, self.weights, self.labels)
            self.X.to_pickle(cache)
        self.data_dir = data_dir


def split_721(labels, seed):
    """Stratified 70/20/10 split (the MGTAB paper's 7:2:1 ratio); same as features828.py."""
    tr, rest = train_test_split(np.arange(len(labels)), test_size=0.3, stratify=labels, random_state=seed)
    va, te = train_test_split(rest, test_size=1 / 3, stratify=labels[rest], random_state=seed)
    return tr, va, te


def neighbour_summaries(D, Xs, train, precision=np.float32):
    """RNS input: the account's own features + for each relation the neighbours' mean of log(1 + x),
    the number of distinct neighbours, and the share of bots among neighbours that are training
    accounts (-1 when there are none). Same construction as graph_models.py; the account's own label is
    never used. graph_models.py stores log(1 + x) as float32; the feature-group run used float64."""
    xl = np.log1p(np.clip(Xs.values, 0, None)).astype(precision)
    is_tr = np.zeros(D.n, bool); is_tr[train] = True
    cols = []
    for r in RELS:
        p = D.pairs[r]
        a = np.concatenate([p[:, 0], p[:, 1]]); b = np.concatenate([p[:, 1], p[:, 0]])
        deg = np.bincount(a, minlength=D.n).astype(float)
        s = np.zeros((D.n, xl.shape[1])); np.add.at(s, a, xl[b])
        mean = s / np.maximum(deg, 1)[:, None]
        lab = is_tr[b]
        kn = np.bincount(a[lab], minlength=D.n)
        kb = np.bincount(a[lab], weights=D.labels[b[lab]], minlength=D.n)
        share = np.where(kn > 0, kb / np.maximum(kn, 1), -1.0)
        cols.append(pd.DataFrame(np.column_stack([mean, deg, share]),
                                 columns=[f'{r}_nbmean_{c}' for c in Xs.columns] + [f'{r}_n', f'{r}_botshare']))
    return pd.concat([Xs.reset_index(drop=True)] + cols, axis=1)


def rf_prob(D, Xm, train, seed):
    m = R.feature_model('Random Forest', seed, D.labels[train]).fit(Xm.iloc[train], D.labels[train])
    return m.predict_proba(Xm)[:, 1]


def log_prior(D, prob, train):
    p = np.clip(prob, 0.01, 0.99)
    p[train] = np.where(D.labels[train] == 1, 0.999, 0.001)
    return np.log(np.stack([1 - p, p], 1))


def best_threshold(labels, prob, idx):
    f = [f1_score(labels[idx], prob[idx] >= t, zero_division=0) for t in THRESHOLDS]
    i = int(np.argmax(f)); return THRESHOLDS[i], f[i]


def corrected_t(a, b, n_train=6119, n_test=2040):
    """Paired corrected resampled t-test (Nadeau & Bengio 2003): the variance of the per-split differences
    is inflated by (1/k + n_test/n_train) because the k splits share accounts."""
    d = np.asarray(a) - np.asarray(b); k = len(d)
    t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / k + n_test / n_train))
    return d.mean(), int((d > 0).sum()), t, 2 * stats.t.sf(abs(t), k - 1)


def save(df, out_dir, name):
    path = os.path.join(out_dir, name); df.to_csv(path, index=False); print('wrote', path, flush=True)


# ------------------------------------------------------------------------------------------- analyses
def run_mixing(D, out_dir):
    L, rows, comp = D.labels, [], []
    for r, p in D.pairs.items():
        a = np.concatenate([p[:, 0], p[:, 1]]); b = np.concatenate([p[:, 1], p[:, 0]])
        e = np.zeros((2, 2)); np.add.at(e, (L[a], L[b]), 1); e /= e.sum()
        ai = e.sum(1)
        bots_of_bots = L[b][L[a] == 1].mean()
        rows.append({'relation': r, 'unique_pairs': len(p),
                     'bot_share_of_bots_neighbours': bots_of_bots,
                     'bot_share_of_humans_neighbours': L[b][L[a] == 0].mean(),
                     'bot_share_of_link_ends': L[a].mean(),
                     'bot_bot_observed_over_expected': bots_of_bots / L[a].mean(),
                     'bot_bot_links_all_labels': int(((L[p[:, 0]] == 1) & (L[p[:, 1]] == 1)).sum()),
                     'edge_homophily': (L[p[:, 0]] == L[p[:, 1]]).mean(),
                     'assortativity': (np.trace(e) - (ai ** 2).sum()) / (1 - (ai ** 2).sum())})
        for seed in R.SEEDS:
            tr, _, _ = R.make_split(L, seed)
            psi = np.exp(R.compatibility(p, L, tr))
            it = np.zeros(D.n, bool); it[tr] = True; q = p[it[p[:, 0]] & it[p[:, 1]]]
            comp.append({'relation': r, 'seed': seed, 'psi_hh': psi[0, 0], 'psi_hb': psi[0, 1], 'psi_bb': psi[1, 1],
                         'bot_bot_training_links': int(((L[q[:, 0]] == 1) & (L[q[:, 1]] == 1)).sum())})
    save(pd.DataFrame(rows), out_dir, 'label_mixing.csv')
    c = pd.DataFrame(comp); save(c, out_dir, 'compatibilities_per_split.csv')
    print(c.groupby('relation', sort=False)[['psi_hh', 'psi_hb', 'psi_bb']].median().round(3))


def run_significance(graph_csv, replication_csv, out_dir):
    g = pd.read_csv(graph_csv)
    r = pd.read_csv(replication_csv); r = r[r.split == 'test']
    allm = pd.concat([g, r[~r.model.isin(g.model.unique())]], ignore_index=True)
    best = 'RF + neighbour summaries + MRF'
    rows = []
    for metric in ['f1', 'macro_f1', 'average_precision']:
        pv = allm.pivot_table(index='model', columns='seed', values=metric)
        for other in pv.index:
            if other == best:
                continue
            m, wins, t, p = corrected_t(pv.loc[best].values, pv.loc[other].values)
            rows.append({'metric': metric, 'other_model': other, 'mean_difference': m, 'splits_won': wins, 't': t, 'p': p})
    d = pd.DataFrame(rows); save(d, out_dir, 'significance_rns_mrf_vs_others.csv')
    print(d[d.metric == 'f1'].sort_values('p').round(4).to_string(index=False))


def run_threshold(D, out_dir):
    rows, t0 = [], time.time()
    for seed in R.SEEDS:
        tr, va, te = R.make_split(D.labels, seed)
        p_rf = rf_prob(D, D.X, tr, seed)
        p_rns = rf_prob(D, neighbour_summaries(D, D.X, tr), tr, seed)
        for base, prior in [('Random Forest', p_rf), ('RNS', p_rns)]:
            t, _ = best_threshold(D.labels, prior, va)
            rows.append({'seed': seed, 'model': base, 'f1_at_0.5': f1_score(D.labels[te], prior[te] >= 0.5),
                         'threshold': t, 'f1_tuned': f1_score(D.labels[te], prior[te] >= t),
                         'ap': average_precision_score(D.labels[te], prior[te])})
            # MRF at the paper's setting (beta chosen on validation F1 at 0.5) ...
            post, _ = R.run_mrf(D.labels, D.pairs, RELS, tr, va, prior)
            # ... and with beta and threshold chosen together on validation
            rel_edges = [(D.pairs[r], R.compatibility(D.pairs[r], D.labels, tr)) for r in RELS]
            lp = log_prior(D, prior, tr); best = None
            for beta in R.MRF_BETAS:
                q = R.loopy_bp(D.n, rel_edges, lp, beta); tq, fq = best_threshold(D.labels, q, va)
                if best is None or fq > best[0]:
                    best = (fq, beta, tq, q)
            name = 'RF + MRF' if base == 'Random Forest' else 'RNS-MRF'
            rows.append({'seed': seed, 'model': name, 'f1_at_0.5': f1_score(D.labels[te], post[te] >= 0.5),
                         'threshold': best[2], 'beta_tuned': best[1], 'f1_tuned': f1_score(D.labels[te], best[3][te] >= best[2]),
                         'ap': average_precision_score(D.labels[te], post[te])})
        print('threshold', seed, f'{time.time() - t0:.0f}s', flush=True)
    d = pd.DataFrame(rows); save(d, out_dir, 'threshold_check_per_split.csv')
    print(d.groupby('model')[['f1_at_0.5', 'f1_tuned', 'threshold', 'ap']].mean().round(4))
    pv = d.pivot_table(index='seed', columns='model', values='f1_tuned')
    for a, b in [('RNS', 'RNS-MRF'), ('RF + MRF', 'Random Forest'), ('RNS', 'Random Forest')]:
        m, wins, t, p = corrected_t(pv[a].values, pv[b].values)
        print(f'tuned threshold: {a} vs {b}: diff {m:+.4f}, wins {wins}/{len(pv)}, corrected p {p:.3f} (needs >= 2 seeds)')


def run_rns_parts(D, out_dir):
    rows = []
    for seed in R.SEEDS:
        tr, va, te = R.make_split(D.labels, seed)
        Xn = neighbour_summaries(D, D.X, tr)
        share = [c for c in Xn.columns if c.endswith('_botshare')]
        means = [c for c in Xn.columns if '_nbmean_' in c]
        for name, cols in [('RNS (all 292 columns)', list(Xn.columns)),
                           ('RNS without label shares', [c for c in Xn.columns if c not in share]),
                           ('RNS without neighbour feature means', [c for c in Xn.columns if c not in means])]:
            p = rf_prob(D, Xn[cols], tr, seed)
            rows.append({'seed': seed, 'model': name, 'f1': f1_score(D.labels[te], p[te] >= 0.5),
                         'ap': average_precision_score(D.labels[te], p[te])})
    d = pd.DataFrame(rows); save(d, out_dir, 'rns_label_share_ablation.csv')
    print(d.groupby('model')[['f1', 'ap']].mean().round(4))


def bp_rounds(D, rel_edges, lp, beta, iters=300, damping=0.5, tol=1e-4):
    """Same message updates as replicate_all.loopy_bp, but reports the round at which it converges."""
    src, dst, pot, rev, start = [], [], [], [], 0
    for pr, logpsi in rel_edges:
        m = len(pr); src += [pr[:, 0], pr[:, 1]]; dst += [pr[:, 1], pr[:, 0]]
        pot.append(np.broadcast_to(beta * logpsi, (2 * m, 2, 2)))
        idx = np.arange(2 * m); rev.append(start + np.where(idx < m, idx + m, idx - m)); start += 2 * m
    src, dst, pot, rev = map(np.concatenate, (src, dst, pot, rev))
    msg = np.zeros((len(src), 2))
    for it in range(1, iters + 1):
        bel = lp.copy()
        for c in (0, 1):
            bel[:, c] += np.bincount(dst, weights=msg[:, c], minlength=D.n)
        cav = bel[src] - msg[rev]
        new = np.logaddexp(cav[:, [0]] + pot[:, 0, :], cav[:, [1]] + pot[:, 1, :])
        new -= np.logaddexp(new[:, [0]], new[:, [1]]); new = damping * msg + (1 - damping) * new
        d = np.abs(new - msg).max(); msg = new
        if d < tol:
            return it
    return None


def run_bp(D, out_dir):
    rows = []
    for seed in R.SEEDS:
        tr, va, te = R.make_split(D.labels, seed)
        prior = rf_prob(D, neighbour_summaries(D, D.X, tr), tr, seed)
        _, info = R.run_mrf(D.labels, D.pairs, RELS, tr, va, prior)       # the coupling RNS-MRF chooses
        beta = info['beta']
        rel_edges = [(D.pairs[r], R.compatibility(D.pairs[r], D.labels, tr)) for r in RELS]
        lp = log_prior(D, prior, tr)
        p30 = R.loopy_bp(D.n, rel_edges, lp, beta); pc = R.loopy_bp(D.n, rel_edges, lp, beta, iters=300)
        rows.append({'seed': seed, 'beta': beta, 'rounds_to_tolerance': bp_rounds(D, rel_edges, lp, beta),
                     'max_prob_diff_test': float(np.abs(p30[te] - pc[te]).max()),
                     'test_labels_changed': int(((p30[te] >= .5) != (pc[te] >= .5)).sum())})
        print(rows[-1], flush=True)
    save(pd.DataFrame(rows), out_dir, 'bp_convergence_check.csv')


def run_groups(D, out_dir):
    rows, t0 = [], time.time()
    for seed in R.SEEDS:
        tr, va, te = R.make_split(D.labels, seed); cols = []
        for gname, g in GROUPS:
            cols = cols + g; Xs = D.X[cols]; probs = {}
            for m in ['Logistic Regression', 'XGBoost', 'Random Forest']:
                probs[m] = R.feature_model(m, seed, D.labels[tr]).fit(Xs.iloc[tr], D.labels[tr]).predict_proba(Xs)[:, 1]
            probs['Random Forest + MRF'], _ = R.run_mrf(D.labels, D.pairs, RELS, tr, va, probs['Random Forest'])
            probs['RNS'] = rf_prob(D, neighbour_summaries(D, Xs, tr, precision=np.float64), tr, seed)
            probs['RNS-MRF'], _ = R.run_mrf(D.labels, D.pairs, RELS, tr, va, probs['RNS'])
            for m, p in probs.items():
                rows.append({'seed': seed, 'group': gname, 'n_features': len(cols), 'model': m,
                             'f1': f1_score(D.labels[te], p[te] >= 0.5)})
            print('groups', seed, gname, f'{time.time() - t0:.0f}s', flush=True)
    d = pd.DataFrame(rows); save(d, out_dir, 'ablation_all_models_per_split.csv')
    s = d.pivot_table(index='group', columns='model', values='f1', sort=False).round(4)
    s.to_csv(os.path.join(out_dir, 'ablation_all_models_summary.csv')); print(s.to_string())


def run_rns721(D, out_dir):
    rows = []
    for seed in R.SEEDS:
        tr, va, te = split_721(D.labels, seed)
        p = rf_prob(D, neighbour_summaries(D, D.X, tr), tr, seed)
        post, info = R.run_mrf(D.labels, D.pairs, RELS, tr, va, p)
        for m, prob in [('RNS', p), ('RNS-MRF', post)]:
            pred = prob[te] >= 0.5
            rows.append({'seed': seed, 'model': m, 'macro_f1': f1_score(D.labels[te], pred, average='macro'),
                         'bot_f1': f1_score(D.labels[te], pred), 'accuracy': accuracy_score(D.labels[te], pred),
                         'beta': info['beta']})
    d = pd.DataFrame(rows); save(d, out_dir, 'rns_mrf_network_only_721.csv')
    print(d.groupby('model')[['macro_f1', 'bot_f1', 'accuracy']].mean().round(4))


def run_rns788(D, out_dir):
    import torch, scipy.sparse as sp
    prof = torch.load(os.path.join(D.data_dir, 'features.pt')).numpy().astype(np.float32)
    assert prof.shape == (D.n, 788)
    adj, deg, nbmean = {}, {}, {}
    for r in RELS:
        p = D.pairs[r]
        a = sp.coo_matrix((np.ones(2 * len(p), np.float32), (np.concatenate([p[:, 0], p[:, 1]]),
                           np.concatenate([p[:, 1], p[:, 0]]))), shape=(D.n, D.n)).tocsr(); a.data[:] = 1.0
        adj[r] = a; deg[r] = np.asarray(a.sum(1)).ravel()
        nbmean[r] = (a @ prof) / np.maximum(deg[r], 1)[:, None]     # 788 averaged as given (they include negatives)

    def rns_matrix(train):
        y_tr = np.zeros(D.n, np.float32); y_tr[train] = D.labels[train]
        is_tr = np.zeros(D.n, np.float32); is_tr[train] = 1
        blocks = [prof]
        for r in RELS:
            kn = adj[r] @ is_tr; kb = adj[r] @ y_tr
            share = np.where(kn > 0, kb / np.maximum(kn, 1), -1.0).astype(np.float32)
            blocks += [nbmean[r].astype(np.float32), deg[r][:, None].astype(np.float32), share[:, None]]
        return np.hstack(blocks)                                    # 788 + 6 x (788 + 2) = 5,528 columns

    rows = []
    for scheme, splitter in [('60/20/20', R.make_split), ('70/20/10', split_721)]:
        for seed in R.SEEDS:
            tr, va, te = splitter(D.labels, seed); Xr = rns_matrix(tr)
            p = R.feature_model('Random Forest', seed, D.labels[tr]).fit(Xr[tr], D.labels[tr]).predict_proba(Xr)[:, 1]
            post, _ = R.run_mrf(D.labels, D.pairs, RELS, tr, va, p)
            for m, prob in [('RNS (788)', p), ('RNS-MRF (788)', post)]:
                rows.append({'scheme': scheme, 'seed': seed, 'model': m, **R.metrics(D.labels[te], prob[te])})
            print('rns788', scheme, seed, flush=True)
    d = pd.DataFrame(rows); save(d, out_dir, 'rns_788_per_split.csv')
    print(d.groupby(['model', 'scheme'])[['macro_f1', 'f1', 'accuracy']].mean().unstack('scheme').round(4).to_string())


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('analysis', choices=['all', 'mixing', 'significance', 'threshold', 'rns_parts', 'bp',
                                         'groups', 'rns721', 'rns788'])
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out-dir', default='paper_checks')
    ap.add_argument('--graph', default='graph_models_per_split.csv', help='per-split output of graph_models.py')
    ap.add_argument('--replication', default='results/results_per_split.csv', help='per-split output of replicate_all.py')
    ap.add_argument('--seeds', default=None, help='comma-separated seeds for a quick test, e.g. 42 (default: 42-46)')
    args = ap.parse_args()
    if args.seeds:
        R.SEEDS = [int(s) for s in args.seeds.split(',')]
    os.makedirs(args.out_dir, exist_ok=True)
    todo = ['mixing', 'significance', 'threshold', 'rns_parts', 'bp', 'groups', 'rns721', 'rns788'] \
        if args.analysis == 'all' else [args.analysis]
    D = None
    for a in todo:
        print(f'=== {a}', flush=True)
        if a == 'significance':
            run_significance(args.graph, args.replication, args.out_dir); continue
        if a == 'rns788' and not os.path.exists(os.path.join(args.data_dir, 'features.pt')):
            print('skipped: features.pt not found in', args.data_dir); continue
        D = D or Data(args.data_dir, args.out_dir)
        globals()['run_' + a](D, args.out_dir)


if __name__ == '__main__':
    main()
