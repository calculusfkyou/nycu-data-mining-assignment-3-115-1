"""Stage 3 of the personal round (dm3_personal_plan.md): second-layer personalised reranking of D+'s top 100.

Usage (from work3/):
  .venv/Scripts/python scripts/vec/rerank.py features rtrain val   # build candidate features (test only in stage 4)
  .venv/Scripts/python scripts/vec/rerank.py train                 # fit on rtrain, choose on val, ablation
Candidates: D+ (A+ history, V2-k, popularity, V1 fill; configs/personal.json stage2). Every feature is cut at the
question (the user's / group's sends before it in event order, the 30-day window before its day).
The reranker only reorders the 100 candidates, so Recall@100 does not change; answers outside them stay unranked.
"""
import json, math, pickle, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import personal as pp, recall_vec as rv

FEATS = Path('data/personal')
MODELS = Path('models/rerank')
GROUPS_OF = {  # feature groups for the ablation
    'id': ['user_count', 'aplus', 'days_since_use', 'used_before', 'hist_rank', 'user_share'],
    'group': ['pop30', 'pop_rank', 'group_count', 'group_age', 'seen_in_group'],
    'visual': ['has_vec', 'v2_sim', 'v2k_sim', 'nn_hist_sim', 'near_dup'],
    'ctx': ['ctx_sim'],
    'other': ['animated', 'dplus_pos', 'from_hist', 'from_v2k', 'from_pop', 'from_v1', 'user_activity'],
}
NAMES = [f for g in GROUPS_OF.values() for f in g]


def dplus(split, cfg, keep=None):
    """Per group: rows, D+ K=100 and K=10 lists, plus what the features need.
    keep(G, row, names) -> bool mask of pool stickers V1 / V2-k may return (None: all; materials.py M6 pool check)."""
    s2 = cfg['stage2']
    assert s2['d_plus_route'] == 'V2-k' and s2['history'] == 'A+'
    P = torch.from_numpy(np.load(rv.EMB / f'{pp.SIG_TAG}_img.npy')).cuda()
    data = pp.load_split(split, P)
    for g, d in data.items():
        Pg, loc, names = d['Pg'], d['loc'], d['names']
        d['T'] = torch.from_numpy(np.load(pp.CACHE / f'ctx_siglip2_N{pp.SIG_CFG["N"]}_{split}_g{g}.npy')).cuda()
        d['L100'], d['L10'], d['cent'], d['seg'] = [], [], [], []
        for k, r in enumerate(d['rows']):
            mask = None if keep is None else keep(d['G'], r, names)
            v1t = d['v1_top'][k] if mask is None else \
                [names[j] for j in torch.where(mask, Pg @ d['T'][k], -1e9).topk(200).indices.cpu().tolist()]
            sc = pp.decay_scores(r['ht'], r['hs'], r['t'], s2['tau'])
            items = [s for s in sc if s in loc]
            vt, C = [], None
            if items:
                X = Pg[[loc[s] for s in items]]
                w = torch.tensor([sc[s] for s in items], device='cuda', dtype=torch.float64)
                C = pp.kmeans(X, w, min(s2['k_max'], len(items)))
                v = (Pg @ C.T).max(1).values
                v[[loc[s] for s in items]] = -9
                if mask is not None:
                    v[~mask] = -1e9
                vt = [names[j] for j in v.topk(200).indices.cpu().tolist()]
            hist = sorted(sc, key=lambda s: -sc[s])
            q = (s2['h'], s2['v2'], s2['p'])
            L = pp.mixed_list(hist, r['pop100'], v1t, vt, 100, *q)
            d['L100'].append(L)
            d['L10'].append(pp.mixed_list(hist, r['pop100'], v1t, vt, 10, *q))
            d['cent'].append(C)
            # which route put each candidate in the list (same order as mixed_list)
            hs_, vs_, ps_ = set(hist[:s2['h']]), set(vt[:s2['v2']]), set(r['pop100'][:s2['p']])
            d['seg'].append([0 if s in hs_ else 1 if s in vs_ else 2 if s in ps_ else 3 for s in L])
            d.setdefault('sc', []).append(sc)
    return data


def features(split, keep=None):
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    data = dplus(split, cfg, keep)
    X, y, qid, meta = [], [], [], []
    for g, d in data.items():
        Pg, loc, G = d['Pg'], d['loc'], d['G']
        for k, r in enumerate(d['rows']):
            L, sc, C = d['L100'][k], d['sc'][k], d['cent'][k]
            hist = sorted(sc, key=lambda s: -sc[s])
            hrank = {s: i + 1 for i, s in enumerate(hist)}
            last = {}
            for a, s in zip(r['ht'], r['hs']):
                last[s] = a
            cnt = {}
            for s in r['hs']:
                cnt[s] = cnt.get(s, 0) + 1
            day = r['t'][:10]
            G.pop(r['t'], 1)  # fills the day's 30-day counter
            popc = G._pop[day]
            prank = {s: i + 1 for i, (s, _) in enumerate(popc.most_common(1000))}
            top5 = [s for s, _ in sorted(cnt.items(), key=lambda x: -x[1])][:5]  # ties: first use (dict order)
            hidx = [loc[s] for s in sc if s in loc]
            Hv = Pg[hidx] if hidx else None
            cv = [loc.get(s) for s in L]
            V = Pg[[c for c in cv if c is not None]] if any(c is not None for c in cv) else None
            vi = {j: i for i, j in enumerate(c for c in cv if c is not None)}
            ctx = (V @ d['T'][k]).cpu().numpy() if V is not None else None
            v2k = (V @ C.T).max(1).values.cpu().numpy() if V is not None and C is not None else None
            hsims = (V @ Hv.T).cpu().numpy() if V is not None and Hv is not None else None
            t5 = [hidx.index(loc[s]) for s in top5 if s in loc]
            nn = t5v = None
            if hsims is not None:  # similarity to the user's *other* history stickers (a candidate's own vector masked)
                hpos = {h_: m for m, h_ in enumerate(hidx)}
                hs2 = hsims.copy()
                for c_, j in vi.items():
                    if c_ in hpos:
                        hs2[j, hpos[c_]] = -np.inf
                nn = hs2.max(1)
                t5v = hs2[:, t5].max(1) if t5 else None
            for i, s in enumerate(L):
                c = cv[i]
                f = dict(user_count=math.log1p(cnt.get(s, 0)), aplus=sc.get(s, 0.0),
                         days_since_use=math.log1p(pp.days(last[s], r['t'])) if s in last else math.log1p(3650),
                         used_before=float(s in sc), hist_rank=math.log(hrank.get(s, 1000)),
                         user_share=cnt.get(s, 0) / max(1, len(r['hs'])),
                         pop30=math.log1p(popc.get(s, 0)), pop_rank=math.log(prank.get(s, 1000)),
                         group_count=math.log1p(G.count_before(s, r['mid'])),
                         seen_in_group=float(G.count_before(s, r['mid']) > 0),
                         group_age=math.log1p(pp.days(G.ev[G.si[s][0]][0], r['t'])) if G.count_before(s, r['mid']) > 0 else 0.0,
                         has_vec=float(c is not None), v2_sim=0.0, v2k_sim=0.0, nn_hist_sim=0.0, near_dup=0.0,
                         ctx_sim=0.0, animated=float(not s.lower().endswith('.png')), dplus_pos=math.log(i + 1),
                         from_hist=float(d['seg'][k][i] == 0), from_v2k=float(d['seg'][k][i] == 1),
                         from_pop=float(d['seg'][k][i] == 2), from_v1=float(d['seg'][k][i] == 3),
                         user_activity=math.log1p(len(r['hs'])))
                if c is not None:
                    j = vi[c]
                    f['ctx_sim'] = float(ctx[j])
                    if v2k is not None:
                        f['v2k_sim'] = float(v2k[j])
                    if nn is not None and np.isfinite(nn[j]):
                        f['nn_hist_sim'] = float(nn[j])
                        f['near_dup'] = float(nn[j] >= 0.98)
                    if t5v is not None and np.isfinite(t5v[j]):
                        f['v2_sim'] = float(t5v[j])
                X.append([f[n] for n in NAMES]); y.append(float(s == r['s'])); qid.append(len(meta))
            meta.append(dict(group=g, message_id=r['mid'], answer=r['s'], category=r['cat'], new_user=int(r['new_user']),
                             prior_sends=len(r['hs']), cands=L, r10_dplus=pp.pos(d['L10'][k], r['s']),
                             r100_dplus=pp.pos(L, r['s'])))
    FEATS.mkdir(parents=True, exist_ok=True)
    np.savez(FEATS / f'rerank_feats_{split}.npz', X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.float32),
             qid=np.array(qid), names=np.array(NAMES))
    (FEATS / f'rerank_meta_{split}.json').write_text(json.dumps(meta), encoding='utf-8')
    print(split, 'questions', len(meta), 'rows', len(X), 'answer in candidates', round(float(np.mean([m['r100_dplus'] <= 100 for m in meta])), 4), flush=True)


def load(split):
    z = np.load(FEATS / f'rerank_feats_{split}.npz')
    meta = json.loads((FEATS / f'rerank_meta_{split}.json').read_text(encoding='utf-8'))
    assert list(z['names']) == NAMES
    return z['X'], z['y'], z['qid'], meta


def ranks_from_scores(score, qid, y, meta):
    """New 1-based rank of the answer among its question's candidates (NONE if not a candidate)."""
    r = np.full(len(meta), pp.NONE)
    for q in range(len(meta)):
        m = qid == q
        if y[m].max() > 0:
            s = score[m]
            r[q] = int((s > s[y[m].argmax()]).sum()) + 1  # ties optimistic (answer ahead of equal scores), as rank_of
    return r


def evaluate(r10, r100, meta, cats=('all', 'new_to_user')):
    out = []
    for g in pp.GROUPS:
        for cat in cats:
            idx = [i for i, m in enumerate(meta) if m['group'] == g and (cat == 'all' or m['new_user'])]
            v = np.mean([pp.metrics(int(r10[i]), int(r100[i])) for i in idx], axis=0)
            out.append(dict(group=g, category=cat, n=len(idx), **dict(zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), (round(float(x), 4) for x in v)))))
    return out


def avg_ndcg(res):
    return float(np.mean([x['NDCG@10'] for x in res if x['category'] == 'all']))


class LogReg:
    def __init__(self, l2):
        self.l2 = l2

    def fit(self, X, y, qid):
        torch.manual_seed(0)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd); yt = torch.tensor(y)
        self.w = torch.zeros(X.shape[1], requires_grad=True); self.b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], max_iter=200, line_search_fn='strong_wolfe')
        pw = torch.tensor((1 - y.mean()) / y.mean())  # balance the 1-in-100 positives

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ self.w + self.b, yt, pos_weight=pw) + self.l2 * (self.w ** 2).sum()
            loss.backward(); return loss
        opt.step(closure)
        return self

    def predict(self, X):
        with torch.no_grad():
            return (torch.tensor((X - self.mu) / self.sd) @ self.w + self.b).numpy()


class Lgb:
    def __init__(self, leaves, trees):
        self.leaves, self.trees = leaves, trees

    def fit(self, X, y, qid):
        import lightgbm as lgb
        sizes = np.bincount(qid)  # rows are grouped by question in order
        params = dict(objective='lambdarank', num_leaves=self.leaves, learning_rate=0.05, min_data_in_leaf=50, seed=0,
                      deterministic=True, force_row_wise=True, num_threads=1, verbose=-1)
        self.m = lgb.train(params, lgb.Dataset(X, y, group=sizes[sizes > 0]), num_boost_round=self.trees)
        return self

    def predict(self, X):
        return self.m.predict(X)


def keep_answered(X, y, qid):
    """Training uses only questions whose answer is among the candidates."""
    ok = np.zeros(qid.max() + 1, bool)
    ok[np.unique(qid[y > 0])] = True
    m = ok[qid]
    _, new = np.unique(qid[m], return_inverse=True)
    return X[m], y[m], new


def train():
    Xtr, ytr, qtr, _ = load('rtrain')
    Xva, yva, qva, mva = load('val')
    Xtr, ytr, qtr = keep_answered(Xtr, ytr, qtr)
    base10 = np.array([m['r10_dplus'] for m in mva]); base100 = np.array([m['r100_dplus'] for m in mva])
    rows = [dict(model='(a) D+ order', params='', **x) for x in evaluate(base10, base100, mva)]
    cands = [('(b) logreg', f'l2={l2}', lambda l2=l2: LogReg(l2)) for l2 in (1e-4, 1e-3, 1e-2, 1e-1)]
    cands += [('(c) lightgbm', f'leaves={lv},trees={nt}', lambda lv=lv, nt=nt: Lgb(lv, nt)) for lv in (15, 31) for nt in (100, 300)]
    best = None
    for name, params, make in cands:
        m = make().fit(Xtr, ytr, qtr)
        r = ranks_from_scores(m.predict(Xva), qva, yva, mva)
        res = evaluate(r, r, mva)
        rows += [dict(model=name, params=params, **x) for x in res]
        print(name, params, 'val NDCG@10 avg', round(avg_ndcg(res), 4), flush=True)
        if best is None or avg_ndcg(res) > best[0]:
            best = (avg_ndcg(res), name, params, make, m, r)
    pp.write_csv(pp.OUT / 'rerank_val.csv', rows)
    base_ndcg = avg_ndcg([x for x in rows if x['model'] == '(a) D+ order'])
    score, name, params, make, model, r = best
    adopt = bool(score > base_ndcg)
    MODELS.mkdir(parents=True, exist_ok=True)
    with open(MODELS / 'reranker.pkl', 'wb') as f:
        pickle.dump(dict(name=name, params=params, model=model, features=NAMES), f)
    pp.write_csv(pp.OUT / 'rerank_val_ranks.csv', [dict(group=m['group'], message_id=m['message_id'], r10_dplus=m['r10_dplus'],
                                                         r100_dplus=m['r100_dplus'], r_rerank=int(r[i])) for i, m in enumerate(mva)])
    # ablation: refit the chosen model type without one feature group
    abl = [dict(dropped='(none)', **x) for x in evaluate(r, r, mva)]
    for grp, fs in GROUPS_OF.items():
        keep = [i for i, n in enumerate(NAMES) if n not in fs]
        m = make().fit(Xtr[:, keep], ytr, qtr)
        rr = ranks_from_scores(m.predict(Xva[:, keep]), qva, yva, mva)
        abl += [dict(dropped=grp, **x) for x in evaluate(rr, rr, mva)]
        print('ablation drop', grp, round(avg_ndcg([x for x in abl if x['dropped'] == grp]), 4), flush=True)
    pp.write_csv(pp.OUT / 'ablation_val.csv', abl)
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    cfg['stage3'] = dict(model=name, params=params, val_ndcg10_avg=round(score, 4), dplus_order_ndcg10_avg=round(base_ndcg, 4),
                         adopt_reranker=adopt, model_file=str(MODELS / 'reranker.pkl'), train_split='rtrain', tuned_on='val')
    pp.CONFIG.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print('stage 3:', cfg['stage3'])


if __name__ == '__main__':
    from datetime import datetime
    print('run', sys.argv[1:], 'at', datetime.now().isoformat(timespec='seconds'), flush=True)
    if sys.argv[1] == 'features':
        for s in sys.argv[2:]:
            features(s)
    else:
        train()
