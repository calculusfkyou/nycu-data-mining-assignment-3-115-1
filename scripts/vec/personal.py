"""Personalised recall round (dm3_personal_plan.md).

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1):
  .venv/Scripts/python scripts/vec/personal.py stage0
Stage 0: questions (rtrain / val / test), per-question user history cache, SigLIP 2 context vectors (N=3),
ranks of the baselines (MostPop, UserFreq, A, V1, V2, D with last round's fixed SigLIP 2 config) and
Recall@10/100, NDCG@10, MRR. A and D must reproduce analysis/vector_recall/siglip2-so400m-patch14-384 exactly.

Rank convention: every method gives a ranked list; rank = 1-based position of the answer, NONE if absent.
Mixed methods (D) build a separate list for K=10 (quotas scaled by K/100, as in recall_vec.mixed), so they keep
two ranks: r10 (in the K=10 list; used for R@10 and NDCG@10) and r100 (K=100 list; R@100 and MRR).
Other methods' lists are prefix-consistent, so r10 = r100.
"""
import bisect, csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import encoders, recall_vec as rv

OUT, CACHE = Path('analysis/personal'), Path('data/personal')
SIG_TAG = encoders.Siglip2.tag
SIG_DIR = Path('analysis/vector_recall') / SIG_TAG
SIG_CFG = json.loads(Path(f'configs/vec_recall_{SIG_TAG}.json').read_text(encoding='utf-8'))
GROUPS, SPLITS, NONE = (15, 40), ('rtrain', 'val', 'test'), 10 ** 9
CATS = ('all', 'new', 'once', 'common', 'new_to_user')
ACTIVITY = ((0, 5), (5, 20), (20, 100), (100, NONE))  # user's sends before the question


def pop_cutoff(day):
    """Same 30-day window start as recall_vec.build_rows (one calendar month back)."""
    return f'{int(day[:4]) - (day[5:7] == "01")}-{(int(day[5:7]) - 2) % 12 + 1:02d}{day[7:]}'


class Group:
    """All sends of one group, indexed by time, so any feature can be cut at a question's time t."""

    def __init__(self, g):
        self.g = g
        self.msgs = json.loads((rv.RAW / f'{g:02d}.json').read_text(encoding='utf-8'))
        self.ev = sorted((m['datetime'], m['from_id'], m['sticker'].split('/')[-1], m['message_id']) for m in self.msgs
                         if m.get('from_id') and isinstance(m.get('sticker'), str) and m['sticker'].lower().endswith(rv.EXT))
        self.times = [e[0] for e in self.ev]
        self.idx = {e[3]: i for i, e in enumerate(self.ev)}
        # 'before' = earlier in this sort order (same as build_rows); sends in the same second keep that order
        self.ui, self.ut, self.us, self.si = (defaultdict(list) for _ in range(4))
        for i, (t, u, s, _) in enumerate(self.ev):
            self.ui[u].append(i); self.ut[u].append(t); self.us[u].append(s); self.si[s].append(i)
        self._pop = {}

    def history(self, u, mid):
        """User's sends before message mid, oldest first: (times, stickers)."""
        i = bisect.bisect_left(self.ui[u], self.idx[mid])
        return self.ut[u][:i], self.us[u][:i]

    def pop(self, t, n):
        """Group's top-n stickers in the 30-day window before t's day (ties in first-seen order, as build_rows)."""
        day = t[:10]
        if day not in self._pop:
            lo, hi = bisect.bisect_left(self.times, pop_cutoff(day)), bisect.bisect_left(self.times, day)
            self._pop[day] = Counter(self.ev[i][2] for i in range(lo, hi))
        return [s for s, _ in self._pop[day].most_common(n)]

    def count_before(self, s, mid):
        return bisect.bisect_left(self.si.get(s, []), self.idx[mid])


def load_pool(first_seen):
    """Candidate pool B (as recall_vec.evaluate): this group's stickers with a SigLIP 2 image vector."""
    pool = {r['sticker']: int(r['row']) for r in csv.DictReader(open(rv.EMB / f'{SIG_TAG}_img_index.csv', encoding='utf-8'))}
    names = [s for s in pool if s in first_seen]
    return names, [pool[s] for s in names], {s: k for k, s in enumerate(names)}


def mixed_list(hist, pop, v1_top, v2_top, K, h, v2, p):
    """The ranked list behind recall_vec.mixed."""
    f = K / 100
    cand = list(dict.fromkeys(hist[:round(h * f)] + v2_top[:round(v2 * f)] + pop[:round(p * f)]))[:K]
    seen = set(cand)
    for s in v1_top:
        if len(cand) >= K:
            break
        if s not in seen:
            cand.append(s); seen.add(s)
    return cand


def pos(lst, s):
    return lst.index(s) + 1 if s in lst else NONE


def metrics(r10, r100):
    """Per-question R@10, R@100, NDCG@10, MRR (single relevant item)."""
    return (r10 <= 10, r100 <= 100, 1 / math.log2(r10 + 1) if r10 <= 10 else 0.0, 1 / r100 if r100 <= 100 else 0.0)


def in_cat(r, cat):
    if cat.startswith('act_'):  # activity bucket: user's sends before the question (needs r['hs'])
        return bucket(len(r['hs'])) == cat[4:]
    if cat.startswith('nu_act_'):  # same, only answers new to the user (the visual routes' target)
        return r['new_user'] and bucket(len(r['hs'])) == cat[7:]
    return {'all': True, 'new_to_user': r['new_user'], 'others_used': r['new_user'] and r['cat'] != 'new'}.get(cat, r['cat'] == cat)


def summarize(split, g, rows, ranks, pool_n, cats=CATS):
    """ranks: method -> (r10 list, r100 list). Adds the analytic random baseline."""
    out = []
    for cat in cats:
        idx = [k for k, r in enumerate(rows) if in_cat(r, cat)]
        rnd = (10 / pool_n, 100 / pool_n, sum(1 / math.log2(i + 1) for i in range(1, 11)) / pool_n,
               sum(1 / i for i in range(1, 101)) / pool_n)
        out.append(dict(split=split, group=g, method='Random', category=cat, n=len(idx),
                        **dict(zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), (round(x, 4) for x in rnd)))))
        for m, (a, b) in ranks.items():
            vals = np.mean([metrics(a[k], b[k]) for k in idx], axis=0) if idx else [float('nan')] * 4
            out.append(dict(split=split, group=g, method=m, category=cat, n=len(idx),
                            **dict(zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), (round(float(x), 4) for x in vals)))))
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def stage0():
    P = torch.from_numpy(np.load(rv.EMB / f'{SIG_TAG}_img.npy')).cuda()
    enc = encoders.get('siglip2')
    N, H, h, v2, p = (SIG_CFG[k] for k in ('N', 'H', 'h', 'v2', 'p'))
    CACHE.mkdir(parents=True, exist_ok=True)
    qrows = []
    for split in SPLITS:
        summary = []
        hist_cache = open(CACHE / f'hist_{split}.jsonl', 'w', encoding='utf-8')
        for g in GROUPS:
            G = Group(g)
            rows, first_seen = rv.build_rows(G.msgs, split)
            names, ids, loc = load_pool(first_seen)
            Pg = P[ids]
            T = rv.encode_text(enc, rv.contexts(G.msgs, [r['mid'] for r in rows], N))
            np.save(CACHE / f'ctx_siglip2_N{N}_{split}_g{g}.npy', T.cpu().numpy())
            S = T @ Pg.T
            v1_top = [[names[j] for j in t] for t in S.topk(200, dim=1).indices.cpu().tolist()]
            rk = defaultdict(lambda: ([], []))
            ev_rows = []
            for k, r in enumerate(rows):
                ht, hs = G.history(r['user'], r['mid'])
                cnt = Counter(hs)
                hist50, pop50 = [s for s, _ in cnt.most_common(50)], G.pop(r['t'], 50)
                assert hist50 == r['hist'] and pop50 == r['pop'], (g, split, r['mid'])  # same inputs as build_rows
                assert all(x <= r['t'] for x in ht) and G.count_before(r['s'], r['mid']) == r['n_before']
                hist_cache.write(json.dumps(dict(group=g, message_id=r['mid'], user=r['user'], t=r['t'],
                                                 hist=[[a, b] for a, b in zip(ht, hs)])) + '\n')
                in_pool = r['s'] in loc
                v1 = rv.rank_of(S[k], loc[r['s']]) if in_pool else NONE
                sc = rv.v2_scores(Pg, [loc[s] for s in hist50[:H] if s in loc])
                v2t = [] if sc is None else [names[j] for j in sc.topk(200).indices.cpu().tolist()]
                v2r = rv.rank_of(sc, loc[r['s']]) if sc is not None and in_pool and r['s'] not in hist50[:H] else NONE
                A = list(dict.fromkeys(hist50 + pop50))[:100]
                assert A[:10] == list(dict.fromkeys(hist50[:10] + pop50))[:10]  # A is prefix-consistent
                d10 = mixed_list(hist50, pop50, v1_top[k], v2t, 10, h, v2, p)
                d100 = mixed_list(hist50, pop50, v1_top[k], v2t, 100, h, v2, p)
                assert (r['s'] in d100) == rv.mixed(r, v1_top[k], v2t, 100, h, v2, p)
                lists = {'MostPop': G.pop(r['t'], 100), 'UserFreq': [s for s, _ in cnt.most_common(100)], 'A_id': A}
                for m, lst in lists.items():
                    x = pos(lst, r['s']); rk[m][0].append(x); rk[m][1].append(x)
                for m, x in (('V1', v1), ('V2', v2r)):
                    rk[m][0].append(x); rk[m][1].append(x)
                rk['D_mixed'][0].append(pos(d10, r['s'])); rk['D_mixed'][1].append(pos(d100, r['s']))
                ev_rows.append(dict(message_id=r['mid'], user=r['user'], t=r['t'], sticker=r['s'], category=r['cat'],
                                    new_to_user=int(r['new_user']), in_pool=int(in_pool), prior_sends=len(hs),
                                    prior_distinct=len(cnt), **{f'{m}_r10': a[-1] for m, (a, _) in rk.items()},
                                    **{f'{m}_r100': b[-1] for m, (_, b) in rk.items()}))
            if split == 'rtrain':
                qrows += [dict(split=split, group=g, message_id=r['mid'], user=r['user'], datetime=r['t'], answer=r['s'],
                               category=r['cat'], n_before_in_group=r['n_before'], new_to_user=int(r['new_user']),
                               answer_in_pool=int(r['s'] in loc)) for r in sorted(rows, key=lambda r: (r['t'], r['mid']))]
                continue
            # cross-check with last round's per-question ranks and summary
            ref = {e['message_id']: e for e in csv.DictReader(open(SIG_DIR / f'{split}_events_g{g}.csv', encoding='utf-8'))}
            for e in ev_rows:
                o = ref[e['message_id']]
                assert str(e['V1_r100']) == (o['v1_rank'] or str(NONE)) and str(e['V2_r100']) == (o['v2_rank'] or str(NONE))
            write_csv(OUT / f'{split}_ranks_g{g}.csv', ev_rows)
            summary += summarize(split, g, rows, rk, len(names))
        hist_cache.close()
        if split == 'rtrain':
            write_csv(OUT / 'train_questions.csv', qrows)
            continue
        old = {(int(r['group']), r['method'], r['category'], int(r['K'])): r['recall']
               for r in csv.DictReader(open(SIG_DIR / f'{split}_summary.csv', encoding='utf-8'))}
        for s in summary:
            if s['method'] in ('A_id', 'D_mixed') and s['category'] != 'new_to_user':
                for K in (10, 100):
                    assert float(old[(s['group'], s['method'], s['category'], K)]) == s[f'R@{K}'], (s, K)
        write_csv(OUT / f'baselines_{split}.csv', summary)
    print('stage 0 done; A and D reproduce', SIG_DIR)


TAUS = (None, 7, 30, 90, 365)  # days; None = no decay (pure counts)
QUOTA = dict(h=(10, 20, 30, 40, 50, 60, 70, 80, 90, 100), v2=(0, 10, 20, 30, 40, 50, 60), p=(0, 5, 10))
CONFIG = Path('configs/personal.json')


def days(a, b):
    """Days from timestamp a to b (ISO strings)."""
    from datetime import datetime
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 86400


def decay_scores(ht, hs, t, tau):
    """A+ score of each sticker in the user's history: sum of exp(-age / tau) over its sends (tau None: counts)."""
    sc = {}
    for a, s in zip(ht, hs):  # dict keeps first-use order, so ties break like Counter.most_common
        sc[s] = sc.get(s, 0.0) + (1.0 if tau is None else math.exp(-days(a, t) / tau))
    return sc


def a_plus(ht, hs, t, tau):
    sc = decay_scores(ht, hs, t, tau)
    return sorted(sc, key=lambda s: -sc[s])  # stable: equal scores keep first-use order


def bucket(n):
    return next(f'{lo}-{hi - 1}' if hi < NONE else f'{lo}+' for lo, hi in ACTIVITY if lo <= n < hi)


def load_split(split, P):
    """Per group: rows, Group, pool, V1 top-200 (cached SigLIP 2 context vectors) and V2 top-200 (last round's H)."""
    out = {}
    for g in GROUPS:
        G = Group(g)
        rows, first_seen = rv.build_rows(G.msgs, split)
        names, ids, loc = load_pool(first_seen)
        Pg = P[ids]
        T = torch.from_numpy(np.load(CACHE / f'ctx_siglip2_N{SIG_CFG["N"]}_{split}_g{g}.npy')).cuda()
        v1_top = [[names[j] for j in t] for t in (T @ Pg.T).topk(200, dim=1).indices.cpu().tolist()]
        v2_top = []
        for r in rows:
            sc = rv.v2_scores(Pg, [loc[s] for s in r['hist'][:SIG_CFG['H']] if s in loc])
            v2_top.append([] if sc is None else [names[j] for j in sc.topk(200).indices.cpu().tolist()])
        for k, r in enumerate(rows):
            r['ht'], r['hs'] = G.history(r['user'], r['mid'])
            r['pop100'] = G.pop(r['t'], 100)
        out[g] = dict(rows=rows, G=G, names=names, ids=ids, loc=loc, Pg=Pg, v1_top=v1_top, v2_top=v2_top)
    return out


def stage1():
    P = torch.from_numpy(np.load(rv.EMB / f'{SIG_TAG}_img.npy')).cuda()
    data = load_split('val', P)
    base = {(int(r['group']), r['method'], r['category']): r for r in csv.DictReader(open(OUT / 'baselines_val.csv', encoding='utf-8'))}
    d_base = np.mean([float(base[(g, 'D_mixed', 'all')]['R@100']) for g in GROUPS])
    res, tuning, best = [], [], None
    for tau in TAUS:
        lists = {g: [list(dict.fromkeys(a_plus(r['ht'], r['hs'], r['t'], tau) + r['pop100']))[:100] for r in d['rows']]
                 for g, d in data.items()}
        hists = {g: [a_plus(r['ht'], r['hs'], r['t'], tau) for r in d['rows']] for g, d in data.items()}
        top_q, top_sc = None, -1
        for h in QUOTA['h']:
            for v2 in QUOTA['v2']:
                for p in QUOTA['p']:
                    sc = np.mean([np.mean([r['s'] in mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], d['v2_top'][k], 100, h, v2, p)
                                           for k, r in enumerate(d['rows'])]) for g, d in data.items()])
                    tuning.append(dict(tau=tau or 'none', h=h, v2=v2, p=p, d_recall100_avg=round(float(sc), 4)))
                    if sc > top_sc:
                        top_sc, top_q = sc, (h, v2, p)
        if best is None or top_sc > best[1]:
            best = (tau, top_sc, top_q)
        for g, d in data.items():
            rows = d['rows']
            ap = [pos(lists[g][k], r['s']) for k, r in enumerate(rows)]
            dl10 = [pos(mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], d['v2_top'][k], 10, *top_q), r['s']) for k, r in enumerate(rows)]
            dl100 = [pos(mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], d['v2_top'][k], 100, *top_q), r['s']) for k, r in enumerate(rows)]
            for s in summarize('val', g, rows, {'A+': (ap, ap), 'D_A+': (dl10, dl100)}, len(d['names'])):
                if s['method'] != 'Random':
                    res.append(dict(tau=tau or 'none', h=top_q[0], v2=top_q[1], p=top_q[2], **s))
            if tau == best[0] and top_q == best[2]:
                d['chosen'] = (ap, dl10, dl100)
        print('tau', tau, 'best D_A+ R@100 avg', round(float(top_sc), 4), top_q, flush=True)
    write_csv(OUT / 'val_A+.csv', res)
    write_csv(OUT / 'val_A+_tuning.csv', tuning)
    # activity buckets and per-question ranks for the chosen tau
    act, rk_rows = [], []
    for g, d in data.items():
        ref = {e['message_id']: e for e in csv.DictReader(open(OUT / f'val_ranks_g{g}.csv', encoding='utf-8'))}
        ap, dl10, dl100 = d['chosen']
        for k, r in enumerate(d['rows']):
            e = ref[r['mid']]
            rk_rows.append(dict(group=g, message_id=r['mid'], prior_sends=len(r['hs']), bucket=bucket(len(r['hs'])),
                                category=r['cat'], new_to_user=int(r['new_user']), A_id=e['A_id_r100'],
                                D_mixed_r10=e['D_mixed_r10'], D_mixed_r100=e['D_mixed_r100'], A_plus=ap[k],
                                D_A_plus_r10=dl10[k], D_A_plus_r100=dl100[k]))
    for g in GROUPS:
        sub = [x for x in rk_rows if x['group'] == g]
        for b in [bucket(lo) for lo, _ in ACTIVITY] + ['all']:
            s = [x for x in sub if b == 'all' or x['bucket'] == b]
            for m, c10, c100 in (('A_id', 'A_id', 'A_id'), ('A+', 'A_plus', 'A_plus'), ('D_mixed', 'D_mixed_r10', 'D_mixed_r100'),
                                 ('D_A+', 'D_A_plus_r10', 'D_A_plus_r100')):
                v = np.mean([metrics(int(x[c10]), int(x[c100])) for x in s], axis=0)
                act.append(dict(group=g, bucket=b, n=len(s), method=m, **dict(zip(('R@10', 'R@100', 'NDCG@10', 'MRR'),
                                                                                  (round(float(y), 4) for y in v)))))
    write_csv(OUT / 'val_activity_stage1.csv', act)
    write_csv(OUT / 'val_ranks_stage1.csv', rk_rows)
    tau, sc, (h, v2, p) = best
    adopt = bool(sc >= d_base + 0.005)
    cfg = dict(stage1=dict(tau=tau, h=h, v2=v2, p=p, d_a_plus_recall100_avg=round(float(sc), 4),
                           d_baseline_recall100_avg=round(float(d_base), 4), adopt_a_plus=adopt, tuned_on='val'))
    CONFIG.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print('stage 1:', cfg)


KMAX, ALPHAS, LAMBDAS = (1, 3, 5, 10, 20), (0, 0.25, 0.5, 1, 2, 4), (0, 0.1, 0.25, 0.5, 1)
CATS2 = ('all', 'new_to_user', 'new', 'others_used', 'once', 'common') + tuple(f'{a}act_{bucket(lo)}' for a in ('', 'nu_') for lo, _ in ACTIVITY)
L1_N = json.loads(Path('configs/vec_recall_siglip2-ctx-L1.json').read_text(encoding='utf-8'))['N']


def kmeans(X, w, k, iters=20):
    """Weighted spherical k-means; X rows unit-norm (first-use order), init = the k heaviest items (ties: first use)."""
    # float64 and per-cluster rescaling before the norm: decayed weights can be ~1e-60, which underflows in float32
    X, w = X.double(), w.double() / w.max()
    C = X[torch.argsort(-w, stable=True)[:k]].clone()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        S = torch.nn.functional.one_hot(a, k).to(X.dtype).T @ (X * w[:, None])  # matmul, not index_add_: deterministic
        m = S.abs().amax(dim=1)
        nz = m > 0  # an empty (or all-zero-weight) cluster keeps its centroid
        S = S[nz] / m[nz, None]
        C[nz] = S / S.norm(dim=1, keepdim=True)  # exact unit vectors
    return C.float()


def zscore(x, mask):
    """Standardise over the pool items where mask is True."""
    m = x[mask]
    return (x - m.mean()) / (m.std() + 1e-8)


def ctx_vectors(split, g, msgs, rows, source):
    """Context vectors per question: zero-shot SigLIP 2 (cached in stage 0) or the trained L1 (cleaned context)."""
    if source == 'siglip2':
        return torch.from_numpy(np.load(CACHE / f'ctx_siglip2_N{SIG_CFG["N"]}_{split}_g{g}.npy')).cuda()
    path = CACHE / f'ctx_siglip2-ctx-L1_N{L1_N}_{split}_g{g}.npy'
    if not path.exists():
        import ctx_clean
        enc = ctx_vectors.enc = getattr(ctx_vectors, 'enc', None) or encoders.get('siglip2-ctx-L1')
        T = rv.encode_text(enc, rv.contexts(msgs, [r['mid'] for r in rows], L1_N, ctx_clean.keep_fn(g)))
        np.save(path, T.cpu().numpy())
    return torch.from_numpy(np.load(path)).cuda()


def visual_routes(split, data, tau):
    """Ranks (and top-200 lists) of V2-k, S and F for every grid value; history items excluded except in S."""
    out = {}
    for g, d in data.items():
        rows, Pg, loc, names = d['rows'], d['Pg'], d['loc'], d['names']
        T = {src: ctx_vectors(split, g, d['G'].msgs, rows, src) for src in ('siglip2', 'L1')}
        ranks, tops = defaultdict(list), defaultdict(list)
        for k, r in enumerate(rows):
            sc = decay_scores(r['ht'], r['hs'], r['t'], tau)
            items = [s for s in sc if s in loc]
            in_pool = r['s'] in loc
            excl = torch.zeros(len(names), dtype=torch.bool, device='cuda')
            excl[[loc[s] for s in items]] = True
            ok = in_pool and r['s'] not in sc  # answers the user already sent are A+'s job
            ctx = {src: Pg @ T[src][k] for src in T}

            def put(key, score, allowed):
                ranks[key].append(rv.rank_of(score, loc[r['s']]) if score is not None and allowed else NONE)
                tops[key].append([] if score is None else [names[j] for j in score.topk(200).indices.cpu().tolist()])

            X = Pg[[loc[s] for s in items]] if items else None
            w = torch.tensor([sc[s] for s in items], device='cuda', dtype=torch.float64) if items else None
            v2k = {}
            for km in KMAX:
                s_ = None
                if items:
                    s_ = (Pg @ kmeans(X, w, min(km, len(items))).T).max(1).values
                    s_[excl] = -9
                v2k[km] = s_
                put(('V2-k', km), s_, ok)
            c1 = kmeans(X, w, 1)[0] if items else None
            for a in ALPHAS:
                t_ = T['siglip2'][k] / T['siglip2'][k].norm()
                q = T['siglip2'][k] if c1 is None else torch.nn.functional.normalize(t_ + a * c1, dim=0)
                put(('S', a), Pg @ q, in_pool)
            for src in T:
                for lam in LAMBDAS:
                    for km in KMAX:
                        if v2k[km] is None:
                            f = None if lam == 0 else zscore(ctx[src], ~excl)
                        else:
                            f = zscore(v2k[km], ~excl) + lam * zscore(ctx[src], ~excl)
                            f[excl] = -1e9
                        put(('F', src, lam, km), f, ok)
        out[g] = (ranks, tops)
    return out


def stage2():
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    s1 = cfg['stage1']
    tau = s1['tau'] if s1['adopt_a_plus'] else None
    P = torch.from_numpy(np.load(rv.EMB / f'{SIG_TAG}_img.npy')).cuda()
    data = load_split('val', P)
    routes = visual_routes('val', data, tau)
    avg_nu = lambda key: np.mean([np.mean([x <= 100 for x, r in zip(routes[g][0][key], d['rows']) if r['new_user']])
                                  for g, d in data.items()])
    # Q2: best k_max by new-to-user Recall@100, vs last round's V2 (H=5)
    v2_nu = np.mean([np.mean([int(e['V2_r100']) <= 100 for e in csv.DictReader(open(OUT / f'val_ranks_g{g}.csv', encoding='utf-8'))
                              if e['new_to_user'] == '1']) for g in GROUPS])
    km = max(KMAX, key=lambda m: avg_nu(('V2-k', m)))
    adopt_v2k = bool(avg_nu(('V2-k', km)) > v2_nu)
    # Q3: fusion on top of the chosen visual pool; S is reported whatever it does
    f_best = max(((src, lam) for src in ('siglip2', 'L1') for lam in LAMBDAS if lam > 0), key=lambda x: avg_nu(('F',) + x + (km,)))
    f_gain = avg_nu(('F',) + f_best + (km,)) - avg_nu(('F', 'siglip2', 0, km))
    ctx_helps = bool(f_gain >= 0.01)
    # summaries
    res = []
    for g, d in data.items():
        ranks = {f"V2_H{SIG_CFG['H']}": ([int(e['V2_r100']) for e in csv.DictReader(open(OUT / f'val_ranks_g{g}.csv', encoding='utf-8'))],) * 2}
        ranks.update({'|'.join(map(str, key)): (v, v) for key, v in routes[g][0].items()})
        res += [s for s in summarize('val', g, d['rows'], ranks, len(d['names']), CATS2)]
    write_csv(OUT / 'val_visual.csv', res)
    rk = []
    for g, d in data.items():
        for k, r in enumerate(d['rows']):
            rk.append(dict(group=g, message_id=r['mid'], **{'|'.join(map(str, key)): v[k] for key, v in routes[g][0].items()}))
    write_csv(OUT / 'val_visual_ranks.csv', rk)
    # D+: A+ (or A) history, one visual route, popularity, V1 fill; quotas tuned on val
    choices = {'V2': None, 'V2-k': ('V2-k', km), 'F': ('F',) + f_best + (km,)}
    hists = {g: [a_plus(r['ht'], r['hs'], r['t'], tau) if s1['adopt_a_plus'] else r['hist'] for r in d['rows']] for g, d in data.items()}
    tuning, best = [], None
    for route, key in choices.items():
        vt = {g: d['v2_top'] if key is None else routes[g][1][key] for g, d in data.items()}
        for h in QUOTA['h']:
            for v2 in QUOTA['v2']:
                for p in QUOTA['p']:
                    sc = np.mean([np.mean([r['s'] in mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], vt[g][k], 100, h, v2, p)
                                           for k, r in enumerate(d['rows'])]) for g, d in data.items()])
                    tuning.append(dict(route=route, h=h, v2=v2, p=p, d_recall100_avg=round(float(sc), 4)))
                    if best is None or sc > best[1]:
                        best = (route, sc, (h, v2, p))
        print('route', route, 'done', flush=True)
    write_csv(OUT / 'val_Dplus_tuning.csv', tuning)
    route, sc, q = best
    dres, drk = [], []
    for g, d in data.items():
        vt = d['v2_top'] if choices[route] is None else routes[g][1][choices[route]]
        l10 = [pos(mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], vt[k], 10, *q), r['s']) for k, r in enumerate(d['rows'])]
        l100 = [pos(mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], vt[k], 100, *q), r['s']) for k, r in enumerate(d['rows'])]
        dres += [s for s in summarize('val', g, d['rows'], {'D+': (l10, l100)}, len(d['names']), CATS2) if s['method'] != 'Random']
        drk += [dict(group=g, message_id=r['mid'], D_plus_r10=l10[k], D_plus_r100=l100[k]) for k, r in enumerate(d['rows'])]
    write_csv(OUT / 'val_Dplus.csv', dres)
    write_csv(OUT / 'val_Dplus_ranks.csv', drk)
    cfg['stage2'] = dict(k_max=km, v2k_new_to_user_r100=round(float(avg_nu(('V2-k', km))), 4), v2_new_to_user_r100=round(float(v2_nu), 4),
                         adopt_v2k=adopt_v2k, fusion_ctx=f_best[0], fusion_lambda=f_best[1], fusion_gain=round(float(f_gain), 4),
                         ctx_helps=ctx_helps, d_plus_route=route, h=q[0], v2=q[1], p=q[2], d_plus_recall100_avg=round(float(sc), 4),
                         history='A+' if s1['adopt_a_plus'] else 'A', tau=tau, tuned_on='val')
    CONFIG.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print('stage 2:', cfg['stage2'])


if __name__ == '__main__':
    from datetime import datetime
    print("run", sys.argv[1], "at", datetime.now().isoformat(timespec="seconds"), flush=True)
    {"stage0": stage0, "stage1": stage1, "stage2": stage2}[sys.argv[1]]()
