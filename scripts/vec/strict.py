"""Strict protocol (third review): no interaction from the evaluated period enters processed data.

Every split is frozen at its own start: rtrain 2024-04-01, val 2024-07-01, test 2024-10-01. User histories and
counts, group popularity and counts, and the candidate pool (stickers with a vector first sent in the group before
the freeze) all stop there; the only per-question input after the freeze is the question's own chat text (the
previous 3 text messages) and its time t. Questions and categories (new to user / group) are the same as in every
other run. Random is the analytic chance on the frozen pool, with answers outside it counted as misses.

The pipeline code is reused unchanged (personal.py stage1/stage2, rerank.py features/train, personal_test.main);
this module patches its inputs and redirects every output, so the main-protocol results are never touched:
  analysis/strict/, configs/strict.json, data/strict/ (ranker features), models/strict/ (ranker).

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1):
  .venv/Scripts/python scripts/vec/strict.py selfcheck     # freeze off: the patched loader == pp.load_split on val
  .venv/Scripts/python scripts/vec/strict.py stage0        # frozen baselines on val (+ asserts vs frozen_check)
  .venv/Scripts/python scripts/vec/strict.py stage1        # tau and D_A+ quotas on frozen val
  .venv/Scripts/python scripts/vec/strict.py stage2        # k_max, fusion, D+ route and quotas on frozen val
  .venv/Scripts/python scripts/vec/strict.py features rtrain val
  .venv/Scripts/python scripts/vec/strict.py train         # ranker on frozen rtrain, chosen on frozen val
  .venv/Scripts/python scripts/vec/strict.py test          # ONCE: refuses if analysis/strict/test_started.txt exists
"""
import bisect, csv, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import personal as pp, recall_vec as rv, rerank as rr, personal_test as pt

FREEZE_AT = {'rtrain': rv.RTRAIN_START, 'val': rv.TRAIN_END, 'test': rv.VAL_END}
STATE = {'F': None}  # current freeze time; None = main (streaming) protocol
ND, MR = sum(1 / np.log2(i + 1) for i in range(1, 11)), sum(1 / i for i in range(1, 101))

_history, _pop, _count_before = pp.Group.history, pp.Group.pop, pp.Group.count_before
_build_rows, _load_split, _summarize = rv.build_rows, pp.load_split, pp.summarize


def history(self, u, mid):
    ht, hs = _history(self, u, mid)
    if STATE['F'] is None:
        return ht, hs
    k = bisect.bisect_left(ht, STATE['F'])
    return ht[:k], hs[:k]


def pop(self, t, n):
    """Frozen: the calendar month before the freeze day, stored under t's day (rerank.features reads G._pop[day])."""
    if STATE['F'] is None:
        return _pop(self, t, n)
    day, fday = t[:10], STATE['F'][:10]
    if day not in self._pop:
        lo, hi = bisect.bisect_left(self.times, pp.pop_cutoff(fday)), bisect.bisect_left(self.times, fday)
        self._pop[day] = Counter(self.ev[i][2] for i in range(lo, hi))
    return [s for s, _ in self._pop[day].most_common(n)]


def count_before(self, s, mid):
    if STATE['F'] is None:
        return _count_before(self, s, mid)
    return bisect.bisect_left(self.si.get(s, []), bisect.bisect_left(self.times, STATE['F']))


def build_rows(msgs, split):
    rows, first_seen = _build_rows(msgs, split)
    if STATE['F'] is not None:  # the pool: stickers first sent before the freeze
        first_seen = {s: t for s, t in first_seen.items() if t < STATE['F']}
    return rows, first_seen


def load_split(split, P, strict=True):
    """pp.load_split with every history / popularity input recomputed through the (patched) Group."""
    STATE['F'] = FREEZE_AT[split] if strict else None
    H, out = pp.SIG_CFG['H'], {}
    for g in pp.GROUPS:
        G = pp.Group(g)
        rows, first_seen = rv.build_rows(G.msgs, split)
        names, ids, loc = pp.load_pool(first_seen)
        Pg = P[ids]
        T = torch.from_numpy(np.load(pp.CACHE / f'ctx_siglip2_N{pp.SIG_CFG["N"]}_{split}_g{g}.npy')).cuda()
        assert T.shape[0] == len(rows)
        v1_top = [[names[j] for j in t] for t in (T @ Pg.T).topk(200, dim=1).indices.cpu().tolist()]
        for r in rows:
            r['ht'], r['hs'] = G.history(r['user'], r['mid'])
            if STATE['F'] is not None:
                assert all(x < STATE['F'] for x in r['ht'])
            r['hist'] = [s for s, _ in Counter(r['hs']).most_common(50)]
            r['pop'], r['pop100'] = G.pop(r['t'], 50), G.pop(r['t'], 100)
            r['in_pool'] = r['s'] in loc
        v2_top = []
        for r in rows:
            sc = rv.v2_scores(Pg, [loc[s] for s in r['hist'][:H] if s in loc])
            v2_top.append([] if sc is None else [names[j] for j in sc.topk(200).indices.cpu().tolist()])
        out[g] = dict(rows=rows, G=G, names=names, ids=ids, loc=loc, Pg=Pg, v1_top=v1_top, v2_top=v2_top)
    return out


def summarize(split, g, rows, ranks, pool_n, cats=pp.CATS):
    """pp.summarize, with Random counting answers outside the pool as misses."""
    out = _summarize(split, g, rows, ranks, pool_n, cats)
    for o in out:
        if o['method'] == 'Random':
            sel = [r for r in rows if pp.in_cat(r, o['category'])]
            f = float(np.mean([r.get('in_pool', True) for r in sel])) if sel else float('nan')
            for k, c in zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), (10, 100, ND, MR)):
                o[k] = round(f * c / pool_n, 4)
    return out


_dplus = rr.dplus


def dplus(split, cfg, keep=None):
    """rerank.dplus, extended to stage 2's fused route F (rerank.py only handles V2-k). The F list is built exactly as
    personal.visual_routes scores it: z(V2-k) + lambda * z(chat), both over non-history pool items, history masked."""
    s2 = cfg['stage2']
    if s2['d_plus_route'] == 'V2-k':
        return _dplus(split, cfg, keep)
    assert s2['d_plus_route'] == 'F' and s2['history'] == 'A+' and keep is None
    lam = s2['fusion_lambda']
    P = torch.from_numpy(np.load(rv.EMB / f'{pp.SIG_TAG}_img.npy')).cuda()
    data = pp.load_split(split, P)
    for g, d in data.items():
        Pg, loc, names = d['Pg'], d['loc'], d['names']
        d['T'] = torch.from_numpy(np.load(pp.CACHE / f'ctx_siglip2_N{pp.SIG_CFG["N"]}_{split}_g{g}.npy')).cuda()
        Tf = pp.ctx_vectors(split, g, d['G'].msgs, d['rows'], s2['fusion_ctx'])
        d['L100'], d['L10'], d['cent'], d['seg'] = [], [], [], []
        for k, r in enumerate(d['rows']):
            sc = pp.decay_scores(r['ht'], r['hs'], r['t'], s2['tau'])
            items = [s for s in sc if s in loc]
            excl = torch.zeros(len(names), dtype=torch.bool, device='cuda')
            excl[[loc[s] for s in items]] = True
            ctx = Pg @ Tf[k]
            C = None
            if items:
                X = Pg[[loc[s] for s in items]]
                w = torch.tensor([sc[s] for s in items], device='cuda', dtype=torch.float64)
                C = pp.kmeans(X, w, min(s2['k_max'], len(items)))
                v = (Pg @ C.T).max(1).values
                v[excl] = -9
                f = pp.zscore(v, ~excl) + lam * pp.zscore(ctx, ~excl)
                f[excl] = -1e9
            else:
                f = pp.zscore(ctx, ~excl)  # lam > 0 here (route F needs it)
            vt = [names[j] for j in f.topk(200).indices.cpu().tolist()]
            hist = sorted(sc, key=lambda s: -sc[s])
            q = (s2['h'], s2['v2'], s2['p'])
            L = pp.mixed_list(hist, r['pop100'], d['v1_top'][k], vt, 100, *q)
            d['L100'].append(L)
            d['L10'].append(pp.mixed_list(hist, r['pop100'], d['v1_top'][k], vt, 10, *q))
            d['cent'].append(C)
            hs_, vs_, ps_ = set(hist[:s2['h']]), set(vt[:s2['v2']]), set(r['pop100'][:s2['p']])
            d['seg'].append([0 if s in hs_ else 1 if s in vs_ else 2 if s in ps_ else 3 for s in L])
            d.setdefault('sc', []).append(sc)
    if split == 'val':  # must reproduce stage 2's chosen D+ exactly
        ref = {(int(e['group']), e['message_id']): e for e in csv.DictReader(open(pp.OUT / 'val_Dplus_ranks.csv', encoding='utf-8'))}
        for g, d in data.items():
            for k, r in enumerate(d['rows']):
                e = ref[(g, str(r['mid']))]
                assert (pp.pos(d['L10'][k], r['s']), pp.pos(d['L100'][k], r['s'])) == (int(e['D_plus_r10']), int(e['D_plus_r100'])), (g, r['mid'])
        print('strict D+ (route F) reproduces val_Dplus_ranks.csv for', len(ref), 'questions', flush=True)
    return data


def setup():
    pp.Group.history, pp.Group.pop, pp.Group.count_before = history, pop, count_before
    rv.build_rows, pp.load_split, pp.summarize, rr.dplus = build_rows, load_split, summarize, dplus
    # chat-vector caches are copied so that any new one (L1 on rtrain for route F) is written here, not in data/personal
    cache = Path('data/strict/ctx')
    cache.mkdir(parents=True, exist_ok=True)
    for f in pp.CACHE.glob('ctx_*.npy'):
        if not (cache / f.name).exists():
            (cache / f.name).write_bytes(f.read_bytes())
    pp.CACHE = cache
    pp.OUT, pp.CONFIG = Path('analysis/strict'), Path('configs/strict.json')
    rr.FEATS, rr.MODELS = Path('data/strict'), Path('models/strict')
    pt.LOG = pp.OUT / 'test_run.log'
    pp.OUT.mkdir(parents=True, exist_ok=True)


def selfcheck():
    """With the freeze off, the patched loader must reproduce the original pp.load_split on val exactly."""
    P = torch.from_numpy(np.load(rv.EMB / f'{pp.SIG_TAG}_img.npy')).cuda()
    a, b = _load_split('val', P), load_split('val', P, strict=False)
    for g in pp.GROUPS:
        assert a[g]['names'] == b[g]['names'] and a[g]['v1_top'] == b[g]['v1_top'] and a[g]['v2_top'] == b[g]['v2_top']
        for x, y in zip(a[g]['rows'], b[g]['rows']):
            assert x['mid'] == y['mid'] and x['ht'] == y['ht'] and x['hs'] == y['hs'] and x['pop100'] == y['pop100']
            assert x['hist'] == y['hist'] and x['pop'] == y['pop']
    print('selfcheck: patched loader (freeze off) == pp.load_split on val,', sum(len(a[g]['rows']) for g in pp.GROUPS), 'questions')


def baselines(split):
    """Frozen stage-0 baselines (MostPop, UserFreq, A, V1, V2, D with last round's fixed SigLIP 2 config)."""
    P = torch.from_numpy(np.load(rv.EMB / f'{pp.SIG_TAG}_img.npy')).cuda()
    data = pp.load_split(split, P)
    H, h, v2, p = (pp.SIG_CFG[k] for k in ('H', 'h', 'v2', 'p'))
    summary = []
    for g, d in data.items():
        rows, names, loc, Pg = d['rows'], d['names'], d['loc'], d['Pg']
        S = torch.from_numpy(np.load(pp.CACHE / f'ctx_siglip2_N{pp.SIG_CFG["N"]}_{split}_g{g}.npy')).cuda() @ Pg.T
        rk, ev_rows = defaultdict(lambda: ([], [])), []
        for k, r in enumerate(rows):
            cnt, hist50, pop50 = Counter(r['hs']), r['hist'], r['pop']
            v1 = rv.rank_of(S[k], loc[r['s']]) if r['in_pool'] else pp.NONE
            sc = rv.v2_scores(Pg, [loc[s] for s in hist50[:H] if s in loc])
            v2r = rv.rank_of(sc, loc[r['s']]) if sc is not None and r['in_pool'] and r['s'] not in hist50[:H] else pp.NONE
            A = list(dict.fromkeys(hist50 + pop50))[:100]
            d10 = pp.mixed_list(hist50, pop50, d['v1_top'][k], d['v2_top'][k], 10, h, v2, p)
            d100 = pp.mixed_list(hist50, pop50, d['v1_top'][k], d['v2_top'][k], 100, h, v2, p)
            for m, lst in {'MostPop': r['pop100'], 'UserFreq': [s for s, _ in cnt.most_common(100)], 'A_id': A}.items():
                x = pp.pos(lst, r['s']); rk[m][0].append(x); rk[m][1].append(x)
            for m, x in (('V1', v1), ('V2', v2r)):
                rk[m][0].append(x); rk[m][1].append(x)
            rk['D_mixed'][0].append(pp.pos(d10, r['s'])); rk['D_mixed'][1].append(pp.pos(d100, r['s']))
            ev_rows.append(dict(message_id=r['mid'], user=r['user'], t=r['t'], sticker=r['s'], category=r['cat'],
                                new_to_user=int(r['new_user']), in_pool=int(r['in_pool']), prior_sends=len(r['hs']),
                                prior_distinct=len(cnt), **{f'{m}_r10': a[-1] for m, (a, _) in rk.items()},
                                **{f'{m}_r100': b[-1] for m, (_, b) in rk.items()}))
        pp.write_csv(pp.OUT / f'{split}_ranks_g{g}.csv', ev_rows)
        summary += pp.summarize(split, g, rows, rk, len(names))
    pp.write_csv(pp.OUT / f'baselines_{split}.csv', summary)
    if split == 'val':  # same definitions as frozen_check.py, so the ID baselines must agree exactly
        ref = {(int(r['group']), r['method'], r['category']): r for r in csv.DictReader(open('analysis/materials/frozen_val.csv', encoding='utf-8'))
               if r['protocol'] == 'frozen'}
        n = 0
        for s in summary:
            if s['method'] in ('MostPop', 'UserFreq', 'A_id', 'Random') and s['category'] in ('all', 'new_to_user'):
                o = ref[(s['group'], s['method'], s['category'])]
                assert all(abs(s[k] - float(o[k])) < 1e-9 for k in ('R@10', 'R@100', 'NDCG@10', 'MRR')), (s, o)
                n += 1
        print('frozen val baselines match analysis/materials/frozen_val.csv:', n, 'rows')


def test():
    started = pp.OUT / 'test_started.txt'
    if started.exists():
        raise SystemExit('strict test already started once; refusing to run again')
    started.write_text(datetime.now().isoformat(timespec='seconds') + '\n', encoding='utf-8')
    baselines('test')
    pt.main()


if __name__ == '__main__':
    setup()
    print('strict run', sys.argv[1:], 'at', datetime.now().isoformat(timespec='seconds'), flush=True)
    cmd = sys.argv[1]
    if cmd == 'features':
        for s in sys.argv[2:]:
            rr.features(s)
    else:
        {'selfcheck': selfcheck, 'stage0': lambda: baselines('val'), 'stage1': pp.stage1, 'stage2': pp.stage2,
         'train': rr.train, 'test': test}[cmd]()
