"""Rule-compliant check (after the second review): user histories, counts and popularity are frozen at the start
of the evaluated period, so no interaction from that period enters processed data (hw3 spec, 3.1 and 6).
Only the ID methods (MostPop, UserFreq, A, A+); CPU only, no training.

Usage (from work3/):  .venv/Scripts/python scripts/vec/frozen_check.py val | test
  val : frozen at 2024-07-01 (train period only). Also rebuilds the streaming lists (up to t) and asserts they
        equal analysis/personal/baselines_val.csv and val_A+.csv, then picks tau by the rule below.
  test: frozen at 2024-10-01 (train + val periods), tau from frozen_tau.json. Runs once: refuses if
        analysis/materials/frozen_test_run.log exists.
Rule (fixed before test): tau in {none, 7, 30, 90, 365} with the highest frozen-validation A+ Recall@10,
mean of the two groups. Questions are the same capped rows as every other run (rv.build_rows).
Random: analytic chance on the frozen pool (stickers with a vector first sent before the freeze);
answers outside it count as misses.
"""
import bisect, csv, json, math, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import personal as pp, recall_vec as rv
from personal_test import bootstrap

OUT = Path('analysis/materials')
FREEZE = {'val': rv.TRAIN_END, 'test': rv.VAL_END}
TAU_CFG, LOG = OUT / 'frozen_tau.json', OUT / 'frozen_test_run.log'
METRICS = ('R@10', 'R@100', 'NDCG@10', 'MRR')
ND, MR = sum(1 / math.log2(i + 1) for i in range(1, 11)), sum(1 / i for i in range(1, 101))


def lists(G, r, t0, taus, frozen):
    ht, hs = G.history(r['user'], r['mid'])
    if frozen:
        k = bisect.bisect_left(ht, t0)  # ht is time-sorted; drops every send at or after the freeze
        ht, hs = ht[:k], hs[:k]
        assert all(x < t0 for x in ht)
    cnt = Counter(hs)
    pop = G.pop(t0 if frozen else r['t'], 100)  # month before the freeze day (frozen) or before t's day
    out = {'MostPop': pop, 'UserFreq': [s for s, _ in cnt.most_common(100)],
           'A_id': list(dict.fromkeys([s for s, _ in cnt.most_common(50)] + pop[:50]))[:100]}
    for tau in taus:
        out[f'A+|{tau}'] = list(dict.fromkeys(pp.a_plus(ht, hs, r['t'], tau) + pop))[:100]
    return out, set(hs)


def run(split, taus, frozen):
    """Per-question rows: user, new_to_user, '{method}:{metric}' values, answerability flags."""
    t0, q = FREEZE[split], []
    for g in pp.GROUPS:
        G = pp.Group(g)
        rows, first_seen = rv.build_rows(G.msgs, split)
        names, _, _ = pp.load_pool(first_seen)
        pool = {s for s in names if first_seen[s] < t0}
        for r in rows:
            ls, hist = lists(G, r, t0, taus, frozen)
            x = dict(group=g, message_id=r['mid'], user=r['user'], new_to_user=int(r['new_user']),
                     in_hist=int(r['s'] in hist), in_pool=int(r['s'] in pool))
            for m, lst in ls.items():
                rk = pp.pos(lst, r['s'])
                x[f'{m}:rank'] = rk if rk <= 100 else ''
                x.update({f'{m}:{k}': float(v) for k, v in zip(METRICS, pp.metrics(rk, rk))})
            ok, n = x['in_pool'], len(pool)
            x.update({'Random:R@10': ok * 10 / n, 'Random:R@100': ok * 100 / n, 'Random:NDCG@10': ok * ND / n,
                      'Random:MRR': ok * MR / n, 'pool_n': n})
            q.append(x)
    return q


def summary(split, q, methods, protocol):
    out = []
    for g in pp.GROUPS:
        for cat in ('all', 'new_to_user'):
            sel = [x for x in q if x['group'] == g and (cat == 'all' or x['new_to_user'])]
            for m in methods:
                out.append(dict(split=split, protocol=protocol, group=g, method=m, category=cat, n=len(sel),
                                **{k: round(float(np.mean([x[f'{m}:{k}'] for x in sel])), 4) for k in METRICS}))
    return out


def val():
    taus = pp.TAUS
    stream = run('val', taus, frozen=False)
    ms = ['MostPop', 'UserFreq', 'A_id'] + [f'A+|{t}' for t in taus]
    ss = {(s['group'], s['method']): s for s in summary('val', stream, ms, 'stream') if s['category'] == 'all'}
    ref = {(int(r['group']), r['method']): r for r in csv.DictReader(open(pp.OUT / 'baselines_val.csv', encoding='utf-8'))
           if r['category'] == 'all' and r['method'] in ('MostPop', 'UserFreq', 'A_id')}
    ref.update({(int(r['group']), f"A+|{None if r['tau'] == 'none' else int(r['tau'])}"): r
                for r in csv.DictReader(open(pp.OUT / 'val_A+.csv', encoding='utf-8')) if r['method'] == 'A+' and r['category'] == 'all'})
    for key, r in ref.items():
        for k in METRICS:
            assert abs(ss[key][k] - float(r[k])) < 1e-9, (key, k, ss[key][k], r[k])
    print('streaming val lists reproduce', len(ref), 'reference rows exactly', flush=True)
    fz = run('val', taus, frozen=True)
    rows = summary('val', fz, ms + ['Random'], 'frozen') + summary('val', stream, ms, 'stream')
    pp.write_csv(OUT / 'frozen_val.csv', rows)
    score = {t: np.mean([s['R@10'] for s in rows if s['protocol'] == 'frozen' and s['category'] == 'all'
                         and s['method'] == f'A+|{t}']) for t in taus}
    best = max(taus, key=lambda t: score[t])  # max keeps the first (none) on exact ties
    for t in taus:
        print('tau', t, 'frozen val A+ R@10 mean', round(100 * score[t], 2), '<- chosen' if t == best else '', flush=True)
    for g in pp.GROUPS:
        sel = [x for x in fz if x['group'] == g]
        print(g, 'frozen val: answer in user history %.1f%%, in frozen pool %.1f%%, pool %d' % (
            100 * np.mean([x['in_hist'] for x in sel]), 100 * np.mean([x['in_pool'] for x in sel]), sel[0]['pool_n']))
    TAU_CFG.write_text(json.dumps(dict(tau=best, rule='max frozen-val A+ Recall@10, mean of groups',
                                       score={str(t): round(float(score[t]), 4) for t in taus},
                                       tuned_at=datetime.now().isoformat(timespec='seconds')), indent=2), encoding='utf-8')
    print('wrote', TAU_CFG, flush=True)


def test():
    if LOG.exists():
        raise SystemExit('frozen test already run once; refusing to run again')
    tau = json.loads(TAU_CFG.read_text(encoding='utf-8'))['tau']
    LOG.write_text(f'frozen test started {datetime.now().isoformat(timespec="seconds")}, tau={tau}\n', encoding='utf-8')
    q = run('test', (tau,), frozen=True)
    for x in q:
        for k in [k for k in x if k.startswith('A+|')]:
            x['A+' + k[k.index(':'):]] = x.pop(k)
    ms = ['Random', 'MostPop', 'UserFreq', 'A_id', 'A+']
    pp.write_csv(OUT / 'frozen_test.csv', summary('test', q, ms, 'frozen'))
    pp.write_csv(OUT / 'frozen_ranks_test.csv', [{k: v for k, v in x.items() if not k.split(':')[-1] in METRICS[1:]} for x in q])
    boot = []
    for g in pp.GROUPS:
        sel = [x for x in q if x['group'] == g]
        for a, b in (('A+', 'A_id'), ('A_id', 'MostPop')):
            for metric in ('R@10', 'NDCG@10'):
                d, lo, hi = bootstrap(sel, a, b, metric, 'all')
                boot.append(dict(group=g, a=a, b=b, metric=metric, diff=round(d, 4), lo=round(lo, 4), hi=round(hi, 4)))
    pp.write_csv(OUT / 'frozen_bootstrap_test.csv', boot)
    with open(LOG, 'a', encoding='utf-8') as f:
        for g in pp.GROUPS:
            sel = [x for x in q if x['group'] == g]
            f.write('%d: %d questions, answer in frozen user history %.1f%%, in frozen pool %.1f%%, pool %d\n' % (
                g, len(sel), 100 * np.mean([x['in_hist'] for x in sel]), 100 * np.mean([x['in_pool'] for x in sel]), sel[0]['pool_n']))
        f.write(f'finished {datetime.now().isoformat(timespec="seconds")}\n')
    print(LOG.read_text(encoding='utf-8'))


if __name__ == '__main__':
    {'val': val, 'test': test}[sys.argv[1]]()
