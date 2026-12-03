"""Stage 4 of the personal round (dm3_personal_plan.md): run the fixed configs on test ONCE.

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1):  .venv/Scripts/python scripts/vec/personal_test.py
Reads configs/personal.json (stage1-3, tuned on val) and models/rerank/reranker.pkl; refuses to run if
analysis/personal/test_run.log exists. Stage-0 baselines on test (fixed last-round configs) come from
analysis/personal/test_ranks_g*.csv. Writes test_ranks_final.csv, test_summary.csv, test_bootstrap.csv, test_cost.csv.
"""
import csv, json, pickle, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import personal as pp, recall_vec as rv, rerank as rr

LOG = pp.OUT / 'test_run.log'
COMPARE = [('final', 'A_id'), ('final', 'D_mixed'), ('D+', 'D_mixed'), ('final', 'D+'), ('A+', 'A_id'), ('V2-k', 'V2')]
NB, SEED = 1000, 0


def load_model():
    import __main__  # the pickle was written from rerank.py run as __main__
    __main__.Lgb, __main__.LogReg = rr.Lgb, rr.LogReg
    with open(rr.MODELS / 'reranker.pkl', 'rb') as f:
        return pickle.load(f)


def bootstrap(q, a, b, metric, cat):
    """Paired bootstrap over users: 95% CI of mean(metric[a]) - mean(metric[b])."""
    sel = [x for x in q if cat == 'all' or x['new_to_user'] == 1]
    users = sorted({x['user'] for x in sel})
    by_u = {u: [] for u in users}
    for x in sel:
        by_u[x['user']].append(x[f'{a}:{metric}'] - x[f'{b}:{metric}'])
    sums = np.array([sum(by_u[u]) for u in users]); cnts = np.array([len(by_u[u]) for u in users])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(users), size=(NB, len(users)))
    diffs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    if LOG.exists():
        raise SystemExit('test already run once; refusing to run again')
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    s1, s2, s3 = cfg['stage1'], cfg['stage2'], cfg['stage3']
    assert s1['adopt_a_plus'] and s2['adopt_v2k'] and s3['adopt_reranker']
    # S: the best alpha on val (new-to-user Recall@100, two-group average) is reported next to V2-k
    vv = [r for r in csv.DictReader(open(pp.OUT / 'val_visual.csv', encoding='utf-8')) if r['category'] == 'new_to_user']
    alpha = max(pp.ALPHAS, key=lambda a: np.mean([float(r['R@100']) for r in vv if r['method'] == f'S|{a}']))
    pp.KMAX, pp.ALPHAS, pp.LAMBDAS = (s2['k_max'],), (alpha,), (s2['fusion_lambda'],)
    started = datetime.now().isoformat(timespec='seconds')
    cost = {}
    P = torch.from_numpy(np.load(rv.EMB / f'{pp.SIG_TAG}_img.npy')).cuda()
    data = pp.load_split('test', P)
    nq = sum(len(d['rows']) for d in data.values())

    t = time.perf_counter()
    hists = {g: [pp.a_plus(r['ht'], r['hs'], r['t'], s1['tau']) for r in d['rows']] for g, d in data.items()}
    aplus = {g: [list(dict.fromkeys(h + r['pop100']))[:100] for h, r in zip(hists[g], d['rows'])] for g, d in data.items()}
    cost['A+ list'] = time.perf_counter() - t
    t = time.perf_counter()
    routes = pp.visual_routes('test', data, s1['tau'])  # V2-k, S and F at the chosen values only
    cost['V2-k + S + F scores (incl. L1 context encoding)'] = time.perf_counter() - t
    t = time.perf_counter()
    rr.features('test')
    cost['D+ lists + reranker features'] = time.perf_counter() - t
    X, y, qid, meta = rr.load('test')
    m = load_model()
    assert m['name'] == s3['model'] and m['params'] == s3['params'] and m['features'] == rr.NAMES
    t = time.perf_counter()
    score = m['model'].predict(X)
    cost['reranker predict'] = time.perf_counter() - t
    rnk = rr.ranks_from_scores(score, qid, y, meta)

    kv2k, ks, kf = ('V2-k', s2['k_max']), ('S', alpha), ('F', s2['fusion_ctx'], s2['fusion_lambda'], s2['k_max'])
    mi = {(x['group'], x['message_id']): i for i, x in enumerate(meta)}
    q, ranks = [], {g: {} for g in pp.GROUPS}
    for g, d in data.items():
        ref = {e['message_id']: e for e in csv.DictReader(open(pp.OUT / f'test_ranks_g{g}.csv', encoding='utf-8'))}
        rows = d['rows']
        da10 = [pp.pos(pp.mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], d['v2_top'][k], 10, s1['h'], s1['v2'], s1['p']), r['s']) for k, r in enumerate(rows)]
        da100 = [pp.pos(pp.mixed_list(hists[g][k], r['pop100'], d['v1_top'][k], d['v2_top'][k], 100, s1['h'], s1['v2'], s1['p']), r['s']) for k, r in enumerate(rows)]
        R = ranks[g]
        for mname in ('MostPop', 'UserFreq', 'A_id', 'V1', 'V2', 'D_mixed'):
            R[mname] = ([int(ref[r['mid']][f'{mname}_r10']) for r in rows], [int(ref[r['mid']][f'{mname}_r100']) for r in rows])
        ap = [pp.pos(aplus[g][k], r['s']) for k, r in enumerate(rows)]
        R['A+'] = (ap, ap)
        R['D_A+'] = (da10, da100)
        for name, key in (('V2-k', kv2k), (f'S(alpha={alpha})', ks), (f'F({kf[1]},lambda={kf[2]})', kf)):
            R[name] = (routes[g][0][key], routes[g][0][key])
        idx = [mi[(g, r['mid'])] for r in rows]
        R['D+'] = ([meta[i]['r10_dplus'] for i in idx], [meta[i]['r100_dplus'] for i in idx])
        R['final'] = ([int(rnk[i]) for i in idx], [int(rnk[i]) for i in idx])
        for k, r in enumerate(rows):
            i = idx[k]
            order = np.argsort(-score[qid == i], kind='stable')[:10]
            x = dict(group=g, message_id=r['mid'], user=r['user'], t=r['t'], answer=r['s'], category=r['cat'],
                     new_to_user=int(r['new_user']), prior_sends=len(r['hs']), bucket=pp.bucket(len(r['hs'])),
                     final_top10=' '.join(meta[i]['cands'][j] for j in order))
            for mname, (a10, a100) in R.items():
                x[f'{mname}_r10'], x[f'{mname}_r100'] = a10[k], a100[k]
                for mt, v in zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), pp.metrics(a10[k], a100[k])):
                    x[f'{mname}:{mt}'] = float(v)
            q.append(x)
    summary = []
    for g, d in data.items():
        summary += pp.summarize('test', g, d['rows'], ranks[g], len(d['names']), pp.CATS2)
    pp.write_csv(pp.OUT / 'test_summary.csv', summary)
    pp.write_csv(pp.OUT / 'test_ranks_final.csv', [{k: v for k, v in x.items() if ':' not in k} for x in q])
    boot = []
    for g in pp.GROUPS:
        qg = [x for x in q if x['group'] == g]
        for a, b in COMPARE:
            for cat in ('all', 'new_to_user'):
                for mt in ('R@10', 'R@100', 'NDCG@10', 'MRR'):
                    diff, lo, hi = bootstrap(qg, a, b, mt, cat)
                    boot.append(dict(group=g, a=a, b=b, category=cat, metric=mt, diff=round(diff, 4), ci_low=round(lo, 4),
                                     ci_high=round(hi, 4), significant=int(lo > 0 or hi < 0)))
    pp.write_csv(pp.OUT / 'test_bootstrap.csv', boot)
    pp.write_csv(pp.OUT / 'test_cost.csv', [dict(step=k, seconds=round(v, 2), questions=nq, ms_per_question=round(1000 * v / nq, 2))
                                           for k, v in cost.items()])
    LOG.write_text(f'test run started {started}, finished {datetime.now().isoformat(timespec="seconds")}\n'
                   f'config {json.dumps(cfg)}\nS alpha {alpha}\nreranker {m["name"]} {m["params"]}\n', encoding='utf-8')
    print('test done', nq, 'questions')


if __name__ == '__main__':
    main()
