# -*- coding: utf-8 -*-
"""Extra material for the paper (dm3_materials_plan.md). Reads saved results; never touches configs/, models/rerank/
or analysis/personal/. Only `pool_test` touches test: frozen models on the restricted pool, run once after review.

Usage (from work3/; cost/example/pool need HF_HOME=models HF_HUB_OFFLINE=1):
  .venv/Scripts/python scripts/vec/materials.py importance   # M2 LightGBM gain/split per feature and group
  .venv/Scripts/python scripts/vec/materials.py errors       # M3 why the final method misses the top 10 (val, test)
  .venv/Scripts/python scripts/vec/materials.py cost         # M1 re-time every step (re-encodes and retrains only to compare)
  .venv/Scripts/python scripts/vec/materials.py cost_summary # M1 per-method totals from cost.csv
  .venv/Scripts/python scripts/vec/materials.py pipeline     # M4 pipeline figure (png + svg)
  .venv/Scripts/python scripts/vec/materials.py example      # M5 one processed val question, main method and baselines
  .venv/Scripts/python scripts/vec/materials.py pool         # M6 candidate pool restricted to stickers already seen (val only)
  .venv/Scripts/python scripts/vec/materials.py pool_report  # M6 report only, from the saved csv
  .venv/Scripts/python scripts/vec/materials.py pool_test    # M6 on test, once (refuses if pool_sensitivity_test.csv exists)
Outputs: analysis/materials/, reports/materials/, scratch in data/materials/.
"""
import csv, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import personal as pp, rerank as rr

OUT, REP, TMP = Path('analysis/materials'), Path('reports/materials'), Path('data/materials')
for d in (OUT, REP, TMP):
    d.mkdir(parents=True, exist_ok=True)


def load_model():
    import __main__  # the pickle was written from rerank.py run as __main__
    __main__.Lgb, __main__.LogReg = rr.Lgb, rr.LogReg
    import pickle
    with open(rr.MODELS / 'reranker.pkl', 'rb') as f:
        return pickle.load(f)


def pct(x):
    return f'{100 * x:.1f}'


# ---------------------------------------------------------------- M2
def importance():
    m = load_model()
    b = m['model'].m
    assert m['features'] == rr.NAMES == b.feature_name() or b.feature_name() == [f'Column_{i}' for i in range(len(rr.NAMES))]
    gain, split = b.feature_importance('gain'), b.feature_importance('split')
    group_of = {f: g for g, fs in rr.GROUPS_OF.items() for f in fs}
    tot = gain.sum()
    rows = [dict(feature=f, group=group_of[f], gain=round(float(gain[i]), 4), gain_share=round(float(gain[i] / tot), 4),
                 split=int(split[i])) for i, f in enumerate(rr.NAMES)]
    rows.sort(key=lambda r: -r['gain'])
    for g in rr.GROUPS_OF:
        rows.append(dict(feature=f'(group) {g}', group=g, gain=round(float(sum(gain[rr.NAMES.index(f)] for f in rr.GROUPS_OF[g])), 4),
                         gain_share=round(float(sum(gain[rr.NAMES.index(f)] for f in rr.GROUPS_OF[g]) / tot), 4),
                         split=int(sum(split[rr.NAMES.index(f)] for f in rr.GROUPS_OF[g]))))
    pp.write_csv(OUT / 'feature_importance.csv', rows)
    print('total gain', round(float(tot), 4), 'trees', b.num_trees())


# ---------------------------------------------------------------- M3
KINDS = ('hit', 'rank_11_100', 'miss_user_used', 'miss_group_seen', 'miss_group_new')
KIND_ZH = {'hit': '前 10 名命中', 'rank_11_100': '在候選裡，排 11–100', 'miss_user_used': '不在候選：使用者傳過',
           'miss_group_seen': '不在候選：使用者沒傳過、群組出現過', 'miss_group_new': '不在候選：答案在群組第一次出現'}


def kind(r10, r100, new_to_user, category):
    if r10 <= 10:
        return 'hit'
    if r100 <= 100:
        return 'rank_11_100'
    if not new_to_user:
        return 'miss_user_used'
    return 'miss_group_new' if category == 'new' else 'miss_group_seen'


def question_rows(split):
    """One row per question: final r10/r100, D+ r100, category flags, the answer's prior use by this user."""
    hc = {(h['group'], h['message_id']): h for h in map(json.loads, open(pp.CACHE / f'hist_{split}.jsonl', encoding='utf-8'))}
    if split == 'test':
        src = [dict(group=int(x['group']), message_id=x['message_id'], answer=x['answer'], category=x['category'],
                    new_to_user=int(x['new_to_user']), prior_sends=int(x['prior_sends']), t=x['t'],
                    r10=int(x['final_r10']), r100=int(x['final_r100']), r100_dplus=int(x['D+_r100']))
               for x in csv.DictReader(open(pp.OUT / 'test_ranks_final.csv', encoding='utf-8'))]
    else:
        meta = {(m['group'], m['message_id']): m for m in json.load(open(rr.FEATS / 'rerank_meta_val.json', encoding='utf-8'))}
        src = []
        for x in csv.DictReader(open(pp.OUT / 'rerank_val_ranks.csv', encoding='utf-8')):
            m = meta[(int(x['group']), x['message_id'])]
            r = int(x['r_rerank'])
            src.append(dict(group=m['group'], message_id=m['message_id'], answer=m['answer'], category=m['category'],
                            new_to_user=m['new_user'], prior_sends=m['prior_sends'], t=None,
                            r10=r, r100=r, r100_dplus=int(x['r100_dplus'])))
    if split == 'val':  # rerank_val_ranks.csv must be the chosen model (configs/personal.json stage3)
        s3 = json.loads(pp.CONFIG.read_text(encoding='utf-8'))['stage3']
        ref = {int(r['group']): float(r['R@10']) for r in csv.DictReader(open(pp.OUT / 'rerank_val.csv', encoding='utf-8'))
               if r['model'] == s3['model'] and r['params'] == s3['params'] and r['category'] == 'all'}
        for g in pp.GROUPS:
            got = np.mean([x['r10'] <= 10 for x in src if x['group'] == g])
            assert abs(got - ref[g]) < 1e-4, (g, got, ref[g])
    out = []
    for x in src:
        h, qt = hc[(x['group'], x['message_id'])]['hist'], hc[(x['group'], x['message_id'])]['t']
        assert len(h) == x['prior_sends']
        uses = [tt for tt, s in h if s == x['answer']]
        assert (len(uses) == 0) == bool(x['new_to_user'])
        x['answer_prior_uses'] = len(uses)
        x['days_since_answer'] = round(pp.days(uses[-1], qt), 1) if uses else ''  # from the user's last send of the answer to the question
        x['bucket'] = pp.bucket(x['prior_sends'])
        x['kind'] = kind(x['r10'], x['r100'], x['new_to_user'], x['category'])
        assert (x['r100'] <= 100) == (x['r100_dplus'] <= 100)
        out.append(x)
    return out


def errors():
    md = ['# 最終方法的錯誤分解', '',
          '> 由 `scripts/vec/materials.py errors` 從已存的每題結果產生（test 沒有重跑）。最終方法 = D+ 前 100 名 + LightGBM 重排。',
          '> 每題只算一次：前 10 名命中；或在 D+ 前 100 名但排 11–100；或不在候選裡，再依答案「使用者出題前傳過」「使用者沒傳過但群組出現過」「群組第一次出現」分開。',
          '> 「出題前」都照事件順序：依（時間、傳送者、貼圖、message_id）排序，和評估相同。',
          '> 活躍程度 = 使用者出題前傳過幾次貼圖（0–4、5–19、20–99、100 次以上）。', '']
    for split in ('val', 'test'):
        q = question_rows(split)
        rows = []
        for g in pp.GROUPS:
            for sl in ['all'] + [b for b in ('0-4', '5-19', '20-99', '100+')]:
                sel = [x for x in q if x['group'] == g and (sl == 'all' or x['bucket'] == sl)]
                c = Counter(x['kind'] for x in sel)
                assert sum(c.values()) == len(sel)
                rows.append(dict(split=split, group=g, slice=sl, n=len(sel), **{k: c[k] for k in KINDS},
                                 **{f'{k}_share': round(c[k] / len(sel), 4) for k in KINDS}))
        pp.write_csv(OUT / f'errors_{split}.csv', rows)
        pp.write_csv(TMP / f'errors_{split}_questions.csv', q)
        md += [f'## {split}', '', '| 群組 | 活躍程度 | 題數 | ' + ' | '.join(KIND_ZH[k] for k in KINDS) + ' |', '|---' * (3 + len(KINDS)) + '|']
        for r in rows:
            md.append(f"| {r['group']} | {r['slice']} | {r['n']} | " + ' | '.join(f"{r[k]}（{pct(r[k] / r['n'])}%）" for k in KINDS) + ' |')
        # rank of the in-candidate misses, and the history misses' prior use
        md += ['', f'{split} 細節：', '']
        for g in pp.GROUPS:
            mid = [x['r10'] for x in q if x['group'] == g and x['kind'] == 'rank_11_100']
            hu = [x for x in q if x['group'] == g and x['kind'] == 'miss_user_used']
            once = sum(x['answer_prior_uses'] == 1 for x in hu)
            old = [x['days_since_answer'] for x in hu if x['days_since_answer'] != '']
            tail = (f"使用者傳過卻不在候選的 {len(hu)} 題中，答案以前只傳過 1 次的有 {once} 題；"
                    f"從使用者上一次傳這張到出題的天數中位數 {np.median(old):.0f} 天（{len(old)} 題）。") if hu else '沒有「使用者傳過卻不在候選」的題目。'
            md.append(f"- {g} 號：排 11–100 的 {len(mid)} 題中，11–20 名 {sum(r <= 20 for r in mid)} 題、21–50 名 {sum(20 < r <= 50 for r in mid)} 題、"
                      f"51–100 名 {sum(r > 50 for r in mid)} 題。" + tail)
        md.append('')
    (REP / 'errors.md').write_text('\n'.join(md), encoding='utf-8')
    print('wrote', REP / 'errors.md')


# ---------------------------------------------------------------- M1
def cost():
    """Re-time every step on val (2,659 questions) and the one-off builds; nothing saved over existing files."""
    import time, torch, encoders
    from PIL import Image
    import recall_vec as rv
    rows, checks = [], {}

    def timed(step, used_by, phase, n, fn):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter(); out = fn(); torch.cuda.synchronize(); dt = time.perf_counter() - t
        rows.append(dict(step=step, used_by=used_by, phase=phase, seconds=round(dt, 3), n=n,
                         ms_per_item=round(1000 * dt / n, 3) if n else '', gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)))
        print(step, round(dt, 2), 's', flush=True)
        return out

    # --- built in advance: sticker vectors (same procedure as embed_images.py siglip2), compared with the saved file
    root = Path('data/u-sticker')
    index = list(csv.DictReader(open(rv.EMB / f'{pp.SIG_TAG}_img_index.csv', encoding='utf-8')))

    def load_rgb(p):
        im = Image.open(p).convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im).convert('RGB')
    enc = timed('load SigLIP 2 model', 'V1, V2, V2-k, D, D+, final', 'build', 0, lambda: encoders.get('siglip2'))

    def embed():
        out = []
        for b in range(0, len(index), 32):
            out.append(enc.encode_images([load_rgb(root / r['path']) for r in index[b:b + 32]]).float().cpu().numpy())
        return np.concatenate(out)
    E = timed('sticker image vectors (13,851 stickers)', 'V1, V2, V2-k, D, D+, final', 'build', len(index), embed)
    saved = np.load(rv.EMB / f'{pp.SIG_TAG}_img.npy')
    cos = (E * saved).sum(1) / np.linalg.norm(E, axis=1) / np.linalg.norm(saved, axis=1)
    checks['image_vectors'] = dict(rows=len(index), min_cosine=float(cos.min()), mean_cosine=float(cos.mean()))
    del E

    # --- per recommendation, on val
    P = torch.from_numpy(saved).cuda()
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    s1, s2 = cfg['stage1'], cfg['stage2']
    N, H, h, v2, p = (pp.SIG_CFG[k] for k in ('N', 'H', 'h', 'v2', 'p'))
    data = {}
    for g in pp.GROUPS:
        G = pp.Group(g)
        rows_, first_seen = rv.build_rows(G.msgs, 'val')
        names, ids, loc = pp.load_pool(first_seen)
        data[g] = dict(G=G, rows=rows_, names=names, loc=loc, Pg=P[ids])
    nq = sum(len(d['rows']) for d in data.values())
    hist = timed('user history lookup', 'all personal methods', 'inference', nq,
                 lambda: {g: [d['G'].history(r['user'], r['mid']) for r in d['rows']] for g, d in data.items()})
    timed('MostPop list (30-day counts)', 'MostPop, A, D, A+, D+', 'inference', nq,
          lambda: {g: [d['G'].pop(r['t'], 100) for r in d['rows']] for g, d in data.items()})
    pop = {g: [d['G'].pop(r['t'], 100) for r in d['rows']] for g, d in data.items()}  # cached by day; timing above includes the fill
    uf = timed('UserFreq list (counts)', 'UserFreq, A, D', 'inference', nq,
               lambda: {g: [[s for s, _ in Counter(hs).most_common(100)] for _, hs in hist[g]] for g in data})
    timed('A list (top-50 history + popular)', 'A, D', 'inference', nq,
          lambda: {g: [list(dict.fromkeys(u[:50] + pp_[:50]))[:100] for u, pp_ in zip(uf[g], pop[g])] for g in data})
    ap = timed('A+ list (7-day decay)', 'A+, D+, final', 'inference', nq,
               lambda: {g: [pp.a_plus(ht, hs, r['t'], s1['tau']) for (ht, hs), r in zip(hist[g], data[g]['rows'])] for g in data})
    timed('A+ fill with popular', 'A+', 'inference', nq,
          lambda: {g: [list(dict.fromkeys(a + pp_))[:100] for a, pp_ in zip(ap[g], pop[g])] for g in data})
    T = timed('context encoding (zero-shot SigLIP 2, N=3)', 'V1, D, D+, final', 'inference', nq,
              lambda: {g: rv.encode_text(enc, rv.contexts(d['G'].msgs, [r['mid'] for r in d['rows']], N)) for g, d in data.items()})
    for g in pp.GROUPS:  # same vectors as the stage-0 cache
        ref = torch.from_numpy(np.load(pp.CACHE / f'ctx_siglip2_N{N}_val_g{g}.npy')).cuda()
        checks[f'ctx_vectors_g{g}'] = float((T[g] - ref).abs().max())
    v1 = timed('V1 top-200 (context vs all stickers)', 'V1, D, D+, final', 'inference', nq,
               lambda: {g: [[data[g]['names'][j] for j in t] for t in (T[g] @ data[g]['Pg'].T).topk(200, dim=1).indices.cpu().tolist()] for g in data})

    def v2_route():
        out = {}
        for g, d in data.items():
            out[g] = []
            for u in uf[g]:
                sc = rv.v2_scores(d['Pg'], [d['loc'][s] for s in u[:H] if s in d['loc']])
                out[g].append([] if sc is None else [d['names'][j] for j in sc.topk(200).indices.cpu().tolist()])
        return out
    v2t = timed('V2 top-200 (5 most-used stickers)', 'V2, D', 'inference', nq, v2_route)

    def v2k_route():
        out = {}
        for g, d in data.items():
            out[g] = []
            for (ht, hs), r in zip(hist[g], d['rows']):
                sc = pp.decay_scores(ht, hs, r['t'], s2['tau'])
                items = [s for s in sc if s in d['loc']]
                if not items:
                    out[g].append([]); continue
                w = torch.tensor([sc[s] for s in items], device='cuda', dtype=torch.float64)
                C = pp.kmeans(d['Pg'][[d['loc'][s] for s in items]], w, min(s2['k_max'], len(items)))
                v = (d['Pg'] @ C.T).max(1).values
                v[[d['loc'][s] for s in items]] = -9
                out[g].append([d['names'][j] for j in v.topk(200).indices.cpu().tolist()])
        return out
    v2k = timed('V2-k top-200 (k-means, k=3)', 'V2-k, D+, final', 'inference', nq, v2k_route)
    timed('D list assembly', 'D', 'inference', nq,
          lambda: {g: [pp.mixed_list(u[:50], pp_[:50], a, b, 100, h, v2, p) for u, pp_, a, b in zip(uf[g], pop[g], v1[g], v2t[g])] for g in data})
    dp = timed('D+ list assembly', 'D+, final', 'inference', nq,
               lambda: {g: [pp.mixed_list(hl, pp_, a, b, 100, s2['h'], s2['v2'], s2['p'])
                            for hl, pp_, a, b in zip(ap[g], pop[g], v1[g], v2k[g])] for g in data})
    # same D+ lists as the saved features' candidates
    meta = {(m['group'], m['message_id']): m['cands'] for m in json.load(open(rr.FEATS / 'rerank_meta_val.json', encoding='utf-8'))}
    checks['dplus_lists_equal'] = all(dp[g][k] == meta[(g, r['mid'])] for g in data for k, r in enumerate(data[g]['rows']))

    # reranker features (rebuilds D+ internally) and prediction; written to data/materials, compared with the saved ones
    saved_feats = rr.FEATS
    rr.FEATS = TMP
    try:
        timed('reranker features for val (includes its own D+ build)', 'final', 'inference', nq, lambda: rr.features('val'))
        Xn = rr.load('val')[0]
        Xs = np.load(saved_feats / 'rerank_feats_val.npz')['X']
        checks['val_features_max_abs_diff'] = float(np.abs(Xn - Xs).max())
        m = load_model()
        sc = timed('reranker predict (LightGBM)', 'final', 'inference', nq, lambda: m['model'].predict(Xs))
        # --- built in advance: training data and the model (fit again, compared, not saved over models/rerank)
        timed('reranker training features (rtrain, 2,791 questions)', 'final', 'build', 2791, lambda: rr.features('rtrain'))
        Xt, yt, qt, _ = rr.load('rtrain')
        Xt, yt, qt = rr.keep_answered(Xt, yt, qt)
        new = timed('LightGBM training (15 leaves, 100 trees)', 'final', 'build', 0, lambda: rr.Lgb(15, 100).fit(Xt, yt, qt))
        checks['retrained_vs_saved_val_pred_max_abs_diff'] = float(np.abs(new.predict(Xs) - sc).max())
        saved_tr = np.load(saved_feats / 'rerank_feats_rtrain.npz')['X']
        checks['rtrain_features_max_abs_diff'] = float(np.abs(np.load(TMP / 'rerank_feats_rtrain.npz')['X'] - saved_tr).max())
    finally:
        rr.FEATS = saved_feats
    checks['questions'] = nq
    pp.write_csv(OUT / 'cost.csv', rows)
    (OUT / 'cost_checks.json').write_text(json.dumps(checks, indent=1), encoding='utf-8')
    print(json.dumps(checks, indent=1))


def cost_summary():
    """Per method: build seconds and inference ms/question, summed from cost.csv (no new timing)."""
    c = {r['step']: r for r in csv.DictReader(open(OUT / 'cost.csv', encoding='utf-8'))}
    load, emb = 'load SigLIP 2 model', 'sticker image vectors (13,851 stickers)'
    hist, mp, uf, a, ap, apf = ('user history lookup', 'MostPop list (30-day counts)', 'UserFreq list (counts)',
                                'A list (top-50 history + popular)', 'A+ list (7-day decay)', 'A+ fill with popular')
    ctx, v1, v2, v2k = ('context encoding (zero-shot SigLIP 2, N=3)', 'V1 top-200 (context vs all stickers)',
                        'V2 top-200 (5 most-used stickers)', 'V2-k top-200 (k-means, k=3)')
    dasm, dpasm = 'D list assembly', 'D+ list assembly'
    feats, pred = 'reranker features for val (includes its own D+ build)', 'reranker predict (LightGBM)'
    rtf, lgbt = 'reranker training features (rtrain, 2,791 questions)', 'LightGBM training (15 leaves, 100 trees)'
    cpu = {hist, mp, uf, a, ap, apf, dasm, dpasm, pred, lgbt}  # no GPU work; their gpu_peak is only resident tensors
    nq, nrt = int(c[hist]['n']), int(c[rtf]['n'])
    # rtrain context vectors were read from the stage-0 cache, so the run did not time them: estimate at the val rate
    rt_ctx = float(c[ctx]['seconds']) / nq * nrt
    METHODS = {  # method: (build steps, inference steps, note)
        'Random': ([], [], 'analytic (K / pool size); nothing to build or run'),
        'MostPop': ([], [mp], ''),
        'UserFreq': ([], [hist, uf], ''),
        'A (ID only)': ([], [hist, mp, uf, a], ''),
        'V1': ([load, emb], [ctx, v1], ''),
        'V2': ([load, emb], [hist, uf, v2], 'inference GPU peak includes the resident SigLIP 2 weights (~2.1 GB); the route itself only needs the sticker vectors'),
        'D (last round)': ([load, emb], [hist, mp, uf, ctx, v1, v2, dasm], ''),
        'A+': ([], [hist, mp, ap, apf], ''),
        'D_A+': ([load, emb], [hist, mp, uf, ap, ctx, v1, v2, dasm], 'list assembly timed for D (same mixed_list call)'),
        'V2-k': ([load, emb], [hist, v2k], 'inference GPU peak includes the resident SigLIP 2 weights (~2.1 GB); the route itself only needs the sticker vectors'),
        'D+': ([load, emb], [hist, mp, ap, ctx, v1, v2k, dpasm], 'upper bound: the A+ and V2-k steps each compute the decay scores, '
               'rerank.dplus computes them once (about 0.2 ms/question counted twice)'),
        'final (D+ + LightGBM)': ([load, emb, rtf, lgbt], [ctx, feats, pred],
                                  f'build adds an estimated {rt_ctx:.2f} s for rtrain context vectors (val rate; read from cache in this run); '
                                  'the features step also rebuilds history, A+, V1, V2 (unused), V2-k and D+ and writes files, so inference is an upper bound'),
    }
    rows = []
    for m, (b, i, note) in METHODS.items():
        bsec = sum(float(c[s]['seconds']) for s in b) + (rt_ctx if m.startswith('final') else 0.0)
        gb = [float(c[s]['gpu_peak_gb']) for s in b if s not in cpu]
        gi = [float(c[s]['gpu_peak_gb']) for s in i if s not in cpu]
        rows.append(dict(method=m, build_seconds=round(bsec, 2), build_steps=' + '.join(b) or 'none',
                         inference_ms_per_question=round(1000 * sum(float(c[s]['seconds']) for s in i) / nq, 3),
                         inference_steps=' + '.join(i) or 'none',
                         build_gpu_peak_gb=max(gb) if gb else 0, inference_gpu_peak_gb=max(gi) if gi else 0, note=note))
    rows += [dict(method='S(alpha=4) and F(L1,lambda=0.1)', build_seconds='', build_steps='not timed separately',
                  inference_ms_per_question='', inference_steps='', build_gpu_peak_gb='', inference_gpu_peak_gb='',
                  note='only timed together with V2-k on test: 192.2 ms/question incl. L1 context encoding (analysis/personal/test_cost.csv); F also needs the L1 text encoder'),
             dict(method='LLM query rewriting (round 3 pilot, not in final system)', build_seconds='', build_steps='not re-timed',
                  inference_ms_per_question=780.0, inference_steps='Qwen3-4B generation only, batches of 16 (dm3_llm_query_plan.md stage 0)',
                  build_gpu_peak_gb='', inference_gpu_peak_gb=9.2, note='earlier measurement of the generation step only'),
             dict(method='V1 fine-tuning L1 (round 2, not in final system)', build_seconds='', build_steps='not timed',
                  inference_ms_per_question='', inference_steps='', build_gpu_peak_gb='', inference_gpu_peak_gb='',
                  note='training time was not recorded')]
    pp.write_csv(OUT / 'cost_by_method.csv', rows)


# ---------------------------------------------------------------- M4
def pipeline():
    """Pipeline figure (English, for the paper and slides) as SVG + 300-dpi PNG from one layout."""
    from PIL import Image, ImageDraw, ImageFont
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    s1, s2, s3 = cfg['stage1'], cfg['stage2'], cfg['stage3']
    leaves, trees = (int(x.split('=')[1]) for x in s3['params'].split(','))
    nf = {g: len(f) for g, f in rr.GROUPS_OF.items()}
    rmeta = json.load(open(rr.FEATS / 'rerank_meta_rtrain.json', encoding='utf-8'))
    n_fit = sum(m['r100_dplus'] <= 100 for m in rmeta)  # questions whose answer is in D+ (the rest have no positive)
    W, Hh = 1600, 770
    BLUE, GREEN, ORANGE, GRAY = '#dbe8f6', '#dcefdc', '#fbe5cc', '#eeeeee'
    boxes = {  # name: (x, y, w, h, fill, lines)
        'imgs': (40, 80, 300, 130, GRAY, ['Sticker images', '13,851 encoded;', 'pools 15: 9,178, 40: 4,912', 'animated: middle frame']),
        'enc': (400, 80, 330, 130, BLUE, ['SigLIP 2 image encoder', '(frozen) -> 1152-d vectors,', 'used by V2-k, V1', 'and the features']),
        'rq': (790, 80, 330, 130, GRAY, ['Reranker training questions', '2024-04-01 ~ 06-30', f'{len(rmeta):,} questions, {n_fit:,} with', 'the answer in D+ (used)']),
        'lgb': (1180, 80, 380, 130, ORANGE, ['LightGBM lambdarank', f'{leaves} leaves, {trees} trees', 'tuned on val (2024-07 ~ 09)']),
        'in': (40, 390, 250, 150, GRAY, ['Input at time t', 'user u, group g', "u's sends before t", f'last {pp.SIG_CFG["N"]} text messages']),
        'aplus': (360, 290, 330, 95, GREEN, ['A+ history', f'sum exp(-age / {s1["tau"]} days)']),
        'v2k': (360, 395, 330, 95, BLUE, [f'V2-k: k-means (k <= {s2["k_max"]})', "on u's sticker vectors,", 'nearest stickers u never sent']),
        'pop': (360, 500, 330, 95, GREEN, ['Popular in g', '30 days before t']),
        'v1': (360, 605, 330, 95, BLUE, ['V1: text -> image', 'SigLIP 2 text encoder', 'vs sticker vectors']),
        'mix': (770, 400, 300, 190, GREEN, ['D+ candidate list', f'history {s2["h"]} + V2-k {s2["v2"]}', f'+ popular {s2["p"]} in order,', 'dedupe, cut at 100,',
                                           'fill gaps with V1']),
        'feat': (1130, 410, 200, 170, ORANGE, [f'{sum(nf.values())} features', f'id {nf["id"]}, group {nf["group"]}', f'visual {nf["visual"]}, context {nf["ctx"]}',
                                              f'other {nf["other"]}']),
        'out': (1370, 430, 200, 130, GRAY, ['LightGBM score', '-> top-10', 'stickers for u']),
    }
    arrows = [('imgs', 'enc'), ('rq', 'lgb'), ('in', 'aplus'), ('in', 'v2k'), ('in', 'pop'), ('in', 'v1'),
              ('aplus', 'mix'), ('v2k', 'mix'), ('pop', 'mix'), ('v1', 'mix'), ('mix', 'feat'), ('feat', 'out')]
    dashed = [('lgb', 'out')]  # trained model is used at the scoring step
    lanes = [(20, 40, W - 40, 190, 'Built in advance (once)'), (20, 240, W - 40, 490, 'At each recommendation (per question)')]

    def anchor(a, b):
        ax, ay, aw, ah = boxes[a][:4]; bx, by, bw, bh = boxes[b][:4]
        if bx >= ax + aw:  # b to the right
            return (ax + aw, ay + ah / 2), (bx, by + bh / 2)
        return (ax + aw / 2, ay + ah), (bx + bw / 2, by)  # b below

    # SVG
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" viewBox="0 0 {W} {Hh}" font-family="Arial">',
           '<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>',
           f'<rect width="{W}" height="{Hh}" fill="white"/>']
    for x, y, w, h, t in lanes:
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#999" stroke-dasharray="8,6" rx="10"/>'
                   f'<text x="{x + 12}" y="{y + 28}" font-size="22" font-weight="bold" fill="#444">{t}</text>')
    for a, b in arrows + dashed:
        (x1, y1), (x2, y2) = anchor(a, b)
        da = ' stroke-dasharray="6,5"' if (a, b) in dashed else ''
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" stroke-width="2.5"{da} marker-end="url(#a)"/>')
    for x, y, w, h, fill, lines in boxes.values():
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="#333" stroke-width="2" rx="8"/>')
        y0 = y + h / 2 - (len(lines) - 1) * 14
        for i, t in enumerate(lines):
            wt = ' font-weight="bold"' if i == 0 else ''
            svg.append(f'<text x="{x + w / 2}" y="{y0 + i * 28 + 8}" font-size="{22 if i == 0 else 19}" text-anchor="middle"{wt}>{t}</text>')
    svg.append('</svg>')
    (REP / 'pipeline.svg').write_text('\n'.join(svg), encoding='utf-8')

    # PNG at 2x (1600 px wide -> 3200 px, ~300 dpi at 10.7 in)
    S = 2
    im = Image.new('RGB', (W * S, Hh * S), 'white'); dr = ImageDraw.Draw(im)
    f_b = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 22 * S); f_r = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 19 * S)

    def line(p1, p2, dash=False):
        (x1, y1), (x2, y2) = p1, p2
        L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
        if dash:
            for s in np.arange(0, L - 10, 11):
                e = min(s + 6, L - 10)
                dr.line([((x1 + ux * s) * S, (y1 + uy * s) * S), ((x1 + ux * e) * S, (y1 + uy * e) * S)], fill='#333', width=3 * S // 2 + 1)
        else:
            dr.line([(x1 * S, y1 * S), ((x2 - ux * 10) * S, (y2 - uy * 10) * S)], fill='#333', width=3 * S // 2 + 1)
        px, py = -uy, ux
        dr.polygon([(x2 * S, y2 * S), ((x2 - ux * 12 + px * 5) * S, (y2 - uy * 12 + py * 5) * S),
                    ((x2 - ux * 12 - px * 5) * S, (y2 - uy * 12 - py * 5) * S)], fill='#333')
    for x, y, w, h, t in lanes:
        dr.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=10 * S, outline='#999', width=2 * S)
        dr.text(((x + 12) * S, (y + 8) * S), t, font=f_b, fill='#444')
    for a, b in arrows:
        line(*anchor(a, b))
    for a, b in dashed:
        line(*anchor(a, b), dash=True)
    for x, y, w, h, fill, lines in boxes.values():
        dr.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=8 * S, fill=fill, outline='#333', width=2 * S)
        y0 = y + h / 2 - (len(lines) - 1) * 14
        for i, t in enumerate(lines):
            f = f_b if i == 0 else f_r
            tw = dr.textlength(t, font=f)
            dr.text(((x + w / 2) * S - tw / 2, (y0 + i * 28 - 12) * S), t, font=f, fill='black')
    im.save(REP / 'pipeline.png', dpi=(300, 300))
    print('wrote', REP / 'pipeline.svg', REP / 'pipeline.png')


# ---------------------------------------------------------------- shared for M5 / M6
def val_data(split='val'):
    import torch
    P = torch.from_numpy(np.load(pp.rv.EMB / f'{pp.SIG_TAG}_img.npy')).cuda()
    data = pp.load_split(split, P)
    for g, d in data.items():
        d['T'] = torch.from_numpy(np.load(pp.CACHE / f'ctx_siglip2_N{pp.SIG_CFG["N"]}_{split}_g{g}.npy')).cuda()
    return data


def seen_mask(G, r, names):
    """Pool stickers already sent in the group before question r (event order, as the answer categories)."""
    import torch
    q = G.idx[r['mid']]
    return torch.tensor([G.si[s][0] < q for s in names], device='cuda')


def thumbs(stickers, path, out, size=112, labels=None):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
    lab_h = 22 if labels else 0
    im = Image.new('RGB', (size * len(stickers), size + lab_h), 'white'); dr = ImageDraw.Draw(im)
    for i, s in enumerate(stickers):
        bg = Image.new('RGBA', (size, size), (235, 235, 235, 255))
        p = path.get(s)
        if p and p.exists():
            t = Image.open(p).convert('RGBA'); t.thumbnail((size - 6, size - 6))
            bg.alpha_composite(t, ((size - t.width) // 2, (size - t.height) // 2))
        im.paste(bg.convert('RGB'), (i * size, 0))
        dr.rectangle([i * size, 0, (i + 1) * size - 1, size - 1], outline='white', width=2)
        if labels:
            tw = dr.textlength(labels[i], font=font)
            dr.text((i * size + (size - tw) / 2, size + 2), labels[i], font=font, fill='black')
    im.save(out)


# ---------------------------------------------------------------- M5
def example():
    import random, torch
    import recall_vec as rv
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    s1, s2 = cfg['stage1'], cfg['stage2']
    data = val_data()
    pool = [(g, k) for g in pp.GROUPS for k, r in enumerate(data[g]['rows']) if len(r['hs']) >= 20]
    g, k = random.Random(0).choice(sorted(pool))
    d = data[g]; r = d['rows'][k]; Pg, loc, names = d['Pg'], d['loc'], d['names']
    index = list(csv.DictReader(open(rv.EMB / f'{pp.SIG_TAG}_img_index.csv', encoding='utf-8')))
    path = {x['sticker']: Path('data/u-sticker') / x['path'] for x in index}
    meta = json.load(open(rr.FEATS / 'rerank_meta_val.json', encoding='utf-8'))
    qi = next(i for i, m in enumerate(meta) if m['group'] == g and m['message_id'] == r['mid'])
    z = np.load(rr.FEATS / 'rerank_feats_val.npz')
    X, qid = z['X'], z['qid']
    Xq = X[qid == qi]
    cands = meta[qi]['cands']
    score = load_model()['model'].predict(Xq)
    order = np.argsort(-score, kind='stable')
    ctx = rv.context_lists(d['G'].msgs, [r['mid']], pp.SIG_CFG['N'])[0]
    # 1) one sticker after processing: its vector's nearest stickers in the group pool
    a = r['s']
    nn = (Pg @ Pg[loc[a]]).topk(6) if a in loc else None
    nn_list = [(names[j], round(float(v), 3)) for v, j in zip(nn.values.tolist(), nn.indices.tolist())] if nn is not None else []
    # 2) the user's history after processing (A+)
    sc = pp.decay_scores(r['ht'], r['hs'], r['t'], s1['tau'])
    cnt = Counter(r['hs']); last = {s: t for t, s in zip(r['ht'], r['hs'])}
    aplus = sorted(sc, key=lambda s: -sc[s])
    hist_tab = [dict(rank=i + 1, sticker=s, sends=cnt[s], days_since_last=round(pp.days(last[s], r['t']), 1), aplus=round(sc[s], 4),
                     count_rank=[x for x, _ in cnt.most_common()].index(s) + 1) for i, s in enumerate(aplus[:10])]
    # 3) interest centres (same call as rerank.dplus)
    items = [s for s in sc if s in loc]
    w = torch.tensor([sc[s] for s in items], device='cuda', dtype=torch.float64)
    Xh = Pg[[loc[s] for s in items]]
    C = pp.kmeans(Xh, w, min(s2['k_max'], len(items)))
    assign = (Xh @ C.T).argmax(1).tolist()
    excl = torch.zeros(len(names), dtype=torch.bool, device='cuda'); excl[[loc[s] for s in items]] = True
    clusters = []
    for c in range(C.shape[0]):
        mem = [s for s, a_ in zip(items, assign) if a_ == c]
        sims = (Pg @ C[c]); sims[excl] = -9
        clusters.append(dict(members=len(mem), weight=round(sum(sc[s] for s in mem), 4),
                             top_members=sorted(mem, key=lambda s: -sc[s])[:4],
                             nearest_unseen=[names[j] for j in sims.topk(4).indices.tolist()]))
    # 4) D+ list with routes, 5) features and final order
    route = {(1, 0, 0, 0): 'history', (0, 1, 0, 0): 'V2-k', (0, 0, 1, 0): 'popular', (0, 0, 0, 1): 'V1'}
    fi = [rr.NAMES.index(f) for f in ('from_hist', 'from_v2k', 'from_pop', 'from_v1')]
    routes = [route[tuple(int(v) for v in Xq[i, fi])] for i in range(len(cands))]
    show = [int(order[i]) for i in range(3)] + ([cands.index(a)] if a in cands and cands.index(a) not in order[:3] else [])
    feats = [dict(sticker=cands[i], dplus_rank=i + 1, final_rank=int(np.where(order == i)[0][0]) + 1, is_answer=cands[i] == a,
                  score=round(float(score[i]), 4), **{n: round(float(Xq[i, j]), 4) for j, n in enumerate(rr.NAMES)}) for i in show]
    # baselines after processing
    A = list(dict.fromkeys(r['hist'][:50] + r['pop']))[:100]
    mostpop = r['pop100']
    ex = dict(group=g, message_id=r['mid'], user=r['user'], t=r['t'], answer=a, category=r['cat'], new_to_user=int(r['new_user']),
              prior_sends=len(r['hs']), distinct_history=len(cnt), context=ctx, nearest=nn_list, history=hist_tab, clusters=clusters,
              dplus_top10=[dict(pos=i + 1, sticker=s, route=routes[i]) for i, s in enumerate(cands[:10])],
              final_top10=[cands[i] for i in order[:10]], features=feats, A_top10=A[:10], MostPop_top10=mostpop[:10],
              ranks=dict(A=pp.pos(A, a), MostPop=pp.pos(mostpop, a), Dplus=pp.pos(cands, a),
                         final=int(np.where(np.array(cands)[order] == a)[0][0]) + 1 if a in cands else pp.NONE))
    ex['ranks'] = {m: (None if v >= pp.NONE else v) for m, v in ex['ranks'].items()}  # None = not in that method's 100-item list
    rank_txt = lambda v: '不在前 100 名' if v is None else str(v)
    catname = {'new': '群組第一次出現', 'once': '群組出現過 1 次', 'common': '群組出現過 ≥ 2 次'}[r['cat']]
    (OUT / 'example.json').write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding='utf-8')
    thumbs([s for s, _ in nn_list], path, REP / 'example_nearest.png', labels=['answer'] + [f'{v:.2f}' for _, v in nn_list[1:]])
    thumbs([x['sticker'] for x in hist_tab], path, REP / 'example_history.png', labels=[f"{x['sends']}x, {x['aplus']:.2f}" for x in hist_tab])
    for c, cl in enumerate(clusters):
        thumbs(cl['top_members'] + cl['nearest_unseen'], path, REP / f'example_cluster{c + 1}.png',
               labels=['history'] * len(cl['top_members']) + ['new'] * len(cl['nearest_unseen']))
    thumbs(cands[:10], path, REP / 'example_dplus.png', labels=routes[:10])
    thumbs([cands[i] for i in order[:10]], path, REP / 'example_final.png', labels=['ANSWER' if cands[i] == a else f'D+ {i + 1}' for i in order[:10]])
    thumbs(A[:10], path, REP / 'example_A.png', labels=[str(cnt.get(s, 0)) + 'x' if s in cnt else 'pop' for s in A[:10]])
    thumbs(mostpop[:10], path, REP / 'example_mostpop.png', labels=[str(i + 1) for i in range(10)])
    md = ['# 處理後實例（val 一題）', '',
          f"> 由 `scripts/vec/materials.py example` 產生。從 val 中「使用者出題前傳過 ≥ 20 次」的 {len(pool)} 題用 `random.Random(0)` 抽 1 題。數字都在 `analysis/materials/example.json`。", '',
          f"- 群組 {g}，題目 `{r['mid'][:12]}`，時間 {r['t'][:16]}；答案 `{a}`（類別 {r['cat']} = 出題前{catname}，使用者{'沒' if r['new_user'] else ''}傳過）",
          f"- 使用者出題前傳過 {len(r['hs'])} 次、{len(cnt)} 張不同的貼圖",
          f"- 前 {pp.SIG_CFG['N']} 則文字訊息（V1 的輸入）：" + ' / '.join(f'`{t[:80]}`' for t in ctx),
          f"- 答案名次：A {rank_txt(ex['ranks']['A'])}、MostPop {rank_txt(ex['ranks']['MostPop'])}、D+ {rank_txt(ex['ranks']['Dplus'])}、"
          f"最終 {rank_txt(ex['ranks']['final'])}" + ('（答案出題前沒在群組出現過，對應 errors.md 的「群組第一次出現」類）' if r['cat'] == 'new' else ''), '',
          '## 1. 一張貼圖處理後：SigLIP 2 向量（1152 維）在群組候選池裡最像的貼圖', '',
          '第 1 張是答案本身，下方數字是 cosine 相似度。', '', '![nearest](example_nearest.png)', '',
          f'## 2. 使用者歷史處理後：A+ 分數（τ = {s1["tau"]} 天）前 10 名', '',
          '| A+ 名次 | 貼圖 | 傳過次數 | 依次數的名次 | 距上次使用（天） | A+ 分數 |', '|---|---|---|---|---|---|']
    md += [f"| {x['rank']} | `{x['sticker']}` | {x['sends']} | {x['count_rank']} | {x['days_since_last']} | {x['aplus']} |" for x in hist_tab]
    md += ['', '縮圖下方：傳過次數、A+ 分數。', '', '![history](example_history.png)', '',
           f'## 3. 興趣中心（V2-k，k ≤ {s2["k_max"]}，權重 = A+ 分數）', '',
           '每列左邊是這一群裡 A+ 分數最高的歷史貼圖，右邊是離這個中心最近、使用者沒傳過的貼圖（V2-k 推薦的來源）。', '']
    for c, cl in enumerate(clusters):
        md += [f"第 {c + 1} 群：{cl['members']} 張歷史貼圖，A+ 權重合計 {cl['weight']}", '', f'![cluster{c + 1}](example_cluster{c + 1}.png)', '']
    md += [f'## 4. D+ 候選清單前 10 名（共 100 張：依序串接歷史前 {s2["h"]}、V2-k 前 {s2["v2"]}、熱門前 {s2["p"]}，去重後截到 100，不足 100 再用 V1 補滿）', '',
           f'歷史有 {s2["h"]} 張以上時，V2-k 只剩 {100 - s2["h"]} 個名額，熱門只有在歷史和 V2-k 去重後不到 100 張時才進得來。這一題的 100 張來源：'
           + '、'.join(f'{k} {v}' for k, v in Counter(routes).items()) + '。', '',
           '縮圖下方是這張候選來自哪條路線。', '', '![dplus](example_dplus.png)', '',
           '## 5. 排序模型的輸入：24 個特徵（最終前 3 名' + ('和答案' if len(show) > 3 else '') + '）', '',
           '| 特徵 | ' + ' | '.join(f"`{f['sticker'][:14]}`{'（答案）' if f['is_answer'] else ''}" for f in feats) + ' |', '|---' * (1 + len(feats)) + '|']
    for n in ['dplus_rank', 'final_rank', 'score'] + rr.NAMES:
        md.append(f'| {n} | ' + ' | '.join(str(f[n]) for f in feats) + ' |')
    md += ['', '（dplus_rank、final_rank、score 不是特徵：前兩個是在 D+ 清單和最終排序的名次，score 是 LightGBM 輸出；特徵 dplus_pos = log(D+ 名次)。）', '',
           '## 6. 最終前 10 名（LightGBM 重排）', '', '![final](example_final.png)', '',
           '## 7. Baseline 處理後', '', '只用 ID（A）：使用者最常用的前 50 張（依次數），後面接 30 天熱門，去重後取 100 張。縮圖下方是傳過次數（pop = 來自熱門）。', '',
           '![A](example_A.png)', '', 'MostPop：群組出題日前 30 天最常出現的貼圖。', '', '![mostpop](example_mostpop.png)', '']
    (REP / 'example.md').write_text('\n'.join(md), encoding='utf-8')
    print('example', g, r['mid'][:12], ex['ranks'])


# ---------------------------------------------------------------- M6
def pool_check(split='val'):
    """Candidate pool = stickers already sent in the group before the question vs. the full pool."""
    import torch
    import recall_vec as rv
    cfg = json.loads(pp.CONFIG.read_text(encoding='utf-8'))
    s1, s2 = cfg['stage1'], cfg['stage2']
    N, H, h, v2, p = (pp.SIG_CFG[k] for k in ('N', 'H', 'h', 'v2', 'p'))
    data = val_data(split)
    res, sizes = [], []
    ranks = {mode: {g: {} for g in pp.GROUPS} for mode in ('full', 'seen')}
    allowed_n = {g: [] for g in pp.GROUPS}
    for g, d in data.items():
        rows, Pg, loc, names = d['rows'], d['Pg'], d['loc'], d['names']
        for mode in ('full', 'seen'):
            R = {m: ([], []) for m in ('V2', 'V2-k', 'D_mixed', 'D+')}
            for k, r in enumerate(rows):
                mask = seen_mask(d['G'], r, names) if mode == 'seen' else torch.ones(len(names), dtype=torch.bool, device='cuda')
                if mode == 'seen':
                    allowed_n[g].append(int(mask.sum()))
                ok_a = r['s'] in loc and bool(mask[loc[r['s']]])
                v1t = [names[j] for j in torch.where(mask, Pg @ d['T'][k], -1e9).topk(200).indices.cpu().tolist()]
                sc = rv.v2_scores(Pg, [loc[s] for s in r['hist'][:H] if s in loc])
                if sc is not None:
                    sc = torch.where(mask, sc, -1e9)
                v2t = [] if sc is None else [names[j] for j in sc.topk(200).indices.cpu().tolist()]
                x = rv.rank_of(sc, loc[r['s']]) if sc is not None and ok_a and r['s'] not in r['hist'][:H] else pp.NONE
                R['V2'][0].append(x); R['V2'][1].append(x)
                R['D_mixed'][0].append(pp.pos(pp.mixed_list(r['hist'], r['pop'], v1t, v2t, 10, h, v2, p), r['s']))
                R['D_mixed'][1].append(pp.pos(pp.mixed_list(r['hist'], r['pop'], v1t, v2t, 100, h, v2, p), r['s']))
                dsc = pp.decay_scores(r['ht'], r['hs'], r['t'], s1['tau'])
                items = [s for s in dsc if s in loc]
                vt, x = [], pp.NONE
                if items:
                    w = torch.tensor([dsc[s] for s in items], device='cuda', dtype=torch.float64)
                    v = (Pg @ pp.kmeans(Pg[[loc[s] for s in items]], w, min(s2['k_max'], len(items))).T).max(1).values
                    v[[loc[s] for s in items]] = -9
                    v = torch.where(mask, v, -1e9)
                    vt = [names[j] for j in v.topk(200).indices.cpu().tolist()]
                    if ok_a and r['s'] not in dsc:
                        x = rv.rank_of(v, loc[r['s']])
                R['V2-k'][0].append(x); R['V2-k'][1].append(x)
                hl = sorted(dsc, key=lambda s: -dsc[s])
                R['D+'][0].append(pp.pos(pp.mixed_list(hl, r['pop100'], v1t, vt, 10, s2['h'], s2['v2'], s2['p']), r['s']))
                R['D+'][1].append(pp.pos(pp.mixed_list(hl, r['pop100'], v1t, vt, 100, s2['h'], s2['v2'], s2['p']), r['s']))
            ranks[mode][g] = R
    # final: reranker on features rebuilt with the restricted candidates (written to data/materials), model not retrained
    m = load_model()
    saved_feats = rr.FEATS
    for mode in ('full', 'seen'):
        # own subfolder: keeps the M1 cost-check copies in data/materials untouched
        rr.FEATS = saved_feats if mode == 'full' else TMP / ('seenpool' if split == 'val' else f'seenpool_{split}')
        try:
            if mode == 'seen':
                rr.FEATS.mkdir(parents=True, exist_ok=True)
                rr.features(split, keep=seen_mask)
            X, y, qid, meta = rr.load(split)
        finally:
            rr.FEATS = saved_feats
        r_ = rr.ranks_from_scores(m['model'].predict(X), qid, y, meta)
        for g in pp.GROUPS:
            idx = {mm['message_id']: i for i, mm in enumerate(meta) if mm['group'] == g}
            fr = [int(r_[idx[r['mid']]]) for r in data[g]['rows']]
            ranks[mode][g]['final'] = (fr, fr)
            assert [meta[idx[r['mid']]]['r100_dplus'] for r in data[g]['rows']] == ranks[mode][g]['D+'][1]  # same D+ as above
    # metrics, with the full-pool row checked against the saved val results
    ref = {}
    if split == 'val':
        for f, key in (('baselines_val', 'method'), ('val_visual', 'method'), ('val_Dplus', 'method')):
            for x in csv.DictReader(open(pp.OUT / f'{f}.csv', encoding='utf-8')):
                ref[(x[key], int(x['group']), x['category'])] = x
        s3 = cfg['stage3']
        for x in csv.DictReader(open(pp.OUT / 'rerank_val.csv', encoding='utf-8')):
            if x['model'] == s3['model'] and x['params'] == s3['params']:
                ref[('final', int(x['group']), x['category'])] = x
        refname = {'V2': 'V2', 'V2-k': f"V2-k|{s2['k_max']}", 'D_mixed': 'D_mixed', 'D+': 'D+', 'final': 'final'}
    else:  # the single test run's results
        for x in csv.DictReader(open(pp.OUT / 'test_summary.csv', encoding='utf-8')):
            ref[(x['method'], int(x['group']), x['category'])] = x
        refname = {m: m for m in ('V2', 'V2-k', 'D_mixed', 'D+', 'final')}
    for g in pp.GROUPS:
        rows = data[g]['rows']
        for cat in ('all', 'new_to_user', 'answerable'):
            sel = [k for k, r in enumerate(rows) if cat == 'all' or (cat == 'new_to_user' and r['new_user']) or (cat == 'answerable' and r['cat'] != 'new')]
            for mode in ('full', 'seen'):
                for meth, (a10, a100) in ranks[mode][g].items():
                    v = np.mean([pp.metrics(a10[k], a100[k]) for k in sel], axis=0)
                    row = dict(group=g, pool=mode, method=meth, category=cat, n=len(sel),
                               **dict(zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), (round(float(t), 4) for t in v))))
                    if mode == 'full' and cat != 'answerable':
                        o = ref[(refname[meth], g, cat)]
                        assert all(abs(float(o[mt]) - row[mt]) < 1e-4 for mt in ('R@10', 'R@100', 'NDCG@10', 'MRR')), (row, dict(o))
                    res.append(row)
        sizes.append(dict(group=g, n=len(rows), full_pool=len(data[g]['names']), mean_seen_pool=round(float(np.mean(allowed_n[g])), 1),
                          min_seen_pool=min(allowed_n[g]), unanswerable=sum(r['cat'] == 'new' for r in rows),
                          random_seen_R10=round(float(np.mean([10 / n for n in allowed_n[g]])), 4),
                          random_seen_R100=round(float(np.mean([min(100, n) / n for n in allowed_n[g]])), 4)))
    pp.write_csv(OUT / f'pool_sensitivity_{split}.csv', res)
    pp.write_csv(OUT / f'pool_size_{split}.csv', sizes)
    if split == 'test':
        pool_test_boot(data, ranks)
    pool_report(split)


def pool_test_boot(data, ranks):
    """Per-question ranks on both pools and paired bootstrap CIs (same function and seed as personal_test.py)."""
    from personal_test import bootstrap
    base = {x['message_id']: x for x in csv.DictReader(open(pp.OUT / 'test_ranks_final.csv', encoding='utf-8'))}
    q = []
    for g in pp.GROUPS:
        for k, r in enumerate(data[g]['rows']):
            b = base[r['mid']]
            x = dict(group=g, message_id=r['mid'], user=r['user'], new_to_user=int(r['new_user']))
            src = {'A_id': (int(b['A_id_r10']), int(b['A_id_r100'])), 'A+': (int(b['A+_r10']), int(b['A+_r100']))}  # history + popular: pool-free
            for mode in ('full', 'seen'):
                for meth, (a10, a100) in ranks[mode][g].items():
                    src[f'{meth}_{mode}'] = (a10[k], a100[k])
            for name, (a10, a100) in src.items():
                x[f'{name}_r10'], x[f'{name}_r100'] = a10, a100
                for mt, v in zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), pp.metrics(a10, a100)):
                    x[f'{name}:{mt}'] = float(v)
            assert x['final_full_r10'] == int(b['final_r10']) and x['D+_full_r100'] == int(b['D+_r100'])  # same questions, same ranks
            q.append(x)
    pp.write_csv(OUT / 'pool_ranks_test.csv', [{k: v for k, v in x.items() if ':' not in k} for x in q])
    ref = {(int(x['group']), x['a'], x['b'], x['category'], x['metric']): x
           for x in csv.DictReader(open(pp.OUT / 'test_bootstrap.csv', encoding='utf-8'))}
    boot = []
    for g in pp.GROUPS:
        qg = [x for x in q if x['group'] == g]
        for a, b, cat, mt in (('final_full', 'A_id', 'all', 'R@10'), ('final_full', 'D+_full', 'all', 'R@10'),
                              ('final_seen', 'A_id', 'all', 'R@10'), ('final_seen', 'A_id', 'all', 'NDCG@10'),
                              ('final_seen', 'A+', 'all', 'R@10'), ('final_seen', 'A+', 'all', 'NDCG@10'),
                              ('final_seen', 'D+_seen', 'all', 'R@10'), ('D+_seen', 'D_mixed_seen', 'all', 'R@10'),
                              ('V2-k_seen', 'V2_seen', 'new_to_user', 'R@100')):
            diff, lo, hi = bootstrap(qg, a, b, mt, cat)
            boot.append(dict(group=g, a=a, b=b, category=cat, metric=mt, diff=round(diff, 4), ci_low=round(lo, 4),
                             ci_high=round(hi, 4), significant=int(lo > 0 or hi < 0)))
            if a.endswith('_full'):  # must reproduce the single test run's CI
                o = ref[(g, a[:-5], b[:-5] if b.endswith('_full') else b, cat, mt)]
                assert all(abs(float(o[c]) - boot[-1][c]) < 1e-4 for c in ('diff', 'ci_low', 'ci_high')), (boot[-1], dict(o))
    pp.write_csv(OUT / 'pool_bootstrap_test.csv', boot)


def pool_report(split='val'):
    """pool_sensitivity(_test).md from the csv files (no GPU)."""
    num = lambda x: {k: (float(v) if k in ('R@10', 'R@100', 'NDCG@10', 'MRR', 'mean_seen_pool', 'random_seen_R10', 'random_seen_R100')
                         else int(v) if k not in ('pool', 'method', 'category') else v) for k, v in x.items()}
    res = [num(x) for x in csv.DictReader(open(OUT / f'pool_sensitivity_{split}.csv', encoding='utf-8'))]
    sizes = [num(x) for x in csv.DictReader(open(OUT / f'pool_size_{split}.csv', encoding='utf-8'))]
    get = lambda g, pool, meth, cat: next(x for x in res if x['group'] == g and x['pool'] == pool and x['method'] == meth and x['category'] == cat)
    md = ['# 候選池敏感度（只在 val）', '',
          '> 由 `scripts/vec/materials.py pool` 產生，test 沒有用到。full = 原本的候選池（群組整段期間出現過、有圖片向量的貼圖）；'
          'seen = 只保留出題當下群組已經有人傳過的貼圖（事件順序）。排序模型沒有重新訓練，只用新的候選重算特徵後再預測。'
          'full 那一列和 `analysis/personal/` 的 val 數字逐一比對過（程式內 assert）。', ''] if split == 'val' else \
         ['# 候選池敏感度（test，評審後補跑一次）', '',
          '> 由 `scripts/vec/materials.py pool_test` 產生。設定、模型都是凍結的（configs/personal.json、models/rerank/reranker.pkl），'
          '沒有用這次結果選任何東西。full = 原本的候選池；seen = 只保留出題當下群組已經有人傳過的貼圖（事件順序）。'
          'full 那一列和 `analysis/personal/test_summary.csv`、`test_bootstrap.csv` 逐一比對過（程式內 assert）。'
          'A、A+、UserFreq、MostPop 的候選只來自使用者歷史和出題前一個月的熱門，兩種池結果相同。', '']
    for g in pp.GROUPS:
        ps = next(x for x in sizes if x['group'] == g)
        md += [f"## {g} 號（{ps['n']} 題；候選池 {ps['full_pool']} 張 → 平均 {ps['mean_seen_pool']} 張；答案是群組第一次出現、seen 規則下答不到的 {ps['unanswerable']} 題）", '',
               '| 方法 | 類別 | R@10 full → seen | R@100 full → seen | NDCG@10 full → seen | MRR full → seen |', '|---|---|---|---|---|---|']
        for meth in ('V2', 'V2-k', 'D_mixed', 'D+', 'final'):
            for cat in ('all', 'new_to_user', 'answerable'):
                f_ = next(x for x in res if x['group'] == g and x['pool'] == 'full' and x['method'] == meth and x['category'] == cat)
                s_ = next(x for x in res if x['group'] == g and x['pool'] == 'seen' and x['method'] == meth and x['category'] == cat)
                md.append(f'| {meth} | {cat}（{f_["n"]}） | ' + ' | '.join(f"{pct(f_[mt])} → {pct(s_[mt])}" for mt in ('R@10', 'R@100', 'NDCG@10', 'MRR')) + ' |')
        md.append('')
    md.append('類別：all = 全部題目；new_to_user = 使用者沒傳過的答案；answerable = 答案出題前在群組出現過，也就是 seen 規則下理論上答得到的題目'
              '（不是「答案在候選清單裡」）。')
    if split == 'test':
        md += ['', 'seen 池的 Random：' + '；'.join(f"{x['group']} 號 R@10 {pct(x['random_seen_R10'])}、R@100 {pct(x['random_seen_R100'])}" for x in sizes) + '。',
               '', '## Paired bootstrap（使用者層級，1,000 次，seed 0，和 personal_test.py 相同）', '',
               '| 群組 | 比較 | 類別 | 指標 | 差（百分點） | 95% CI |', '|---|---|---|---|---|---|']
        for x in csv.DictReader(open(OUT / 'pool_bootstrap_test.csv', encoding='utf-8')):
            md.append(f"| {x['group']} | {x['a']} vs. {x['b']} | {x['category']} | {x['metric']} | {100 * float(x['diff']):+.1f} | "
                      f"[{100 * float(x['ci_low']):.1f}, {100 * float(x['ci_high']):.1f}] |")
        (REP / 'pool_sensitivity_test.md').write_text('\n'.join(md), encoding='utf-8')
        print('wrote', REP / 'pool_sensitivity_test.md')
        return
    md += ['', '## 結論', '',
           '- 最終方法的 R@10：' + '；'.join(f"{g} 號 {pct(get(g, 'full', 'final', 'all')['R@10'])} → {pct(get(g, 'seen', 'final', 'all')['R@10'])}"
                                       f"（answerable {pct(get(g, 'full', 'final', 'answerable')['R@10'])} → {pct(get(g, 'seen', 'final', 'answerable')['R@10'])}）"
                                       for g in pp.GROUPS) + '。answerable 題目幾乎不變，整體的下降幾乎都來自 seen 規則下答不到的題目（答案在群組第一次出現）。',
           '- seen 池下 V2 / V2-k 在 answerable 的 R@100 略升，是因為候選池變小：題目之後才出現的貼圖不再佔名額。這不代表方法變好。']
    (REP / 'pool_sensitivity.md').write_text('\n'.join(md), encoding='utf-8')
    print('wrote', REP / 'pool_sensitivity.md')


def pool_test():
    if (OUT / 'pool_sensitivity_test.csv').exists():
        raise SystemExit('restricted-pool test already run once; refusing to run again')
    pool_check('test')


if __name__ == '__main__':
    {'importance': importance, 'errors': errors, 'cost': cost, 'cost_summary': cost_summary, 'pipeline': pipeline, 'example': example,
     'pool': pool_check, 'pool_report': pool_report, 'pool_test': pool_test}[sys.argv[1]]()
