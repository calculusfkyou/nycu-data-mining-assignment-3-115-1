"""Stages 3/4: first-layer recall with ID routes and CLIP vector routes.

Usage (from work3/, with HF_HOME=models HF_HUB_OFFLINE=1):
  val (tunes, writes config):  .venv/Scripts/python scripts/vec/recall_vec.py val  15 40 [--model clip|siglip2|qwen3vl|qwen3vl-mf]
  test (once, reads config):   .venv/Scripts/python scripts/vec/recall_vec.py test 15 40 [--model ...]
CLIP (default) keeps the original paths; other models write to analysis/vector_recall/<tag>/ and
configs/vec_recall_<tag>.json.

Events, sampling (20 per user, seed 0) and the ID routes follow scripts/recall_stats.py exactly,
so method A must reproduce its numbers. Answer category is based on how often the sticker was
used in the group before t: new (0), once (1), common (>=2).
Methods: A = ID only (history then 30-day popularity), V1 = context text -> image,
V2 = images most similar to the user's history (history items themselves excluded),
D = mixed (history + V2 + popularity quotas, the rest filled by V1).
"""
import bisect, csv, json, random, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ctx_clean, encoders

TRAIN_END, VAL_END = '2024-07-01', '2024-10-01'  # split A
RTRAIN_START = '2024-04-01'
EXT = ('.png', '.webm', '.gif')
KS = (10, 50, 100, 200)
RAW, EMB = Path('data/u-sticker/raw'), Path('embeddings')
TAG, OUT, CONFIG = encoders.Clip.tag, Path('analysis/vector_recall'), Path('configs/vec_recall.json')  # set in main
GRID = dict(N=(3, 5, 10), H=(3, 5, 10, 30), h=(10, 20, 30, 40, 50), v2=(0, 10, 20, 30, 40, 50, 60), p=(0, 5, 10))


def top(counter, k):
    return [s for s, _ in counter.most_common(k)]


def build_rows(msgs, split):
    """Replicates recall_stats.py; returns the capped (20 per user) rows of the split."""
    # rtrain: last 3 months of train, questions for training the personal reranker (dm3_personal_plan.md)
    start, end = {'rtrain': (RTRAIN_START, TRAIN_END), 'val': (TRAIN_END, VAL_END), 'test': (VAL_END, '9999')}[split]
    ev = sorted((m['datetime'], m['from_id'], m['sticker'].split('/')[-1], m['message_id']) for m in msgs
                if m.get('from_id') and isinstance(m.get('sticker'), str) and m['sticker'].lower().endswith(EXT))
    user_hist, group, recent, day, pop_30, rows = defaultdict(Counter), Counter(), [], None, [], []
    for t, u, s, mid in ev:
        if t >= end:
            break  # val mode never reads past VAL_END
        if t >= start:
            if t[:10] != day:  # popularity from events before this day
                day = t[:10]
                cutoff = f'{int(day[:4]) - (day[5:7] == "01")}-{(int(day[5:7]) - 2) % 12 + 1:02d}{day[7:]}'
                pop_30 = top(Counter(x for d, x in recent if d >= cutoff), 50)
            rows.append(dict(user=u, mid=mid, s=s, t=t, n_before=group[s], new_user=s not in user_hist[u],
                             hist=top(user_hist[u], 50), pop=pop_30))
        user_hist[u][s] += 1; group[s] += 1; recent.append((t[:10], s))
    random.seed(0)
    per_user = defaultdict(list)
    for r in rows:
        per_user[r['user']].append(r)
    capped = [r for rs in per_user.values() for r in random.sample(rs, min(20, len(rs)))]
    for r in capped:
        r['cat'] = 'new' if r['n_before'] == 0 else 'once' if r['n_before'] == 1 else 'common'
    first_seen = {}
    for t, _, s, _ in ev:
        first_seen.setdefault(s, t)
    return capped, first_seen


def context_lists(msgs, mids, n, keep=None):
    """Previous n text messages (within 50 messages) before each sticker message, oldest first.
    keep: optional filter on the message dict (ctx_clean.keep_fn); dropped messages still count toward the 50."""
    order = sorted(msgs, key=lambda m: m.get('datetime') or '')
    pos = {m['message_id']: i for i, m in enumerate(order)}
    out = []
    for mid in mids:
        i, txt = pos[mid], []
        for j in range(i - 1, max(-1, i - 51), -1):
            t = order[j].get('text')
            if isinstance(t, str) and t.strip() and (keep is None or keep(order[j])):
                txt.append(t.strip())
                if len(txt) == n:
                    break
        out.append(txt[::-1])
    return out


def contexts(msgs, mids, n, keep=None):
    return [' '.join(t) for t in context_lists(msgs, mids, n, keep)]


def encode_text(enc, texts, bs=64):
    return torch.cat([enc.encode_texts(texts[i:i + bs]) for i in range(0, len(texts), bs)])


def rank_of(scores, a):
    """1-based rank of index a in a score vector (counts strictly greater scores, so ties are optimistic: the answer goes ahead of equal scores)."""
    return int((scores > scores[a]).sum().item()) + 1


def v2_scores(P, hist_idx):
    if not hist_idx:
        return None
    sc = (P[hist_idx] @ P.T).max(0).values
    sc[hist_idx] = -9
    return sc


def mixed(r, v1_top, v2_top, K, h, v2, p):
    f = K / 100
    cand = list(dict.fromkeys(r['hist'][:round(h * f)] + v2_top[:round(v2 * f)] + r['pop'][:round(p * f)]))[:K]
    seen = set(cand)
    for s in v1_top:
        if len(cand) >= K:
            break
        if s not in seen:
            cand.append(s); seen.add(s)
    return r['s'] in seen


def evaluate(g, split, enc, P, pool, cfg_grid):
    msgs = json.loads((RAW / f'{int(g):02d}.json').read_text(encoding='utf-8'))
    rows, group_stickers = build_rows(msgs, split)  # group_stickers: sticker -> first time used
    pool_ids = [i for s, i in pool.items() if s in group_stickers]  # candidate pool B: this group's stickers with an image
    Pg = P[pool_ids]
    names = [s for s, i in pool.items() if s in group_stickers]
    loc = {s: k for k, s in enumerate(names)}
    in_pool = [r['s'] in loc for r in rows]
    res = {}
    keep = ctx_clean.keep_fn(g) if getattr(enc, 'clean', False) else None  # *-ctx-* models clean the context
    # near-duplicate check: max similarity of each answer to other stickers first used in the group before t
    order = sorted(range(len(names)), key=lambda j: group_stickers[names[j]])
    pos_in_order = {j: p for p, j in enumerate(order)}
    times = [group_stickers[names[j]] for j in order]
    Po = Pg[order]
    res['nn_prev'] = []
    for k, r in enumerate(rows):
        n_prev = bisect.bisect_left(times, r['t'])
        if not in_pool[k] or n_prev == 0:
            res['nn_prev'].append(None); continue
        sims = Po[:n_prev] @ Pg[loc[r['s']]]
        p = pos_in_order[loc[r['s']]]
        if p < n_prev:  # the answer itself was used before t; compare with other stickers only
            sims[p] = -9
        res['nn_prev'].append(float(sims.max()))
    # V1 for each context length
    for n in cfg_grid['N']:
        T = encode_text(enc, contexts(msgs, [r['mid'] for r in rows], n, keep))
        S = T @ Pg.T
        ranks = [rank_of(S[k], loc[r['s']]) if in_pool[k] else 10 ** 9 for k, r in enumerate(rows)]
        tops = S.topk(min(200, len(names)), dim=1).indices.cpu().tolist()
        res[('V1', n)] = (ranks, [[names[j] for j in t] for t in tops])
    # V2 for each history depth
    for H in cfg_grid['H']:
        ranks, tops = [], []
        for k, r in enumerate(rows):
            sc = v2_scores(Pg, [loc[s] for s in r['hist'][:H] if s in loc])
            if sc is None:
                ranks.append(10 ** 9); tops.append([]); continue
            ranks.append(rank_of(sc, loc[r['s']]) if in_pool[k] and r['s'] not in r['hist'][:H] else 10 ** 9)
            tops.append([names[j] for j in sc.topk(min(200, len(names))).indices.cpu().tolist()])
        res[('V2', H)] = (ranks, tops)
    return rows, len(names), in_pool, res


def recall(hits, rows, cat):
    sel = [h for h, r in zip(hits, rows) if cat == 'all' or r['cat'] == cat]
    return (sum(sel) / len(sel) if sel else float('nan')), len(sel)


def table(split, g, rows, pool_n, res, cfg):
    out = []
    v1r, v1t = res[('V1', cfg['N'])]
    v2r, v2t = res[('V2', cfg['H'])]
    for K in KS:
        methods = {
            'A_id': [r['s'] in list(dict.fromkeys(r['hist'][:K] + r['pop']))[:K] for r in rows],
            'B_v1': [x <= K for x in v1r],
            'C_v2': [x <= K for x in v2r],
            'D_mixed': [mixed(r, v1t[k], v2t[k], K, cfg['h'], cfg['v2'], cfg['p']) for k, r in enumerate(rows)],
        }
        for m, hits in methods.items():
            for cat in ('all', 'new', 'once', 'common'):
                rc, n = recall(hits, rows, cat)
                out.append(dict(split=split, group=g, method=m, category=cat, K=K, n=n, recall=round(rc, 4),
                                random_baseline=round(min(1, K / pool_n), 4)))
    # reproduction check for acceptance 3-1: rolling history only, @30
    out.append(dict(split=split, group=g, method='check_hist_only', category='all', K=30, n=len(rows),
                    recall=round(sum(r['s'] in r['hist'][:30] for r in rows) / len(rows), 4), random_baseline=''))
    return out


def write_events(split, g, rows, in_pool, res, cfg):
    v1r, v2r = res[('V1', cfg['N'])][0], res[('V2', cfg['H'])][0]
    with open(OUT / f'{split}_events_g{g}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['message_id', 'user', 'sticker', 'category', 'n_before', 'new_to_user', 'in_pool',
                    'hist_rank', 'v1_rank', 'v2_rank', 'nn_prev_sim'])
        for k, r in enumerate(rows):
            hr = r['hist'].index(r['s']) + 1 if r['s'] in r['hist'] else ''
            w.writerow([r['mid'], r['user'], r['s'], r['cat'], r['n_before'], int(r['new_user']), int(in_pool[k]), hr,
                        v1r[k] if v1r[k] < 10 ** 9 else '', v2r[k] if v2r[k] < 10 ** 9 else '',
                        '' if res['nn_prev'][k] is None else round(res['nn_prev'][k], 4)])


def tune(results):
    """Pick N, H, then quotas on val Recall@100 averaged over groups."""
    log = []
    avg = lambda f: np.mean([f(rows, res) for rows, res in results.values()])
    N = max(GRID['N'], key=lambda n: avg(lambda rows, res: np.mean([x <= 100 for x in res[('V1', n)][0]])))
    H = max(GRID['H'], key=lambda h: avg(lambda rows, res: np.mean([x <= 100 for x in res[('V2', h)][0]])))
    for n in GRID['N']:
        log.append(dict(param='N', value=n, recall100=avg(lambda rows, res: np.mean([x <= 100 for x in res[('V1', n)][0]]))))
    for h in GRID['H']:
        log.append(dict(param='H', value=h, recall100=avg(lambda rows, res: np.mean([x <= 100 for x in res[('V2', h)][0]]))))
    best, best_q = -1, None
    for h in GRID['h']:
        for v2 in GRID['v2']:
            for p in GRID['p']:
                sc = avg(lambda rows, res: np.mean([mixed(r, res[('V1', N)][1][k], res[('V2', H)][1][k], 100, h, v2, p)
                                                    for k, r in enumerate(rows)]))
                log.append(dict(param=f'h={h},v2={v2},p={p}', value='', recall100=sc))
                if sc > best:
                    best, best_q = sc, (h, v2, p)
    return dict(model=TAG, N=N, H=H, h=best_q[0], v2=best_q[1], p=best_q[2], tuned_on='val',
                tuned_at=datetime.now().isoformat(timespec='seconds')), log


def main():
    global TAG, OUT, CONFIG
    args = sys.argv[1:]
    key = 'clip'
    if '--model' in args:
        k = args.index('--model'); key = args[k + 1]; del args[k:k + 2]
    split, groups = args[0], args[1:]
    TAG = encoders.ENCODERS[key].tag
    if key != 'clip':
        OUT, CONFIG = Path('analysis/vector_recall') / TAG, Path(f'configs/vec_recall_{TAG}.json')
    assert split in ('val', 'test')
    OUT.mkdir(parents=True, exist_ok=True)
    if split == 'test':
        if (OUT / 'test_summary.csv').exists():
            raise SystemExit('test already run once; refusing to run again')
        cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
        grid = dict(N=(cfg['N'],), H=(cfg['H'],))
    else:
        grid = GRID
    img = getattr(encoders.ENCODERS[key], 'img_tag', TAG)  # *-ctx-* models reuse SigLIP 2's image vectors
    P = torch.from_numpy(np.load(EMB / f'{img}_img.npy')).cuda()
    pool = {r['sticker']: int(r['row']) for r in csv.DictReader(open(EMB / f'{img}_img_index.csv', encoding='utf-8'))}
    enc = encoders.get(key)
    results, meta = {}, {}
    for g in groups:
        rows, pool_n, in_pool, res = evaluate(g, split, enc, P, pool, grid)
        results[g] = (rows, res); meta[g] = (pool_n, in_pool)
        print(f'group {g} {split}: {len(rows)} capped events, pool {pool_n}, answer in pool {np.mean(in_pool):.1%}', flush=True)
    if split == 'val':
        cfg, log = tune(results)
        CONFIG.parent.mkdir(exist_ok=True)
        CONFIG.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        with open(OUT / 'val_tuning.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['param', 'value', 'recall100']); w.writeheader(); w.writerows(log)
        print('config:', cfg)
    summary = []
    for g, (rows, res) in results.items():
        summary += table(split, g, rows, meta[g][0], res, cfg)
        write_events(split, g, rows, meta[g][1], res, cfg)
    with open(OUT / f'{split}_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    if split == 'test':
        (OUT / 'test_run.log').write_text(f'test run at {datetime.now().isoformat(timespec="seconds")} with {cfg}\n',
                                          encoding='utf-8')
    print('done', split)


if __name__ == '__main__':
    main()
