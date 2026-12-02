"""Stage 1 of the V1-LLM round: pilot on 300 val questions per group.

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1):
  .venv/Scripts/python scripts/vec/llm_pilot.py run p1          # generate (cached) + score one prompt version
  .venv/Scripts/python scripts/vec/llm_pilot.py report p1 max   # 20 examples with thumbnails for the chosen setting
Questions: recall_vec.build_rows(msgs, 'val') (20 per user, seed 0), then random.Random(0).sample(rows, 300) per group.
Scoring: each description is encoded by the SigLIP 2 text encoder and compared with the SigLIP 2 image vectors of
candidate pool B (same as recall_vec). Merge over the 5 descriptions by max score, or by the normalised mean vector.
Rank = 1 + #candidates scoring strictly higher than the answer. Zero-shot V1 and L1 ranks for the same questions are
read from the earlier val_events csvs.
"""
import csv, json, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import ctx_clean, encoders, llm_query
from recall_vec import EMB, RAW, build_rows, context_lists

GROUPS, NPILOT, NCTX = (15, 40), 300, 10
OUT = Path('analysis/llm_query')
CATS = ('all', 'new', 'once', 'common')
PREV = {'zero-shot V1': 'analysis/vector_recall/siglip2-so400m-patch14-384', 'L1': 'analysis/vector_recall/siglip2-ctx-L1'}


def pilot_items():
    index = [r for r in csv.DictReader(open(EMB / f'{encoders.Siglip2.tag}_img_index.csv', encoding='utf-8'))]
    items, pools = [], {}
    for g in GROUPS:
        msgs = json.loads((RAW / f'{g:02d}.json').read_text(encoding='utf-8'))
        rows, first_seen = build_rows(msgs, 'val')
        pick = sorted(random.Random(0).sample(rows, NPILOT), key=lambda r: (r['t'], r['mid']))
        ctx = context_lists(msgs, [r['mid'] for r in pick], NCTX, ctx_clean.keep_fn(g))
        for r, c in zip(pick, ctx):
            items.append(dict(key=f"val/{g}/{r['mid']}", split='val', group=g, message_id=r['mid'], t=r['t'], ctx=c,
                              answer=r['s'], cat=r['cat'], hist=r['hist']))
        names = [x['sticker'] for x in index if x['sticker'] in first_seen]
        pools[g] = (names, [int(x['row']) for x in index if x['sticker'] in first_seen])
    return items, pools, {x['sticker']: x['path'] for x in index}


def descs_of(rec, version):
    if not rec['descs']:
        return [' '.join(rec['ctx'])]  # parse failure -> fall back to the context
    t = llm_query.PROMPTS[version].get('template', '{}')
    return [t.format(d) for d in rec['descs']]


def score(items, recs, pools, enc, P, version):
    """-> {agg: {key: (rank, top5 names)}}"""
    out = {'max': {}, 'mean': {}}
    for g in GROUPS:
        names, rows = pools[g]
        Pg = P[rows]
        loc = {s: k for k, s in enumerate(names)}
        for it in [i for i in items if i['group'] == g]:
            D = enc.encode_texts(descs_of(recs[it['key']], version))  # (<=5, d), normalised
            for agg, s in (('max', (D @ Pg.T).max(0).values), ('mean', F.normalize(D.mean(0), dim=-1) @ Pg.T)):
                a = loc.get(it['answer'])
                rank = int((s > s[a]).sum()) + 1 if a is not None else 10 ** 9
                out[agg][it['key']] = (rank, [names[j] for j in s.topk(5).indices.tolist()])
    return out


def prev_ranks():
    r = {}
    for name, d in PREV.items():
        for g in GROUPS:
            for e in csv.DictReader(open(f'{d}/val_events_g{g}.csv', encoding='utf-8')):
                r[(name, f"val/{g}/{e['message_id']}")] = int(e['v1_rank']) if e['v1_rank'] else 10 ** 9
    return r


def run(version):
    items, pools, _ = pilot_items()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'pilot_questions.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['key', 'group', 'message_id', 't', 'category', 'answer'])
        for it in items:
            w.writerow([it['key'], it['group'], it['message_id'], it['t'], it['cat'], it['answer']])
    recs = llm_query.generate(items, version)
    enc = encoders.get('siglip2')
    P = torch.from_numpy(np.load(EMB / f'{encoders.Siglip2.tag}_img.npy')).cuda()
    with torch.no_grad():
        sc = score(items, recs, pools, enc, P, version)
    prev = prev_ranks()
    methods = {f'{version}-{agg}': {k: v[0] for k, v in sc[agg].items()} for agg in sc}
    methods.update({n: {it['key']: prev[(n, it['key'])] for it in items} for n in PREV})
    summary = []
    for m, ranks in methods.items():
        for g in GROUPS:
            for cat in CATS:
                sel = [it for it in items if it['group'] == g and (cat == 'all' or it['cat'] == cat)]
                hits = sum(ranks[it['key']] <= 100 for it in sel)
                summary.append(dict(method=m, group=g, category=cat, n=len(sel), hits=hits,
                                    recall100=round(hits / len(sel), 4) if sel else '',
                                    random=round(100 / len(pools[g][0]), 4)))
    f = OUT / 'pilot_summary.csv'
    old = [r for r in csv.DictReader(open(f, encoding='utf-8'))] if f.exists() else []
    old = [r for r in old if r['method'] not in methods]
    with open(f, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(old + summary)
    with open(OUT / f'pilot_ranks_{version}.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['key', 'group', 'category', 'answer', 'rank_max', 'rank_mean', 'parse'])
        for it in items:
            w.writerow([it['key'], it['group'], it['cat'], it['answer'], sc['max'][it['key']][0],
                        sc['mean'][it['key']][0], recs[it['key']]['parse']])
    fails = sum(recs[it['key']]['parse'] == 'failed' for it in items)
    print(f'{version}: parse failed {fails}/{len(items)}; lines-fallback',
          sum(recs[it['key']]['parse'] == 'lines' for it in items))
    for r in summary:
        if r['category'] in ('all', 'new'):
            print(r)


def report(version, agg):
    """20 examples (10 per group, seed 0) for the chosen setting: contact sheets + markdown fragment."""
    items, pools, path = pilot_items()
    recs = llm_query.load_cache(version)
    enc = encoders.get('siglip2')
    P = torch.from_numpy(np.load(EMB / f'{encoders.Siglip2.tag}_img.npy')).cuda()
    S = 112
    md = []
    for g in GROUPS:
        sel = sorted(random.Random(0).sample([i for i in items if i['group'] == g], 10), key=lambda i: i['t'])
        with torch.no_grad():
            sc = score(sel, recs, pools, enc, P, version)[agg]
        sheet = Image.new('RGB', (S * 6, (S + 20) * len(sel)), 'white'); d = ImageDraw.Draw(sheet)
        md += [f'### {g} 號', '', f'![](llm_query_pilot/g{g}.png)', '']
        for i, it in enumerate(sel):
            rank, top5 = sc[it['key']]
            d.text((4, i * (S + 20) + 4), f'#{i + 1} rank {rank if rank < 10 ** 9 else "-"} ({it["cat"]})', fill='black')
            for j, n in enumerate([it['answer']] + top5):
                if n in path:
                    im = Image.open('data/u-sticker/' + path[n]).convert('RGBA'); im.thumbnail((S, S))
                    bg = Image.new('RGBA', (S, S), (225, 225, 225, 255))
                    bg.alpha_composite(im, ((S - im.width) // 2, (S - im.height) // 2))
                    sheet.paste(bg.convert('RGB'), (j * S, i * (S + 20) + 20))
            rec = recs[it['key']]
            md += [f'{i + 1}. 類別 {it["cat"]}，排名 {rank if rank < 10 ** 9 else "（答案不在候選池）"}，答案 `{it["answer"]}`',
                   f'   - 前文：`{" ‖ ".join(it["ctx"])[:400]}`'.replace('\n', ' '),
                   f'   - LLM 推測的反應：{_reaction(rec["raw"])}',
                   '   - LLM 描述：' + '；'.join(f'"{x}"' for x in rec['descs'])]
        Path('reports/llm_query_pilot').mkdir(parents=True, exist_ok=True)
        sheet.save(f'reports/llm_query_pilot/g{g}.png')
        md.append('')
    (OUT / f'pilot_examples_{version}_{agg}.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('written', OUT / f'pilot_examples_{version}_{agg}.md')


def _reaction(raw):
    try:
        return json.loads(raw[raw.index('{'):raw.rindex('}') + 1]).get('reaction', '')
    except (ValueError, json.JSONDecodeError, AttributeError):
        return '（無法解析）'


def rerank(version, agg):
    """Extra diagnostic: among the user's own top-50 history stickers, does the LLM description rank the answer
    higher than plain usage frequency? Only questions whose answer is in that history list (with an image)."""
    items, pools, _ = pilot_items()
    recs = llm_query.load_cache(version)
    enc = encoders.get('siglip2')
    P = torch.from_numpy(np.load(EMB / f'{encoders.Siglip2.tag}_img.npy')).cuda()
    rows = []
    for g in GROUPS:
        names, prow = pools[g]
        row_of = dict(zip(names, prow))
        for it in [i for i in items if i['group'] == g]:
            hist = [s for s in it['hist'] if s in row_of]
            if it['answer'] not in hist or len(hist) < 2:
                continue
            with torch.no_grad():
                D = enc.encode_texts(descs_of(recs[it['key']], version))
                H = P[[row_of[s] for s in hist]]
                sc = (D @ H.T).max(0).values if agg == 'max' else F.normalize(D.mean(0), dim=-1) @ H.T
            a = hist.index(it['answer'])
            rows.append(dict(group=g, n_hist=len(hist), freq_rank=a + 1, llm_rank=int((sc > sc[a]).sum()) + 1,
                             random_rank=(len(hist) + 1) / 2))
    import pandas as pd
    d = pd.DataFrame(rows)
    out = []
    for g, x in list(d.groupby('group')) + [('all', d)]:
        out.append(dict(group=g, n=len(x), mean_hist=round(x.n_hist.mean(), 1),
                        **{f'{m}_hit5': round((x[f'{m}_rank'] <= 5).mean(), 3) for m in ('freq', 'llm')},
                        random_hit5=round((5 / x.n_hist).clip(upper=1).mean(), 3),
                        **{f'{m}_mean_rank': round(x[f'{m}_rank'].mean(), 1) for m in ('freq', 'llm', 'random')}))
    pd.DataFrame(out).to_csv(OUT / f'pilot_rerank_{version}_{agg}.csv', index=False)
    print(pd.DataFrame(out).to_string())


if __name__ == '__main__':
    cmd = sys.argv[1]
    {'run': lambda: run(sys.argv[2]), 'report': lambda: report(sys.argv[2], sys.argv[3]),
     'rerank': lambda: rerank(sys.argv[2], sys.argv[3])}[cmd]()
