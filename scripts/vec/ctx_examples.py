"""Stage 3 inspection for the contrastive V1 round (run after the single test run; reads no new labels for tuning).

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1): .venv/Scripts/python scripts/vec/ctx_examples.py 15 40
1. 10 random (seed 0) test questions per group that L1's V1 ranks <= 100: context, answer, L1 top-5 -> contact sheets
   reports/ctx_examples/g<g>.png and reports/ctx_examples.md.
2. Popularity check over all test questions: how often were the stickers in V1's top-100 used in the train period,
   L1 vs zero-shot SigLIP 2 (its own config: uncleaned context, N from configs/vec_recall_siglip2-*.json).
"""
import csv, json, random, sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import ctx_clean, encoders
from recall_vec import EMB, EXT, RAW, build_rows, contexts

ROOT, OUT, MD = Path('data/u-sticker'), Path('reports/ctx_examples'), Path('reports/ctx_examples.md')
L1 = json.loads(Path('configs/vec_recall_siglip2-ctx-L1.json').read_text(encoding='utf-8'))
ZS = json.loads(Path(f'configs/vec_recall_{encoders.Siglip2.tag}.json').read_text(encoding='utf-8'))
S = 112


def thumb(p):
    im = Image.open(p).convert('RGBA'); im.thumbnail((S, S))
    bg = Image.new('RGBA', (S, S), (225, 225, 225, 255))
    bg.alpha_composite(im, ((S - im.width) // 2, (S - im.height) // 2))
    return bg.convert('RGB')


def main(groups):
    OUT.mkdir(parents=True, exist_ok=True)
    enc = encoders.Siglip2CtxL1()
    index = list(csv.DictReader(open(EMB / f'{encoders.Siglip2.tag}_img_index.csv', encoding='utf-8')))
    P = torch.from_numpy(np.load(EMB / f'{encoders.Siglip2.tag}_img.npy')).cuda()
    path = {r['sticker']: ROOT / r['path'] for r in index}
    md = ['# 學過的 V1（L1）在 test 上命中的例子', '',
          '> 由 `scripts/vec/ctx_examples.py` 產生（test 只跑一次之後才做，不影響任何參數）。每群隨機抽 10 題 L1 的 V1 排名 ≤ 100 的題目（seed 0）。'
          '縮圖每列：第 1 張是答案，後 5 張是 L1 的前 5 名。', '']
    pop_rows = []
    for g in groups:
        msgs = json.loads((RAW / f'{int(g):02d}.json').read_text(encoding='utf-8'))
        rows, first_seen = build_rows(msgs, 'test')
        names = [r['sticker'] for r in index if r['sticker'] in first_seen]
        loc = {s: k for k, s in enumerate(names)}
        Pg = P[[int(r['row']) for r in index if r['sticker'] in first_seen]]
        mids = [r['mid'] for r in rows]
        ctx_l1 = contexts(msgs, mids, L1['N'], ctx_clean.keep_fn(g))
        with torch.no_grad():
            T1 = torch.cat([enc.encode_texts(ctx_l1[i:i + 64]) for i in range(0, len(rows), 64)])
            ctx_zs = contexts(msgs, mids, ZS['N'])
            T0 = torch.cat([encoders.Siglip2.encode_texts(enc, ctx_zs[i:i + 64]) for i in range(0, len(rows), 64)])
        S1, S0 = T1 @ Pg.T, T0 @ Pg.T
        # 1. examples
        ev = {e['message_id']: e for e in csv.DictReader(open(f'analysis/vector_recall/siglip2-ctx-L1/test_events_g{g}.csv', encoding='utf-8'))}
        hits = [k for k, r in enumerate(rows) if ev[str(r['mid'])]['v1_rank'] and int(ev[str(r['mid'])]['v1_rank']) <= 100]
        pick = sorted(random.Random(0).sample(hits, min(10, len(hits))))
        sheet = Image.new('RGB', (S * 6, (S + 20) * len(pick)), 'white'); d = ImageDraw.Draw(sheet)
        md += [f'## {g} 號（test 中 L1 的 V1 命中 {len(hits)} 題，抽 10 題）', '', f'![](ctx_examples/g{g}.png)', '']
        for i, k in enumerate(pick):
            r = rows[k]
            top5 = [names[j] for j in S1[k].topk(5).indices.tolist()]
            rank = int((S1[k] > S1[k, loc[r['s']]]).sum()) + 1
            assert rank == int(ev[str(r['mid'])]['v1_rank'])
            d.text((4, i * (S + 20) + 4), f'#{i + 1} rank {rank} ({r["cat"]})', fill='black')
            for j, n in enumerate([r['s']] + top5):
                sheet.paste(thumb(path[n]), (j * S, i * (S + 20) + 20))
            md += [f'{i + 1}. 類別 {r["cat"]}，L1 排名 {rank}，答案 `{r["s"]}`，答案在前 5 名：{"是" if r["s"] in top5 else "否"}',
                   f'   - 清理後前文：`{ctx_l1[k][:300]}`'.replace('\n', ' ')]
        sheet.save(OUT / f'g{g}.png')
        md.append('')
        # 2. popularity of the top-100 candidates
        train_use = Counter(m['sticker'].split('/')[-1] for m in msgs if m.get('from_id') and isinstance(m.get('sticker'), str)
                            and m['sticker'].lower().endswith(EXT) and m['datetime'] < ctx_clean.TRAIN_END)
        use = torch.tensor([train_use.get(s, 0) for s in names], dtype=torch.float32).cuda()
        for name, Sc in (('上一輪 SigLIP 2（零樣本）', S0), ('L1', S1)):
            top = Sc.topk(100, dim=1).indices
            u = use[top]
            pop_rows.append((g, name, float(u.mean()), float(u.median()), float((u == 0).float().mean()),
                             len(torch.unique(top))))
    md += ['## V1 前 100 名的貼圖有多熱門（test 全部題目）', '',
           '「train 期使用次數」是該貼圖在 2024-07-01 以前被傳過幾次。「不同貼圖數」是所有題目的前 100 名合起來共有幾張不同的貼圖，越少代表不管對話是什麼，都推同一批貼圖。', '',
           '| 群組 | 版本 | 平均使用次數 | 中位數 | train 期沒用過的比例 | 不同貼圖數 |', '|---|---|---|---|---|---|']
    md += [f'| {g} | {n} | {a:.1f} | {m:.0f} | {z:.1%} | {c:,} |' for g, n, a, m, z, c in pop_rows]
    MD.write_text('\n'.join(md) + '\n', encoding='utf-8')
    for x in pop_rows:
        print(x)


if __name__ == '__main__':
    main(sys.argv[1:])
