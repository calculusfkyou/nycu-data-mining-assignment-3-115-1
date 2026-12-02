"""Stage 2 checks on the image vectors: near-duplicate analysis and contact sheets for eyeballing.

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1):
  .venv/Scripts/python scripts/vec/stage2_analysis.py 15 40 [--model clip|siglip2|qwen3vl|qwen3vl-mf]
Writes reports/vec_stage2_neardup[_<tag>].md and reports/vec_stage2_samples[/<tag>]/*.png (CLIP keeps the original names)
"""
import csv, json, random, sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import encoders

args = sys.argv[1:]
KEY = 'clip'
if '--model' in args:
    k = args.index('--model'); KEY = args[k + 1]; del args[k:k + 2]
TAG = encoders.ENCODERS[KEY].tag
ROOT, EMB = Path('data/u-sticker'), Path('embeddings')
OUT = Path('reports/vec_stage2_samples') / ('' if KEY == 'clip' else TAG)
REPORT = Path('reports') / ('vec_stage2_neardup.md' if KEY == 'clip' else f'vec_stage2_neardup_{TAG}.md')
EXT = ('.png', '.webm', '.gif')
QUERIES = ['crying', 'laughing', 'thumbs up', 'angry cat', 'good night']
OUT.mkdir(parents=True, exist_ok=True)

E = np.load(EMB / f'{TAG}_img.npy')
idx = list(csv.DictReader(open(EMB / f'{TAG}_img_index.csv', encoding='utf-8')))
row = {r['sticker']: int(r['row']) for r in idx}
path = {r['sticker']: ROOT / r['path'] for r in idx}


def thumb(name, size=128):
    im = Image.open(path[name]).convert('RGBA')
    im.thumbnail((size, size))
    bg = Image.new('RGBA', (size, size), (225, 225, 225, 255))
    bg.alpha_composite(im, ((size - im.width) // 2, (size - im.height) // 2))
    return bg.convert('RGB')


def sheet(rows_of_names, labels, file):
    s, pad = 128, 22
    W = s * max(len(r) for r in rows_of_names)
    img = Image.new('RGB', (W, (s + pad) * len(rows_of_names)), 'white')
    d = ImageDraw.Draw(img)
    for i, (names, lab) in enumerate(zip(rows_of_names, labels)):
        d.text((4, i * (s + pad) + 4), lab, fill='black')
        for j, n in enumerate(names):
            img.paste(thumb(n, s), (j * s, i * (s + pad) + pad))
    img.save(OUT / file)


def group_stickers(g):
    msgs = json.loads((ROOT / 'raw' / f'{int(g):02d}.json').read_text(encoding='utf-8'))
    return Counter(m['sticker'].split('/')[-1] for m in msgs
                   if m.get('from_id') and isinstance(m.get('sticker'), str) and m['sticker'].lower().endswith(EXT))


lines = [f'# 階段 2：近似重複分析（{TAG}）', '',
         '每張貼圖和同群組中「最像的另一張」的 cosine 相似度。「全期只用 1 次」是描述統計（用到全期間資料），不是實驗定義。', '',
         '| 群組 | 範圍 | 張數 | 中位數 | P90 | ≥ 0.90 | ≥ 0.95 | ≥ 0.98 |', '|---|---|---|---|---|---|---|---|']
rng = random.Random(0)
enc = encoders.get(KEY)
for g in args:
    cnt = group_stickers(g)
    names = [s for s in cnt if s in row]
    X = torch.from_numpy(E[[row[s] for s in names]]).cuda()
    S = X @ X.T
    S.fill_diagonal_(-1)
    nn = S.max(1).values.cpu().numpy()
    for lab, mask in (('全部', np.ones(len(names), bool)), ('全期只用 1 次', np.array([cnt[s] == 1 for s in names]))):
        v = nn[mask]
        lines.append(f'| {g} | {lab} | {len(v)} | {np.median(v):.3f} | {np.quantile(v, .9):.3f} | {(v >= .9).mean():.1%} | '
                     f'{(v >= .95).mean():.1%} | {(v >= .98).mean():.1%} |')
    # image -> image samples
    picks = rng.sample(range(len(names)), 5)
    top = S[picks].topk(5, dim=1).indices.cpu().tolist()
    sheet([[names[p]] + [names[j] for j in t] for p, t in zip(picks, top)],
          [f'query (first) -> top5, group {g}'] * 5, f'img2img_g{g}.png')
    # a few near-duplicate pairs (>= 0.95) to see what they look like
    pairs = [(i, int(S[i].argmax())) for i in np.where(nn >= .95)[0][:6]]
    if pairs:
        sheet([[names[a], names[b]] for a, b in pairs], [f'{nn[a]:.3f}' for a, _ in pairs], f'neardup_g{g}.png')
    # text -> image samples
    T = enc.encode_texts(QUERIES)
    tt = (T @ X.T).topk(5, dim=1).indices.cpu().tolist()
    sheet([[names[j] for j in r] for r in tt], [f'"{q}" top5, group {g}' for q in QUERIES], f'text2img_g{g}.png')
REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
