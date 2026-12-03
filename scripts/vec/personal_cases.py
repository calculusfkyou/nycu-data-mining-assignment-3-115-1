"""Case studies for the personal round, picked from the test results AFTER the single test run (changes nothing).

Usage (from work3/): .venv/Scripts/python scripts/vec/personal_cases.py
Three kinds, one random case per group each (random.Random(0)):
  helped  : final top-3 hit while last round's D missed the top 10
  hurt    : last round's A had the answer in the top 10 but the final method did not
  differs : answer new to the user, found by V2-k (top 100) but not by last round's V2
Each case image: answer | the user's 5 most recent stickers | final top 5. Writes reports/personal_cases.md (+ images).
"""
import csv, json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import recall_vec as rv

ROOT, OUT, MD = Path('data/u-sticker'), Path('reports/personal_cases'), Path('reports/personal_cases.md')
S, GAP = 112, 24
KINDS = {
    'helped': ('有幫助：最終方法前 3 名命中，上一輪 D 前 10 名沒有', lambda x: x['final_r10'] <= 3 and x['D_mixed_r10'] > 10),
    'hurt': ('有傷害：上一輪 A 前 10 名命中，最終方法前 10 名沒有', lambda x: x['A_id_r10'] <= 10 and x['final_r10'] > 10),
    'differs': ('方法間不同：使用者沒傳過的答案，V2-k 前 100 名找到、上一輪 V2 沒找到',
                lambda x: x['new_to_user'] == 1 and x['V2-k_r100'] <= 100 and x['V2_r100'] > 100),
}
SHOW = ['A_id', 'D_mixed', 'V2', 'A+', 'V2-k', 'D+', 'final']


def thumb(p):
    bg = Image.new('RGB', (S, S), (225, 225, 225))
    if p and p.exists():
        im = Image.open(p).convert('RGBA'); im.thumbnail((S, S))
        canvas = Image.new('RGBA', (S, S), (225, 225, 225, 255))
        canvas.alpha_composite(im, ((S - im.width) // 2, (S - im.height) // 2))
        bg = canvas.convert('RGB')
    return bg


def strip(path, answer, hist, top):
    """answer | gap | history | gap | top 5; answers inside history/top get a red frame."""
    cells = [[answer], hist, top]
    w = sum(len(c) * S for c in cells) + GAP * 2
    im = Image.new('RGB', (w, S), (255, 255, 255)); dr = ImageDraw.Draw(im)
    x = 0
    for c in cells:
        for s in c:
            im.paste(thumb(path.get(s)), (x, 0))
            if s == answer:
                dr.rectangle([x, 0, x + S - 1, S - 1], outline=(220, 0, 0), width=4)
            x += S
        x += GAP
    return im


def main():
    q = [dict(r) for r in csv.DictReader(open('analysis/personal/test_ranks_final.csv', encoding='utf-8'))]
    for x in q:
        for k in list(x):
            if k.endswith(('_r10', '_r100')) or k in ('group', 'new_to_user', 'prior_sends'):
                x[k] = int(x[k])
    index = list(csv.DictReader(open(rv.EMB / 'siglip2-so400m-patch14-384_img_index.csv', encoding='utf-8')))
    path = {r['sticker']: ROOT / r['path'] for r in index}
    hist = {(h['group'], h['message_id']): h['hist'] for h in map(json.loads, open('data/personal/hist_test.jsonl', encoding='utf-8'))}
    msgs = {g: json.loads((rv.RAW / f'{g:02d}.json').read_text(encoding='utf-8')) for g in (15, 40)}
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    md = ['# 個人化召回與排序：test 案例', '',
          '> 由 `scripts/vec/personal_cases.py` 在 test 只跑一次之後產生，不影響任何參數。每類每群隨機抽 1 題（`random.Random(0)`）。',
          '> 縮圖每列：第 1 張是答案；中間 5 張是使用者出題前最近傳的 5 張貼圖（新到舊）；最後 5 張是最終方法（D+ + LightGBM）的前 5 名。紅框是答案。',
          '> 名次 1000000000 代表不在該方法的名單裡。', '']
    for kind, (title, cond) in KINDS.items():
        md += [f'## {title}', '']
        for g in (15, 40):
            pool = [x for x in q if x['group'] == g and cond(x)]
            x = rng.choice(pool)
            h = hist[(g, x['message_id'])]
            recent = list(dict.fromkeys(s for _, s in reversed(h)))[:5]
            top = x['final_top10'].split()[:5]
            img = OUT / f'{kind}_g{g}.png'
            strip(path, x['answer'], recent, top).save(img)
            ctx = rv.context_lists(msgs[g], [x['message_id']], 5)[0]
            ranks = '、'.join(f"{m.replace('final', '最終')} {x[f'{m}_r100']}" for m in SHOW)  # position in each 100-list
            md += [f'### {g} 號（符合條件 {len(pool)} 題）', '',
                   f"- 題目 `{x['message_id'][:12]}`，時間 {x['t'][:16]}，答案 `{x['answer']}`，類別 {x['category']}，"
                   f"使用者{'沒' if x['new_to_user'] else ''}傳過，出題前傳過 {x['prior_sends']} 次",
                   f'- 各方法名次：{ranks}',
                   '- 前 5 則文字訊息：' + ' / '.join(f'`{t[:80]}`' for t in ctx), '',
                   f'![{kind} {g}](personal_cases/{img.name})', '']
    MD.write_text('\n'.join(md), encoding='utf-8')
    print('wrote', MD)


if __name__ == '__main__':
    main()
