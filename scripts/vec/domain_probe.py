"""Probe: query SigLIP 2 with game character names and show the top-8 stickers of each group (domain-knowledge check)."""
import sys, json, csv
sys.path.insert(0, 'scripts/vec')
import numpy as np, torch
from PIL import Image, ImageDraw
import encoders
from recall_vec import RAW, EXT
from collections import Counter
OUT = sys.argv[1]  # usage: .venv/Scripts/python scripts/vec/domain_probe.py reports/domain_probe
Q = {15: ['Zhongli from Genshin Impact', 'Furina from Genshin Impact', 'Hu Tao from Genshin Impact', 'Klee from Genshin Impact', 'Paimon from Genshin Impact', 'Qiqi from Genshin Impact'],
     40: ['Layla from Mobile Legends', 'Miya from Mobile Legends', 'Alucard from Mobile Legends', 'Nana from Mobile Legends', 'a hamster', 'a crying cat']}
idx = list(csv.DictReader(open('embeddings/siglip2-so400m-patch14-384_img_index.csv', encoding='utf-8')))
P = torch.from_numpy(np.load('embeddings/siglip2-so400m-patch14-384_img.npy')).cuda()
enc = encoders.get('siglip2')
S = 96
for g, qs in Q.items():
    msgs = json.loads((RAW / f'{g:02d}.json').read_text(encoding='utf-8'))
    used = {m['sticker'].split('/')[-1] for m in msgs if m.get('from_id') and isinstance(m.get('sticker'), str) and m['sticker'].lower().endswith(EXT)}
    rows = [r for r in idx if r['sticker'] in used]
    Pg = P[[int(r['row']) for r in rows]]
    T = enc.encode_texts(qs)
    top = (T @ Pg.T).topk(8, dim=1).indices.tolist()
    sheet = Image.new('RGB', (S * 8, (S + 16) * len(qs)), 'white'); d = ImageDraw.Draw(sheet)
    for i, (q, t) in enumerate(zip(qs, top)):
        d.text((4, i * (S + 16) + 2), q, fill='black')
        for j, k in enumerate(t):
            im = Image.open('data/u-sticker/' + rows[k]['path']).convert('RGBA'); im.thumbnail((S, S))
            bg = Image.new('RGBA', (S, S), (225, 225, 225, 255)); bg.alpha_composite(im, ((S - im.width) // 2, (S - im.height) // 2))
            sheet.paste(bg.convert('RGB'), (j * S, i * (S + 16) + 16))
    sheet.save(f'{OUT}/probe_g{g}.png')
print('ok')
