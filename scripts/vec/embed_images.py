"""Encode every available sticker image and save L2-normalised vectors.

Usage: .venv/Scripts/python scripts/vec/embed_images.py data/u-sticker embeddings [clip|siglip2|qwen3vl|qwen3vl-mf]
Writes: <out>/<tag>_img.npy (float32, N x d) and <out>/<tag>_img_index.csv (row, sticker, path)
Animated stickers use the middle frame from <root>/frames; qwen3vl-mf instead feeds the 8 frames in
<root>/frames8/<name>/ as a video (falls back to the middle frame if missing). Transparency is composited on white.
The sticker set is the same for every model: stickers with a middle-frame/static image.
"""
import csv, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import encoders

root, out = Path(sys.argv[1]), Path(sys.argv[2])
key = sys.argv[3] if len(sys.argv) > 3 else 'clip'
BATCH = {'clip': 64, 'siglip2': 32, 'qwen3vl': 16, 'qwen3vl-mf': 8}[key]
out.mkdir(exist_ok=True)


def image_path(name):
    p = root / 'frames' / (name + '.png') if name.lower().endswith(('.gif', '.webm')) else root / 'images' / name
    return p if p.exists() else None


def load_rgb(p):
    im = Image.open(p).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert('RGB')


def load_item(name, p):
    if key == 'qwen3vl-mf' and name.lower().endswith(('.gif', '.webm')):
        frames = sorted((root / 'frames8' / name).glob('*.png'))
        if len(frames) >= 2:
            return [load_rgb(f) for f in frames]
    return load_rgb(p)


if __name__ == '__main__':
    enc = encoders.get(key)
    names = [r['sticker'] for r in csv.DictReader(open(root / 'needed_stickers.csv', encoding='utf-8'))]
    rows = [(n, image_path(n)) for n in names]
    rows = [(n, p) for n, p in rows if p]
    todo = list(range(len(rows)))
    emb = None
    if key == 'qwen3vl-mf':  # static stickers are identical to the single-frame run; only re-encode animated ones
        base = np.load(out / f'{encoders.Qwen3VL.tag}_img.npy')
        base_names = [r['sticker'] for r in csv.DictReader(open(out / f'{encoders.Qwen3VL.tag}_img_index.csv', encoding='utf-8'))]
        assert base_names == [n for n, _ in rows]
        emb = base.copy()
        todo = [i for i, (n, _) in enumerate(rows) if n.lower().endswith(('.gif', '.webm'))]
    vecs = []
    for b in range(0, len(todo), BATCH):
        vecs.append(enc.encode_images([load_item(*rows[i]) for i in todo[b:b + BATCH]]).cpu().numpy())
        if b % (BATCH * 50) == 0:
            print(b, '/', len(todo), flush=True)
    new = np.concatenate(vecs).astype(np.float32)
    if emb is None:
        emb = new
    else:
        emb[todo] = new
    assert emb.shape[0] == len(rows) and not np.isnan(emb).any()
    np.save(out / f'{enc.tag}_img.npy', emb)
    with open(out / f'{enc.tag}_img_index.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['row', 'sticker', 'path'])
        for i, (n, p) in enumerate(rows):
            w.writerow([i, n, os.path.relpath(p, root)])
    print(f'{enc.tag}: {emb.shape} saved; {len(names) - len(rows)} stickers without image skipped')
