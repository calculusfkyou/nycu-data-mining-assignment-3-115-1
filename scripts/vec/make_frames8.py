"""Take 8 evenly spaced frames of each animated sticker (gif / webm) for video input to Qwen3-VL-Embedding.

Usage: .venv/Scripts/python scripts/vec/make_frames8.py data/u-sticker
Writes <root>/frames8/<name>/0.png ... 7.png (RGBA). Stickers that fail are printed; the embedder then
falls back to the single middle frame.
"""
import shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
src, dst = root / 'images', root / 'frames8'
N = 8


def gif_frames(p, out):
    im = Image.open(p)
    n = getattr(im, 'n_frames', 1)
    for k, i in enumerate(np.linspace(0, n - 1, N).round().astype(int)):
        im.seek(int(i)); im.convert('RGBA').save(out / f'{k}.png')


def webm_frames(p, out):
    dur = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                         capture_output=True, text=True).stdout.strip()
    d = float(dur) if dur and dur != 'N/A' else 3.0
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-c:v', 'libvpx-vp9', '-i', str(p), '-vf', f'fps={N / d:.4f}',
                    '-frames:v', str(N), '-pix_fmt', 'rgba', '-start_number', '0', str(out / '%d.png')],
                   capture_output=True)


if __name__ == '__main__':
    files = [p for p in src.iterdir() if p.suffix.lower() in ('.gif', '.webm')]
    ok = fail = 0
    for i, p in enumerate(files):
        out = dst / p.name
        if out.exists() and len(list(out.glob('*.png'))) >= 2:
            ok += 1; continue
        out.mkdir(parents=True, exist_ok=True)
        try:
            (gif_frames if p.suffix.lower() == '.gif' else webm_frames)(p, out)
        except Exception:
            pass
        if len(list(out.glob('*.png'))) >= 2:
            ok += 1
        else:
            fail += 1; shutil.rmtree(out)
            print('FAIL', p.name)
        if i % 1000 == 0:
            print(i, '/', len(files), flush=True)
    print(f'frames8: {ok} ok, {fail} failed')
