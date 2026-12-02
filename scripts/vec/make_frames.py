"""Take the middle frame of each animated sticker (gif / webm) as an RGBA png.

Usage: python scripts/vec/make_frames.py data/u-sticker
Reads <root>/images/*.gif|*.webm, writes <root>/frames/<name>.png, prints failures.
"""
import subprocess, sys
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
src, dst = root / 'images', root / 'frames'
dst.mkdir(exist_ok=True)


def gif_mid(p, out):
    im = Image.open(p)
    im.seek(getattr(im, 'n_frames', 1) // 2)
    im.convert('RGBA').save(out)


def webm_mid(p, out):
    dur = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                         capture_output=True, text=True).stdout.strip()
    t = float(dur) / 2 if dur and dur != 'N/A' else 0
    # libvpx-vp9 decoder keeps the alpha channel that Telegram webm stickers use
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-c:v', 'libvpx-vp9', '-ss', f'{t:.3f}', '-i', str(p),
                        '-frames:v', '1', '-pix_fmt', 'rgba', str(out)], capture_output=True, text=True)
    if r.returncode or not out.exists():  # fall back to the default decoder / first frame
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(p), '-frames:v', '1', '-pix_fmt', 'rgba', str(out)],
                       capture_output=True)
    if not out.exists():
        raise RuntimeError(r.stderr[-200:])


if __name__ == '__main__':
    files = [p for p in src.iterdir() if p.suffix.lower() in ('.gif', '.webm')]
    fail = []
    for i, p in enumerate(files):
        out = dst / (p.name + '.png')
        if out.exists():
            continue
        try:
            (gif_mid if p.suffix.lower() == '.gif' else webm_mid)(p, out)
            Image.open(out).verify()
        except Exception as e:
            fail.append((p.name, str(e)[:100]))
        if i % 1000 == 0:
            print(i, '/', len(files), flush=True)
    print(f'frames: {len(files) - len(fail)} ok, {len(fail)} failed')
    for f in fail:
        print('FAIL', *f)
