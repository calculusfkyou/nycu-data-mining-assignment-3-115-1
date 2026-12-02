"""Extract only the stickers used by the chosen groups from the U-Sticker split zip.

The last part `u-sticker.zip` was removed from HF main (still at revision bed2a268), so instead of
relying on the central directory we read local file headers sequentially across
u-sticker.z01..z06 (+ u-sticker.zip if present), then apply u-sticker-patch.zip (normal zip).

Usage: python -I scripts/vec/extract_stickers.py data/u-sticker 15 40
Writes: <root>/needed_stickers.csv, <root>/images/<name>, <root>/missing_stickers.csv
"""
import csv, json, os, struct, sys, zipfile, zlib
from pathlib import Path

root = Path(sys.argv[1])
groups = [int(g) for g in sys.argv[2:]]
EXT = ('.png', '.webm', '.gif')
out = root / 'images'
out.mkdir(exist_ok=True)


def needed_stickers():
    need = {}
    for g in groups:
        for m in json.loads((root / 'raw' / f'{g:02d}.json').read_text(encoding='utf-8')):
            s = m.get('sticker')
            if isinstance(s, str) and s.lower().endswith(EXT):
                need.setdefault(os.path.basename(s), set()).add(g)
    return need


class Parts:
    """Read several files as one continuous stream."""
    def __init__(self, paths):
        self.f = [open(p, 'rb') for p in paths]
        self.size = [os.path.getsize(p) for p in paths]
        self.i = 0

    def read(self, n):
        buf = b''
        while n and self.i < len(self.f):
            b = self.f[self.i].read(n)
            if not b:
                self.i += 1
                continue
            buf += b; n -= len(b)
        return buf

    def skip(self, n):
        while n and self.i < len(self.f):
            f = self.f[self.i]
            left = self.size[self.i] - f.tell()
            if n < left:
                f.seek(n, 1); return
            f.seek(0, 2); n -= left; self.i += 1


def decode(meth, data):
    if meth == 0:
        return data
    if meth == 8:
        return zlib.decompressobj(-15).decompress(data)
    raise ValueError(f'compression method {meth}')


def scan_split(need, got):
    parts = sorted(root.glob('zips/u-sticker.z[0-9][0-9]'))
    if (root / 'zips' / 'u-sticker.zip').exists():  # last part, only on HF revision bed2a268
        parts.append(root / 'zips' / 'u-sticker.zip')
    print('parts:', [p.name for p in parts])
    s = Parts(parts)
    if s.read(4) != b'PK\x07\x08':  # spanning marker
        s = Parts(parts)
    seen = bad = 0
    while True:
        sig = s.read(4)
        if sig != b'PK\x03\x04':
            print('stop at signature', sig, '(end of available parts)')
            break
        h = s.read(26)
        if len(h) < 26:
            break
        ver, flag, meth, _, _, crc, cs, us, nl, el = struct.unpack('<HHHHHIIIHH', h)
        if flag & 8:
            raise SystemExit('entry uses a data descriptor; sequential reading not supported')
        name = s.read(nl).decode('utf-8', 'replace'); s.read(el)
        base = os.path.basename(name)
        seen += 1
        if base in need and base not in got:
            data = s.read(cs)
            if len(data) < cs:
                print('truncated at end of parts:', name); break
            raw = decode(meth, data)
            if zlib.crc32(raw) != crc or len(raw) != us:
                bad += 1; continue
            (out / base).write_bytes(raw); got[base] = 'split'
        else:
            s.skip(cs)
    print(f'split zip: {seen} entries scanned, {bad} crc errors')


def apply_patch(need, got):
    p = root / 'zips' / 'u-sticker-patch.zip'
    with zipfile.ZipFile(p) as z:
        n = 0
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if base in need and not info.is_dir():
                (out / base).write_bytes(z.read(info)); got[base] = 'patch'; n += 1
    print(f'patch: {n} needed files written')


if __name__ == '__main__':
    need = needed_stickers()
    with open(root / 'needed_stickers.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['sticker', 'groups'])
        for k in sorted(need):
            w.writerow([k, ' '.join(map(str, sorted(need[k])))])
    print('needed stickers:', len(need))
    got = {}
    scan_split(need, got)
    apply_patch(need, got)
    missing = sorted(set(need) - set(got))
    with open(root / 'missing_stickers.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['sticker', 'groups'])
        for k in missing:
            w.writerow([k, ' '.join(map(str, sorted(need[k])))])
    print(f'got {len(got)} / {len(need)} ({len(got) / len(need):.2%}); missing {len(missing)}')
