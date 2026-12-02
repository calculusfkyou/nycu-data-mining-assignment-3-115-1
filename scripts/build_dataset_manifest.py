"""Write the dataset manifests (dataset/ in the repo) so others can check exactly which U-Sticker data we used.

Usage (from work3/, raw data in data/u-sticker, image index in embeddings/):
  .venv/Scripts/python scripts/build_dataset_manifest.py <out_dir> [--no-hash]
Outputs:
  raw_files.csv         files downloaded from Hugging Face: size and hash, local vs the HF record
  sticker_events_g15.csv / _g40.csv   every message with a sticker field in groups 15 / 40
  questions_val.csv / questions_test.csv   the evaluation questions (recall_vec.build_rows: 20 per user, seed 0)
  stickers.csv          the stickers of groups 15 / 40: format, send counts, image and embedding status
  processed/            small derived files used by the methods (bot list, train sticker pools)
Self-check: the question lists must match analysis/vector_recall/<siglip2>/<split>_events_g*.csv exactly.
"""
import csv, hashlib, json, shutil, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'vec'))
from recall_vec import EXT, TRAIN_END, VAL_END, build_rows  # same split and question sampling as the experiments

GROUPS = (15, 40)
U = Path('data/u-sticker')
MAIN, OLD = 'c136ba9cee0299a8bbc8c9d8c04993323cb315cb', 'bed2a2685b783147b57e7192bab310140f02d8cf'
# file -> (local path, used for, HF revision, size, hash type, hash) from the Hugging Face file records
HF = {
    '15.json': (U / 'raw/15.json', 'group 15 chat log', MAIN, 268421560, 'sha256', '24c41a6057834043d44af9df7f492c787c05cfac1be95602dd9882a6607d123e'),
    '40.json': (U / 'raw/40.json', 'group 40 chat log', MAIN, 361817868, 'sha256', '91f7b07aaf0a8dc6cb5dbd33cd7f3a9558ef29ba8a0a8d0593f1192f5515d4ae'),
    'idx_to_domain.txt': (U / 'raw/idx_to_domain.txt', 'group -> domain', MAIN, 1201, 'git-sha1', 'dc099647e7bab35161bf912fa09c5a0c75caf064'),
    'u-sticker.z01': (U / 'zips/u-sticker.z01', 'sticker images (split zip 1/7)', MAIN, 4294967296, 'sha256', '078b7093a217f18f6b17e782bd167a5c94b627084d06505d531b4d7fcb4c8217'),
    'u-sticker.z02': (U / 'zips/u-sticker.z02', 'sticker images (split zip 2/7)', MAIN, 4294967296, 'sha256', '0a2195aef134fce584968b5e6d6778eb0d2ddd6c4a44470fb5e6e07e6f365932'),
    'u-sticker.z03': (U / 'zips/u-sticker.z03', 'sticker images (split zip 3/7)', MAIN, 4294967296, 'sha256', 'cf1308844aa0c0e4383bec834ae0a4f75b1aabb5dfbc1f79cb2e0dd0c24f7f7c'),
    'u-sticker.z04': (U / 'zips/u-sticker.z04', 'sticker images (split zip 4/7)', MAIN, 4294967296, 'sha256', '930d27b608f749152d4132fb286e956018e711969204a28a39fc72bcc3fa5459'),
    'u-sticker.z05': (U / 'zips/u-sticker.z05', 'sticker images (split zip 5/7)', MAIN, 4294967296, 'sha256', '7304b883ea7d5807c293b14f65b0e3284cfc417f0a68822bd0b570162fd3105a'),
    'u-sticker.z06': (U / 'zips/u-sticker.z06', 'sticker images (split zip 6/7)', MAIN, 4294967296, 'sha256', '3def938ae77fbd49144cfd7e538563eb542a0dc7bf979026ba52dc2805acbafd'),
    'u-sticker.zip': (U / 'zips/u-sticker.zip', 'sticker images (split zip 7/7, only in the old revision)', OLD, 2840171475, 'sha256', 'eda7c712e15e12ae3e861e6bce87f348318b5e300c3e0493dc663c65acc4cf42'),
    'u-sticker-patch.zip': (U / 'zips/u-sticker-patch.zip', 'official patch with missing stickers', MAIN, 379515811, 'sha256', '0e98110bbf9d1a09ddf81c9d8a805f9c1d83c9ce3a02682769a40e1e0fb74b0a'),
}
IMG_INDEX = Path('embeddings/siglip2-so400m-patch14-384_img_index.csv')
EVENTS = Path('analysis/vector_recall/siglip2-so400m-patch14-384')


def file_hash(path, kind):
    h = hashlib.sha256() if kind == 'sha256' else hashlib.sha1(b'blob %d\0' % path.stat().st_size)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def split_of(t):
    return 'train' if t < TRAIN_END else 'val' if t < VAL_END else 'test'


def write(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print('wrote', path, len(rows), 'rows')


def main(out, do_hash):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (p, use, rev, size, kind, ref) in HF.items():
        local = file_hash(p, kind) if do_hash and p.exists() else ''
        rows.append([name, use, rev, size, p.stat().st_size if p.exists() else '', kind, ref, local,
                     ('yes' if local == ref else 'NO') if local else 'not checked'])
    write(out / 'raw_files.csv', ['file', 'used_for', 'hf_revision', 'hf_size', 'local_size', 'hash_type', 'hf_hash',
                                  'local_hash', 'match'], rows)

    images = {p.name for p in (U / 'images').iterdir()}
    embedded = {r['sticker'] for r in csv.DictReader(open(IMG_INDEX, encoding='utf-8'))}
    sends, first = {g: Counter() for g in GROUPS}, {}
    q = {'val': [], 'test': []}
    for g in GROUPS:
        msgs = json.loads((U / f'raw/{g}.json').read_text(encoding='utf-8'))
        ev = []
        for m in msgs:
            s = m.get('sticker')
            if not isinstance(s, str) or not s:
                continue
            ok = s.lower().endswith(EXT)
            name = s.split('/')[-1] if ok else ''
            kind = 'sticker' if ok else 'removed_offensive' if 'offensive' in s else 'other'
            ev.append([m['message_id'], m.get('from_id') or '', m['datetime'], split_of(m['datetime']), kind, name,
                       int(name in images) if ok else 0])
            if ok and m.get('from_id'):
                sends[g][name] += 1
                first[name] = min(first.get(name, m['datetime']), m['datetime'])
        ev.sort(key=lambda r: r[2])
        write(out / f'sticker_events_g{g}.csv', ['message_id', 'user', 'datetime', 'split', 'kind', 'sticker', 'has_image'], ev)
        for split in q:
            capped, _ = build_rows(msgs, split)
            q[split] += [[split, g, r['mid'], r['user'], r['t'], r['s'], r['cat'], r['n_before'], int(r['new_user']),
                          int(r['s'] in embedded)] for r in sorted(capped, key=lambda r: (r['t'], r['mid']))]
            # self-check against the event files of the experiments
            ref = {e['message_id']: e for e in csv.DictReader(open(EVENTS / f'{split}_events_g{g}.csv', encoding='utf-8'))}
            mine = [x for x in q[split] if x[1] == g]
            assert len(mine) == len(ref) and all(x[2] in ref and ref[x[2]]['category'] == x[6] and ref[x[2]]['sticker'] == x[5]
                                                 and int(ref[x[2]]['in_pool']) == x[9] for x in mine), (g, split)
    for split, rows in q.items():
        write(out / f'questions_{split}.csv', ['split', 'group', 'message_id', 'user', 'datetime', 'answer', 'category',
                                               'n_before_in_group', 'new_to_user', 'answer_in_pool'], rows)

    names = sorted(set(sends[15]) | set(sends[40]))
    write(out / 'stickers.csv', ['sticker', 'format', 'sends_g15', 'sends_g40', 'first_seen', 'has_image', 'embedded'],
          [[s, s.rsplit('.', 1)[-1], sends[15][s], sends[40][s], first[s], int(s in images), int(s in embedded)] for s in names])

    (out / 'processed').mkdir(exist_ok=True)
    for f in ('bots.json', 'train_pool_g15.csv', 'train_pool_g40.csv'):
        shutil.copy(Path('data/ctx_pairs') / f, out / 'processed' / f)
    print('train_pairs.jsonl sha256', file_hash(Path('data/ctx_pairs/train_pairs.jsonl'), 'sha256'))


if __name__ == '__main__':
    main(Path(sys.argv[1]), '--no-hash' not in sys.argv)
