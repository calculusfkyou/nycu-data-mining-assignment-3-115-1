"""Download large HF files with many parallel HTTP range requests (one connection is throttled to ~0.7 MB/s).

Usage: python -I scripts/vec/download_parallel.py data/u-sticker/zips 24 u-sticker.z01 ... u-sticker-patch.zip
Resumable: finished chunks are listed in <file>.done; the file is complete when <file>.done says ALL.
"""
import os, sys, threading, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://huggingface.co/datasets/metchee/u-sticker/resolve/main/'
CHUNK = 64 * 1024 * 1024
out_dir, workers, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
lock = threading.Lock()


def url_of(name):
    return name if name.startswith('http') else BASE + name  # full URLs are allowed too


def size_of(name):
    req = urllib.request.Request(url_of(name), method='HEAD')
    with urllib.request.urlopen(req) as r:
        return int(r.headers['Content-Length'])


def get_chunk(name, path, start, end, done_path):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url_of(name), headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f'short read {len(data)}')
            with lock:
                with open(path, 'r+b') as f:
                    f.seek(start); f.write(data)
                with open(done_path, 'a') as d:
                    d.write(f'{start}\n')
            return
        except Exception as e:
            time.sleep(5 * (attempt + 1))
            err = e
    raise RuntimeError(f'{name} {start}: {err}')


def main():
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for name in files:
        path = os.path.join(out_dir, urllib.parse.unquote(name.rsplit('/', 1)[-1])); done_path = path + '.done'
        total = size_of(name)
        done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
        if 'ALL' in done:
            print('already complete', name); continue
        if not os.path.exists(path) or os.path.getsize(path) != total:
            with open(path, 'wb') as f:
                f.truncate(total)
            done = set()
            open(done_path, 'w').close()
        for s in range(0, total, CHUNK):
            if str(s) not in done:
                jobs.append((name, path, s, min(s + CHUNK, total) - 1, done_path))
        print(name, total, 'bytes,', len([j for j in jobs if j[0] == name]), 'chunks to fetch', flush=True)
    t0, n = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        for fut in [ex.submit(get_chunk, *j) for j in jobs]:
            fut.result(); n += 1
            if n % 20 == 0:
                mb = n * CHUNK / 1e6
                print(f'{n}/{len(jobs)} chunks, {mb / (time.time() - t0):.1f} MB/s', flush=True)
    for name in files:
        total = size_of(name)
        done_path = os.path.join(out_dir, urllib.parse.unquote(name.rsplit('/', 1)[-1])) + '.done'
        got = set(open(done_path).read().split())
        if 'ALL' in got or len(got) == (total + CHUNK - 1) // CHUNK:
            with open(done_path, 'a') as d:
                d.write('ALL\n')
            print('complete', name)
        else:
            print('INCOMPLETE', name)


if __name__ == '__main__':
    main()
