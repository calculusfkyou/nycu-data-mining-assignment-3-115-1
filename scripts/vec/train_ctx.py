"""Stage 1 of the contrastive V1 round: train the text side so a cleaned context lands near its sticker's
(frozen) SigLIP 2 image vector. Loss = softmax cross-entropy over the whole train-period sticker pool of the
pair's group (InfoNCE with full-pool negatives), learnable temperature.

Usage (from work3/, HF_HOME=models HF_HUB_OFFLINE=1):
  .venv/Scripts/python scripts/vec/train_ctx.py l1grid   # 6 L1 runs (N x cap), picks the best into models/ctx_ft/L1
  .venv/Scripts/python scripts/vec/train_ctx.py l2       # L2 with the N and cap chosen by l1grid
Only train-period pairs enter the gradient; val (capped rows, same as recall_vec.py) is used only to pick the
epoch (early stopping) and the L1 grid point, by V1 Recall@100 averaged over the two groups.
"""
import copy, csv, hashlib, json, math, random, shutil, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import ctx_clean, encoders
from recall_vec import EMB, RAW, build_rows, contexts

GROUPS = ('15', '40')
PAIRS, POOLS, OUT = Path('data/ctx_pairs/train_pairs.jsonl'), Path('data/ctx_pairs'), Path('analysis/ctx_contrastive')
SEED, MAX_EPOCHS, PATIENCE, NS, CAPS = 0, 10, 2, (3, 5, 10), (0, 20)  # cap 0 = no cap
HP = {'L1': dict(batch=256, lr_head=1e-3, lr_text=0, unfreeze=0),
      'L2': dict(batch=64, lr_head=1e-3, lr_text=1e-5, unfreeze=4)}


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def load_train(P):
    pairs = [json.loads(l) for l in open(PAIRS, encoding='utf-8')]
    pools = {}
    for g in GROUPS:
        rows = list(csv.DictReader(open(POOLS / f'train_pool_g{g}.csv', encoding='utf-8')))
        pools[g] = (P[[int(r['img_row']) for r in rows]], {r['sticker']: k for k, r in enumerate(rows)})
    labels = torch.tensor([pools[str(p['group'])][1][p['sticker']] for p in pairs]).cuda()
    return pairs, pools, labels


def load_val(P):
    """Same rows, candidate pool and ranks as recall_vec.evaluate (V1, val)."""
    index = {r['sticker']: int(r['row']) for r in
             csv.DictReader(open(EMB / f'{encoders.Siglip2.tag}_img_index.csv', encoding='utf-8'))}
    val = {}
    for g in GROUPS:
        msgs = json.loads((RAW / f'{int(g):02d}.json').read_text(encoding='utf-8'))
        rows, first_seen = build_rows(msgs, 'val')
        names = [s for s in index if s in first_seen]
        loc = {s: k for k, s in enumerate(names)}
        keep = ctx_clean.keep_fn(g)
        val[g] = dict(Pg=P[[index[s] for s in names]], tgt=torch.tensor([loc.get(r['s'], -1) for r in rows]).cuda(),
                      texts={n: contexts(msgs, [r['mid'] for r in rows], n, keep) for n in NS})
    return val


def recall100(T, Pg, tgt):
    """Share of rows whose answer ranks <= 100 (rank = 1 + #scores strictly greater, as recall_vec.rank_of)."""
    S = T @ Pg.T
    ok = tgt >= 0
    sc = S[torch.arange(len(tgt)), tgt.clamp(min=0)]
    rank = (S > sc[:, None]).sum(1) + 1
    return float(((rank <= 100) & ok).float().mean())


def encode(fn, texts, bs=64):
    with torch.no_grad():
        return torch.cat([fn(texts[i:i + bs]) for i in range(0, len(texts), bs)])


def epoch_batches(pairs, cap, batch, ep):
    """Group-homogeneous shuffled batches; with cap > 0 each sticker contributes at most `cap` pairs per epoch."""
    rng = random.Random(SEED * 1000 + ep)
    out = []
    for g in GROUPS:
        by_s = {}
        for i, p in enumerate(pairs):
            if str(p['group']) == g:
                by_s.setdefault(p['sticker'], []).append(i)
        idx = [i for v in by_s.values() for i in (rng.sample(v, cap) if cap and len(v) > cap else v)]
        rng.shuffle(idx)
        out += [(g, idx[k:k + batch]) for k in range(0, len(idx), batch)]
    rng.shuffle(out)
    return out


def ctx_text(p, n):
    return ' '.join(p['ctx'][-n:])


def train(name, variant, N, cap, enc, pairs, pools, labels, val, train_feats=None):
    """enc: Siglip2CtxL1 (uses precomputed frozen features) or Siglip2CtxL2 (full text forward)."""
    seed_all()
    hp = HP[variant]
    enc.head = encoders.CtxHead().cuda()  # fresh head for every run
    log_scale = torch.nn.Parameter(torch.tensor(math.log(enc.logit_scale_init), device='cuda'))
    groups = [dict(params=list(enc.head.parameters()) + [log_scale], lr=hp['lr_head'])]
    if variant == 'L2':
        groups.append(dict(params=[p for p in enc.text.parameters() if p.requires_grad], lr=hp['lr_text']))
    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    def q_train(idx):
        if variant == 'L1':
            return enc.head(train_feats[N][idx])
        return enc.features([ctx_text(pairs[i], N) for i in idx])

    @torch.no_grad()
    def val_r100():
        enc.head.eval()
        if variant == 'L2':
            enc.text.eval()
        r = {}
        for g, v in val.items():
            T = enc.head(val_feats[g]) if variant == 'L1' else encode(enc.features, v['texts'][N])
            r[g] = recall100(T, v['Pg'], v['tgt'])
        return r

    val_feats = {g: base_feats(enc, v['texts'][N]) for g, v in val.items()} if variant == 'L1' else None
    log, best, best_state, bad = [], -1, None, 0
    r = val_r100()
    log.append(dict(epoch=0, train_loss='', **{f'val_r100_g{g}': round(x, 4) for g, x in r.items()},
                    val_r100_avg=round(np.mean(list(r.values())), 4), logit_scale=round(log_scale.exp().item(), 2)))
    print(name, log[-1], flush=True)
    for ep in range(1, MAX_EPOCHS + 1):
        enc.head.train()
        if variant == 'L2':
            enc.text.train()
        losses = []
        for g, idx in epoch_batches(pairs, cap, hp['batch'], ep):
            q = q_train(idx)
            logits = log_scale.exp().clamp(max=200) * q @ pools[g][0].T
            loss = F.cross_entropy(logits, labels[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        r = val_r100()
        avg = float(np.mean(list(r.values())))
        log.append(dict(epoch=ep, train_loss=round(float(np.mean(losses)), 4),
                        **{f'val_r100_g{g}': round(x, 4) for g, x in r.items()}, val_r100_avg=round(avg, 4),
                        logit_scale=round(log_scale.exp().item(), 2)))
        print(name, log[-1], flush=True)
        if avg > best:
            best, bad = avg, 0
            best_state = dict(epoch=ep, head=copy.deepcopy(enc.head.state_dict()), scale=log_scale.exp().item(),
                              text=enc.trainable_text_state() if variant == 'L2' else None, val=r)
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    # restore the kept epoch and check the model fits its own training data
    enc.head.load_state_dict(best_state['head'])
    if variant == 'L2':
        enc.text.load_state_dict({k: v.cuda() for k, v in best_state['text'].items()}, strict=False)
    enc.head.eval()
    if variant == 'L2':
        enc.text.eval()
    sample = random.Random(SEED).sample(range(len(pairs)), 1000)
    hits, rnd = [], []
    with torch.no_grad():
        for g in GROUPS:
            idx = [i for i in sample if str(pairs[i]['group']) == g]
            T = enc.head(train_feats[N][idx]) if variant == 'L1' else encode(enc.features, [ctx_text(pairs[i], N) for i in idx])
            hits.append(recall100(T, pools[g][0], labels[idx]) * len(idx)); rnd.append(min(1, 100 / len(pools[g][1])) * len(idx))
    out = encoders.CTX_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state['head'], out / 'head.pt')
    if variant == 'L2':
        torch.save(best_state['text'], out / 'text_layers.pt')
    with open(out / 'train_log.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    cfg = dict(name=name, variant=variant, N=N, cap=cap, seed=SEED, **hp, max_epochs=MAX_EPOCHS, patience=PATIENCE,
               weight_decay=0.01, loss='softmax CE over the group train pool, learnable temperature',
               base_model=encoders.Siglip2.tag, image_vectors=f'embeddings/{encoders.Siglip2.tag}_img.npy',
               pairs_file=str(PAIRS), pairs_sha256=hashlib.sha256(PAIRS.read_bytes()).hexdigest(), n_pairs=len(pairs),
               best_epoch=best_state['epoch'], val_r100={g: round(x, 4) for g, x in best_state['val'].items()},
               val_r100_avg=round(best, 4), logit_scale=round(best_state['scale'], 2),
               train_sample_r100=round(sum(hits) / 1000, 4), train_sample_random=round(sum(rnd) / 1000, 4),
               trained_at=datetime.now().isoformat(timespec='seconds'))
    (out / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print('saved', out, cfg, flush=True)
    return cfg


def base_feats(enc, texts):
    """Frozen zero-shot SigLIP 2 text vectors (the L1 head's input), batch 64 as in recall_vec.encode_text."""
    return encode(lambda t: encoders.Siglip2.encode_texts(enc, t), texts)


def main(cmd):
    P = torch.from_numpy(np.load(EMB / f'{encoders.Siglip2.tag}_img.npy')).cuda()
    pairs, pools, labels = load_train(P)
    val = load_val(P)
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == 'l1grid':
        enc = encoders.Siglip2CtxL1(load=False)
        feats = {n: base_feats(enc, [ctx_text(p, n) for p in pairs]) for n in NS}
        grid = []
        for n in NS:
            for cap in CAPS:
                cfg = train(f'L1_N{n}_cap{cap}', 'L1', n, cap, enc, pairs, pools, labels, val, feats)
                ep0 = list(csv.DictReader(open(encoders.CTX_DIR / cfg['name'] / 'train_log.csv', encoding='utf-8')))[0]
                grid.append(dict(name=cfg['name'], N=n, cap=cap, best_epoch=cfg['best_epoch'],
                                 val_r100_g15=cfg['val_r100']['15'], val_r100_g40=cfg['val_r100']['40'],
                                 val_r100_avg=cfg['val_r100_avg'], zero_shot_clean_avg=ep0['val_r100_avg'],
                                 train_sample_r100=cfg['train_sample_r100'], train_sample_random=cfg['train_sample_random']))
        with open(OUT / 'l1_grid.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(grid[0])); w.writeheader(); w.writerows(grid)
        best = max(grid, key=lambda r: r['val_r100_avg'])
        dst = encoders.CTX_DIR / 'L1'
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(encoders.CTX_DIR / best['name'], dst)
        print('L1 =', best)
    elif cmd == 'l2':
        l1 = json.loads((encoders.CTX_DIR / 'L1' / 'config.json').read_text(encoding='utf-8'))
        enc = encoders.Siglip2CtxL2(load=False)
        train('L2', 'L2', l1['N'], l1['cap'], enc, pairs, pools, labels, val)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1])
