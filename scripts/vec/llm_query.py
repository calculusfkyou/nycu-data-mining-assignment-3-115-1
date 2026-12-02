"""LLM query generation for the V1-LLM round (dm3_llm_query_plan.md): cleaned context -> 5 sticker descriptions.

The LLM sees only the group intro and the previous cleaned text messages (never the answer, sticker IDs or user
history). Greedy decoding; outputs are cached in analysis/llm_query/cache_<prompt>.jsonl, one line per question:
  key (split/group/message_id), split, group, message_id, t, batch (keys generated together, so a batch can be
  re-run exactly), raw (LLM text), descs (parsed list), parse (json | lines | failed).
Usage as a module: generate(items, prompt_version) where items = [dict(key, split, group, message_id, t, ctx)].
"""
import json, re
from pathlib import Path
import torch

MODEL_DIR = Path(__file__).resolve().parents[2] / 'models' / 'Qwen3-4B-Instruct-2507'
CACHE_DIR = Path('analysis/llm_query')
BATCH, MAX_NEW = 16, 200
GROUP_INTRO = {
    15: 'an English-speaking Telegram group of Genshin Impact (anime-style game) players',
    40: 'a Telegram group of Mobile Legends: Bang Bang players in Singapore; members write in Singlish, Malay and game slang',
}
PROMPTS = {
    'p1': dict(
        system='You help a sticker recommender. Given the latest messages of a group chat, you predict which sticker '
               'a member is most likely to send next, and describe what that sticker looks like.',
        user='Chat: {intro}.\nLatest messages (oldest first):\n{ctx}\n\n'
             'A member is about to reply with a sticker. Think about how people would react to this conversation, then '
             'give 5 different guesses of the sticker. Describe each one by its visual appearance in at most 12 words '
             '(who or what is shown, facial expression, action, any text on it). Make the 5 guesses cover different '
             'possible reactions.\nAnswer only with JSON: {{"reaction": "<one short phrase>", "stickers": ["...", "...", "...", "...", "..."]}}'),
    # p2: generic reaction stickers only (p1 copied chat-specific names/text that no sticker shows)
    'p2': dict(
        system='You help a sticker recommender. Given the latest messages of a group chat, you predict which reaction '
               'sticker a member is most likely to send next.',
        user='Chat: {intro}.\nLatest messages (oldest first):\n{ctx}\n\n'
             'A member is about to reply with a reaction sticker. First decide how members would most likely react '
             '(the emotion or intent). Then give 5 guesses of the sticker. Each guess is a short generic visual '
             'description in at most 8 words: a subject plus its expression or action, for example "an anime girl '
             'crying loudly", "a cat staring in shock", "a cartoon blob laughing", "a man facepalming". Do NOT copy '
             'names, objects or words from the chat; describe only the reaction. Cover different plausible reactions.'
             '\nAnswer only with JSON: {{"reaction": "<one short phrase>", "stickers": ["...", "...", "...", "...", "..."]}}'),
    # p3: short reaction phrases, like the words people search stickers with
    'p3': dict(
        system='You help a sticker recommender. Given the latest messages of a group chat, you predict what the next '
               'sticker sent by a member would express.',
        user='Chat: {intro}.\nLatest messages (oldest first):\n{ctx}\n\n'
             'A member is about to reply with a sticker. Give 5 different short phrases (1 to 4 words each) that the '
             'sticker would express, like what the sender means by it, for example "lol", "no way", "so sad", '
             '"good night", "bruh", "i am dead". Cover different plausible reactions.'
             '\nAnswer only with JSON: {{"reaction": "<one short phrase>", "stickers": ["...", "...", "...", "...", "..."]}}',
        template='a reaction sticker meaning "{}"'),
}


def prompt_text(tok, version, group, ctx):
    p = PROMPTS[version]
    lines = '\n'.join('- ' + m.replace('\n', ' ')[:300] for m in ctx)
    msgs = [{'role': 'system', 'content': p['system']},
            {'role': 'user', 'content': p['user'].format(intro=GROUP_INTRO[int(group)], ctx=lines)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse(raw):
    """-> (descs, how). JSON first, then bullet / numbered lines."""
    m = re.search(r'\{.*\}', raw, re.S)
    if m:
        try:
            d = [s.strip() for s in json.loads(m.group(0)).get('stickers', []) if isinstance(s, str) and s.strip()]
            if d:
                return d[:5], 'json'
        except (json.JSONDecodeError, AttributeError):
            pass
    d = [re.sub(r'^\s*(?:[-*•]|\d+[.)])\s*', '', l).strip(' "') for l in raw.splitlines()
         if re.match(r'^\s*(?:[-*•]|\d+[.)])\s+', l)]
    d = [x for x in d if x]
    return (d[:5], 'lines') if d else ([], 'failed')


def load_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    return tok, model


@torch.no_grad()
def run_batch(tok, model, prompts):
    x = tok(prompts, return_tensors='pt', padding=True).to('cuda')
    out = model.generate(**x, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, x['input_ids'].shape[1]:], skip_special_tokens=True)


def load_cache(version):
    f = CACHE_DIR / f'cache_{version}.jsonl'
    return {r['key']: r for r in map(json.loads, open(f, encoding='utf-8'))} if f.exists() else {}


def generate(items, version, llm=None, log_every=20):
    """Generate for items not yet cached (in the given order, fixed batches of BATCH); returns key -> record."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_cache(version)
    todo = [it for it in items if it['key'] not in cache]
    if todo:
        tok, model = llm or load_llm()
        with open(CACHE_DIR / f'cache_{version}.jsonl', 'a', encoding='utf-8') as f:
            for b in range(0, len(todo), BATCH):
                chunk = todo[b:b + BATCH]
                raws = run_batch(tok, model, [prompt_text(tok, version, it['group'], it['ctx']) for it in chunk])
                for it, raw in zip(chunk, raws):
                    descs, how = parse(raw)
                    rec = dict(key=it['key'], split=it['split'], group=int(it['group']), message_id=it['message_id'],
                               t=it['t'], ctx=it['ctx'], batch=[c['key'] for c in chunk], raw=raw, descs=descs, parse=how)
                    cache[it['key']] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()
                if (b // BATCH) % log_every == 0:
                    print(f'{version}: {b + len(chunk)} / {len(todo)}', flush=True)
    return {it['key']: cache[it['key']] for it in items}


if __name__ == '__main__':  # parser self-check
    assert parse('{"reaction": "x", "stickers": ["a", "b"]}') == (['a', 'b'], 'json')
    assert parse('Here:\n1. a cat\n2) a dog\n- a frog') == (['a cat', 'a dog', 'a frog'], 'lines')
    assert parse('nothing') == ([], 'failed')
    print('ok')
