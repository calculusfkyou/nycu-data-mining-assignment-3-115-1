"""Image / text encoders for the vector recall experiments, one interface per model.

get(key) -> encoder with .tag, .encode_images(list of PIL RGB images or lists of frames), .encode_texts(list of str)
Both return L2-normalised float32 torch tensors on the GPU.
Models are read from work3/models (HF_HOME cache for CLIP, local folders for the others).
"""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

MODELS = Path(__file__).resolve().parents[2] / 'models'
QWEN_QUERY = 'Retrieve the sticker that the user is most likely to send next in this group chat conversation.'


class Clip:
    tag, model_id = 'clip-vit-large-patch14', 'openai/clip-vit-large-patch14'

    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(self.model_id, torch_dtype=torch.float16).cuda().eval()
        self.proc = CLIPProcessor.from_pretrained(self.model_id)

    @torch.no_grad()
    def encode_images(self, images):
        x = self.proc(images=images, return_tensors='pt')['pixel_values']
        return F.normalize(self.model.get_image_features(pixel_values=x.cuda().half()).float(), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts):
        """CLIP allows 77 tokens; keep the last 75 so the words closest to the sticker survive."""
        tok = self.proc.tokenizer
        bos, eos = tok.bos_token_id, tok.eos_token_id
        ids = [[bos] + tok(t, add_special_tokens=False)['input_ids'][-75:] + [eos] for t in texts]
        x = torch.full((len(ids), 77), eos); m = torch.zeros((len(ids), 77), dtype=torch.long)
        for k, seq in enumerate(ids):
            x[k, :len(seq)] = torch.tensor(seq); m[k, :len(seq)] = 1
        f = self.model.get_text_features(input_ids=x.cuda(), attention_mask=m.cuda()).float()
        return F.normalize(f, dim=-1)


class Siglip2:
    tag = 'siglip2-so400m-patch14-384'

    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        path = MODELS / Siglip2.tag  # subclasses (ctx variants) change tag but load the same model
        self.model = AutoModel.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
        self.proc = AutoProcessor.from_pretrained(path)
        self.proc.tokenizer.truncation_side = 'left'  # 64-token limit: keep the end of the context

    @torch.no_grad()
    def encode_images(self, images):
        x = self.proc(images=images, return_tensors='pt')['pixel_values']
        return F.normalize(self.model.get_image_features(pixel_values=x.cuda().half()).float(), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts):
        return F.normalize(self.model.get_text_features(input_ids=siglip_tokens(self.proc.tokenizer, texts)).float(), dim=-1)


def siglip_tokens(tok, texts):
    # SigLIP 2 was trained on lower-cased text padded to 64 tokens
    return tok([s.lower() for s in texts], padding='max_length', max_length=64, truncation=True,
               return_tensors='pt')['input_ids'].cuda()


# ---- contrastive V1 round (dm3_ctx_contrastive_plan.md): image vectors stay SigLIP 2's, only the text side changes
CTX_DIR = MODELS / 'ctx_ft'


class CtxHead(torch.nn.Module):
    """Residual MLP on the normalised SigLIP 2 text vector. The last layer starts at zero, so training starts
    exactly from zero-shot SigLIP 2."""

    def __init__(self, d=1152):
        super().__init__()
        self.fc1, self.fc2 = torch.nn.Linear(d, d), torch.nn.Linear(d, d)
        torch.nn.init.zeros_(self.fc2.weight); torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return F.normalize(x + self.fc2(F.gelu(self.fc1(x))), dim=-1)


class Siglip2CtxL0(Siglip2):
    """Zero-shot SigLIP 2 with cleaned contexts (control)."""
    tag, img_tag, clean = 'siglip2-ctx-L0', Siglip2.tag, True


class Siglip2CtxL1(Siglip2):
    """Frozen SigLIP 2 text encoder (fp16, as zero-shot) + trained CtxHead."""
    tag, img_tag, clean = 'siglip2-ctx-L1', Siglip2.tag, True

    def __init__(self, path=CTX_DIR / 'L1', load=True):
        super().__init__()
        self.head = CtxHead().cuda()
        if load:
            self.head.load_state_dict(torch.load(path / 'head.pt', map_location='cuda'))
        self.logit_scale_init = float(self.model.logit_scale.exp())

    @torch.no_grad()
    def encode_texts(self, texts):
        self.head.eval()
        return self.head(super().encode_texts(texts))


class Siglip2CtxL2:
    """SigLIP 2 text tower in fp32 run under bf16 autocast; the last `unfreeze` layers, the final norm and the
    text projection are trainable, plus CtxHead. The same code path is used for training and inference."""
    tag, img_tag, clean = 'siglip2-ctx-L2', Siglip2.tag, True

    def __init__(self, path=CTX_DIR / 'L2', load=True, unfreeze=4):
        from transformers import AutoModel, AutoProcessor
        base = MODELS / Siglip2.tag
        full = AutoModel.from_pretrained(base, torch_dtype=torch.float32)
        self.logit_scale_init = float(full.logit_scale.exp())
        self.text = full.text_model.cuda().eval()
        del full
        self.tok = AutoProcessor.from_pretrained(base).tokenizer
        self.tok.truncation_side = 'left'
        self.head = CtxHead().cuda()
        self.text.requires_grad_(False)
        for m in list(self.text.encoder.layers[-unfreeze:]) + [self.text.final_layer_norm, self.text.head]:
            m.requires_grad_(True)
        if load:
            missing = self.text.load_state_dict(torch.load(path / 'text_layers.pt', map_location='cuda'), strict=False)
            assert not missing.unexpected_keys
            self.head.load_state_dict(torch.load(path / 'head.pt', map_location='cuda'))

    def trainable_text_state(self):
        names = {n for n, p in self.text.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.text.state_dict().items() if k in names}

    def features(self, texts):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            f = self.text(input_ids=siglip_tokens(self.tok, texts)).pooler_output
        return self.head(F.normalize(f.float(), dim=-1))

    @torch.no_grad()
    def encode_texts(self, texts):
        self.text.eval(); self.head.eval()
        return self.features(texts)


class Qwen3VL:
    tag = dirname = 'Qwen3-VL-Embedding-2B'

    def __init__(self, frames=8):
        path = MODELS / self.dirname
        sys.path.insert(0, str(path / 'scripts'))
        from qwen3_vl_embedding import Qwen3VLEmbedder
        self.emb = Qwen3VLEmbedder(str(path), torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                   num_frames=frames, max_frames=frames)

    @torch.no_grad()
    def encode_images(self, images):
        """An item is a PIL image, or a list of PIL frames (treated as a video)."""
        items = [{'video': x} if isinstance(x, list) else {'image': x} for x in images]
        return F.normalize(self.emb.process(items).float(), dim=-1)  # re-normalise after bf16

    @torch.no_grad()
    def encode_texts(self, texts):
        return F.normalize(self.emb.process([{'text': t, 'instruction': QWEN_QUERY} for t in texts]).float(), dim=-1)


class Qwen3VLMultiFrame(Qwen3VL):
    tag = 'Qwen3-VL-Embedding-2B-mf'  # same model; animated stickers fed as 8-frame videos


ENCODERS = {'clip': Clip, 'siglip2': Siglip2, 'qwen3vl': Qwen3VL, 'qwen3vl-mf': Qwen3VLMultiFrame,
            'siglip2-ctx-L0': Siglip2CtxL0, 'siglip2-ctx-L1': Siglip2CtxL1, 'siglip2-ctx-L2': Siglip2CtxL2}


def get(key):
    return ENCODERS[key]()
