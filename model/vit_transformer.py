import torch
import torch.nn as nn
import torch.nn.functional as F

from model.embedding import CaptionEmbedding
from model.encoders import build_encoder, build_transform, cnn_stages, is_cnn  # noqa: F401

ARCH = "vit_trf"


class ViTTransformerCaptioner(nn.Module):
    def __init__(self, vocab_size, encoder_name="openai/clip-vit-base-patch16", d_model=512, n_layers=4,
                 n_heads=8, ff_dim=2048, dropout=0.1, max_len=32, pad_id=0, pretrained=True):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, encoder_name=encoder_name, d_model=d_model, n_layers=n_layers,
                           n_heads=n_heads, ff_dim=ff_dim, dropout=dropout, max_len=max_len, pad_id=pad_id)
        self.pad_id, self.max_len = pad_id, max_len
        self.is_cnn = is_cnn(encoder_name)

        self.encoder, enc_dim, n_mem = build_encoder(encoder_name, pretrained)
        self.proj = nn.Sequential(nn.Linear(enc_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.mem_pos = nn.Parameter(torch.zeros(1, n_mem, d_model))
        nn.init.normal_(self.mem_pos, std=0.02)

        self.embed = CaptionEmbedding(vocab_size, d_model, pad_id, max_len, dropout)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.set_trainable_encoder(0)

    def set_trainable_encoder(self, n_last):
        for p in self.encoder.parameters():
            p.requires_grad = False
        if n_last > 0:
            blocks = (cnn_stages(self.encoder) if self.is_cnn
                      else list(next(m for n, m in self.encoder.named_modules() if n.endswith("encoder.layers"))))
            blocks = blocks[:n_last] if self.is_cnn else blocks[-n_last:]
            for b in blocks:
                for p in b.parameters():
                    p.requires_grad = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.encoder.parameters()):
            self.encoder.eval()
        return self

    def encode(self, pixel_values):
        if self.is_cnn:
            feats = self.encoder(pixel_values).flatten(2).transpose(1, 2)
        else:
            feats = self.encoder(pixel_values=pixel_values).last_hidden_state
        return self.proj(feats) + self.mem_pos

    def decode(self, ids, memory):
        T = ids.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
        h = self.decoder(self.embed(ids), memory, tgt_mask=causal, tgt_key_padding_mask=ids.eq(self.pad_id))
        return self.lm_head(h)

    def forward(self, pixel_values, ids, img_index=None):
        memory = self.encode(pixel_values)
        if img_index is not None:
            memory = memory[img_index]
        return self.decode(ids[:, :-1], memory)

    @torch.no_grad()
    def greedy(self, pixel_values, bos_id, eos_id, max_len=24):
        memory = self.encode(pixel_values)
        ids = torch.full((memory.size(0), 1), bos_id, dtype=torch.long, device=memory.device)
        done = torch.zeros(memory.size(0), dtype=torch.bool, device=memory.device)
        for _ in range(max_len - 1):
            nxt = self.decode(ids, memory)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt.eq(eos_id)
            if done.all():
                break
        return ids[:, 1:]

    @torch.no_grad()
    def beam_search(self, pixel_values, bos_id, eos_id, beam_size=3, max_len=24, min_len=1,
                    rep_penalty=1.2, length_alpha=0.7, num_return=1, no_penalty_ids=(), end_ids=()):
        memory = self.encode(pixel_values[:1])
        beams = [([bos_id], 0.0, 0.0)]
        finished = []
        free = set(no_penalty_ids) | {eos_id}
        for step in range(max_len - 1):
            ids = torch.tensor([b[0] for b in beams], device=memory.device)
            logits = self.decode(ids, memory.expand(len(beams), -1, -1))[:, -1].float()
            raw = F.log_softmax(logits, -1)
            if rep_penalty != 1.0:
                for i, (toks, _, _) in enumerate(beams):
                    prev = torch.tensor([t for t in set(toks[1:]) if t not in free], dtype=torch.long,
                                        device=logits.device)
                    if len(prev):
                        l = logits[i, prev]
                        logits[i, prev] = torch.where(l > 0, l / rep_penalty, l * rep_penalty)
            logp = F.log_softmax(logits, -1)
            if step + 1 < min_len:
                logp[:, [eos_id, *end_ids]] = -float("inf")
            top_lp, top_tok = logp.topk(beam_size, -1)
            cands = []
            for i, (toks, s, r) in enumerate(beams):
                for lp, tok in zip(top_lp[i].tolist(), top_tok[i].tolist()):
                    cands.append((toks + [tok], s + lp, r + raw[i, tok].item()))
            cands.sort(key=lambda c: c[1], reverse=True)
            beams = []
            for c in cands:
                (finished if c[0][-1] == eos_id else beams).append(c)
                if len(beams) == beam_size:
                    break
            if len(finished) >= beam_size or not beams:
                break
        finished += beams
        out = []
        for toks, s, r in finished:
            n = len(toks) - 1
            out.append((toks[1:], s / (n ** length_alpha), float(torch.tensor(r / n).exp())))
        out.sort(key=lambda o: o[1], reverse=True)
        return out[:num_return]

    def save(self, path, **extra):
        torch.save({"arch": ARCH, "config": self.config, "model": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = dict(ckpt["config"])
        model = cls(**cfg, pretrained=False)
        model.load_state_dict(ckpt["model"])
        return model, ckpt
