"""Baseline của B: CNN pretrained + LSTM decoder có Bahdanau attention (kiểu Show, Attend and Tell).

    ảnh (3x224x224) -> ResNet (bỏ avgpool + fc) -> 49 vùng x 2048 -> Linear + ReLU -> memory (49 x enc_dim)
    mỗi bước t:  context_t = Attention(memory, h_{t-1})
                 h_t, c_t  = LSTMCell([embedding(w_{t-1}) ; context_t], (h_{t-1}, c_{t-1}))
                 p(w_t)    = softmax(Linear(h_t))
    h_0, c_0 = Linear(trung bình memory)

Interface giống ViTTransformerCaptioner (forward / greedy / beam_search / save / load / set_trainable_encoder)
để dùng chung training/train.py, evaluation/metrics.py và inference/caption.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoders import build_encoder, cnn_stages, is_cnn

ARCH = "cnn_lstm"


class BahdanauAttention(nn.Module):
    """Additive attention: score_i = v^T tanh(W_e m_i + W_d h)."""

    def __init__(self, encoder_dim=512, decoder_dim=512, attention_dim=512):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, memory, h, memory_proj=None):
        """memory: (B, N, enc_dim); h: (B, dec_dim); memory_proj: encoder_att(memory) đã tính sẵn (tuỳ chọn).
        Trả context (B, enc_dim), alpha (B, N)."""
        mp = self.encoder_att(memory) if memory_proj is None else memory_proj
        scores = self.full_att(torch.tanh(mp + self.decoder_att(h).unsqueeze(1))).squeeze(2)   # (B, N)
        alpha = scores.softmax(dim=1)
        context = (memory * alpha.unsqueeze(2)).sum(dim=1)
        return context, alpha


class CNNLSTMCaptioner(nn.Module):
    def __init__(self, vocab_size, encoder_name="resnet101", enc_dim=512, embed_dim=256, decoder_dim=512,
                 attention_dim=512, dropout=0.5, pad_id=0, pretrained=True):
        super().__init__()
        if not is_cnn(encoder_name):
            raise ValueError(f"CNN-LSTM cần encoder CNN (resnet*), nhận {encoder_name}")
        self.config = dict(vocab_size=vocab_size, encoder_name=encoder_name, enc_dim=enc_dim, embed_dim=embed_dim,
                           decoder_dim=decoder_dim, attention_dim=attention_dim, dropout=dropout, pad_id=pad_id)
        self.pad_id, self.vocab_size = pad_id, vocab_size
        self.is_cnn = True

        self.encoder, feat_dim, self.n_mem = build_encoder(encoder_name, pretrained)
        self.proj = nn.Sequential(nn.Linear(feat_dim, enc_dim), nn.ReLU(), nn.Dropout(dropout))

        self.attention = BahdanauAttention(enc_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm_cell = nn.LSTMCell(embed_dim + enc_dim, decoder_dim)
        self.init_h = nn.Linear(enc_dim, decoder_dim)
        self.init_c = nn.Linear(enc_dim, decoder_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(decoder_dim, vocab_size)
        self.set_trainable_encoder(0)

    # ---------- encoder: đóng băng / mở dần ----------
    def set_trainable_encoder(self, n_last):
        """n_last = 0: đóng băng toàn bộ CNN; 1: mở layer4; 2: mở layer4 + layer3."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        for b in cnn_stages(self.encoder)[:max(0, n_last)]:
            for p in b.parameters():
                p.requires_grad = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # CNN đóng băng thì để eval: BatchNorm không cập nhật running mean/var
        if not any(p.requires_grad for p in self.encoder.parameters()):
            self.encoder.eval()
        return self

    # ---------- các khối ----------
    def encode(self, pixel_values):
        feats = self.encoder(pixel_values).flatten(2).transpose(1, 2)    # (B, 49, 2048)
        return self.proj(feats)                                          # (B, 49, enc_dim)

    def init_state(self, memory):
        m = memory.mean(dim=1)
        return self.init_h(m), self.init_c(m)

    def step(self, memory, memory_proj, tok_emb, h, c):
        """1 bước giải mã -> logits (B, V), h, c, alpha (B, N)."""
        context, alpha = self.attention(memory, h, memory_proj)
        h, c = self.lstm_cell(torch.cat([tok_emb, context], dim=1), (h, c))
        return self.fc(self.drop(h)), h, c, alpha

    # ---------- forward (teacher forcing) ----------
    def forward(self, pixel_values, ids, img_index=None, return_alphas=False):
        """ids: (M, T) caption có <bos> ... <eos>; img_index: (M,) caption thứ m thuộc ảnh nào trong batch.
        Trả logits (M, T-1, V) để dự đoán ids[:, 1:] (+ alphas (M, T-1, N) nếu return_alphas)."""
        memory = self.encode(pixel_values)
        if img_index is not None:
            memory = memory[img_index]     # 1 ảnh -> nhiều caption, CNN chỉ chạy 1 lần/ảnh
        memory_proj = self.attention.encoder_att(memory)
        h, c = self.init_state(memory)
        emb = self.drop(self.embedding(ids[:, :-1]))
        logits, alphas = [], []
        for t in range(emb.size(1)):
            out, h, c, alpha = self.step(memory, memory_proj, emb[:, t], h, c)
            logits.append(out)
            alphas.append(alpha)
        logits = torch.stack(logits, 1)
        return (logits, torch.stack(alphas, 1)) if return_alphas else logits

    # ---------- giải mã ----------
    @torch.no_grad()
    def greedy(self, pixel_values, bos_id, eos_id, max_len=24):
        """Giải mã tham lam theo batch. Trả (B, <=max_len-1)."""
        memory = self.encode(pixel_values)
        memory_proj = self.attention.encoder_att(memory)
        h, c = self.init_state(memory)
        tok = torch.full((memory.size(0),), bos_id, dtype=torch.long, device=memory.device)
        done = torch.zeros_like(tok, dtype=torch.bool)
        out = []
        for _ in range(max_len - 1):
            logits, h, c, _ = self.step(memory, memory_proj, self.embedding(tok), h, c)
            tok = torch.where(done, torch.full_like(tok, eos_id), logits.argmax(-1))
            out.append(tok)
            done |= tok.eq(eos_id)
            if done.all():
                break
        return torch.stack(out, 1)

    @torch.no_grad()
    def beam_search(self, pixel_values, bos_id, eos_id, beam_size=3, max_len=24, min_len=1,
                    rep_penalty=1.2, length_alpha=0.7, num_return=1, no_penalty_ids=(), end_ids=()):
        """Beam search cho 1 ảnh, cùng tham số và cùng đầu ra với ViTTransformerCaptioner.beam_search:
        list (token_ids, điểm xếp hạng, confidence), tốt nhất trước."""
        memory = self.encode(pixel_values[:1])
        memory_proj = self.attention.encoder_att(memory)
        h, c = self.init_state(memory)
        beams = [([bos_id], 0.0, 0.0)]          # (tokens, tổng logp đã phạt, tổng logp gốc)
        finished = []
        free = set(no_penalty_ids) | {eos_id}
        for step in range(max_len - 1):
            n = len(beams)
            last = torch.tensor([b[0][-1] for b in beams], device=memory.device)
            logits, h, c, _ = self.step(memory.expand(n, -1, -1), memory_proj.expand(n, -1, -1),
                                        self.embedding(last), h, c)
            logits = logits.float()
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
                    cands.append((toks + [tok], s + lp, r + raw[i, tok].item(), i))
            cands.sort(key=lambda x: x[1], reverse=True)
            beams, parents = [], []
            for toks, s, r, i in cands:
                if toks[-1] == eos_id:
                    finished.append((toks, s, r))
                else:
                    beams.append((toks, s, r))
                    parents.append(i)
                if len(beams) == beam_size:
                    break
            if len(finished) >= beam_size or not beams:
                break
            idx = torch.tensor(parents, device=memory.device)
            h, c = h[idx], c[idx]                # trạng thái LSTM đi theo beam cha
        finished += beams
        out = []
        for toks, s, r in finished:
            n = len(toks) - 1                    # số token đã sinh (tính cả <eos>)
            out.append((toks[1:], s / (n ** length_alpha), float(torch.tensor(r / n).exp())))
        out.sort(key=lambda o: o[1], reverse=True)
        return out[:num_return]

    # ---------- lưu / nạp ----------
    def save(self, path, **extra):
        torch.save({"arch": ARCH, "config": self.config, "model": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**ckpt["config"], pretrained=False)
        model.load_state_dict(ckpt["model"])
        return model, ckpt
