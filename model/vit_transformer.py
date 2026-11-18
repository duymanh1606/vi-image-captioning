"""Mô hình chính của C: encoder ảnh pretrained (CLIP ViT) + Transformer decoder tự viết.

    ảnh (3x224x224) -> encoder -> N vector đặc trưng -> proj -> memory (N x d_model)
    <bos> w1 w2 ... -> CaptionEmbedding -> TransformerDecoder (self-attn có causal mask
                       + cross-attn vào memory) -> lm_head -> xác suất token tiếp theo

encoder_name:
    "openai/clip-vit-base-patch16"  mô hình chính (197 vector, 768 chiều)
    "resnet50"                      bản đối chứng CNN + Transformer (49 vector, 2048 chiều)
    "clip-tiny-random"              CLIP nhỏ khởi tạo ngẫu nhiên, chỉ để test code không cần mạng
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.embedding import CaptionEmbedding

CLIP_MEAN, CLIP_STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def build_transform(encoder_name, train):
    from torchvision import transforms as T
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if encoder_name.startswith("resnet") else (CLIP_MEAN, CLIP_STD)
    tf = [T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC)]
    # không lật ngang: caption có thể nói "bên trái/bên phải"
    tf += [T.RandomCrop(IMAGE_SIZE), T.ColorJitter(0.1, 0.1, 0.1)] if train else [T.CenterCrop(IMAGE_SIZE)]
    tf += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(tf)


def _build_encoder(name, pretrained=True):
    """Trả (encoder, số chiều đặc trưng, số vector đặc trưng). pretrained=False: chỉ dựng khung (khi nạp checkpoint)."""
    if name.startswith("resnet"):
        import torchvision
        net = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
        body = nn.Sequential(*list(net.children())[:-2])         # bỏ avgpool + fc -> (B, C, 7, 7)
        return body, net.fc.in_features, (IMAGE_SIZE // 32) ** 2
    from transformers import CLIPVisionConfig, CLIPVisionModel
    if name == "clip-tiny-random":
        cfg = CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                               num_attention_heads=2, image_size=IMAGE_SIZE, patch_size=32)
        enc = CLIPVisionModel(cfg)
    elif pretrained:
        enc = CLIPVisionModel.from_pretrained(name)
    else:
        enc = CLIPVisionModel(CLIPVisionConfig.from_pretrained(name))
    c = enc.config
    return enc, c.hidden_size, (c.image_size // c.patch_size) ** 2 + 1   # + token CLS


class ViTTransformerCaptioner(nn.Module):
    def __init__(self, vocab_size, encoder_name="openai/clip-vit-base-patch16", d_model=512, n_layers=4,
                 n_heads=8, ff_dim=2048, dropout=0.1, max_len=32, pad_id=0, pretrained=True):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, encoder_name=encoder_name, d_model=d_model, n_layers=n_layers,
                           n_heads=n_heads, ff_dim=ff_dim, dropout=dropout, max_len=max_len, pad_id=pad_id)
        self.pad_id, self.max_len = pad_id, max_len
        self.is_cnn = encoder_name.startswith("resnet")

        self.encoder, enc_dim, n_mem = _build_encoder(encoder_name, pretrained)
        self.proj = nn.Sequential(nn.Linear(enc_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.mem_pos = nn.Parameter(torch.zeros(1, n_mem, d_model))  # CNN không có vị trí sẵn như ViT
        nn.init.normal_(self.mem_pos, std=0.02)

        self.embed = CaptionEmbedding(vocab_size, d_model, pad_id, max_len, dropout)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.set_trainable_encoder(0)

    # ---------- encoder: đóng băng / mở dần ----------
    def set_trainable_encoder(self, n_last):
        """n_last = 0: đóng băng toàn bộ encoder; n_last = k: mở k khối cuối (ViT layer / ResNet stage)."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        if n_last > 0:
            blocks = ([self.encoder[-1], self.encoder[-2]] if self.is_cnn   # layer4, layer3
                      # transformers 4.x: vision_model.encoder.layers, 5.x: encoder.layers
                      else list(next(m for n, m in self.encoder.named_modules() if n.endswith("encoder.layers"))))
            blocks = blocks[:n_last] if self.is_cnn else blocks[-n_last:]
            for b in blocks:
                for p in b.parameters():
                    p.requires_grad = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # encoder đóng băng thì để eval (BatchNorm của ResNet không cập nhật thống kê)
        if not any(p.requires_grad for p in self.encoder.parameters()):
            self.encoder.eval()
        return self

    # ---------- forward ----------
    def encode(self, pixel_values):
        if self.is_cnn:
            feats = self.encoder(pixel_values).flatten(2).transpose(1, 2)        # (B, 49, C)
        else:
            feats = self.encoder(pixel_values=pixel_values).last_hidden_state     # (B, 197, C)
        return self.proj(feats) + self.mem_pos

    def decode(self, ids, memory):
        T = ids.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)  # True = bị che
        h = self.decoder(self.embed(ids), memory, tgt_mask=causal, tgt_key_padding_mask=ids.eq(self.pad_id))
        return self.lm_head(h)

    def forward(self, pixel_values, ids, img_index=None):
        """ids: (M, T) caption có <bos> ... <eos>; img_index: (M,) caption thứ m thuộc ảnh nào trong batch.
        Trả logits (M, T-1, V) để dự đoán ids[:, 1:]."""
        memory = self.encode(pixel_values)
        if img_index is not None:
            memory = memory[img_index]     # 1 ảnh -> nhiều caption, encoder chỉ chạy 1 lần/ảnh
        return self.decode(ids[:, :-1], memory)

    # ---------- giải mã ----------
    @torch.no_grad()
    def greedy(self, pixel_values, bos_id, eos_id, max_len=24):
        """Giải mã tham lam theo batch (dùng khi đánh giá nhanh trên val). Trả (B, <=max_len-1)."""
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
        """Beam search cho 1 ảnh. Trả list (token_ids, điểm xếp hạng, confidence), tốt nhất trước.
        - rep_penalty > 1: giảm xác suất token đã sinh (chống lặp từ)
        - length_alpha: chuẩn hoá điểm theo độ dài^alpha; càng lớn càng ưu tiên câu dài
        - min_len: chưa đủ số token này thì cấm <eos> và các token kết câu trong end_ids (vd ".")
        - confidence = exp(trung bình log-xác suất gốc của các token), trong khoảng (0, 1]"""
        memory = self.encode(pixel_values[:1])
        beams = [([bos_id], 0.0, 0.0)]          # (tokens, tổng logp đã phạt, tổng logp gốc)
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
            n = len(toks) - 1                    # số token đã sinh (tính cả <eos>)
            out.append((toks[1:], s / (n ** length_alpha), float(torch.tensor(r / n).exp())))
        out.sort(key=lambda o: o[1], reverse=True)
        return out[:num_return]

    # ---------- lưu / nạp ----------
    def save(self, path, **extra):
        torch.save({"config": self.config, "model": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = dict(ckpt["config"])
        model = cls(**cfg, pretrained=False)   # trọng số lấy từ checkpoint, không tải lại
        model.load_state_dict(ckpt["model"])
        return model, ckpt
