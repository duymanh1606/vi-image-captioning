import math
import torch
import torch.nn as nn

class CaptionEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model=512, pad_id=0, max_len=32, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        # init nhỏ để sau khi nhân sqrt(d_model) token embedding có độ lớn ~1, cân bằng với pos
        nn.init.normal_(self.tok.weight, std=d_model ** -0.5)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()

    def forward(self, ids):
        T = ids.size(1)
        assert T <= self.max_len, f"chuỗi dài {T} > max_len={self.max_len} của positional embedding"
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.tok(ids) * math.sqrt(self.d_model) + self.pos(pos)
        return self.drop(x)
