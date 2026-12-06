"""Chọn mô hình theo tên kiến trúc; nạp checkpoint của bất kỳ mô hình nào.

    model = build_captioner("cnn_lstm", vocab_size, encoder_name="resnet101")
    model, ckpt = load_captioner("storage/models/checkpoints/cnn_lstm/best.pt")
"""
import torch

from model.cnn_lstm import CNNLSTMCaptioner
from model.vit_transformer import ViTTransformerCaptioner

ARCHS = {"vit_trf": ViTTransformerCaptioner, "cnn_lstm": CNNLSTMCaptioner}
DEFAULT_ENCODER = {"vit_trf": "openai/clip-vit-base-patch16", "cnn_lstm": "resnet101"}


def build_captioner(arch, vocab_size, **kw):
    if arch not in ARCHS:
        raise ValueError(f"arch phải là {list(ARCHS)}, nhận {arch}")
    return ARCHS[arch](vocab_size, **kw)


def load_captioner(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    arch = ckpt.get("arch", "vit_trf")        # checkpoint cũ của ViT chưa lưu "arch"
    model = ARCHS[arch](**ckpt["config"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def model_version(arch, encoder_name):
    """Tên phiên bản mặc định trong JSON trả về: vit-trf-v1 / cnn-trf-v1 / cnn-lstm-v1."""
    if arch == "cnn_lstm":
        return "cnn-lstm-v1"
    return "cnn-trf-v1" if encoder_name.startswith("resnet") else "vit-trf-v1"
