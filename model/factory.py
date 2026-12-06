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
    arch = ckpt.get("arch", "vit_trf")
    model = ARCHS[arch](**ckpt["config"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def model_version(arch, encoder_name):
    if arch == "cnn_lstm":
        return "cnn-lstm-v1"
    return "cnn-trf-v1" if encoder_name.startswith("resnet") else "vit-trf-v1"
