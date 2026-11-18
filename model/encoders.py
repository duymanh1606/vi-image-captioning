"""Phần dùng chung cho mọi mô hình: transform ảnh và encoder ảnh pretrained.

    build_transform("resnet101", train=True)   -> transform torchvision
    build_encoder("resnet101")                 -> (module, số chiều đặc trưng, số vector đặc trưng)

encoder_name:
    "openai/clip-vit-base-patch16"   CLIP ViT-B/16 (197 vector, 768 chiều)
    "resnet50" / "resnet101" / ...   CNN torchvision, bỏ avgpool + fc (49 vector, 2048 chiều)
    "clip-tiny-random"               CLIP nhỏ khởi tạo ngẫu nhiên, chỉ để test code không cần mạng
"""
import torch.nn as nn

CLIP_MEAN, CLIP_STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def is_cnn(encoder_name):
    return encoder_name.startswith("resnet")


def build_transform(encoder_name, train):
    from torchvision import transforms as T
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if is_cnn(encoder_name) else (CLIP_MEAN, CLIP_STD)
    tf = [T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC)]
    # không lật ngang: caption có thể nói "bên trái/bên phải"
    tf += [T.RandomCrop(IMAGE_SIZE), T.ColorJitter(0.1, 0.1, 0.1)] if train else [T.CenterCrop(IMAGE_SIZE)]
    tf += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(tf)


def build_encoder(name, pretrained=True):
    """Trả (encoder, số chiều đặc trưng, số vector đặc trưng). pretrained=False: chỉ dựng khung (khi nạp checkpoint)."""
    if is_cnn(name):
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


def cnn_stages(encoder):
    """Các stage của ResNet theo thứ tự mở dần khi fine-tune: [layer4, layer3]."""
    return [encoder[-1], encoder[-2]]
