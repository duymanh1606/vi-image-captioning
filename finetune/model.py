"""Load VLM bằng unsloth và gắn LoRA."""


def load_model(model_name, load_in_4bit=True, lora_r=16, lora_alpha=16, lora_dropout=0.0,
               finetune_vision_layers=False, finetune_language_layers=True, seed=42, **_):
    """Trả (model, processor) đã gắn LoRA, sẵn sàng train."""
    from unsloth import FastVisionModel  # import unsloth trước transformers/trl

    model, processor = FastVisionModel.from_pretrained(
        model_name, load_in_4bit=load_in_4bit, use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=finetune_vision_layers,
        finetune_language_layers=finetune_language_layers,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        random_state=seed,
    )
    return model, processor


def load_finetuned(path, load_in_4bit=True):
    """Load lại adapter LoRA đã lưu bằng save_model()."""
    from unsloth import FastVisionModel

    return FastVisionModel.from_pretrained(str(path), load_in_4bit=load_in_4bit)


def save_model(model, processor, path):
    """Chỉ lưu adapter LoRA (vài chục MB)."""
    model.save_pretrained(str(path))
    processor.save_pretrained(str(path))
