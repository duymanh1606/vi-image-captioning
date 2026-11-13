"""Huấn luyện LoRA bằng TRL SFTTrainer + collator ảnh của unsloth."""


def train(model, processor, train_ds, eval_ds=None, output_dir="outputs", epochs=1, batch_size=2,
          grad_accum=4, lr=2e-4, warmup_ratio=0.03, weight_decay=0.01, max_length=512,
          logging_steps=10, eval_steps=200, save_steps=200, max_steps=-1, seed=42, **_):
    """Train và trả về trainer (trainer.state.log_history chứa loss)."""
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    FastVisionModel.for_training(model)
    bf16 = is_bf16_supported()
    args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=bf16,
        fp16=not bf16,
        logging_steps=logging_steps,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        seed=seed,
        report_to="none",
        # bắt buộc với dữ liệu ảnh: để collator tự xử lý
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=max_length,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        data_collator=UnslothVisionDataCollator(model, processor),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=args,
    )
    trainer.train()
    return trainer
