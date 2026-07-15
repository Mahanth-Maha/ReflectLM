import argparse
import json
import os

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer


class JsonlMetricsLogger(TrainerCallback):
    """Writes every logged metric dict to a local JSONL file, one line per
    logging event, so you can analyze training curves offline (pandas, etc.)
    without depending on TensorBoard being open."""

    def __init__(self, log_path):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        open(self.log_path, "w").close()  # truncate/create

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        record = dict(logs)
        record["step"] = state.global_step
        record["epoch"] = state.epoch
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")


def build_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", default="data/final/train.jsonl")
    ap.add_argument("--val_path", default="data/final/val.jsonl")
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--output_dir", default="checkpoint/qwen2.5_1.5b-finetuned-ep-404")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--per_device_train_batch_size", type=int, default=8)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=8)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--num_train_epochs", type=float, default=3.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--lr_scheduler_type", default="cosine")
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_total_limit", type=int, default=5)
    ap.add_argument("--early_stopping_patience", type=int, default=5,
                     help="Stop if eval_loss doesn't improve for N consecutive evals.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume_from_checkpoint", default=None)
    args = ap.parse_args()

    print(f"Loading dataset from {args.train_path} / {args.val_path} ...")
    train_ds = load_dataset("json", data_files=args.train_path, split="train")
    val_ds = load_dataset("json", data_files=args.val_path, split="train")
    print(f"  train: {len(train_ds)} rows, val: {len(val_ds)} rows")

    model, tokenizer = build_model_and_tokenizer(args.model_name)

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.lr_scheduler_type,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",

        # Train only on assistant-turn tokens (mask system/user/tool_result tokens)
        assistant_only_loss=True,

        # Evaluation + checkpointing
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Logging
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to=["tensorboard"],
        logging_dir=os.path.join(args.output_dir, "tb_logs"),

        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=4,
        remove_unused_columns=True,
        packing=False,  # keep 1 conversation per sample; safer for masking correctness
    )

    jsonl_logger = JsonlMetricsLogger(os.path.join(args.output_dir, "train_metrics.jsonl"))
    early_stop = EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=[jsonl_logger, early_stop],
    )

    print("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    final_dir = os.path.join(args.output_dir, "final_model")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"DONE. Best model saved to {final_dir}")

    metrics = trainer.evaluate()
    print("Final eval metrics:", metrics)
    with open(os.path.join(args.output_dir, "final_eval_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
    
"""
Usage:
    
CUDA_VISIBLE_DEVICES=1 nohup python Phase_01_FineTune_06_Finetune.py \
    --train_path data/final/train.jsonl \
    --val_path data/final/val.jsonl \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --output_dir checkpoint/qwen2.5_1.5b-finetuned-ep-001 \
    --max_length 2048 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --num_train_epochs 3 \
    --warmup_ratio 0.03 \
    --eval_steps 200 --save_steps 200 --logging_steps 10 \
    > logs/gen/01_06_Finetune_01.log 2>&1 &

Monitor with:
    tensorboard --logdir checkpoint/qwen2.5_1.5b-finetuned-ep-001/tb_logs
"""