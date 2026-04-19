#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fine-tune XLM-R large ("XLM-L") on MASSIVE intent classification for 5 source languages:
- Swahili
- Arabic
- Russian
- Turkish
- Japanese

It will train and save 5 models under:
  {output_root}/massive_intent/{lang}/
"""

import os
import argparse
import random
from typing import Dict, Any

import numpy as np
import torch

# ✅ 关键：关闭 datasets 进度条
from datasets import load_dataset, disable_progress_bar
disable_progress_bar()

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

# -----------------------
# Reproducibility helpers
# -----------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------
# Metrics (Intent)
# -----------------------
def compute_accuracy(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean().item() if hasattr((preds == labels).mean(), "item") else float((preds == labels).mean())
    return {"accuracy": acc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="xlm-roberta-large")
    parser.add_argument("--output_root", type=str, default="/ACL_exp/LS_Downstream/XLM-MASSIVE")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    # ✅ 仅修改这里：sources 扩展为 5 种语言
    # MASSIVE 的 config 形如 "xx-XX"
    sources = {
    "Malayalam": "ml-IN",
    "Bengali": "bn-BD",
    "Burmese": "my-MM",
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    for src_name, src_cfg in sources.items():
        print(f"\n==============================")
        print(f"[MASSIVE-Intent] Source = {src_name} ({src_cfg})")
        print(f"==============================")

        ds = load_dataset("AmazonScience/massive", src_cfg)

        train_ds = ds["train"]
        val_ds = ds["validation"]
        test_ds = ds["test"]

        if args.max_train_samples > 0:
            train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
        if args.max_eval_samples > 0:
            val_ds = val_ds.select(range(min(args.max_eval_samples, len(val_ds))))
            test_ds = test_ds.select(range(min(args.max_eval_samples, len(test_ds))))

        label_feature = train_ds.features["intent"]
        label_names = label_feature.names
        id2label = {i: name for i, name in enumerate(label_names)}
        label2id = {name: i for i, name in enumerate(label_names)}

        print(f"Num intents: {len(label_names)}")

        def tokenize_fn(examples: Dict[str, Any]) -> Dict[str, Any]:
            return tokenizer(
                examples["utt"],
                truncation=True,
                max_length=args.max_length,
            )

        train_tok = train_ds.map(tokenize_fn, batched=True)
        val_tok = val_ds.map(tokenize_fn, batched=True)
        test_tok = test_ds.map(tokenize_fn, batched=True)

        train_tok = train_tok.rename_column("intent", "labels")
        val_tok = val_tok.rename_column("intent", "labels")
        test_tok = test_tok.rename_column("intent", "labels")

        keep_cols = {"input_ids", "attention_mask", "labels"}
        def drop_unused(ds_):
            drop_cols = [c for c in ds_.column_names if c not in keep_cols]
            return ds_.remove_columns(drop_cols)

        train_tok = drop_unused(train_tok)
        val_tok = drop_unused(val_tok)
        test_tok = drop_unused(test_tok)

        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=len(label_names),
            id2label=id2label,
            label2id=label2id,
        )

        out_dir = os.path.join(args.output_root, "massive_intent", src_cfg)
        os.makedirs(out_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=out_dir,
            overwrite_output_dir=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="steps",
            logging_steps=50,          # ✅ 每 50 step 一条
            disable_tqdm=True,         # ✅ 关键：关掉所有进度条
            learning_rate=args.lr,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            num_train_epochs=args.num_train_epochs,
            weight_decay=args.weight_decay,
            warmup_ratio=0.06,
            fp16=torch.cuda.is_available(),
            report_to="none",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            save_total_limit=1,
            seed=args.seed,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_tok,
            eval_dataset=val_tok,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_accuracy,
        )

        print(">>> Training ...")
        trainer.train()

        print(">>> Evaluating on test split ...")
        test_metrics = trainer.evaluate(test_tok)
        print(f"[TEST] {src_cfg} metrics:", test_metrics)

        print(">>> Saving best model ...")
        trainer.save_model(out_dir)
        tokenizer.save_pretrained(out_dir)

        print(f"✅ Saved intent model to: {out_dir}")

    print("\nAll done. You should have 5 intent models saved.")


if __name__ == "__main__":
    main()
