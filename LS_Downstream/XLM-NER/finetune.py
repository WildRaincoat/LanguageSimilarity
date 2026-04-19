#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fine-tune XLM-R large ("XLM-L") on WikiANN NER for 5 source languages:
- Swahili (sw)
- Arabic (ar)
- Russian (ru)
- Turkish (tr)
- Japanese (ja)

It will train and save 5 models under:
  {output_root}/wikiann_ner/{lang}/
"""

import os
# ✅ 关掉 tokenizer 并行 warning（可选但推荐）
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import random
from typing import Dict, Any

import numpy as np
import torch

# ✅ 关键：关闭 datasets 的进度条
from datasets import load_dataset, disable_progress_bar
disable_progress_bar()

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)

# Optional: seqeval for standard NER F1
try:
    import evaluate
    _HAS_EVALUATE = True
except Exception:
    _HAS_EVALUATE = False


# -----------------------
# Reproducibility helpers
# -----------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------
# Token/label alignment
# -----------------------
def tokenize_and_align_labels(examples: Dict[str, Any], tokenizer, label_all_tokens: bool) -> Dict[str, Any]:
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=256,
    )

    labels = []
    for i, word_labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(word_labels[word_idx])
            else:
                label_ids.append(word_labels[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx
        labels.append(label_ids)

    tokenized["labels"] = labels
    return tokenized


# -----------------------
# Metrics (NER)
# -----------------------
def build_ner_compute_metrics(id2label: Dict[int, str]):
    if _HAS_EVALUATE:
        seqeval = evaluate.load("seqeval")

        def compute_metrics(p):
            predictions, labels = p
            predictions = np.argmax(predictions, axis=2)

            true_predictions = []
            true_labels = []
            for pred_seq, lab_seq in zip(predictions, labels):
                cur_preds = []
                cur_labs = []
                for pred_id, lab_id in zip(pred_seq, lab_seq):
                    if lab_id == -100:
                        continue
                    cur_preds.append(id2label[int(pred_id)])
                    cur_labs.append(id2label[int(lab_id)])
                true_predictions.append(cur_preds)
                true_labels.append(cur_labs)

            results = seqeval.compute(predictions=true_predictions, references=true_labels)
            return {
                "precision": results.get("overall_precision", 0.0),
                "recall": results.get("overall_recall", 0.0),
                "f1": results.get("overall_f1", 0.0),
                "accuracy": results.get("overall_accuracy", 0.0),
            }

        return compute_metrics
    else:
        def compute_metrics(p):
            predictions, labels = p
            predictions = np.argmax(predictions, axis=2)
            correct, total = 0, 0
            for pred_seq, lab_seq in zip(predictions, labels):
                for pred_id, lab_id in zip(pred_seq, lab_seq):
                    if lab_id == -100:
                        continue
                    total += 1
                    if int(pred_id) == int(lab_id):
                        correct += 1
            acc = correct / total if total > 0 else 0.0
            return {"token_acc": acc}

        return compute_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="xlm-roberta-large")
    parser.add_argument("--output_root", type=str, default="/ACL_exp/LS_Downstream/XLM-NER")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_all_tokens", action="store_true")
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    # ✅ 仅修改这里：sources 扩展为 5 种语言
    sources = {
        "Malayalam": "ml",
        "Bengali": "bn",
        "Burmese": "my",
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    for src_name, src_cfg in sources.items():
        print(f"\n==============================")
        print(f"[WikiANN-NER] Source = {src_name} ({src_cfg})")
        print(f"==============================")

        ds = load_dataset("unimelb-nlp/wikiann", src_cfg)

        train_ds = ds["train"]
        val_ds = ds["validation"]
        test_ds = ds["test"]

        if args.max_train_samples > 0:
            train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
        if args.max_eval_samples > 0:
            val_ds = val_ds.select(range(min(args.max_eval_samples, len(val_ds))))
            test_ds = test_ds.select(range(min(args.max_eval_samples, len(test_ds))))

        label_feature = train_ds.features["ner_tags"]
        label_names = label_feature.feature.names
        id2label = {i: name for i, name in enumerate(label_names)}
        label2id = {name: i for i, name in enumerate(label_names)}

        print(f"Num labels: {len(label_names)}")

        model = AutoModelForTokenClassification.from_pretrained(
            args.model_name,
            num_labels=len(label_names),
            id2label=id2label,
            label2id=label2id,
        )

        def _map_fn(batch):
            return tokenize_and_align_labels(batch, tokenizer, args.label_all_tokens)

        tokenized_train = train_ds.map(_map_fn, batched=True, remove_columns=train_ds.column_names)
        tokenized_val = val_ds.map(_map_fn, batched=True, remove_columns=val_ds.column_names)
        tokenized_test = test_ds.map(_map_fn, batched=True, remove_columns=test_ds.column_names)

        data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

        out_dir = os.path.join(args.output_root, "wikiann_ner", src_cfg)
        os.makedirs(out_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=out_dir,
            overwrite_output_dir=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="steps",
            logging_steps=50,          # ✅ 只保留 step 日志
            disable_tqdm=True,         # ✅ 关闭 Trainer 进度条
            learning_rate=args.lr,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            num_train_epochs=args.num_train_epochs,
            weight_decay=args.weight_decay,
            warmup_ratio=0.06,
            fp16=torch.cuda.is_available(),
            report_to="none",
            load_best_model_at_end=True,
            metric_for_best_model="f1" if _HAS_EVALUATE else "token_acc",
            greater_is_better=True,
            save_total_limit=1,
            seed=args.seed,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=build_ner_compute_metrics(id2label),
        )

        print(">>> Training ...")
        trainer.train()

        print(">>> Evaluating on test split ...")
        test_metrics = trainer.evaluate(tokenized_test)
        print(f"[TEST] {src_cfg} metrics:", test_metrics)

        print(">>> Saving best model ...")
        trainer.save_model(out_dir)
        tokenizer.save_pretrained(out_dir)

        print(f"✅ Saved NER model to: {out_dir}")

    print("\nAll done. You should have 5 NER models saved.")


if __name__ == "__main__":
    main()
