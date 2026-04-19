#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OOM-safe evaluation for cross-lingual transfer on WikiANN NER (token classification).

Given 3 fine-tuned source models (da/it/zh),
evaluate on your 34-language set mapped to WikiANN configs.

- Zero-shot: evaluate source model directly on target test split
- Few-shot: start from source model, further fine-tune on K-shot target train subset,
            then evaluate on target test split

Outputs:
- CSV:  {output_dir}/wikiann_transfer_results.csv
- JSON: {output_dir}/wikiann_transfer_results.json

Key OOM-safe tricks:
- disable tqdm & datasets progress bars
- few-shot training: fp16 OFF by default
- optional Adafactor for few-shot (recommended on 16GB GPUs)
- aggressive GPU memory cleanup after each target few-shot run
- set PYTORCH_CUDA_ALLOC_CONF to reduce fragmentation
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import json
import csv
import gc
import argparse
import random
from typing import Dict, Any, List

import numpy as np
import torch

from datasets import load_dataset, disable_progress_bar
disable_progress_bar()

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)

# Optional: seqeval (entity-level F1). If unavailable, fallback to token accuracy.
try:
    import evaluate
    _HAS_EVALUATE = True
except Exception:
    _HAS_EVALUATE = False


# -----------------------
# Your 34-language set
# -----------------------
LANG_CODE_TO_LID_LABEL = {
    "mya_Mymr": "Burmese",
    "fin_Latn": "Finnish",
    "hun_Latn": "Hungarian",
    "ron_Latn": "Romanian",
    "fra_Latn": "French",
    "ita_Latn": "Italian",
    "por_Latn": "Portuguese",
    "spa_Latn": "Spanish",
    "deu_Latn": "German",
    "dan_Latn": "Danish",
    "eng_Latn": "English",
    "tur_Latn": "Turkish",
    "ind_Latn": "Indonesian",
    "zsm_Latn": "Malay",
    "swh_Latn": "Swahili",
    "lit_Latn": "Lithuanian",
    "pol_Latn": "Polish",
    "mar_Deva": "Marathi",
    "mal_Mlym": "Malayalam",
    "tam_Taml": "Tamil",
    "ben_Beng": "Bengali",
    "heb_Hebr": "Hebrew",
    "zho_Hant": "Chinese",
    "zho_Hans": "Chinese",
    "vie_Latn": "Vietnamese",
    "kaz_Cyrl": "Kazakh",
    "kir_Cyrl": "Kyrgyz",
    "bul_Cyrl": "Bulgarian",
    "rus_Cyrl": "Russian",
    "bel_Cyrl": "Belarusian",
    "ukr_Cyrl": "Ukrainian",
    "ell_Grek": "Greek",
    "hye_Armn": "Armenian",
    "jpn_Jpan": "Japanese",
    "kor_Hang": "Korean",
}

# Map your lang codes -> WikiANN config code
LANGCODE_TO_WIKIANN = {
    "mya_Mymr": "my",
    "fin_Latn": "fi",
    "hun_Latn": "hu",
    "ron_Latn": "ro",
    "fra_Latn": "fr",
    "ita_Latn": "it",
    "por_Latn": "pt",
    "spa_Latn": "es",
    "deu_Latn": "de",
    "dan_Latn": "da",
    "eng_Latn": "en",
    "tur_Latn": "tr",
    "ind_Latn": "id",
    "zsm_Latn": "ms",
    "swh_Latn": "sw",
    "lit_Latn": "lt",
    "pol_Latn": "pl",
    "mar_Deva": "mr",
    "mal_Mlym": "ml",
    "tam_Taml": "ta",
    "ben_Beng": "bn",
    "heb_Hebr": "he",
    "zho_Hans": "zh",
    "zho_Hant": "zh",  # WikiANN usually doesn't separate Hans/Hant
    "vie_Latn": "vi",
    "kaz_Cyrl": "kk",
    "kir_Cyrl": "ky",
    "bul_Cyrl": "bg",
    "rus_Cyrl": "ru",
    "bel_Cyrl": "be",
    "ukr_Cyrl": "uk",
    "ell_Grek": "el",
    "hye_Armn": "hy",
    "jpn_Jpan": "ja",
    "kor_Hang": "ko",
}


# -----------------------
# Helpers
# -----------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def hard_free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe_load_wikiann(cfg: str):
    try:
        return load_dataset("unimelb-nlp/wikiann", cfg)
    except Exception:
        return None


def sample_k_shots(train_ds, k: int, seed: int):
    n = len(train_ds)
    kk = min(k, n)
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    return train_ds.select(idx[:kk])


def tokenize_and_align_labels(examples: Dict[str, Any], tokenizer, label_all_tokens: bool, max_length: int) -> Dict[str, Any]:
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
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

            res = seqeval.compute(predictions=true_predictions, references=true_labels)
            return {
                "precision": res.get("overall_precision", 0.0),
                "recall": res.get("overall_recall", 0.0),
                "f1": res.get("overall_f1", 0.0),
                "accuracy": res.get("overall_accuracy", 0.0),
            }

        return compute_metrics, "f1"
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
            return {"token_acc": (correct / total) if total > 0 else 0.0}

        return compute_metrics, "token_acc"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--src_da", type=str, default="/ACL_exp/LS_Downstream/XLM-NER/wikiann_ner/da")
    ap.add_argument("--src_it", type=str, default="/ACL_exp/LS_Downstream/XLM-NER/wikiann_ner/it")
    ap.add_argument("--src_zh", type=str, default="/ACL_exp/LS_Downstream/XLM-NER/wikiann_ner/zh")
    ap.add_argument("--output_dir", type=str, default="/ACL_exp/LS_Downstream/EVAL_RESULTS")

    ap.add_argument("--shots", type=int, default=32)
    ap.add_argument("--fewshot_epochs", type=float, default=10.0)
    ap.add_argument("--fewshot_lr", type=float, default=2e-5)
    ap.add_argument("--fewshot_batch", type=int, default=2)

    ap.add_argument("--eval_batch", type=int, default=2)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--label_all_tokens", action="store_true")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_test_samples", type=int, default=0)

    ap.add_argument("--fewshot_use_fp16", action="store_true",
                    help="默认关！显存够再开。")
    ap.add_argument("--fewshot_adafactor", action="store_true",
                    help="建议开：few-shot 更省显存。")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    src_models = {
        "Danish": args.src_da,
        "Italian": args.src_it,
        "Chinese": args.src_zh,
    }

    results: List[Dict[str, Any]] = []

    for src_name, src_dir in src_models.items():
        print(f"\n==============================")
        print(f"[WIKIANN EVAL] Source model: {src_name}")
        print(f"Model dir: {src_dir}")
        print(f"==============================")

        tokenizer = AutoTokenizer.from_pretrained(src_dir, use_fast=True)
        data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

        # ✅ zero-shot base model 常驻（减少反复 load 开销）
        base_model = AutoModelForTokenClassification.from_pretrained(src_dir)

        # label mapping
        if isinstance(base_model.config.id2label, dict) and len(base_model.config.id2label) > 0:
            id2label = {int(k): v for k, v in base_model.config.id2label.items()}
        else:
            id2label = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG", 5: "B-LOC", 6: "I-LOC"}

        metric_fn, metric_name = build_ner_compute_metrics(id2label)

        def map_fn(batch):
            return tokenize_and_align_labels(batch, tokenizer, args.label_all_tokens, args.max_length)

        # eval args (zero-shot / few-shot eval)
        eval_args = TrainingArguments(
            output_dir=os.path.join(args.output_dir, "_tmp_wikiann_eval"),
            per_device_eval_batch_size=args.eval_batch,
            disable_tqdm=True,
            report_to="none",
            fp16=torch.cuda.is_available(),  # eval 开 fp16 一般没问题
        )

        for lang_code, lang_label in LANG_CODE_TO_LID_LABEL.items():
            wiki_cfg = LANGCODE_TO_WIKIANN.get(lang_code, None)

            if wiki_cfg is None:
                results.append({
                    "task": "wikiann_ner",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_wikiann_cfg": None,
                    "setting": "zero-shot",
                    "metric": metric_name,
                    "value": None,
                    "status": "skipped_no_mapping",
                })
                results.append({
                    "task": "wikiann_ner",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_wikiann_cfg": None,
                    "setting": f"few-shot-{args.shots}",
                    "metric": metric_name,
                    "value": None,
                    "status": "skipped_no_mapping",
                })
                continue

            ds = safe_load_wikiann(wiki_cfg)
            if ds is None:
                results.append({
                    "task": "wikiann_ner",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_wikiann_cfg": wiki_cfg,
                    "setting": "zero-shot",
                    "metric": metric_name,
                    "value": None,
                    "status": "skipped_load_failed",
                })
                results.append({
                    "task": "wikiann_ner",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_wikiann_cfg": wiki_cfg,
                    "setting": f"few-shot-{args.shots}",
                    "metric": metric_name,
                    "value": None,
                    "status": "skipped_load_failed",
                })
                continue

            test_ds = ds["test"]
            train_ds = ds["train"]

            if args.max_test_samples > 0:
                test_ds = test_ds.select(range(min(args.max_test_samples, len(test_ds))))

            tok_test = test_ds.map(map_fn, batched=True, remove_columns=test_ds.column_names)

            # -------- Zero-shot --------
            zs_trainer = Trainer(
                model=base_model,
                args=eval_args,
                eval_dataset=tok_test,
                tokenizer=tokenizer,
                data_collator=data_collator,
                compute_metrics=metric_fn,
            )
            zs_metrics = zs_trainer.evaluate()
            zs_val = zs_metrics.get(f"eval_{metric_name}", None)

            results.append({
                "task": "wikiann_ner",
                "source": src_name,
                "target_lang_code": lang_code,
                "target_lang_label": lang_label,
                "target_wikiann_cfg": wiki_cfg,
                "setting": "zero-shot",
                "metric": metric_name,
                "value": float(zs_val) if zs_val is not None else None,
                "status": "ok",
            })

            # -------- Few-shot (OOM safe) --------
            few_train = sample_k_shots(train_ds, args.shots, seed=args.seed + 7)
            tok_few = few_train.map(map_fn, batched=True, remove_columns=few_train.column_names)

            # ✅ 每个 target 单独 load 一份模型，训练完彻底释放
            few_model = AutoModelForTokenClassification.from_pretrained(src_dir)

            fs_args = TrainingArguments(
                output_dir=os.path.join(args.output_dir, "_tmp_wikiann_fs"),
                overwrite_output_dir=True,
                num_train_epochs=args.fewshot_epochs,
                learning_rate=args.fewshot_lr,
                per_device_train_batch_size=args.fewshot_batch,
                per_device_eval_batch_size=args.eval_batch,
                evaluation_strategy="no",
                save_strategy="no",
                logging_strategy="steps",
                logging_steps=200,
                disable_tqdm=True,
                report_to="none",

                # ✅ few-shot 默认关 fp16
                fp16=(torch.cuda.is_available() and args.fewshot_use_fp16),

                # ✅ Adafactor 更省 optimizer 显存（建议开）
                adafactor=args.fewshot_adafactor,

                seed=args.seed,
            )

            fs_trainer = Trainer(
                model=few_model,
                args=fs_args,
                train_dataset=tok_few,
                tokenizer=tokenizer,
                data_collator=data_collator,
            )
            fs_trainer.train()

            fs_eval_trainer = Trainer(
                model=few_model,
                args=eval_args,
                eval_dataset=tok_test,
                tokenizer=tokenizer,
                data_collator=data_collator,
                compute_metrics=metric_fn,
            )
            fs_metrics = fs_eval_trainer.evaluate()
            fs_val = fs_metrics.get(f"eval_{metric_name}", None)

            results.append({
                "task": "wikiann_ner",
                "source": src_name,
                "target_lang_code": lang_code,
                "target_lang_label": lang_label,
                "target_wikiann_cfg": wiki_cfg,
                "setting": f"few-shot-{args.shots}",
                "metric": metric_name,
                "value": float(fs_val) if fs_val is not None else None,
                "status": "ok",
            })

            zsv = float(zs_val) if zs_val is not None else float("nan")
            fsv = float(fs_val) if fs_val is not None else float("nan")
            print(f"[{src_name}] Target={wiki_cfg:3s} | ZS {metric_name}={zsv:.4f} | FS{args.shots} {metric_name}={fsv:.4f}")

            # ✅ 重点：释放 few-shot 显存占用
            del fs_eval_trainer, fs_trainer, few_model, tok_few
            hard_free_gpu()

        del base_model
        hard_free_gpu()

    csv_path = os.path.join(args.output_dir, "wikiann_transfer_results.csv")
    json_path = os.path.join(args.output_dir, "wikiann_transfer_results.json")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Saved CSV:  {csv_path}")
    print(f"✅ Saved JSON: {json_path}")
    print("Done.")


if __name__ == "__main__":
    main()
