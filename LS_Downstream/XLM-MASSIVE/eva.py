#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# ✅ 减少显存碎片（非常有用）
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
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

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

LANGCODE_TO_MASSIVE_LOCALE = {
    "mya_Mymr": "my-MM",
    "fin_Latn": "fi-FI",
    "hun_Latn": "hu-HU",
    "ron_Latn": "ro-RO",
    "fra_Latn": "fr-FR",
    "ita_Latn": "it-IT",
    "por_Latn": "pt-PT",
    "spa_Latn": "es-ES",
    "deu_Latn": "de-DE",
    "dan_Latn": "da-DK",
    "eng_Latn": "en-US",
    "tur_Latn": "tr-TR",
    "ind_Latn": "id-ID",
    "zsm_Latn": "ms-MY",
    "swh_Latn": "sw-KE",
    "lit_Latn": None,
    "pol_Latn": "pl-PL",
    "mar_Deva": None,
    "mal_Mlym": "ml-IN",
    "tam_Taml": "ta-IN",
    "ben_Beng": "bn-BD",
    "heb_Hebr": "he-IL",
    "zho_Hans": "zh-CN",
    "zho_Hant": "zh-TW",
    "vie_Latn": "vi-VN",
    "kaz_Cyrl": None,
    "kir_Cyrl": None,
    "bul_Cyrl": None,
    "rus_Cyrl": "ru-RU",
    "bel_Cyrl": None,
    "ukr_Cyrl": None,
    "ell_Grek": "el-GR",
    "hye_Armn": "hy-AM",
    "jpn_Jpan": "ja-JP",
    "kor_Hang": "ko-KR",
}

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_accuracy(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float((preds == labels).mean())}

def tokenize_massive(ds, tokenizer, max_length: int):
    def tok_fn(examples: Dict[str, Any]):
        return tokenizer(examples["utt"], truncation=True, max_length=max_length)
    tok = ds.map(tok_fn, batched=True)
    tok = tok.rename_column("intent", "labels")
    keep = {"input_ids", "attention_mask", "labels"}
    drop = [c for c in tok.column_names if c not in keep]
    return tok.remove_columns(drop)

def sample_k(train_ds, k: int, seed: int):
    n = len(train_ds)
    kk = min(k, n)
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    return train_ds.select(idx[:kk])

def safe_load(locale: str):
    try:
        return load_dataset("AmazonScience/massive", locale)
    except Exception:
        return None

def hard_free_gpu():
    # ✅ 释放 Python 引用 + CUDA cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_ml", type=str, default="/ACL_exp/LS_Downstream/XLM-MASSIVE/massive_intent/ml-IN")
    ap.add_argument("--src_my", type=str, default="/ACL_exp/LS_Downstream/XLM-MASSIVE/massive_intent/my-MM")
    ap.add_argument("--src_bn", type=str, default="/ACL_exp/LS_Downstream/XLM-MASSIVE/massive_intent/bn-BD")
    ap.add_argument("--output_dir", type=str, default="/ACL_exp/LS_Downstream/EVAL_RESULTS")

    ap.add_argument("--shots", type=int, default=32)
    ap.add_argument("--fewshot_epochs", type=float, default=10.0)
    ap.add_argument("--fewshot_lr", type=float, default=2e-5)
    ap.add_argument("--fewshot_batch", type=int, default=2)

    ap.add_argument("--eval_batch", type=int, default=2)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--max_test_samples", type=int, default=0)
    ap.add_argument("--fewshot_use_fp16", action="store_true",
                    help="默认关！如果你显存够再开。")
    ap.add_argument("--fewshot_adafactor", action="store_true",
                    help="默认建议开：更省显存。")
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
        print(f"[MASSIVE EVAL] Source model: {src_name}")
        print(f"Model dir: {src_dir}")
        print(f"==============================")

        tokenizer = AutoTokenizer.from_pretrained(src_dir, use_fast=True)
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # ✅ zero-shot eval 用一个 base_model 常驻 GPU（省加载时间）
        base_model = AutoModelForSequenceClassification.from_pretrained(src_dir)

        for lang_code, lang_label in LANG_CODE_TO_LID_LABEL.items():
            locale = LANGCODE_TO_MASSIVE_LOCALE.get(lang_code, None)

            if locale is None:
                results.append({
                    "task": "massive_intent",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_locale": None,
                    "setting": "zero-shot",
                    "accuracy": None,
                    "status": "skipped_not_in_massive",
                })
                results.append({
                    "task": "massive_intent",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_locale": None,
                    "setting": f"few-shot-{args.shots}",
                    "accuracy": None,
                    "status": "skipped_not_in_massive",
                })
                continue

            ds = safe_load(locale)
            if ds is None:
                results.append({
                    "task": "massive_intent",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_locale": locale,
                    "setting": "zero-shot",
                    "accuracy": None,
                    "status": "skipped_load_failed",
                })
                results.append({
                    "task": "massive_intent",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_locale": locale,
                    "setting": f"few-shot-{args.shots}",
                    "accuracy": None,
                    "status": "skipped_load_failed",
                })
                continue

            test_ds = ds["test"]
            train_ds = ds["train"]
            if args.max_test_samples > 0:
                test_ds = test_ds.select(range(min(args.max_test_samples, len(test_ds))))

            tok_test = tokenize_massive(test_ds, tokenizer, args.max_length)

            # -------- Zero-shot --------
            zs_args = TrainingArguments(
                output_dir=os.path.join(args.output_dir, "_tmp_massive_zs"),
                per_device_eval_batch_size=args.eval_batch,
                disable_tqdm=True,
                report_to="none",
                fp16=torch.cuda.is_available(),  # eval 开 fp16 一般没问题
            )
            zs_trainer = Trainer(
                model=base_model,
                args=zs_args,
                eval_dataset=tok_test,
                tokenizer=tokenizer,
                data_collator=data_collator,
                compute_metrics=compute_accuracy,
            )
            zs_metrics = zs_trainer.evaluate()
            zs_acc = float(zs_metrics.get("eval_accuracy", 0.0))

            results.append({
                "task": "massive_intent",
                "source": src_name,
                "target_lang_code": lang_code,
                "target_lang_label": lang_label,
                "target_locale": locale,
                "setting": "zero-shot",
                "accuracy": zs_acc,
                "status": "ok",
            })

            # -------- Few-shot (OOM safe) --------
            few_train = sample_k(train_ds, args.shots, seed=args.seed + 7)
            tok_few = tokenize_massive(few_train, tokenizer, args.max_length)

            # ✅ 每个 target 都重新 load 一份模型（独立），训练完彻底释放
            few_model = AutoModelForSequenceClassification.from_pretrained(src_dir)

            fs_args = TrainingArguments(
                output_dir=os.path.join(args.output_dir, "_tmp_massive_fs"),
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

                # ✅ few-shot 默认关 fp16（大幅降低显存峰值）
                fp16=(torch.cuda.is_available() and args.fewshot_use_fp16),

                # ✅ 更省显存的优化器（建议开）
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

            # eval adapted model
            fs_eval_trainer = Trainer(
                model=few_model,
                args=zs_args,
                eval_dataset=tok_test,
                tokenizer=tokenizer,
                data_collator=data_collator,
                compute_metrics=compute_accuracy,
            )
            fs_metrics = fs_eval_trainer.evaluate()
            fs_acc = float(fs_metrics.get("eval_accuracy", 0.0))

            results.append({
                "task": "massive_intent",
                "source": src_name,
                "target_lang_code": lang_code,
                "target_lang_label": lang_label,
                "target_locale": locale,
                "setting": f"few-shot-{args.shots}",
                "accuracy": fs_acc,
                "status": "ok",
            })

            print(f"[{src_name}] Target={locale:5s} | ZS acc={zs_acc:.4f} | FS{args.shots} acc={fs_acc:.4f}")

            # ✅ 重点：释放 few-shot 的所有 GPU 占用
            del fs_eval_trainer, fs_trainer, few_model, tok_few
            hard_free_gpu()

        # ✅ source 结束也释放 trainer 引用（base_model 可留到最后也行）
        del base_model
        hard_free_gpu()

    csv_path = os.path.join(args.output_dir, "massive_transfer_results.csv")
    json_path = os.path.join(args.output_dir, "massive_transfer_results.json")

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
