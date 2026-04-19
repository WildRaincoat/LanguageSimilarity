#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

LANG_CODE_TO_LID_LABEL = {
    # ===== 已有语言（保留） =====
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
    "ben_Beng": "Bengali",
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
    "jpn_Jpan": "Japanese",
    "kor_Hang": "Korean",

    # ===== 新增语言（补充） =====
    "afr_Latn": "Afrikaans",
    "arb_Arab": "Arabic",
    "azj_Latn": "Azerbaijani",
    "eus_Latn": "Basque",
    "est_Latn": "Estonian",
    "hin_Deva": "Hindi",
    "jav_Latn": "Javanese",
    "lvs_Latn": "Latvian",
    "khk_Cyrl": "Mongolian",
    "pes_Arab": "Persian",
    "swe_Latn": "Swedish",
    "tha_Thai": "Thai",
    "uzn_Latn": "Uzbek",
    "yor_Latn": "Yoruba",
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
    "ben_Beng": "bn-BD",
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
    "jpn_Jpan": "ja-JP",
    "kor_Hang": "ko-KR",

    # ===== 新增语言 =====
    "afr_Latn": "af-ZA",
    "arb_Arab": "ar-SA",
    "azj_Latn": "az-AZ",
    "eus_Latn": "eu-ES",
    "est_Latn": "et-EE",
    "hin_Deva": "hi-IN",
    "jav_Latn": "jv-ID",
    "lvs_Latn": "lv-LV",
    "khk_Cyrl": "mn-MN",
    "pes_Arab": "fa-IR",
    "swe_Latn": "sv-SE",
    "tha_Thai": "th-TH",
    "uzn_Latn": "uz-UZ",
    "yor_Latn": "yo-NG",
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

def safe_load(locale: str):
    try:
        return load_dataset("AmazonScience/massive", locale)
    except Exception:
        return None

def hard_free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_root", type=str, default="/ACL_exp/LS_Downstream/XLM-MASSIVE/massive_intent",
                    help="Folder that contains fine-tuned models, e.g. .../massive_intent/{locale}/")
    ap.add_argument("--output_dir", type=str, default="/ACL_exp/LS_Downstream/EVAL_RESULTS")

    ap.add_argument("--eval_batch", type=int, default=2)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_test_samples", type=int, default=0)

    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    # ✅ 你图里出现的 source 模型（加入到评估列表）
    # 这里的 key 会写到 results["source"] 里
    src_models = {
        "da-DK": os.path.join(args.models_root, "da-DK"),
        "it-IT": os.path.join(args.models_root, "it-IT"),
        "ja-JP": os.path.join(args.models_root, "ja-JP"),
        "sw-KE": os.path.join(args.models_root, "sw-KE"),
        "zh-CN": os.path.join(args.models_root, "zh-CN"),
        "bn-BD": os.path.join(args.models_root, "bn-BD"),
        "ml-IN": os.path.join(args.models_root, "ml-IN"),
        "my-MM": os.path.join(args.models_root, "my-MM"),
    }

    results: List[Dict[str, Any]] = []

    for src_name, src_dir in src_models.items():
        print(f"\n==============================")
        print(f"[MASSIVE ZS EVAL] Source model: {src_name}")
        print(f"Model dir: {src_dir}")
        print(f"==============================")

        if not os.path.isdir(src_dir):
            print(f"[WARN] Missing model dir -> skip: {src_dir}")
            # 保持“保存逻辑”一致：仍然产出记录
            for lang_code, lang_label in LANG_CODE_TO_LID_LABEL.items():
                locale = LANGCODE_TO_MASSIVE_LOCALE.get(lang_code, None)
                results.append({
                    "task": "massive_intent",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_locale": locale,
                    "setting": "zero-shot",
                    "accuracy": None,
                    "status": "skipped_missing_model_dir",
                })
            continue

        tokenizer = AutoTokenizer.from_pretrained(src_dir, use_fast=True)
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        base_model = AutoModelForSequenceClassification.from_pretrained(src_dir)

        zs_args = TrainingArguments(
            output_dir=os.path.join(args.output_dir, "_tmp_massive_zs"),
            per_device_eval_batch_size=args.eval_batch,
            disable_tqdm=True,
            report_to="none",
            fp16=torch.cuda.is_available(),
        )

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
                continue

            test_ds = ds["test"]
            if args.max_test_samples > 0:
                test_ds = test_ds.select(range(min(args.max_test_samples, len(test_ds))))

            tok_test = tokenize_massive(test_ds, tokenizer, args.max_length)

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

            print(f"[{src_name}] Target={locale:5s} | ZS acc={zs_acc:.4f}")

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
