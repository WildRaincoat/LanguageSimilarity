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
    "ben_Beng": "bn",
    "zho_Hans": "zh",
    "zho_Hant": "zh",  # WikiANN 不区分简繁
    "vie_Latn": "vi",
    "kaz_Cyrl": "kk",
    "kir_Cyrl": "ky",
    "bul_Cyrl": "bg",
    "rus_Cyrl": "ru",
    "bel_Cyrl": "be",
    "ukr_Cyrl": "uk",
    "ell_Grek": "el",
    "jpn_Jpan": "ja",
    "kor_Hang": "ko",

    # ===== 新增语言 =====
    "afr_Latn": "af",
    "arb_Arab": "ar",
    "azj_Latn": "az",
    "eus_Latn": "eu",
    "est_Latn": "et",
    "hin_Deva": "hi",
    "jav_Latn": "jv",
    "lvs_Latn": "lv",
    "khk_Cyrl": "mn",
    "pes_Arab": "fa",
    "swe_Latn": "sv",
    "tha_Thai": "th",
    "uzn_Latn": "uz",
    "yor_Latn": "yo",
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

def tokenize_and_align_labels(examples: Dict[str, Any], tokenizer, label_all_tokens: bool, max_length: int) -> Dict[str, Any]:
    """
    WikiANN provides:
      - tokens: List[str]
      - ner_tags: List[int]
    Align word-level labels to subword pieces.
    """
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

def build_metrics(id2label: Dict[int, str]):
    """
    Prefer entity-level F1 (seqeval) if available.
    Otherwise fallback to token_acc.
    """
    if _HAS_EVALUATE:
        seqeval = evaluate.load("seqeval")

        def compute_metrics(p):
            predictions, labels = p
            predictions = np.argmax(predictions, axis=2)

            true_predictions, true_labels = [], []
            for pred_seq, lab_seq in zip(predictions, labels):
                cur_preds, cur_labs = [], []
                for pred_id, lab_id in zip(pred_seq, lab_seq):
                    if lab_id == -100:
                        continue
                    cur_preds.append(id2label[int(pred_id)])
                    cur_labs.append(id2label[int(lab_id)])
                true_predictions.append(cur_preds)
                true_labels.append(cur_labs)

            res = seqeval.compute(predictions=true_predictions, references=true_labels)
            return {
                "f1": res.get("overall_f1", 0.0),
                "precision": res.get("overall_precision", 0.0),
                "recall": res.get("overall_recall", 0.0),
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
    ap.add_argument("--models_root", type=str, default="/ACL_exp/LS_Downstream/XLM-NER/wikiann_ner",
                    help="Folder that contains fine-tuned NER models, e.g. .../wikiann_ner/{cfg}/")
    ap.add_argument("--output_dir", type=str, default="/ACL_exp/LS_Downstream/EVAL_RESULTS")

    ap.add_argument("--eval_batch", type=int, default=2)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_test_samples", type=int, default=0)
    ap.add_argument("--label_all_tokens", action="store_true")

    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    # ✅ 依据你截图：ar, da, it, ja, ru, sw, tr, zh
    src_models = {
        "da": os.path.join(args.models_root, "da"),
        "it": os.path.join(args.models_root, "it"),
        "ja": os.path.join(args.models_root, "ja"),
        "sw": os.path.join(args.models_root, "sw"),
        "zh": os.path.join(args.models_root, "zh"),
        "ml": os.path.join(args.models_root, "ml"),
        "bn": os.path.join(args.models_root, "bn"),
        "my": os.path.join(args.models_root, "my"),
    }

    results: List[Dict[str, Any]] = []

    for src_name, src_dir in src_models.items():
        print(f"\n==============================")
        print(f"[WIKIANN ZS EVAL] Source model: {src_name}")
        print(f"Model dir: {src_dir}")
        print(f"==============================")

        if not os.path.isdir(src_dir):
            print(f"[WARN] Missing model dir -> skip: {src_dir}")
            for lang_code, lang_label in LANG_CODE_TO_LID_LABEL.items():
                cfg = LANGCODE_TO_WIKIANN.get(lang_code, None)
                results.append({
                    "task": "wikiann_ner",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_wikiann_cfg": cfg,
                    "setting": "zero-shot",
                    "metric": "f1",
                    "value": None,
                    "status": "skipped_missing_model_dir",
                })
            continue

        tokenizer = AutoTokenizer.from_pretrained(src_dir, use_fast=True)
        data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
        model = AutoModelForTokenClassification.from_pretrained(src_dir)

        # id2label
        if isinstance(model.config.id2label, dict) and len(model.config.id2label) > 0:
            id2label = {int(k): v for k, v in model.config.id2label.items()}
        else:
            id2label = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG", 5: "B-LOC", 6: "I-LOC"}

        metric_fn, metric_name = build_metrics(id2label)

        eval_args = TrainingArguments(
            output_dir=os.path.join(args.output_dir, "_tmp_wikiann_zs"),
            per_device_eval_batch_size=args.eval_batch,
            disable_tqdm=True,
            report_to="none",
            fp16=torch.cuda.is_available(),
        )

        def map_fn(batch):
            return tokenize_and_align_labels(batch, tokenizer, args.label_all_tokens, args.max_length)

        for lang_code, lang_label in LANG_CODE_TO_LID_LABEL.items():
            cfg = LANGCODE_TO_WIKIANN.get(lang_code, None)

            if cfg is None:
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
                continue

            ds = safe_load_wikiann(cfg)
            if ds is None:
                results.append({
                    "task": "wikiann_ner",
                    "source": src_name,
                    "target_lang_code": lang_code,
                    "target_lang_label": lang_label,
                    "target_wikiann_cfg": cfg,
                    "setting": "zero-shot",
                    "metric": metric_name,
                    "value": None,
                    "status": "skipped_load_failed",
                })
                continue

            test_ds = ds["test"]
            if args.max_test_samples > 0:
                test_ds = test_ds.select(range(min(args.max_test_samples, len(test_ds))))

            tok_test = test_ds.map(map_fn, batched=True, remove_columns=test_ds.column_names)

            trainer = Trainer(
                model=model,
                args=eval_args,
                eval_dataset=tok_test,
                tokenizer=tokenizer,
                data_collator=data_collator,
                compute_metrics=metric_fn,
            )
            m = trainer.evaluate()
            val = m.get(f"eval_{metric_name}", None)

            results.append({
                "task": "wikiann_ner",
                "source": src_name,
                "target_lang_code": lang_code,
                "target_lang_label": lang_label,
                "target_wikiann_cfg": cfg,
                "setting": "zero-shot",
                "metric": metric_name,
                "value": float(val) if val is not None else None,
                "status": "ok",
            })

            if val is not None:
                print(f"[{src_name}] Target={cfg:3s} | ZS {metric_name}={float(val):.4f}")

        del model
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
