#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import random
from typing import Dict, Any, List, Tuple
from collections import Counter

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_from_disk

# ====== project path ======
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.common import (
    LANG_CODE_TO_LID_LABEL,
    ensure_pad_token,
    save_json_atomic,
)
from utils.noisy_mt5_v3 import add_activation_noise_to_t5_ffn  # <-- decoder-only version you just asked for


# ==========================
# Config
# ==========================
MODEL_NAME = "google/mt5-large"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

# Languages
# LANGS = ["English", "French", "Danish", "Indonesian", "Chinese", "Russian", "Korean"]
LANGS = ["Turkish", "German", "Italian", "English", "French", "Danish", "Chinese", "Russian", "Korean"]
N_PROMPTS_PER_LANG = 20

MAX_NEW_TOKENS = 25
SIGMA_CLEAN = 0.0
N_REPEAT = 10

# sigma multipliers: 0.1x ... 1.0x
SIGMA_MULTS = [i for i in range(1, 11)]

SEED = 42

OUT_DIR = "/ACL_exp/Structure/mT5_sweep"
os.makedirs(OUT_DIR, exist_ok=True)

# Detailed records (large)
OUT_JSON = os.path.join(OUT_DIR, "dep_overlap_records.json")

# Final compact summary
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, "dep_overlap_language_summary.json")

# Stanza resources directory
STANZA_DIR = "/ACL_exp/stanza_resources"

# Escape noise map
ESCAPE_NOISE_JSON = "/ACL_exp/Structure/escape_noise_mt5.json"
FALLBACK_ESCAPE_NOISE = 0.2  # only used if missing; should not happen for your 7 langs

# Save outputs? (these are biggest part of JSON)
SAVE_NOISY_OUTPUTS = True  # 如果 JSON 太大，可以设 False，只保留 clean_output + summary

# Save per-trial metric list? (10 numbers per prompt per sigma)
SAVE_PER_TRIAL_METRICS = False  # 你没要求保存 trial-level；默认关掉减小体积

# Save intermediate progress
SAVE_EVERY_N_PROMPTS = 5


# ==========================
# UD Parser (Stanza pipelines)
# ==========================
LANG_LABEL_TO_STANZA = {
    "Japanese": "ja",
    "Turkish": "tr",
    "Vietnamese": "vi",
    "German": "de",
    "Italian": "it",
    "Afrikaans": "af",
    "Arabic": "ar",
    "Azerbaijani": "az",
    "Basque": "eu",
    "Belarusian": "be",
    "Bengali": "bn",
    "Bulgarian": "bg",
    "Burmese": "my",
    "Chinese": "zh",
    "Danish": "da",
    "English": "en",
    "Estonian": "et",
    "Finnish": "fi",
    "French": "fr",
    "Greek": "el",
    "Hindi": "hi",
    "Hungarian": "hu",
    "Indonesian": "id",
    "Javanese": "jv",
    "Kazakh": "kk",
    "Korean": "ko",
    "Kyrgyz": "ky",
    "Latvian": "lv",
    "Lithuanian": "lt",
    "Malay": "ms",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Mongolian": "mn",
    "Persian": "fa",
    "Polish": "pl",
    "Portuguese": "pt",
    "Romanian": "ro",
    "Russian": "ru",
    "Spanish": "es",
    "Swahili": "sw",
    "Swedish": "sv",
    "Thai": "th",
    "Ukrainian": "uk",
    "Uzbek": "uz",
    "Yoruba": "yo",
}


def load_escape_noise_map(path: str) -> Dict[str, float]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"escape noise json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out = {}
    for k, v in obj.items():
        try:
            out[str(k)] = float(v)
        except Exception:
            continue
    return out


def build_ud_parsers():
    """
    Build one Stanza pipeline per language.
    Parse outputs using the prompt-language pipeline (even if outputs become mixed-language).
    """
    import stanza
    if not os.path.exists(STANZA_DIR):
        raise RuntimeError(f"STANZA_DIR not found: {STANZA_DIR}")

    parsers = {}
    for lab in LANGS:
        lg = LANG_LABEL_TO_STANZA[lab]
        print(f"[Init] Building Stanza pipeline for {lab} ({lg}) ...")
        nlp = stanza.Pipeline(
            lang=lg,
            processors="tokenize,pos,lemma,depparse",
            model_dir=STANZA_DIR,
            verbose=False,
        )
        parsers[lab] = nlp
    return "stanza_multi_lang_pipelines", parsers


def ud_parse(text: str, nlp):
    text = (text or "").strip()
    if not text:
        return [], [], []
    doc = nlp(text)
    upos, heads, deprel = [], [], []
    for sent in doc.sentences:
        for w in sent.words:
            upos.append(w.upos or "X")
            if int(w.head) == 0:
                heads.append(-1)
            else:
                heads.append(int(w.head) - 1)
            deprel.append(w.deprel or "dep")
    return upos, heads, deprel


# ==========================
# Metrics (DEP overlaps)
# ==========================
def edges_from_parse(upos: List[str], heads: List[int], deprel: List[str]):
    labeled = []
    unlabeled = []
    n = min(len(upos), len(heads), len(deprel))
    for i in range(n):
        dep_u = upos[i] or "X"
        h = heads[i]
        head_u = "ROOT" if (h is None or h < 0 or h >= n) else (upos[h] or "X")
        rel = deprel[i] or "dep"
        labeled.append((head_u, dep_u, rel))
        unlabeled.append((head_u, dep_u))
    return labeled, unlabeled


def multiset_overlap_ratio(base: List[Tuple], other: List[Tuple]) -> float:
    if not base:
        return 1.0
    cb = Counter(base)
    co = Counter(other)
    inter = 0
    for k, vb in cb.items():
        inter += min(vb, co.get(k, 0))
    return float(inter / len(base))


# ==========================
# Generation (mT5: seq2seq)
# ==========================
@torch.no_grad()
def mt5_generate_batch(tokenizer, model, device, prompts: List[str], max_new_tokens: int) -> List[str]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    gen_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    outs: List[str] = []
    for i in range(len(prompts)):
        out = tokenizer.decode(gen_ids[i].tolist(), skip_special_tokens=True)
        outs.append((out or "").strip())
    return outs


def build_mt5(device: torch.device, sigma: float):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer = ensure_pad_token(tokenizer)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )

    # <-- 关键：只在 decoder 的 FFN 上注入噪声（你刚刚要的版本）
    add_activation_noise_to_t5_ffn(model, float(sigma))

    model.to(device)
    model.eval()
    return tokenizer, model


# ==========================
# FLORES sampling
# ==========================
def load_text_pool_for_label(ds, label: str) -> List[str]:
    sentence_cols = [c for c in ds.column_names if c.startswith("sentence_")]
    clean_cols = [c.replace("sentence_", "") for c in sentence_cols]
    clean_to_orig = {clean_cols[i]: sentence_cols[i] for i in range(len(clean_cols))}

    codes = [code for code, lab in LANG_CODE_TO_LID_LABEL.items()
             if lab == label and code in clean_to_orig]

    texts: List[str] = []
    for code in codes:
        col = clean_to_orig[code]
        for ex in ds:
            t = ex.get(col, None)
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())
    random.shuffle(texts)
    return texts


# ==========================
# Main
# ==========================
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Init] Loading escape noise map: {ESCAPE_NOISE_JSON}")
    escape_map = load_escape_noise_map(ESCAPE_NOISE_JSON)

    print("[Init] Building UD parsers ...")
    ud_backend, ud_parsers = build_ud_parsers()
    print(f"[Init] UD backend = {ud_backend}")

    flores_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    print(f"[Init] Loading dataset from: {flores_path}")
    ds = load_from_disk(flores_path)

    # Pre-sample prompts once per language (so all sigma share same prompts)
    lang_prompts: Dict[str, List[str]] = {}
    for lang in LANGS:
        pool = load_text_pool_for_label(ds, lang)
        prompts = pool[:N_PROMPTS_PER_LANG]
        if len(prompts) < N_PROMPTS_PER_LANG:
            print(f"[WARN] {lang}: only {len(prompts)} prompts available.")
        lang_prompts[lang] = prompts

    # Build clean model once
    print("[Init] Building clean model (sigma=0) ...")
    tok_clean, model_clean = build_mt5(device, SIGMA_CLEAN)

    # --------- output structures ---------
    records: Dict[str, Any] = {
        "meta": {
            "model": MODEL_NAME,
            "flores_dir": FLORES_DIR,
            "flores_split": FLOORES_SPLIT if False else FLORES_SPLIT,  # keep exact variable
            "langs": LANGS,
            "n_prompts_per_lang": N_PROMPTS_PER_LANG,
            "max_new_tokens": MAX_NEW_TOKENS,
            "sigma_clean": SIGMA_CLEAN,
            "n_repeat": N_REPEAT,
            "sigma_mults": SIGMA_MULTS,
            "ud_backend": ud_backend,
            "stanza_dir": STANZA_DIR,
            "escape_noise_json": ESCAPE_NOISE_JSON,
            "fallback_escape_noise": FALLBACK_ESCAPE_NOISE,
            "save_noisy_outputs": SAVE_NOISY_OUTPUTS,
            "save_per_trial_metrics": SAVE_PER_TRIAL_METRICS,
            "seed": SEED,
            "notes": {
                "sigma_noisy_policy": "sigma_noisy = mult * escape_noise[language]",
                "metrics": ["dep_overlap_labeled", "dep_overlap_uas"],
                "parser_policy": "parse outputs with prompt-language parser",
                "noise_injection": "decoder-only FFN activation noise for mT5",
            },
        },
        "per_language_escape": {},
        "records": {}  # records[mult][lang] = list of prompt records
    }

    summary: Dict[str, Any] = {
        "meta": records["meta"],
        "per_language_escape": {},
        "summary": {}  # summary[mult][lang] = {means/stds}
    }

    # fill escape map info
    for lang in LANGS:
        esc = escape_map.get(lang, None)
        if esc is None:
            esc = float(FALLBACK_ESCAPE_NOISE)
            print(f"[WARN] escape noise missing for {lang} -> fallback escape={esc}")
        records["per_language_escape"][lang] = float(esc)
        summary["per_language_escape"][lang] = float(esc)

    print("\n[Run] ===== Sigma sweep start =====")
    for mult in SIGMA_MULTS:
        mult_key = f"{mult:.1f}x"
        print(f"\n[Run] === mult={mult_key} ===")

        records["records"].setdefault(mult_key, {})
        summary["summary"].setdefault(mult_key, {})

        # per-mult language-level aggregation containers
        for lang in LANGS:
            records["records"][mult_key].setdefault(lang, [])

        # For each language: build noisy model with sigma = mult * escape
        for lang in LANGS:
            esc = records["per_language_escape"][lang]
            sigma_noisy = float(mult) * float(esc)

            print(f"[Run] {lang}: escape={esc:.6f}, sigma={sigma_noisy:.6f}")
            nlp = ud_parsers[lang]
            prompts = lang_prompts[lang]

            # build noisy model for this (lang, mult)
            tok_noisy, model_noisy = build_mt5(device, sigma_noisy)

            # sample-level metric list for language-level summary
            sample_means_labeled = []
            sample_means_uas = []

            for pi, prompt in enumerate(prompts):
                clean_out = mt5_generate_batch(tok_clean, model_clean, device, [prompt], MAX_NEW_TOKENS)[0]
                noisy_outs = mt5_generate_batch(tok_noisy, model_noisy, device, [prompt] * N_REPEAT, MAX_NEW_TOKENS)

                # parse clean once
                c_upos, c_heads, c_deprel = ud_parse(clean_out, nlp)
                c_labeled, c_uas = edges_from_parse(c_upos, c_heads, c_deprel)

                # per-trial overlaps
                overlaps_labeled = []
                overlaps_uas = []

                for no in noisy_outs:
                    n_upos, n_heads, n_deprel = ud_parse(no, nlp)
                    n_labeled, n_uas = edges_from_parse(n_upos, n_heads, n_deprel)

                    m_las = multiset_overlap_ratio(c_labeled, n_labeled)
                    m_uas = multiset_overlap_ratio(c_uas, n_uas)

                    overlaps_labeled.append(m_las)
                    overlaps_uas.append(m_uas)

                # sample-level mean over trials
                s_las = float(np.mean(overlaps_labeled)) if overlaps_labeled else 0.0
                s_uas = float(np.mean(overlaps_uas)) if overlaps_uas else 0.0

                sample_means_labeled.append(s_las)
                sample_means_uas.append(s_uas)

                rec = {
                    "prompt": prompt,
                    "mult": float(mult),
                    "escape_noise": float(esc),
                    "sigma_noisy": float(sigma_noisy),
                    "clean_output": clean_out,
                    "summary": {
                        "dep_overlap_labeled_mean_over_trials": s_las,
                        "dep_overlap_uas_mean_over_trials": s_uas,
                        "dep_overlap_labeled_std_over_trials": float(np.std(overlaps_labeled)) if overlaps_labeled else 0.0,
                        "dep_overlap_uas_std_over_trials": float(np.std(overlaps_uas)) if overlaps_uas else 0.0,
                    }
                }

                if SAVE_NOISY_OUTPUTS:
                    rec["noisy_outputs"] = noisy_outs

                if SAVE_PER_TRIAL_METRICS:
                    rec["per_trial_metrics"] = {
                        "dep_overlap_labeled": overlaps_labeled,
                        "dep_overlap_uas": overlaps_uas,
                    }

                records["records"][mult_key][lang].append(rec)

                # progress print (每 10 个样本打印一次)
                if (pi + 1) % 10 == 0 or (pi + 1) == len(prompts):
                    print(f"  [{lang}][{pi+1}/{len(prompts)}] "
                          f"DEP(L)={s_las:.3f} DEP(UAS)={s_uas:.3f}")

                # periodic save for large runs
                if (pi + 1) % SAVE_EVERY_N_PROMPTS == 0:
                    save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)

            # language-level aggregation for this (mult, lang)
            if len(sample_means_labeled) > 0:
                lang_sum = {
                    "n_prompts": int(len(sample_means_labeled)),
                    "escape_noise": float(esc),
                    "sigma_noisy": float(sigma_noisy),
                    "dep_overlap_labeled_mean": float(np.mean(sample_means_labeled)),
                    "dep_overlap_labeled_std": float(np.std(sample_means_labeled)),
                    "dep_overlap_uas_mean": float(np.mean(sample_means_uas)),
                    "dep_overlap_uas_std": float(np.std(sample_means_uas)),
                }
            else:
                lang_sum = {
                    "n_prompts": 0,
                    "escape_noise": float(esc),
                    "sigma_noisy": float(sigma_noisy),
                    "dep_overlap_labeled_mean": None,
                    "dep_overlap_labeled_std": None,
                    "dep_overlap_uas_mean": None,
                    "dep_overlap_uas_std": None,
                }

            summary["summary"][mult_key][lang] = lang_sum

            print(f"[LangSummary][{mult_key}][{lang}] "
                  f"DEP(L)={lang_sum['dep_overlap_labeled_mean']:.3f}±{lang_sum['dep_overlap_labeled_std']:.3f} | "
                  f"DEP(UAS)={lang_sum['dep_overlap_uas_mean']:.3f}±{lang_sum['dep_overlap_uas_std']:.3f}")

            # cleanup noisy model for this language
            del model_noisy
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # save after each language
            save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
            save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

        # save after each multiplier
        save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
        save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    # cleanup clean model
    del model_clean
    if device.type == "cuda":
        torch.cuda.empty_cache()

    save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
    save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    print("\n[Done]")
    print(f"  Detailed records saved to: {OUT_JSON}")
    print(f"  Final summary saved to:   {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
