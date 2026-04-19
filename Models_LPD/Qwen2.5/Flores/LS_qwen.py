#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import random
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_from_disk

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs):
        return x

from utils.common import (
    # language set (34 langs)
    LANG_CODE_TO_LID_LABEL,
    TARGET_LID_LABELS,

    # shared token table
    load_shared_token_probs,

    # LID
    load_lid_model,
    detect_language,  # ✅ 用于检测“生成回复”的语言

    # token->language weights
    build_token_language_weights,

    # tokenizer helpers
    ensure_pad_token,
    get_special_token_ids,

    # probs aggregation
    aggregate_token_probs_to_language_probs,

    # resume/save
    load_escape_sigma,
    save_escape_sigma,
    load_half_similarity,
    save_similarity_progress,
)

# ✅ 使用你现成的 noisy_qwen.py
from utils.noisy_qwen import add_noise_to_qwen_mlp_activations


# ==========================
# Config (Qwen2.5-1.5B)
# ==========================
MODEL_NAME = "Qwen/Qwen2.5-1.5B"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

OUTPUT_DIR = "/ACL_exp/Models_LPD/Qwen/Flores"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIMILARITY_JSON = os.path.join(OUTPUT_DIR, "language_similarity_qwen.json")
ESCAPE_NOISE_JSON = os.path.join(OUTPUT_DIR, "escape_noise_qwen.json")

TOKEN_LANG_WEIGHTS_JSON = os.path.join(OUTPUT_DIR, "token_lang_weights_qwen.json")
SHARED_TOKENS_JSON = os.path.join(OUTPUT_DIR, "qwen2_5_shared_tokens_v2.json")

LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"

SAMPLES_PER_LANG_ESCAPE = 100
SIGMA_GRID = np.arange(0.01, 0.25, 0.01).tolist()
SEED = 42

# Stage2 仍然只关心 34 种语言
ALLOWED_LANGS = set(TARGET_LID_LABELS)

# Stage1 baseline 样本筛选：最多尝试多少条原始样本（防止极端语言卡死）
MAX_BASELINE_TRIES_MULT = 10

# Stage1：Qwen 直接生成句子
MAX_NEW_TOKENS_STAGE1 = 25


# ==========================
# Data loading
# ==========================
def load_texts_all_and_small():
    flores_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    print(f"\n[Data] Loading dataset from: {flores_path}")
    ds = load_from_disk(flores_path)

    sentence_cols = [c for c in ds.column_names if c.startswith("sentence_")]
    clean_cols = [c.replace("sentence_", "") for c in sentence_cols]
    clean_to_orig = {clean_cols[i]: sentence_cols[i] for i in range(len(clean_cols))}
    missing_codes = [code for code in LANG_CODE_TO_LID_LABEL.keys() if code not in clean_to_orig]
    if missing_codes:
        print("[Data][Warning] Missing language codes in dataset columns:")
        for m in missing_codes:
            print("  -", m)

    lang_to_all = {lab: [] for lab in TARGET_LID_LABELS}
    lang_to_small = {lab: [] for lab in TARGET_LID_LABELS}

    for lang_code, lab in LANG_CODE_TO_LID_LABEL.items():
        if lang_code not in clean_to_orig:
            continue
        col = clean_to_orig[lang_code]
        texts = [ex[col] for ex in ds if isinstance(ex[col], str) and ex[col].strip()]
        random.shuffle(texts)
        lang_to_all[lab].extend(texts)
        lang_to_small[lab].extend(texts[:SAMPLES_PER_LANG_ESCAPE])

    print("\n[Data] Samples per language:")
    for lab in TARGET_LID_LABELS:
        print(f"  - {lab}: {len(lang_to_small[lab])} small / {len(lang_to_all[lab])} all")

    return lang_to_all, lang_to_small


# ==========================
# Model builder (CausalLM + noise via utils/noisy_qwen.py)
# ==========================
def build_noisy_qwen_causallm(sigma: float, device: torch.device):
    print(f"\n[Model] Loading {MODEL_NAME} with sigma={sigma} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer = ensure_pad_token(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )

    # ✅ 关键：用你 noisy_qwen.py 的 MLP-only 激活替换方式注入噪声
    add_noise_to_qwen_mlp_activations(model, float(sigma))

    model.to(device)
    model.eval()

    # quick stochasticity check (debug)
    with torch.no_grad():
        test_ids = torch.randint(low=0, high=min(tokenizer.vocab_size, 32000), size=(1, 16), device=device)
        out1 = model(input_ids=test_ids).logits
        out2 = model(input_ids=test_ids).logits
        diff = (out1 - out2).abs().mean().item()
    print(f"[Debug] sigma={sigma:.2f}, mean |logits1 - logits2| = {diff:.6e}")

    return tokenizer, model


# ==========================
# Stage1: Qwen direct generation
# ==========================
def qwen_generate_reply(
    tokenizer,
    model,
    device,
    text: str,
    max_new_tokens: int = 25,
) -> str:
    """
    直接用 Qwen 生成回复（greedy）。激活噪声会让输出随 sigma 变化而“漂移”。
    """
    enc = tokenizer(text, return_tensors="pt", truncation=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_part = gen_ids[0, input_ids.size(1):]
    out = tokenizer.decode(new_part.tolist(), skip_special_tokens=True)
    return (out or "").strip()


def detect_text_lang_label(
    text: str,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
) -> str:
    lab, _ = detect_language(
        text,
        lid_tokenizer,
        lid_model,
        lid_id2label,
        lid_device,
        short_latin_max_len=2,
        top1_top2_margin=0.1,
    )
    return lab


def pick_baseline_consistent_samples(
    src_lang: str,
    all_texts: list,
    tokenizer0,
    model0,
    device,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    needed: int,
    max_new_tokens: int,
):
    """
    从 all_texts 中挑 needed 条，使得 sigma=0 时，Qwen 生成的回复语言 == src_lang。
    """
    picked = []
    tries = 0
    max_tries = max(needed * MAX_BASELINE_TRIES_MULT, needed)

    for text in all_texts:
        if len(picked) >= needed:
            break
        tries += 1
        if tries > max_tries:
            break

        reply = qwen_generate_reply(tokenizer0, model0, device, text, max_new_tokens=max_new_tokens)
        if not reply:
            continue

        out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
        if out_lang == src_lang:
            picked.append(text)

    if len(picked) < needed:
        print(f"[Stage1][Baseline] {src_lang}: picked {len(picked)}/{needed} baseline-consistent samples (tries={tries}, pool={len(all_texts)})")
    else:
        print(f"[Stage1][Baseline] {src_lang}: picked {len(picked)}/{needed} baseline-consistent samples")

    return picked


def compute_escape_sigma_multi_language_global_sigma_loop(
    langs_needed: list,
    baseline_samples_by_lang: dict,
    device,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    max_new_tokens: int,
):
    """
    ✅ 改进版 Stage1：
    - 对每个 sigma 只加载一次 noisy Qwen
    - 在该 sigma 下把所有语言尚未 escape 的 samples 一次性跑完
    - 每个 sample 记录“首次 escape 的 sigma”
    - 每个语言的 escape_sigma = 该语言样本的 first_escape_sigma 的平均
    """
    first_confuse_sigma_by_lang = {}
    total_samples = 0
    for lang in langs_needed:
        samples = baseline_samples_by_lang.get(lang, [])
        first_confuse_sigma_by_lang[lang] = [None] * len(samples)
        total_samples += len(samples)

    if total_samples == 0:
        return {lang: SIGMA_GRID[-1] for lang in langs_needed}, {}

    global_confused_counts = {}
    per_lang_confused_counts = {lang: {} for lang in langs_needed}

    num_confused_global = 0
    num_confused_by_lang = {lang: 0 for lang in langs_needed}

    active_langs = set([lang for lang in langs_needed if len(baseline_samples_by_lang.get(lang, [])) > 0])

    for sigma in SIGMA_GRID:
        if not active_langs:
            break

        tokenizer, model = build_noisy_qwen_causallm(float(sigma), device)

        newly_confused_global = 0
        newly_confused_by_lang = {lang: 0 for lang in active_langs}

        for lang in list(active_langs):
            samples = baseline_samples_by_lang.get(lang, [])
            flags = first_confuse_sigma_by_lang[lang]
            if not samples:
                active_langs.discard(lang)
                continue

            if num_confused_by_lang[lang] >= len(samples):
                active_langs.discard(lang)
                continue

            for i, text in enumerate(samples):
                if flags[i] is not None:
                    continue

                reply = qwen_generate_reply(tokenizer, model, device, text, max_new_tokens=max_new_tokens)
                out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)

                if out_lang != lang:
                    flags[i] = float(sigma)
                    newly_confused_by_lang[lang] += 1
                    newly_confused_global += 1

            num_confused_by_lang[lang] += newly_confused_by_lang[lang]
            if num_confused_by_lang[lang] >= len(samples):
                active_langs.discard(lang)

        num_confused_global += newly_confused_global
        global_confused_counts[float(sigma)] = int(num_confused_global)
        for lang in langs_needed:
            per_lang_confused_counts[lang][float(sigma)] = int(num_confused_by_lang.get(lang, 0))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for lang in langs_needed:
        flags = first_confuse_sigma_by_lang[lang]
        for i in range(len(flags)):
            if flags[i] is None:
                flags[i] = float(SIGMA_GRID[-1])

    escape_sigma_out = {}
    for lang in langs_needed:
        flags = first_confuse_sigma_by_lang[lang]
        if not flags:
            escape_sigma_out[lang] = float(SIGMA_GRID[-1])
        else:
            escape_sigma_out[lang] = float(sum(flags) / len(flags))

    debug_counts = {
        "global_confused_counts": global_confused_counts,
        "per_lang_confused_counts": per_lang_confused_counts,
    }
    return escape_sigma_out, debug_counts


# ==========================
# Stage2 helper for CausalLM (UPDATED):
# full prompt -> next-token (first generated token) distribution
# ==========================
def causal_first_generated_token_probs_full_prompt(
    tokenizer,
    model,
    device,
    text: str,
):
    """
    ✅ 为了和 mGPT 对齐：不再随机截断 prefix。
    直接把完整输入 prompt 喂给 CausalLM，然后取最后位置 logits：
      P(next_token | full_prompt, sigma)
    这就是“模型生成的第一个 token”的概率分布（在不真正 generate 的情况下）。

    Return: probs (Tensor[V]) on CPU, or None if too short.
    """
    enc = tokenizer(text, return_tensors="pt", truncation=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # 至少要有 1 个 token 才能定义 next-token 分布
    if input_ids.size(1) < 1:
        return None

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # [1, L, V]
    next_logits = logits[0, -1].float().cpu()  # next token after full prompt
    probs = torch.softmax(next_logits, dim=-1)
    return probs


# ==========================
# Main
# ==========================
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lid_device = torch.device("cpu")

    # 1) LID model (XLM-V)
    print("[Main] Loading LID model ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_model.to(lid_device)

    # 2) shared token probs
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_JSON)

    # 3) token -> language weights (cache)
    base_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    base_tokenizer = ensure_pad_token(base_tokenizer)

    token_lang_weights = build_token_language_weights(
        tokenizer=base_tokenizer,
        shared_token_probs=shared_token_probs,
        lid_tokenizer=lid_tokenizer,
        lid_model=lid_model,
        lid_id2label=lid_id2label,
        lid_device=lid_device,
        target_labels=TARGET_LID_LABELS,    # 34 langs
        symbol_label="symbols",
        unknown_label="unknown",
        cache_path=TOKEN_LANG_WEIGHTS_JSON,
        short_latin_max_len=2,
        top1_top2_margin=0.1,
        progress_step_percent=5,
    )

    # 4) dataset
    lang_to_all_texts, _ = load_texts_all_and_small()

    src_langs = [lab for lab in TARGET_LID_LABELS if len(lang_to_all_texts.get(lab, [])) > 0]
    print("\n[Main] Source languages with samples:")
    for lab in src_langs:
        print(f"  - {lab}: {len(lang_to_all_texts[lab])} all")

    # ==================
    # Stage 1: escape sigma (direct generation confusion avg)
    # ==================
    escape_sigma = load_escape_sigma(ESCAPE_NOISE_JSON, src_langs)
    langs_needing_escape = [l for l in src_langs if escape_sigma[l] is None]
    print(f"\n[Stage1] Languages needing escape-noise search: {len(langs_needing_escape)}")

    if langs_needing_escape:
        tok0, model0 = build_noisy_qwen_causallm(0.0, device)

        baseline_samples_by_lang = {}
        for src_lang in langs_needing_escape:
            pool = lang_to_all_texts.get(src_lang, [])
            if not pool:
                baseline_samples_by_lang[src_lang] = []
                continue

            baseline_samples = pick_baseline_consistent_samples(
                src_lang=src_lang,
                all_texts=pool,
                tokenizer0=tok0,
                model0=model0,
                device=device,
                lid_tokenizer=lid_tokenizer,
                lid_model=lid_model,
                lid_id2label=lid_id2label,
                lid_device=lid_device,
                needed=SAMPLES_PER_LANG_ESCAPE,
                max_new_tokens=MAX_NEW_TOKENS_STAGE1,
            )
            baseline_samples_by_lang[src_lang] = baseline_samples

        del model0
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print("\n[Stage1] Global sigma loop over ALL languages' baseline samples (parallel by sigma) ...")
        escape_sigma_new, debug_counts = compute_escape_sigma_multi_language_global_sigma_loop(
            langs_needed=langs_needing_escape,
            baseline_samples_by_lang=baseline_samples_by_lang,
            device=device,
            lid_tokenizer=lid_tokenizer,
            lid_model=lid_model,
            lid_id2label=lid_id2label,
            lid_device=lid_device,
            max_new_tokens=MAX_NEW_TOKENS_STAGE1,
        )

        for src_lang in langs_needing_escape:
            mean_sigma = float(escape_sigma_new.get(src_lang, SIGMA_GRID[-1]))
            escape_sigma[src_lang] = mean_sigma
            bn = len(baseline_samples_by_lang.get(src_lang, []))
            print(f"[Stage1][EscapeAvg] {src_lang}: escape_sigma(mean_confuse_sigma)={mean_sigma:.4f}, baseline_n={bn}")
            save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

        if isinstance(debug_counts, dict) and "global_confused_counts" in debug_counts:
            gc = debug_counts["global_confused_counts"]
            if gc:
                last_sigma = max(gc.keys())
                print(f"[Stage1][Global] Confused@{last_sigma:.2f}: {gc[last_sigma]} total baseline samples")
    else:
        print("\n[Stage1] All escape_sigma already available, skip.")

    for lang in src_langs:
        if escape_sigma[lang] is None:
            escape_sigma[lang] = SIGMA_GRID[-1]
    save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

    # ==================
    # Stage 2: half similarity (token prob aggregation) — NO renormalize
    # ==================
    half_sim = load_half_similarity(SIMILARITY_JSON, src_langs)

    sigma_to_langs = defaultdict(list)
    for lang in src_langs:
        sigma_to_langs[escape_sigma[lang]].append(lang)

    print("\n[Stage2] Compute half similarity at sigma = escape_sigma[lang], using ALL samples. (NO renormalize)")
    for sigma in sorted(sigma_to_langs.keys()):
        langs_at_sigma = [l for l in sigma_to_langs[sigma] if l not in half_sim]
        if not langs_at_sigma:
            continue

        print(f"\n[Stage2] ===== Sigma = {sigma:.4f} ===== for languages: {langs_at_sigma}")
        tokenizer, model = build_noisy_qwen_causallm(float(sigma), device)

        for src_lang in langs_at_sigma:
            texts = lang_to_all_texts.get(src_lang, [])
            if not texts:
                print(f"[Stage2 σ={sigma:.4f}] {src_lang} has 0 all samples -> zeros")
                half_sim[src_lang] = {lab: 0.0 for lab in TARGET_LID_LABELS}
                save_similarity_progress(
                    SIMILARITY_JSON,
                    escape_sigma=escape_sigma,
                    half_sim=half_sim,
                    languages=src_langs,
                    sigma_grid=SIGMA_GRID,
                    notes="Stage1: mean first-confuse sigma via Qwen direct generation (parallel by sigma); Stage2: FULL-PROMPT first generated token prob aggregation (next-token at full prompt) NO renormalize. Noise: utils/noisy_qwen.py MLP-only activation noise.",
                )
                continue

            print(f"[Stage2 σ={sigma:.4f}] Processing {src_lang} with {len(texts)} ALL samples ...")
            sum_lang_probs = defaultdict(float)
            num_valid = 0

            for text in texts:
                probs = causal_first_generated_token_probs_full_prompt(
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    text=text,
                )
                if probs is None:
                    continue

                lang_probs = aggregate_token_probs_to_language_probs(
                    probs,
                    token_lang_weights,
                    allowed_langs=ALLOWED_LANGS,
                    renormalize=False,
                )
                if not lang_probs:
                    continue

                for k, v in lang_probs.items():
                    sum_lang_probs[k] += float(v)
                num_valid += 1

            if num_valid == 0:
                print(f"[Stage2 σ={sigma:.4f}] Warning: no valid samples for {src_lang} -> zeros")
                half_sim[src_lang] = {lab: 0.0 for lab in TARGET_LID_LABELS}
            else:
                avg = {lab: sum_lang_probs.get(lab, 0.0) / num_valid for lab in TARGET_LID_LABELS}
                self_mass = avg.get(src_lang, 0.0)
                print(f"[Stage2 σ={sigma:.4f}] {src_lang}: self_mass={self_mass:.6f}, num_valid={num_valid}")
                half_sim[src_lang] = avg

            save_similarity_progress(
                SIMILARITY_JSON,
                escape_sigma=escape_sigma,
                half_sim=half_sim,
                languages=src_langs,
                sigma_grid=SIGMA_GRID,
                notes="Stage1: mean first-confuse sigma via Qwen direct generation (parallel by sigma); Stage2: FULL-PROMPT first generated token prob aggregation (next-token at full prompt) NO renormalize. Noise: utils/noisy_qwen.py MLP-only activation noise.",
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n[Main] Done. escape_sigma + similarity saved.")


if __name__ == "__main__":
    main()
