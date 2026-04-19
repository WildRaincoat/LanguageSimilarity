#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import random
from collections import defaultdict
from typing import Optional, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_from_disk

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs):
        return x

from utils.common45 import (
    # language set (34 langs)
    LANG_CODE_TO_LID_LABEL,
    TARGET_LID_LABELS,

    # shared token table
    load_shared_token_probs,

    # LID
    load_lid_model,
    detect_language,

    # token->language weights
    build_token_language_weights,

    # tokenizer helpers
    ensure_pad_token,

    # probs aggregation
    aggregate_token_probs_to_language_probs,

    # resume/save
    load_escape_sigma,
    save_escape_sigma,
    load_half_similarity,
    save_similarity_progress,
)

# ✅ 使用你现成的 noisy_mgpt.py
from utils.noisy_mgpt_uni import add_activation_noise_to_gpt2_mlp


# ==========================
# Config (mGPT)
# ==========================
MODEL_NAME = "ai-forever/mGPT"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

OUTPUT_DIR = "/ACL_exp/Models_LPD/mGPT/flores-st-mc4-45-uniform"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ESCAPE_NOISE_JSON = os.path.join(OUTPUT_DIR, "escape_noise_mgpt.json")

TOKEN_LANG_WEIGHTS_JSON = os.path.join(OUTPUT_DIR, "token_lang_weights_mgpt.json")
SHARED_TOKENS_JSON = os.path.join(OUTPUT_DIR, "mgpt_shared_tokens_v2_45.json")

LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"

SAMPLES_PER_LANG_ESCAPE = 100
SIGMA_GRID = np.arange(0.01, 0.3, 0.01).tolist()
SEED = 42

ALLOWED_LANGS = set(TARGET_LID_LABELS)

MAX_BASELINE_TRIES_MULT = 10
MAX_NEW_TOKENS_STAGE1 = 25

# 你导师关心的：前 N-1 个 token 无噪声，第 N 个 token 才加噪声，并评估第 N 个 token 的语言聚合概率
SWITCH_POS_LIST = [2]  # N = 1,5,10,20

# ✅ Stage2 批处理大小（你可以按显存调大/调小）
BATCH_SIZE_STAGE2 = 16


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
# Model builder (CausalLM + optional noise)
# ==========================
def build_mgpt_causallm(
    sigma: float,
    device: torch.device,
    tokenizer: Optional[AutoTokenizer] = None,
    inject_noise: bool = True,
):
    """
    构造 mGPT causalLM。
    - 若 inject_noise=True：在 GPT2MLP.act 注入激活噪声，强度 sigma
    - 若 inject_noise=False：不注入噪声（即 clean model）
    """
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        tokenizer = ensure_pad_token(tokenizer)

    print(f"\n[Model] Loading {MODEL_NAME} | inject_noise={inject_noise} | sigma={sigma} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )

    if inject_noise and float(sigma) > 0.0:
        add_activation_noise_to_gpt2_mlp(model, float(sigma))

    model.to(device)
    model.eval()

    # quick stochasticity check (debug) 仅对 noisy 模型有意义
    if inject_noise and float(sigma) > 0.0:
        with torch.no_grad():
            test_ids = torch.randint(low=0, high=min(tokenizer.vocab_size, 32000), size=(1, 16), device=device)
            out1 = model(input_ids=test_ids).logits
            out2 = model(input_ids=test_ids).logits
            diff = (out1 - out2).abs().mean().item()
        print(f"[Debug] sigma={sigma:.2f}, mean |logits1 - logits2| = {diff:.6e}")

    return tokenizer, model


# ==========================
# Stage1: mGPT direct generation (greedy)
# ==========================
def mgpt_generate_reply(
    tokenizer,
    model,
    device,
    text: str,
    max_new_tokens: int = 25,
) -> str:
    """
    直接用 mGPT 生成回复（greedy）。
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
    从 all_texts 中挑 needed 条，使得 sigma=0 时，mGPT 生成的回复语言 == src_lang。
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

        reply = mgpt_generate_reply(tokenizer0, model0, device, text, max_new_tokens=max_new_tokens)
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


# ==========================
# Stage1 NEW: round-robin sigma search (wheel search)
# ==========================
def compute_escape_sigma_round_robin_mgpt(
    langs: List[str],
    baseline_samples_by_lang: Dict[str, List[str]],
    device,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    max_new_tokens: int,
    shared_tokenizer: AutoTokenizer,
    escape_sigma: Dict[str, Optional[float]],
):
    """
    对每条 baseline sample：
      找最小 sigma，使得“生成回复”的语言 != src_lang；若一直不变，取 SIGMA_GRID[-1]。
    与原先 per-language 的 compute_escape_sigma_by_sentence_confusion 等价，
    只是把循环顺序改为：sigma 外层 + 语言内层（round-robin），并复用每个 sigma 的 noisy model。
    """
    first_confuse_sigma: Dict[str, List[Optional[float]]] = {}
    active_langs: List[str] = []

    for lang in langs:
        if escape_sigma.get(lang, None) is not None:
            continue
        samples = baseline_samples_by_lang.get(lang, [])
        if not samples:
            escape_sigma[lang] = float(SIGMA_GRID[-1])
            print(f"[Stage1][RR] {lang}: 0 baseline samples -> escape_sigma={escape_sigma[lang]:.2f}")
            save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)
            continue
        first_confuse_sigma[lang] = [None] * len(samples)
        active_langs.append(lang)

    if not active_langs:
        return escape_sigma

    print(f"\n[Stage1][RR] Round-robin search start. Active langs={len(active_langs)}")

    for sigma in SIGMA_GRID:
        if not active_langs:
            break

        _, model = build_mgpt_causallm(float(sigma), device, tokenizer=shared_tokenizer, inject_noise=True)

        next_active = []
        for lang in active_langs:
            samples = baseline_samples_by_lang[lang]
            slots = first_confuse_sigma[lang]

            newly_confused = 0
            for i, text in enumerate(samples):
                if slots[i] is not None:
                    continue

                reply = mgpt_generate_reply(shared_tokenizer, model, device, text, max_new_tokens=max_new_tokens)
                if not reply:
                    continue
                out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)

                if out_lang != lang:
                    slots[i] = float(sigma)
                    newly_confused += 1

            total_confused = sum(1 for x in slots if x is not None)

            if total_confused >= len(slots):
                filled = [x if x is not None else float(SIGMA_GRID[-1]) for x in slots]
                mean_sigma = float(sum(filled) / len(filled))
                escape_sigma[lang] = mean_sigma
                print(f"[Stage1][RR][Done@{sigma:.2f}] {lang}: escape_sigma(mean_confuse_sigma)={mean_sigma:.4f}, baseline_n={len(slots)}")
                save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)
            else:
                if newly_confused > 0:
                    print(f"[Stage1][RR][σ={sigma:.2f}] {lang}: +{newly_confused}, confused={total_confused}/{len(slots)}")
                next_active.append(lang)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        active_langs = next_active

    for lang in active_langs:
        slots = first_confuse_sigma[lang]
        filled = [x if x is not None else float(SIGMA_GRID[-1]) for x in slots]
        mean_sigma = float(sum(filled) / len(filled))
        escape_sigma[lang] = mean_sigma
        print(f"[Stage1][RR][Fallback] {lang}: not fully confused -> set remaining to {SIGMA_GRID[-1]:.2f}, escape_sigma={mean_sigma:.4f}")
        save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

    return escape_sigma


# ==========================
# Stage2 helper (核心修改点)
# ✅ 批处理版本：
#   - 前 N-1 个 token 用 clean model (sigma=0, no noise) greedy 生成（batch 进行）
#   - 第 N 个 token 用 noisy model (sigma=escape_sigma) 取其分布并聚合语言概率
# ==========================
def greedy_generate_prefix_tokens_batch(
    model,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    num_new_tokens: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    用 greedy 逐步生成 num_new_tokens 个 token（batch 版本），返回追加后的 (input_ids, attention_mask)。
    关键点：每个样本的“最后一个有效位置”由 attention_mask 决定，因此可以在 batch 内同时 forward。
    """
    if num_new_tokens <= 0:
        return input_ids, attention_mask

    cur_ids = input_ids
    cur_mask = attention_mask

    if cur_mask is None:
        cur_mask = torch.ones_like(cur_ids, device=cur_ids.device)

    with torch.no_grad():
        for _ in range(num_new_tokens):
            out = model(input_ids=cur_ids, attention_mask=cur_mask)
            logits = out.logits  # [B, T, V]

            # 每个样本的 last_pos = sum(mask)-1
            lengths = cur_mask.sum(dim=1).long()              # [B]
            last_pos = (lengths - 1).clamp(min=0)             # [B]
            bsz = cur_ids.size(0)

            # 取每个样本最后有效位置的 logits
            last_logits = logits[torch.arange(bsz, device=cur_ids.device), last_pos, :]  # [B, V]
            next_ids = torch.argmax(last_logits, dim=-1).long()                           # [B]

            # 追加一个 token
            cur_ids = torch.cat([cur_ids, next_ids.unsqueeze(1)], dim=1)                  # [B, T+1]
            one = torch.ones((bsz, 1), device=cur_ids.device, dtype=cur_mask.dtype)
            cur_mask = torch.cat([cur_mask, one], dim=1)                                  # [B, T+1]

    return cur_ids, cur_mask


def token_probs_with_noise_switch_at_N_batch(
    tokenizer,
    model_clean,
    model_noisy,
    device,
    texts: List[str],
    N: int,
) -> Optional[torch.Tensor]:
    """
    返回 batch 中每个样本“第 N 个生成 token”的概率分布：
      - 用 clean model greedy 生成前 N-1 个 token（batch）
      - 然后把 prompt+prefix 喂给 noisy model，取最后有效位置 logits 作为第 N 个 token 的分布
    返回: probs_batch (CPU float32) shape [B, V]
    """
    if N <= 0 or not texts:
        return None

    enc = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    prefix_len = N - 1
    if prefix_len > 0:
        input_ids, attention_mask = greedy_generate_prefix_tokens_batch(
            model_clean, input_ids, attention_mask, num_new_tokens=prefix_len
        )

    with torch.no_grad():
        out = model_noisy(input_ids=input_ids, attention_mask=attention_mask)
        logits = out.logits  # [B, T, V]

        if attention_mask is None:
            # 理论上 tokenizer padding=True 会给 attention_mask；这里做兜底
            attention_mask = torch.ones(input_ids.shape, device=device)

        lengths = attention_mask.sum(dim=1).long()
        last_pos = (lengths - 1).clamp(min=0)
        bsz = input_ids.size(0)
        last_logits = logits[torch.arange(bsz, device=device), last_pos, :]  # [B, V]

        probs = torch.softmax(last_logits.float(), dim=-1)                   # [B, V] (on device)
        probs = probs.detach().cpu()                                         # -> CPU

    return probs


# ==========================
# Main
# ==========================
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lid_device = torch.device("cpu")

    # 0) shared tokenizer (mGPT)
    base_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    base_tokenizer = ensure_pad_token(base_tokenizer)

    # 1) LID model (XLM-V)
    print("[Main] Loading LID model ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_model.to(lid_device)

    # 2) shared token probs
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_JSON)

    # 3) token -> language weights (cache)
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
    # Stage 1: escape sigma (ROUND-ROBIN)
    # ==================
    escape_sigma = load_escape_sigma(ESCAPE_NOISE_JSON, src_langs)
    langs_needing_escape = [l for l in src_langs if escape_sigma[l] is None]
    print(f"\n[Stage1] Languages needing escape-noise search: {len(langs_needing_escape)}")

    if langs_needing_escape:
        # clean model for baseline-consistent picking（只加载一次，逻辑保持不变）
        _, model0 = build_mgpt_causallm(0.0, device, tokenizer=base_tokenizer, inject_noise=False)

        baseline_samples_by_lang: Dict[str, List[str]] = {}
        for src_lang in langs_needing_escape:
            pool = lang_to_all_texts.get(src_lang, [])
            if not pool:
                baseline_samples_by_lang[src_lang] = []
                continue

            baseline_samples_by_lang[src_lang] = pick_baseline_consistent_samples(
                src_lang=src_lang,
                all_texts=pool,
                tokenizer0=base_tokenizer,
                model0=model0,
                device=device,
                lid_tokenizer=lid_tokenizer,
                lid_model=lid_model,
                lid_id2label=lid_id2label,
                lid_device=lid_device,
                needed=SAMPLES_PER_LANG_ESCAPE,
                max_new_tokens=MAX_NEW_TOKENS_STAGE1,
            )

        escape_sigma = compute_escape_sigma_round_robin_mgpt(
            langs=langs_needing_escape,
            baseline_samples_by_lang=baseline_samples_by_lang,
            device=device,
            lid_tokenizer=lid_tokenizer,
            lid_model=lid_model,
            lid_id2label=lid_id2label,
            lid_device=lid_device,
            max_new_tokens=MAX_NEW_TOKENS_STAGE1,
            shared_tokenizer=base_tokenizer,
            escape_sigma=escape_sigma,
        )

        del model0
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print("\n[Stage1] All escape_sigma already available, skip.")

    for lang in src_langs:
        if escape_sigma[lang] is None:
            escape_sigma[lang] = float(SIGMA_GRID[-1])
    save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

    # ==================
    # Stage 2: language similarity at different switch positions N
    #   - 前 N-1 token 无噪声（clean model）
    #   - 第 N token 加噪声（sigma = escape_sigma[src_lang]）
    #   - 聚合第 N token 的语言概率（NO renormalize）
    #   ✅ 增加 batch 批处理：一次推理多个输入
    # ==================
    print("\n[Stage2] Building ONE clean model (no noise) for all N ...")
    _, clean_model = build_mgpt_causallm(0.0, device, tokenizer=base_tokenizer, inject_noise=False)

    sigma_to_langs = defaultdict(list)
    for lang in src_langs:
        sigma_to_langs[escape_sigma[lang]].append(lang)

    for N in SWITCH_POS_LIST:
        similarity_json = os.path.join(OUTPUT_DIR, f"language_similarity_mgpt_switchN{N}.json")
        print(f"\n[Stage2] =============================")
        print(f"[Stage2] Switch position N = {N}")
        print(f"[Stage2] Output: {similarity_json}")
        print(f"[Stage2] =============================")

        half_sim = load_half_similarity(similarity_json, src_langs)

        print(f"\n[Stage2][N={N}] Compute half similarity at sigma = escape_sigma[lang], using ALL samples. (NO renormalize)")
        for sigma in sorted(sigma_to_langs.keys()):
            langs_at_sigma = [l for l in sigma_to_langs[sigma] if l not in half_sim]
            if not langs_at_sigma:
                continue

            print(f"\n[Stage2][N={N}] ===== Sigma = {sigma:.4f} ===== for languages: {langs_at_sigma}")

            # noisy model for this sigma
            _, noisy_model = build_mgpt_causallm(float(sigma), device, tokenizer=base_tokenizer, inject_noise=True)

            for src_lang in langs_at_sigma:
                texts = lang_to_all_texts.get(src_lang, [])
                if not texts:
                    print(f"[Stage2][N={N} σ={sigma:.4f}] {src_lang} has 0 all samples -> zeros")
                    half_sim[src_lang] = {lab: 0.0 for lab in TARGET_LID_LABELS}
                    save_similarity_progress(
                        similarity_json,
                        escape_sigma=escape_sigma,
                        half_sim=half_sim,
                        languages=src_langs,
                        sigma_grid=SIGMA_GRID,
                        notes=(
                            f"Stage1: mean first-confuse sigma via mGPT direct generation; "
                            f"Stage2: token-N distribution with noise switch: first N-1 tokens clean, "
                            f"Nth token noisy; aggregation NO renormalize. "
                            f"Noise: utils/noisy_mgpt.py GPT2MLP.act noise. N={N}. "
                            f"Stage2 uses batching, batch_size={BATCH_SIZE_STAGE2}."
                        ),
                    )
                    continue

                print(f"[Stage2][N={N} σ={sigma:.4f}] Processing {src_lang} with {len(texts)} ALL samples ... (batch={BATCH_SIZE_STAGE2})")
                sum_lang_probs = defaultdict(float)
                num_valid = 0

                # ✅ 批处理：一次处理多个 text
                for i in range(0, len(texts), BATCH_SIZE_STAGE2):
                    batch_texts = texts[i:i + BATCH_SIZE_STAGE2]
                    probs_batch = token_probs_with_noise_switch_at_N_batch(
                        tokenizer=base_tokenizer,
                        model_clean=clean_model,
                        model_noisy=noisy_model,
                        device=device,
                        texts=batch_texts,
                        N=N,
                    )
                    if probs_batch is None:
                        continue

                    # 每个样本独立聚合到语言概率（逻辑保持不变）
                    for row in range(probs_batch.size(0)):
                        probs = probs_batch[row]  # [V] on CPU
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
                    print(f"[Stage2][N={N} σ={sigma:.4f}] Warning: no valid samples for {src_lang} -> zeros")
                    half_sim[src_lang] = {lab: 0.0 for lab in TARGET_LID_LABELS}
                else:
                    avg = {lab: sum_lang_probs.get(lab, 0.0) / num_valid for lab in TARGET_LID_LABELS}
                    self_mass = avg.get(src_lang, 0.0)
                    print(f"[Stage2][N={N} σ={sigma:.4f}] {src_lang}: self_mass={self_mass:.6f}, num_valid={num_valid}")
                    half_sim[src_lang] = avg

                save_similarity_progress(
                    similarity_json,
                    escape_sigma=escape_sigma,
                    half_sim=half_sim,
                    languages=src_langs,
                    sigma_grid=SIGMA_GRID,
                    notes=(
                        f"Stage1: mean first-confuse sigma via mGPT direct generation; "
                        f"Stage2: token-N distribution with noise switch: first N-1 tokens clean, "
                        f"Nth token noisy; aggregation NO renormalize. "
                        f"Noise: utils/noisy_mgpt.py GPT2MLP.act noise. N={N}. "
                        f"Stage2 uses batching, batch_size={BATCH_SIZE_STAGE2}."
                    ),
                )

            del noisy_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"\n[Stage2][N={N}] Done: saved to {similarity_json}")

    del clean_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n[Main] Done. escape_sigma saved + similarity JSONs saved.")


if __name__ == "__main__":
    main()
