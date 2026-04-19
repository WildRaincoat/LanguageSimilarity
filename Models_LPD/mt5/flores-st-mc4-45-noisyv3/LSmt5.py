#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import random
from collections import defaultdict
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_from_disk

import unicodedata  # 用于过滤标点/符号 token

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs):
        return x

from utils.common45 import (
    LANG_CODE_TO_LID_LABEL,
    TARGET_LID_LABELS,

    load_shared_token_probs,

    load_lid_model,
    detect_language,

    build_token_language_weights,

    ensure_pad_token,
    get_special_token_ids,

    aggregate_token_probs_to_language_probs,

    load_escape_sigma,
    save_escape_sigma,
    load_half_similarity,
    save_similarity_progress,
)

# ✅ 注意：Python 文件名不能包含 '-'，请确保你的文件叫 noisy_mt5_v2.py
from utils.noisy_mt5_v3 import add_activation_noise_to_t5_ffn


# ==========================
# Config (mT5-large)
# ==========================
MODEL_NAME = "google/mt5-large"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

OUTPUT_DIR = "/ACL_exp/Models_LPD/mt5/flores-st-mc4-45-noisyv3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIMILARITY_JSON = os.path.join(OUTPUT_DIR, "language_similarity_mt5.json")
ESCAPE_NOISE_JSON = os.path.join(OUTPUT_DIR, "escape_noise_mt5.json")

TOKEN_LANG_WEIGHTS_JSON = os.path.join(OUTPUT_DIR, "token_lang_weights_mt5.json")
SHARED_TOKENS_JSON = os.path.join(OUTPUT_DIR, "mt5large_shared_tokens_v2_45.json")

LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"

SAMPLES_PER_LANG_ESCAPE = 100
SIGMA_GRID = np.arange(0.01, 0.3, 0.01).tolist()
SEED = 42

ALLOWED_LANGS = set(TARGET_LID_LABELS)
MAX_BASELINE_TRIES_MULT = 10  # baseline 样本最多尝试倍数

# Stage2 mask 过滤阈值（“太短的不 mask”）
MIN_TOKEN_TEXT_LEN_TO_MASK = 3

# ✅ NEW: Stage2 批量 forward 的 batch size（你可以调）
BATCH_SIZE_STAGE2 = 15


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
# Model builder (Seq2Seq + noise)
# ==========================
def build_noisy_mt5(sigma: float, device: torch.device):
    print(f"\n[Model] Loading {MODEL_NAME} with sigma={sigma} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    tokenizer = ensure_pad_token(tokenizer)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )

    patched = add_activation_noise_to_t5_ffn(model, float(sigma))
    print(f"[Debug] sigma={sigma:.2f}, patched_ffn={patched}")

    model.to(device)
    model.eval()

    # stochasticity check: [start, <extra_id_0>] and take next-step logits
    with torch.no_grad():
        enc = tokenizer("hello", return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn = enc.get("attention_mask", None)
        if attn is not None:
            attn = attn.to(device)

        extra0_id = _get_extra_id0(tokenizer)
        dec_start = model.config.decoder_start_token_id
        if dec_start is None:
            dec_start = tokenizer.pad_token_id

        decoder_input_ids = torch.tensor([[int(dec_start), int(extra0_id)]], device=device)

        out1 = model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=decoder_input_ids).logits
        out2 = model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=decoder_input_ids).logits

        step1_1 = out1[0, -1]
        step1_2 = out2[0, -1]
        diff = (step1_1 - step1_2).abs().mean().item()

    print(f"[Debug] sigma={sigma:.2f}, mean |fill_step_logits1 - fill_step_logits2| = {diff:.6e}")

    return tokenizer, model


# ==========================
# mT5 infilling helpers
# ==========================
def _get_extra_id0(tokenizer) -> int:
    tid = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    if tid is not None and tid != tokenizer.unk_token_id:
        return int(tid)

    if hasattr(tokenizer, "additional_special_tokens") and tokenizer.additional_special_tokens:
        for t in tokenizer.additional_special_tokens:
            if "extra_id_0" in t:
                tid2 = tokenizer.convert_tokens_to_ids(t)
                if tid2 is not None and tid2 != tokenizer.unk_token_id:
                    return int(tid2)

    fallback = int(tokenizer.vocab_size - 1)
    return fallback


@torch.no_grad()
def _decode_first_fill_token_from_mt5_batch(
    tokenizer,
    model,
    device,
    input_ids_2d: torch.Tensor,         # [B, L]
    attention_mask_2d: Optional[torch.Tensor],  # [B, L] or None
) -> torch.Tensor:
    """
    ✅ 批量版本：decoder_input_ids = [decoder_start_token_id, <extra_id_0>]
    返回 probs: [B, V] (CPU float32)
    """
    input_ids = input_ids_2d.to(device)
    attn = attention_mask_2d.to(device) if attention_mask_2d is not None else None

    dec_start_id = model.config.decoder_start_token_id
    if dec_start_id is None:
        dec_start_id = tokenizer.pad_token_id

    extra0_id = _get_extra_id0(tokenizer)

    B = input_ids.size(0)
    decoder_input_ids = torch.tensor(
        [[int(dec_start_id), int(extra0_id)]] * B,
        device=device,
        dtype=torch.long,
    )

    logits = model(
        input_ids=input_ids,
        attention_mask=attn,
        decoder_input_ids=decoder_input_ids,
    ).logits  # [B, 2, V]

    step_logits = logits[:, -1, :].float()  # [B, V]
    probs = torch.softmax(step_logits, dim=-1).detach().cpu()
    return probs


# ==========================
# Stage1: pseudo-reply (sequential full sentence)
# ==========================
def pseudo_reply_mt5_full_sentence_sequential(
    tokenizer,
    model,
    device,
    text: str,
) -> str:
    enc = tokenizer(text, return_tensors="pt", truncation=True)
    input_ids = enc["input_ids"][0]          # [L]
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask[0]   # [L]

    special_ids = get_special_token_ids(tokenizer)
    extra0_id = _get_extra_id0(tokenizer)

    ids = input_ids.clone()

    for pos in range(ids.size(0)):
        if int(ids[pos].item()) in special_ids:
            continue

        masked = ids.clone()
        masked[pos] = extra0_id

        # 单样本 decode（Stage1 暂不 batch 化）
        pred_id, _ = _decode_first_fill_token_from_mt5_single(
            tokenizer=tokenizer,
            model=model,
            device=device,
            input_ids_1d=masked,
            attention_mask_1d=attention_mask,
        )

        ids[pos] = pred_id

    out = tokenizer.decode(ids.tolist(), skip_special_tokens=True)
    return (out or "").strip()


@torch.no_grad()
def _decode_first_fill_token_from_mt5_single(
    tokenizer,
    model,
    device,
    input_ids_1d: torch.Tensor,
    attention_mask_1d: Optional[torch.Tensor],
) -> Tuple[int, torch.Tensor]:
    """
    单样本版本（用于 Stage1 sequential）
    """
    input_ids = input_ids_1d.unsqueeze(0).to(device)
    attn = attention_mask_1d.unsqueeze(0).to(device) if attention_mask_1d is not None else None

    dec_start_id = model.config.decoder_start_token_id
    if dec_start_id is None:
        dec_start_id = tokenizer.pad_token_id

    extra0_id = _get_extra_id0(tokenizer)
    decoder_input_ids = torch.tensor([[int(dec_start_id), int(extra0_id)]], device=device)

    logits = model(
        input_ids=input_ids,
        attention_mask=attn,
        decoder_input_ids=decoder_input_ids,
    ).logits

    step_logits = logits[0, -1].float().cpu()  # [V]
    probs = torch.softmax(step_logits, dim=-1)
    pred_id = int(torch.argmax(step_logits).item())
    return pred_id, probs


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
):
    picked = []
    tries = 0
    max_tries = max(needed * MAX_BASELINE_TRIES_MULT, needed)

    for text in all_texts:
        if len(picked) >= needed:
            break
        tries += 1
        if tries > max_tries:
            break

        reply = pseudo_reply_mt5_full_sentence_sequential(tokenizer0, model0, device, text)
        if not reply:
            continue

        out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
        if out_lang == src_lang:
            picked.append(text)

    if len(picked) < needed:
        print(f"[Stage1][Baseline] {src_lang}: picked {len(picked)}/{needed} (tries={tries}, pool={len(all_texts)})")
    else:
        print(f"[Stage1][Baseline] {src_lang}: picked {len(picked)}/{needed}")

    return picked


# ==========================
# Stage1 NEW: round-robin sigma search (wheel search)
# ==========================
def compute_escape_sigma_round_robin(
    langs: List[str],
    baseline_samples_by_lang: Dict[str, List[str]],
    device,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    escape_sigma: Dict[str, Optional[float]],
):
    first_confuse_sigma: Dict[str, List[Optional[float]]] = {}
    confused_counts: Dict[str, Dict[float, int]] = {}

    active_langs = []
    for lang in langs:
        samples = baseline_samples_by_lang.get(lang, [])
        if not samples:
            escape_sigma[lang] = SIGMA_GRID[-1]
            print(f"[Stage1][RR] {lang}: 0 baseline samples -> escape_sigma={escape_sigma[lang]:.2f}")
            continue
        first_confuse_sigma[lang] = [None] * len(samples)
        confused_counts[lang] = {}
        active_langs.append(lang)

    if not active_langs:
        return escape_sigma

    print(f"\n[Stage1][RR] Round-robin search start. Active langs={len(active_langs)}")

    for sigma in SIGMA_GRID:
        if not active_langs:
            break

        tokenizer, model = build_noisy_mt5(float(sigma), device)

        next_active = []
        for lang in active_langs:
            samples = baseline_samples_by_lang[lang]
            slots = first_confuse_sigma[lang]

            newly_confused = 0
            for i, text in enumerate(samples):
                if slots[i] is not None:
                    continue

                reply = pseudo_reply_mt5_full_sentence_sequential(tokenizer, model, device, text)
                out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)

                if out_lang != lang:
                    slots[i] = float(sigma)
                    newly_confused += 1

            total_confused = sum(1 for x in slots if x is not None)
            confused_counts[lang][float(sigma)] = int(total_confused)

            if total_confused >= len(slots):
                mean_sigma = float(sum(slots) / len(slots))
                escape_sigma[lang] = mean_sigma
                print(f"[Stage1][RR][Done@{sigma:.2f}] {lang}: escape_sigma(mean)={mean_sigma:.4f}, baseline_n={len(slots)}")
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
        for i in range(len(slots)):
            if slots[i] is None:
                slots[i] = float(SIGMA_GRID[-1])
        mean_sigma = float(sum(slots) / len(slots))
        escape_sigma[lang] = mean_sigma
        print(f"[Stage1][RR][Fallback] {lang}: not fully confused -> set remaining to {SIGMA_GRID[-1]:.2f}, escape_sigma={mean_sigma:.4f}")
        save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

    return escape_sigma


# ==========================
# Stage2 helper (mT5): batch mask -> batch fill-token distributions
# ==========================
def _normalize_spm_piece(piece: str) -> str:
    if piece is None:
        return ""
    s = piece.replace("▁", "").strip()
    return s


def _is_punct_or_symbol_only(s: str) -> bool:
    if not s:
        return True
    has_any = False
    for ch in s:
        if ch.isspace():
            continue
        has_any = True
        cat = unicodedata.category(ch)
        if not (cat.startswith("P") or cat.startswith("S")):
            return False
    return has_any


def is_good_mask_token(tokenizer, token_id: int, min_len: int = MIN_TOKEN_TEXT_LEN_TO_MASK) -> bool:
    piece = tokenizer.convert_ids_to_tokens([int(token_id)])[0]
    norm = _normalize_spm_piece(piece)

    if len(norm) < int(min_len):
        return False
    if _is_punct_or_symbol_only(norm):
        return False
    return True


def pick_random_maskable_position_1d(
    tokenizer,
    ids_1d: torch.Tensor,
    special_ids: set,
) -> Optional[int]:
    candidates = []
    for i in range(ids_1d.numel()):
        tid = int(ids_1d[i].item())
        if tid in special_ids:
            continue
        if not is_good_mask_token(tokenizer, tid, min_len=MIN_TOKEN_TEXT_LEN_TO_MASK):
            continue
        candidates.append(i)

    if not candidates:
        return None
    return int(random.choice(candidates))


def _pad_1d_sequences(
    seqs: List[torch.Tensor],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将 [t1, t2, ...] (不同长度 1D LongTensor) padding 成 [B, L]，并返回 attention_mask [B, L]
    """
    B = len(seqs)
    max_len = max(int(s.numel()) for s in seqs)
    out = torch.full((B, max_len), int(pad_id), dtype=torch.long)
    attn = torch.zeros((B, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        L = int(s.numel())
        out[i, :L] = s
        attn[i, :L] = 1
    return out, attn


def mt5_fill_token_probs_at_random_position_batch(
    tokenizer,
    model,
    device,
    texts: List[str],
    special_ids: set,
) -> List[Optional[torch.Tensor]]:
    """
    ✅ Stage2 批量版本：
    对一批 texts，每条选一个随机可 mask 位置，替换成 <extra_id_0>，
    然后一次 forward 得到 [B, V] probs，最后返回每条对应的 probs（CPU Tensor）或 None。
    """
    extra0_id = _get_extra_id0(tokenizer)

    masked_seqs: List[torch.Tensor] = []
    valid_indices: List[int] = []
    results: List[Optional[torch.Tensor]] = [None] * len(texts)

    for idx, text in enumerate(texts):
        enc = tokenizer(text, return_tensors="pt", truncation=True)
        input_ids = enc["input_ids"][0]

        if input_ids.numel() < 2:
            continue

        pos = pick_random_maskable_position_1d(tokenizer, input_ids, special_ids)
        if pos is None:
            continue

        masked = input_ids.clone()
        masked[pos] = int(extra0_id)

        masked_seqs.append(masked)
        valid_indices.append(idx)

    if not masked_seqs:
        return results

    pad_id = tokenizer.pad_token_id
    input_batch, attn_batch = _pad_1d_sequences(masked_seqs, pad_id=pad_id)

    probs_batch = _decode_first_fill_token_from_mt5_batch(
        tokenizer=tokenizer,
        model=model,
        device=device,
        input_ids_2d=input_batch,
        attention_mask_2d=attn_batch,
    )  # [Bv, V] CPU

    for bi, orig_idx in enumerate(valid_indices):
        results[orig_idx] = probs_batch[bi]

    return results


def chunk_list(xs: List[str], bs: int) -> List[List[str]]:
    if bs <= 0:
        bs = 1
    return [xs[i:i + bs] for i in range(0, len(xs), bs)]


# ==========================
# Main
# ==========================
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lid_device = torch.device("cpu")

    # 1) LID model
    print("[Main] Loading LID model ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_model.to(lid_device)

    # 2) shared token probs
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_JSON)

    # 3) token->language weights
    base_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    base_tokenizer = ensure_pad_token(base_tokenizer)

    token_lang_weights = build_token_language_weights(
        tokenizer=base_tokenizer,
        shared_token_probs=shared_token_probs,
        lid_tokenizer=lid_tokenizer,
        lid_model=lid_model,
        lid_id2label=lid_id2label,
        lid_device=lid_device,
        target_labels=TARGET_LID_LABELS,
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
    # Stage 1: escape sigma
    # ==================
    escape_sigma = load_escape_sigma(ESCAPE_NOISE_JSON, src_langs)
    langs_needing_escape = [l for l in src_langs if escape_sigma[l] is None]
    print(f"\n[Stage1] Languages needing escape-noise search: {len(langs_needing_escape)}")

    if langs_needing_escape:
        tok0, model0 = build_noisy_mt5(0.0, device)

        baseline_samples_by_lang: Dict[str, List[str]] = {}
        for src_lang in langs_needing_escape:
            pool = lang_to_all_texts.get(src_lang, [])
            if not pool:
                baseline_samples_by_lang[src_lang] = []
                continue

            baseline_samples_by_lang[src_lang] = pick_baseline_consistent_samples(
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
            )

        escape_sigma = compute_escape_sigma_round_robin(
            langs=langs_needing_escape,
            baseline_samples_by_lang=baseline_samples_by_lang,
            device=device,
            lid_tokenizer=lid_tokenizer,
            lid_model=lid_model,
            lid_id2label=lid_id2label,
            lid_device=lid_device,
            escape_sigma=escape_sigma,
        )

        del model0
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print("\n[Stage1] All escape_sigma already available, skip.")

    for lang in src_langs:
        if escape_sigma[lang] is None:
            escape_sigma[lang] = SIGMA_GRID[-1]
    save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

    # ==================
    # Stage 2: half similarity (NO renormalize)  ✅ BATCHED
    # ==================
    half_sim = load_half_similarity(SIMILARITY_JSON, src_langs)

    sigma_to_langs = defaultdict(list)
    for lang in src_langs:
        sigma_to_langs[escape_sigma[lang]].append(lang)

    print("\n[Stage2] Compute half similarity at sigma = escape_sigma[lang], using ALL samples. (NO renormalize)")
    print(f"[Stage2] Batch size = {BATCH_SIZE_STAGE2}")

    for sigma in sorted(sigma_to_langs.keys()):
        langs_at_sigma = [l for l in sigma_to_langs[sigma] if l not in half_sim]
        if not langs_at_sigma:
            continue

        print(f"\n[Stage2] ===== Sigma = {sigma:.4f} ===== for languages: {langs_at_sigma}")
        tokenizer, model = build_noisy_mt5(float(sigma), device)
        special_ids = get_special_token_ids(tokenizer)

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
                    notes="Stage1: mean first-confuse sigma via sequential <extra_id_0> infilling + LID; Stage2: random-position <extra_id_0> fill-token prob aggregation NO renormalize. Noise: utils/noisy_mt5_v2.py. Stage2 mask filtering: skip short/punct/symbol tokens. Stage2 is batched.",
                )
                continue

            print(f"[Stage2 σ={sigma:.4f}] Processing {src_lang} with {len(texts)} ALL samples ...")
            sum_lang_probs = defaultdict(float)
            num_valid = 0

            for batch_texts in chunk_list(texts, BATCH_SIZE_STAGE2):
                probs_list = mt5_fill_token_probs_at_random_position_batch(
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    texts=batch_texts,
                    special_ids=special_ids,
                )

                for probs in probs_list:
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
                notes="Stage1: mean first-confuse sigma via sequential <extra_id_0> infilling + LID; Stage2: random-position <extra_id_0> fill-token prob aggregation NO renormalize. Noise: utils/noisy_mt5_v2.py. Stage2 mask filtering: skip short/punct/symbol tokens. Stage2 is batched.",
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n[Main] Done. escape_sigma + similarity saved.")


if __name__ == "__main__":
    main()
