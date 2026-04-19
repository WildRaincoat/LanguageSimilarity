#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs):
        return x


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.common45 import (
    TARGET_LID_LABELS,

    # ✅ Tatoeba loader
    load_texts_from_tatoeba_csv,

    # shared token table
    load_shared_token_probs,

    # LID
    load_lid_model,
    detect_language,

    # token->language weights
    build_token_language_weights,

    # tokenizer helpers
    ensure_pad_token,
    get_special_token_ids,              # (Stage2 不再用，但保留 import 不影响)
    pick_random_non_special_position,   # (Stage2 不再用，但保留 import 不影响)

    # probs aggregation
    aggregate_token_probs_to_language_probs,

    # resume/save
    load_escape_sigma,
    save_escape_sigma,
    load_half_similarity,
    save_similarity_progress,
)

# ✅ Apertus 动态噪声注入
from utils.noisy_apertus import (
    attach_noisy_apertus_mlp_activation_patch,
    restore_patched_mlps,
)

# ==========================
# Config (Apertus-8B-2509 + Tatoeba)
# ==========================
MODEL_NAME = "swiss-ai/Apertus-8B-2509"

# ✅ Tatoeba
TATOEBA_SENTENCES_CSV = "/ACL_exp/data/tatoeba/sentences.csv"

OUTPUT_DIR = "/ACL_exp/Models_LPD/Apertus/Tatoeba45"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIMILARITY_JSON = os.path.join(OUTPUT_DIR, "language_similarity_apertus.json")
ESCAPE_NOISE_JSON = os.path.join(OUTPUT_DIR, "escape_noise_apertus.json")

TOKEN_LANG_WEIGHTS_JSON = os.path.join(OUTPUT_DIR, "token_lang_weights_apertus.json")
SHARED_TOKENS_JSON = os.path.join(OUTPUT_DIR, "apertus_shared_tokens_v2_45.json")

# ✅ NEW: baseline cache file
BASELINE_JSON = os.path.join(OUTPUT_DIR, "baseline_prompts_apertus.json")

LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"

SAMPLES_PER_LANG_ESCAPE = 100
SIGMA_GRID = np.arange(0.003, 0.2, 0.003).tolist()
SEED = 42

# ✅ Stage2：每个语言用于 similarity 的最大样本数（Tatoeba 通常更大，建议 cap）
MAX_SAMPLES_PER_LANG_SIM = 1500

# Stage2 仍然只关心 34 种语言
ALLOWED_LANGS = set(TARGET_LID_LABELS)

# Stage1 baseline 样本筛选：最多尝试多少条原始样本（防止极端语言卡死）
MAX_BASELINE_TRIES_MULT = 10

# Stage1：Apertus 直接生成句子
MAX_NEW_TOKENS_STAGE1 = 25

# ===== Batch knobs =====
ENABLE_BATCH = True
BATCH_SIZE = 8

# 为了和 sanity check 行为一致（长句防 OOM/过慢）
PROMPT_MAX_LEN = 108

# Apertus bfloat16 + auto device_map（不做 int8、不 offload 到 disk）
DTYPE = torch.bfloat16
MAX_MEMORY = {
    0: "13GiB",
    "cpu": "120GiB",
}


# ==========================
# Baseline cache helpers
# ==========================
def _json_load(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _json_save_atomic(obj: Dict[str, Any], path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_or_init_baseline_cache(path: str, languages: List[str]) -> Dict[str, Any]:
    obj = _json_load(path)
    if isinstance(obj, dict) and "languages" in obj and isinstance(obj.get("languages"), dict):
        # ensure all langs exist
        for lab in languages:
            obj["languages"].setdefault(lab, {"prompts": []})
        return obj

    obj = {
        "meta": {
            "model": MODEL_NAME,
            "dataset": "tatoeba/sentences.csv",
            "seed": int(SEED),
            "samples_per_lang_escape": int(SAMPLES_PER_LANG_ESCAPE),
            "prompt_max_len": int(PROMPT_MAX_LEN),
            "max_new_tokens_stage1": int(MAX_NEW_TOKENS_STAGE1),
            "max_baseline_tries_mult": int(MAX_BASELINE_TRIES_MULT),
            "enable_batch": bool(ENABLE_BATCH),
            "batch_size": int(BATCH_SIZE),
            "note": "Baseline prompts where sigma=0 generation language == src_lang. Used for Stage1 escape-noise scan.",
        },
        "languages": {lab: {"prompts": []} for lab in languages},
    }
    _json_save_atomic(obj, path)
    return obj


def get_cached_baseline_prompts(obj: Dict[str, Any], lang: str) -> List[str]:
    try:
        ps = obj["languages"].get(lang, {}).get("prompts", [])
        if isinstance(ps, list):
            return [p for p in ps if isinstance(p, str) and p.strip()]
    except Exception:
        pass
    return []


def set_cached_baseline_prompts(obj: Dict[str, Any], lang: str, prompts: List[str]) -> None:
    obj["languages"].setdefault(lang, {})
    obj["languages"][lang]["prompts"] = list(prompts)


# ==========================
# Data loading (Tatoeba)
# ==========================
def load_texts_all_and_small():
    """
    用 Tatoeba sentences.csv。
    返回结构保持一致：lang_to_all, lang_to_small
    key 为 TARGET_LID_LABELS 里的 label（English/Spanish/...）
    """
    print(f"\n[Data] Loading Tatoeba sentences from: {TATOEBA_SENTENCES_CSV}")

    lang_to_all, lang_to_small = load_texts_from_tatoeba_csv(
        csv_path=TATOEBA_SENTENCES_CSV,
        target_labels=TARGET_LID_LABELS,
        samples_per_lang_small=SAMPLES_PER_LANG_ESCAPE,
        seed=SEED,
    )

    print("\n[Data] Samples per language:")
    for lab in TARGET_LID_LABELS:
        print(f"  - {lab}: {len(lang_to_small.get(lab, []))} small / {len(lang_to_all.get(lab, []))} all")

    return lang_to_all, lang_to_small


# ==========================
# Model builder (CausalLM, load once + dynamic sigma)
# ==========================
def build_apertus_bf16_auto_once() -> Tuple[AutoTokenizer, torch.nn.Module]:
    print(f"\n[Model] Loading {MODEL_NAME} once | dtype={DTYPE} | device_map=auto | max_memory={MAX_MEMORY} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    tokenizer = ensure_pad_token(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
        device_map="auto",
        max_memory=MAX_MEMORY,
        low_cpu_mem_usage=True,
    )
    model.eval()

    dm = getattr(model, "hf_device_map", None)
    if dm is not None:
        # hf_device_map may store int GPU ids (0) instead of "cuda:0"
        def _is_gpu(v) -> bool:
            if isinstance(v, int):
                return True
            return str(v).startswith("cuda")

        cpu_cnt = sum(1 for v in dm.values() if str(v) == "cpu")
        disk_cnt = sum(1 for v in dm.values() if str(v) == "disk")
        gpu_cnt = sum(1 for v in dm.values() if _is_gpu(v))
        print(f"[Model] hf_device_map stats: gpu={gpu_cnt}, cpu={cpu_cnt}, disk={disk_cnt}")

    return tokenizer, model


def debug_stochasticity(tokenizer, model, controller, sigma: float):
    controller.set_sigma(float(sigma))
    with torch.no_grad():
        dev = next(model.parameters()).device
        test_ids = torch.randint(
            low=0,
            high=min(tokenizer.vocab_size, 32000),
            size=(1, 16),
            device=dev,
        )
        out1 = model(input_ids=test_ids).logits
        out2 = model(input_ids=test_ids).logits
        diff = (out1 - out2).abs().mean().item()
    print(f"[Debug] sigma={sigma:.4f}, mean |logits1 - logits2| = {diff:.6e}")


# ==========================
# Stage1: Apertus direct generation (batch)
# ==========================
def apertus_generate_reply_batch(
    tokenizer,
    model,
    texts: List[str],
    max_new_tokens: int = 25,
) -> List[str]:
    """
    批量 greedy generate。激活噪声由 controller 动态控制（外部 set_sigma）。
    """
    if not texts:
        return []

    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(PROMPT_MAX_LEN),
    )
    input_ids = enc["input_ids"]
    attention_mask = enc.get("attention_mask", None)

    dev = next(model.parameters()).device
    input_ids = input_ids.to(dev)
    if attention_mask is not None:
        attention_mask = attention_mask.to(dev)

    with torch.inference_mode():
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
            return_dict_in_generate=False,
            output_scores=False,
        )

    # 每个样本的 prompt 长度（避免 padding 影响切片）
    if attention_mask is None:
        prompt_lens = [input_ids.size(1)] * len(texts)
    else:
        prompt_lens = attention_mask.sum(dim=1).tolist()

    outs: List[str] = []
    for i, L in enumerate(prompt_lens):
        new_part = gen_ids[i, int(L):]
        out = tokenizer.decode(new_part.tolist(), skip_special_tokens=True)
        outs.append((out or "").strip())
    return outs


def apertus_generate_reply_single(
    tokenizer,
    model,
    text: str,
    max_new_tokens: int = 25,
) -> str:
    outs = apertus_generate_reply_batch(tokenizer, model, [text], max_new_tokens=max_new_tokens)
    return (outs[0] if outs else "").strip()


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


def _chunks_indices(idxs: List[int], bs: int):
    for i in range(0, len(idxs), bs):
        yield idxs[i:i + bs]


def pick_baseline_consistent_samples(
    src_lang: str,
    all_texts: list,
    tokenizer,
    model,
    controller,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    needed: int,
    max_new_tokens: int,
    already_picked: Optional[List[str]] = None,
):
    """
    从 all_texts 中挑 needed 条，使得 sigma=0 时，模型生成的回复语言 == src_lang。
    ✅ 新增：already_picked（来自 cache）先占位，不够再补齐
    """
    controller.set_sigma(0.0)

    picked: List[str] = []
    seen = set()

    if already_picked:
        for p in already_picked:
            if isinstance(p, str) and p.strip() and p not in seen:
                picked.append(p)
                seen.add(p)

    if len(picked) >= needed:
        return picked[:needed]

    tries = 0
    max_tries = max(needed * MAX_BASELINE_TRIES_MULT, needed)

    # 避免重复扫描已 picked
    pool = [t for t in all_texts if isinstance(t, str) and t.strip() and t not in seen]

    if ENABLE_BATCH and BATCH_SIZE > 1:
        pool = pool[:max_tries]
        for start in range(0, len(pool), BATCH_SIZE):
            if len(picked) >= needed:
                break
            batch_prompts = pool[start:start + BATCH_SIZE]
            tries += len(batch_prompts)
            replies = apertus_generate_reply_batch(tokenizer, model, batch_prompts, max_new_tokens=max_new_tokens)

            for prompt, reply in zip(batch_prompts, replies):
                if len(picked) >= needed:
                    break
                if not reply:
                    continue
                out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
                if out_lang == src_lang:
                    if prompt not in seen:
                        picked.append(prompt)
                        seen.add(prompt)
    else:
        for text in pool:
            if len(picked) >= needed:
                break
            tries += 1
            if tries > max_tries:
                break
            reply = apertus_generate_reply_single(tokenizer, model, text, max_new_tokens=max_new_tokens)
            if not reply:
                continue
            out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
            if out_lang == src_lang:
                if text not in seen:
                    picked.append(text)
                    seen.add(text)

    if len(picked) < needed:
        print(f"[Stage1][Baseline] {src_lang}: picked {len(picked)}/{needed} baseline-consistent samples (tries={tries}, pool={len(all_texts)}) [cache+new]")
    else:
        print(f"[Stage1][Baseline] {src_lang}: picked {len(picked)}/{needed} baseline-consistent samples [cache+new]")

    return picked[:needed]


def compute_escape_sigma_parallel_roundscan(
    src_langs: List[str],
    baseline_samples_by_lang: Dict[str, List[str]],
    tokenizer,
    model,
    controller,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    max_new_tokens: int,
):
    """
    ✅ 多语言并行（round-robin）扫描 SIGMA_GRID：
    对每个 lang 的每条 baseline sample，记录最小 sigma 使得“生成回复”的语言 != src_lang。
    若一直不变，取 SIGMA_GRID[-1]。
    """
    trackers = {}
    first_confuse_sigma = {}
    confused_counts_by_lang: Dict[str, Dict[float, int]] = {}

    for lang in src_langs:
        bs = baseline_samples_by_lang.get(lang, [])
        first_confuse_sigma[lang] = [None] * len(bs)
        pending = [i for i in range(len(bs))]
        trackers[lang] = {"bs": bs, "pending": pending}
        confused_counts_by_lang[lang] = {}

    if all(len(trackers[l]["pending"]) == 0 for l in trackers):
        return {l: float(SIGMA_GRID[-1]) for l in src_langs}, confused_counts_by_lang

    for sigma in SIGMA_GRID:
        print(f"\n[Stage1] ===== sigma={sigma:.4f} (dynamic, parallel langs) =====")
        controller.set_sigma(float(sigma))
        debug_stochasticity(tokenizer, model, controller, sigma=float(sigma))

        for lang, tr in trackers.items():
            if not tr["pending"]:
                last = 0
                if confused_counts_by_lang[lang]:
                    last = confused_counts_by_lang[lang][max(confused_counts_by_lang[lang].keys())]
                confused_counts_by_lang[lang][float(sigma)] = int(last)
                continue

            still_pending: List[int] = []
            newly_confused = 0

            if ENABLE_BATCH and BATCH_SIZE > 1:
                pending_idxs = tr["pending"]
                for idx_chunk in _chunks_indices(pending_idxs, BATCH_SIZE):
                    batch_prompts = [tr["bs"][idx] for idx in idx_chunk]
                    replies = apertus_generate_reply_batch(tokenizer, model, batch_prompts, max_new_tokens=max_new_tokens)

                    for idx, reply in zip(idx_chunk, replies):
                        if not reply:
                            still_pending.append(idx)
                            continue
                        det = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
                        if det != lang:
                            first_confuse_sigma[lang][idx] = sigma
                            newly_confused += 1
                        else:
                            still_pending.append(idx)
            else:
                for idx in tr["pending"]:
                    prompt = tr["bs"][idx]
                    reply = apertus_generate_reply_single(tokenizer, model, prompt, max_new_tokens=max_new_tokens)
                    if not reply:
                        still_pending.append(idx)
                        continue
                    det = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
                    if det != lang:
                        first_confuse_sigma[lang][idx] = sigma
                        newly_confused += 1
                    else:
                        still_pending.append(idx)

            tr["pending"] = still_pending

            prev = 0
            if confused_counts_by_lang[lang]:
                prev = confused_counts_by_lang[lang][max(confused_counts_by_lang[lang].keys())]
            confused_counts_by_lang[lang][float(sigma)] = int(prev + newly_confused)

        if all(len(tr["pending"]) == 0 for tr in trackers.values()):
            print("[Stage1] All languages finished early.")
            break

    escape_sigma_by_lang = {}
    for lang in src_langs:
        arr = first_confuse_sigma[lang]
        if not arr:
            escape_sigma_by_lang[lang] = float(SIGMA_GRID[-1])
            continue
        for i in range(len(arr)):
            if arr[i] is None:
                arr[i] = SIGMA_GRID[-1]
        escape_sigma_by_lang[lang] = float(sum(arr) / len(arr))

    return escape_sigma_by_lang, confused_counts_by_lang


# ==========================
# Stage2 helper for CausalLM (batch):
# full prompt -> first generated token distribution
# ==========================
def causal_first_generated_token_probs_full_prompt_batch(
    tokenizer,
    model,
    texts: List[str],
) -> Optional[List[torch.Tensor]]:
    """
    ✅ Stage2 对齐到“完整 prompt”：
    批量喂给 CausalLM，取每个样本最后一个有效位置 logits：
      P(next_token | full_prompt, sigma)
    返回：List[probs]，每个 probs 为 cpu float tensor [V]
    """
    if not texts:
        return []

    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(PROMPT_MAX_LEN),
    )
    input_ids = enc["input_ids"]
    attention_mask = enc.get("attention_mask", None)

    if input_ids.size(1) < 1:
        return None

    dev = next(model.parameters()).device
    input_ids = input_ids.to(dev)
    if attention_mask is not None:
        attention_mask = attention_mask.to(dev)

    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # [B, L, V]

    if attention_mask is None:
        last_pos = torch.full((input_ids.size(0),), input_ids.size(1) - 1, device=logits.device, dtype=torch.long)
    else:
        last_pos = attention_mask.sum(dim=1).long() - 1
        last_pos = torch.clamp(last_pos, min=0)

    probs_list: List[torch.Tensor] = []
    for i in range(logits.size(0)):
        next_logits = logits[i, last_pos[i]].float().detach().cpu()
        probs = torch.softmax(next_logits, dim=-1)
        probs_list.append(probs)

    return probs_list


def causal_first_generated_token_probs_full_prompt_single(tokenizer, model, text: str):
    out = causal_first_generated_token_probs_full_prompt_batch(tokenizer, model, [text])
    if not out:
        return None
    return out[0]


# ==========================
# Main
# ==========================
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    lid_device = torch.device("cpu")

    # 1) LID model (XLM-V)
    print("[Main] Loading LID model ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_model.to(lid_device)
    lid_model.eval()

    # 2) shared token probs
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_JSON)

    # 3) load Apertus once (bf16) and patch noisy mlps
    tokenizer, model = build_apertus_bf16_auto_once()
    print("[Main] Patching MLP forward (dynamic sigma activation noise) ...")
    controller, restore_map = attach_noisy_apertus_mlp_activation_patch(model, controller=None, verbose=True)

    # 4) token -> language weights (cache)
    token_lang_weights = build_token_language_weights(
        tokenizer=tokenizer,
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

    # 5) dataset (Tatoeba)
    lang_to_all_texts, _ = load_texts_all_and_small()

    src_langs = [lab for lab in TARGET_LID_LABELS if len(lang_to_all_texts.get(lab, [])) > 0]
    print("\n[Main] Source languages with samples:")
    for lab in src_langs:
        print(f"  - {lab}: {len(lang_to_all_texts[lab])} all")

    # ✅ load/init baseline cache
    baseline_cache = load_or_init_baseline_cache(BASELINE_JSON, src_langs)
    print(f"[Stage1] Baseline cache: {BASELINE_JSON}")

    # ==================
    # Stage 1: escape sigma (direct generation confusion avg)
    # ==================
    escape_sigma = load_escape_sigma(ESCAPE_NOISE_JSON, src_langs)
    langs_needing_escape = [l for l in src_langs if escape_sigma[l] is None]
    print(f"\n[Stage1] Languages needing escape-noise search: {len(langs_needing_escape)}")

    try:
        if langs_needing_escape:
            controller.set_sigma(0.0)
            debug_stochasticity(tokenizer, model, controller, sigma=0.0)

            baseline_samples_by_lang: Dict[str, List[str]] = {}
            for src_lang in src_langs:
                if escape_sigma[src_lang] is not None:
                    continue

                pool = lang_to_all_texts.get(src_lang, [])
                if not pool:
                    baseline_samples_by_lang[src_lang] = []
                    continue

                cached = get_cached_baseline_prompts(baseline_cache, src_lang)
                if cached:
                    print(f"[Stage1][BaselineCache] {src_lang}: loaded {len(cached)} cached prompts")

                picked = pick_baseline_consistent_samples(
                    src_lang=src_lang,
                    all_texts=pool,
                    tokenizer=tokenizer,
                    model=model,
                    controller=controller,
                    lid_tokenizer=lid_tokenizer,
                    lid_model=lid_model,
                    lid_id2label=lid_id2label,
                    lid_device=lid_device,
                    needed=SAMPLES_PER_LANG_ESCAPE,
                    max_new_tokens=MAX_NEW_TOKENS_STAGE1,
                    already_picked=cached,
                )

                baseline_samples_by_lang[src_lang] = picked

                # ✅ save cache immediately (resume-safe)
                set_cached_baseline_prompts(baseline_cache, src_lang, picked)
                _json_save_atomic(baseline_cache, BASELINE_JSON)

            need_langs = [l for l in src_langs if escape_sigma[l] is None]
            escape_by_lang, confused_counts_by_lang = compute_escape_sigma_parallel_roundscan(
                src_langs=need_langs,
                baseline_samples_by_lang=baseline_samples_by_lang,
                tokenizer=tokenizer,
                model=model,
                controller=controller,
                lid_tokenizer=lid_tokenizer,
                lid_model=lid_model,
                lid_id2label=lid_id2label,
                lid_device=lid_device,
                max_new_tokens=MAX_NEW_TOKENS_STAGE1,
            )

            for src_lang in need_langs:
                bs = baseline_samples_by_lang.get(src_lang, [])
                if not bs:
                    escape_sigma[src_lang] = float(SIGMA_GRID[-1])
                    print(f"[Stage1] {src_lang}: 0 baseline samples -> escape_sigma={escape_sigma[src_lang]:.4f}")
                    save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)
                    continue

                mean_sigma = float(escape_by_lang[src_lang])
                escape_sigma[src_lang] = mean_sigma
                print(f"[Stage1][EscapeAvg] {src_lang}: escape_sigma(mean_confuse_sigma)={mean_sigma:.4f}, baseline_n={len(bs)}")

                cc = confused_counts_by_lang.get(src_lang, {})
                if cc:
                    last_sigma = max(cc.keys())
                    print(f"  [Stage1][Confused@{last_sigma:.3f}] {cc[last_sigma]}/{len(bs)}")

                save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

        else:
            print("\n[Stage1] All escape_sigma already available, skip.")

        for lang in src_langs:
            if escape_sigma[lang] is None:
                escape_sigma[lang] = float(SIGMA_GRID[-1])
        save_escape_sigma(ESCAPE_NOISE_JSON, escape_sigma)

        # ==================
        # Stage 2: half similarity (token prob aggregation) — NO renormalize
        #   - FULL prompt next-token distribution
        #   - per-lang cap MAX_SAMPLES_PER_LANG_SIM
        # ==================
        half_sim = load_half_similarity(SIMILARITY_JSON, src_langs)

        sigma_to_langs = defaultdict(list)
        for lang in src_langs:
            sigma_to_langs[escape_sigma[lang]].append(lang)

        print("\n[Stage2] Compute half similarity at sigma = escape_sigma[lang]. (NO renormalize)")
        print(f"[Stage2] Per-language cap for similarity samples: {MAX_SAMPLES_PER_LANG_SIM}")
        print("[Stage2] UPDATED: Use FULL-PROMPT next-token distribution (first generated token).")
        print(f"[Stage2] Batch: ENABLE_BATCH={ENABLE_BATCH}, BATCH_SIZE={BATCH_SIZE}, PROMPT_MAX_LEN={PROMPT_MAX_LEN}")

        for sigma in sorted(sigma_to_langs.keys()):
            langs_at_sigma = [l for l in sigma_to_langs[sigma] if l not in half_sim]
            if not langs_at_sigma:
                continue

            print(f"\n[Stage2] ===== Sigma = {sigma:.4f} ===== for languages: {langs_at_sigma}")
            controller.set_sigma(float(sigma))
            debug_stochasticity(tokenizer, model, controller, sigma=float(sigma))

            for src_lang in langs_at_sigma:
                all_texts = lang_to_all_texts.get(src_lang, [])
                if not all_texts:
                    print(f"[Stage2 σ={sigma:.4f}] {src_lang} has 0 all samples -> zeros")
                    half_sim[src_lang] = {lab: 0.0 for lab in TARGET_LID_LABELS}
                    save_similarity_progress(
                        SIMILARITY_JSON,
                        escape_sigma=escape_sigma,
                        half_sim=half_sim,
                        languages=src_langs,
                        sigma_grid=SIGMA_GRID,
                        notes="Stage1: mean first-confuse sigma via Apertus direct generation (parallel roundscan, dynamic sigma); "
                              "Stage2: FULL-PROMPT first generated token prob aggregation (next-token at full prompt) NO renormalize. "
                              "Dataset: Tatoeba sentences.csv. "
                              "Noise: utils/noisy_apertus.py patch MLP forward after activation (dynamic sigma). "
                              "Loading: bfloat16 + device_map=auto + max_memory (no int8, no disk offload). "
                              f"Stage2 per-lang cap={MAX_SAMPLES_PER_LANG_SIM}. "
                              "Batch enabled for Stage1/Stage2 generation/probs. "
                              f"Baseline cached: {os.path.basename(BASELINE_JSON)}",
                    )
                    continue

                # ✅ Stage2 cap
                if len(all_texts) > MAX_SAMPLES_PER_LANG_SIM:
                    rng = random.Random(SEED + (abs(hash(src_lang)) % 10_000_000))
                    texts = rng.sample(all_texts, k=MAX_SAMPLES_PER_LANG_SIM)
                else:
                    texts = all_texts

                print(f"[Stage2 σ={sigma:.4f}] Processing {src_lang}: use {len(texts)}/{len(all_texts)} samples ...")

                sum_lang_probs = defaultdict(float)
                num_valid = 0

                if ENABLE_BATCH and BATCH_SIZE > 1:
                    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=f"  Stage2 batching {src_lang}"):
                        batch_texts = texts[start:start + BATCH_SIZE]
                        probs_list = causal_first_generated_token_probs_full_prompt_batch(
                            tokenizer=tokenizer,
                            model=model,
                            texts=batch_texts,
                        )
                        if not probs_list:
                            continue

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
                else:
                    for text in tqdm(texts, desc=f"  Stage2 single {src_lang}"):
                        probs = causal_first_generated_token_probs_full_prompt_single(
                            tokenizer=tokenizer,
                            model=model,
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
                    notes="Stage1: mean first-confuse sigma via Apertus direct generation (parallel roundscan, dynamic sigma); "
                          "Stage2: FULL-PROMPT first generated token prob aggregation (next-token at full prompt) NO renormalize. "
                          "Dataset: Tatoeba sentences.csv. "
                          "Noise: utils/noisy_apertus.py patch MLP forward after activation (dynamic sigma). "
                          "Loading: bfloat16 + device_map=auto + max_memory (no int8, no disk offload). "
                          f"Stage2 per-lang cap={MAX_SAMPLES_PER_LANG_SIM}. "
                          "Batch enabled for Stage1/Stage2 generation/probs. "
                          f"Baseline cached: {os.path.basename(BASELINE_JSON)}",
                )

        print("\n[Main] Done. escape_sigma + similarity saved.")

    finally:
        restore_patched_mlps(model, restore_map)
        print("[Cleanup] Restored patched MLP forwards.")


if __name__ == "__main__":
    main()