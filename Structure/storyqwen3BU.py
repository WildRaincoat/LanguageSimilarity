#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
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

from utils.noisy_qwen3 import (
    attach_noisy_qwen_mlp_activation_patch,
    restore_patched_mlps,
)

# ==========================
# Config
# ==========================
MODEL_NAME = "Qwen/Qwen3-8B"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

LANGS = ["Turkish", "German", "Italian", "English", "French", "Danish", "Chinese", "Russian", "Korean"]
N_PROMPTS_PER_LANG = 100

MAX_NEW_TOKENS = 25
SIGMA_CLEAN = 0.0
N_REPEAT = 1
SIGMA_MULTS = [i / 10.0 for i in range(1, 11)]
SEED = 42

OUT_DIR = "/ACL_exp/Structure/Qwen3_story_backup"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "a3_records.json")
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, "a3_summary.json")

STANZA_DIR = "/ACL_exp/stanza_resources"

ESCAPE_NOISE_JSON = "/ACL_exp/Structure/escape_noise_qwen.json"
FALLBACK_ESCAPE_NOISE = 0.2

SAVE_NOISY_OUTPUTS = True
SAVE_PER_TRIAL_DETAIL = False
SAVE_EVERY_N_PROMPTS = 10

BATCH_SIZE = 4

# ✅ 限制输入最大长度，避免长 prompt 触发 KV cache / 激活峰值
TOKEN_MAX_LENGTH = 256   # 可改 128/192/256

# ✅ 关闭 KV cache（省显存，慢一点但稳）
DISABLE_KV_CACHE = True

# ✅ 每个 batch 后清空 CUDA cache（缓解碎片）
EMPTY_CACHE_EVERY_BATCH = True

# Qwen3 int8 offload folder
OFFLOAD_DIR = os.path.join(OUT_DIR, "offload_int8")
os.makedirs(OFFLOAD_DIR, exist_ok=True)


# ==========================
# POS -> content/function/other
# ==========================
CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
FUNCTION_UPOS = {"ADP", "AUX", "CCONJ", "SCONJ", "PART"}

def upos_to_cfo(upos: str) -> str:
    if upos in CONTENT_UPOS:
        return "content"
    if upos in FUNCTION_UPOS:
        return "function"
    return "other"


# ==========================
# UD Parser (Stanza)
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

def ud_tokenize_pos(text: str, nlp) -> Tuple[List[str], List[str]]:
    text = (text or "").strip()
    if not text:
        return [], []
    doc = nlp(text)
    toks, upos = [], []
    for sent in doc.sentences:
        for w in sent.words:
            toks.append(w.text)
            upos.append(w.upos or "X")
    return toks, upos


# ==========================
# Edit script (Levenshtein + backtrace)
# ==========================
def levenshtein_edit_script(a: List[str], b: List[str]) -> List[Tuple[str, int, int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "I"

    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            bj = b[j - 1]
            cost_sub = 0 if ai == bj else 1

            del_cost = dp[i - 1][j] + 1
            ins_cost = dp[i][j - 1] + 1
            sub_cost = dp[i - 1][j - 1] + cost_sub

            best = min(del_cost, ins_cost, sub_cost)
            dp[i][j] = best
            if best == sub_cost:
                bt[i][j] = "M" if cost_sub == 0 else "S"
            elif best == del_cost:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"

    script = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "M" or op == "S":
            script.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "D":
            script.append((op, i - 1, j))
            i -= 1
        elif op == "I":
            script.append((op, i, j - 1))
            j -= 1
        else:
            break
    script.reverse()
    return script

def count_edits_content_function(
    clean_tokens: List[str], clean_upos: List[str],
    noisy_tokens: List[str], noisy_upos: List[str],
) -> Dict[str, Any]:
    script = levenshtein_edit_script(clean_tokens, noisy_tokens)

    counts = {
        "del_content": 0, "del_function": 0,
        "ins_content": 0, "ins_function": 0,
        "sub_from_content": 0, "sub_from_function": 0,
        "sub_to_content": 0, "sub_to_function": 0,
        "del_other": 0, "ins_other": 0,
        "sub_from_other": 0, "sub_to_other": 0,
    }

    for op, i, j in script:
        if op == "M":
            continue
        if op == "D":
            if 0 <= i < len(clean_upos):
                cls = upos_to_cfo(clean_upos[i])
                counts[f"del_{cls}"] += 1
        elif op == "I":
            if 0 <= j < len(noisy_upos):
                cls = upos_to_cfo(noisy_upos[j])
                counts[f"ins_{cls}"] += 1
        elif op == "S":
            if 0 <= i < len(clean_upos):
                cls = upos_to_cfo(clean_upos[i])
                counts[f"sub_from_{cls}"] += 1
            if 0 <= j < len(noisy_upos):
                cls = upos_to_cfo(noisy_upos[j])
                counts[f"sub_to_{cls}"] += 1

    delta_content = (
        counts["del_content"] + counts["ins_content"] +
        counts["sub_from_content"] + counts["sub_to_content"]
    )
    delta_function = (
        counts["del_function"] + counts["ins_function"] +
        counts["sub_from_function"] + counts["sub_to_function"]
    )
    delta_other = (
        counts["del_other"] + counts["ins_other"] +
        counts["sub_from_other"] + counts["sub_to_other"]
    )

    total_cf = delta_content + delta_function
    ratio_content = float(delta_content / total_cf) if total_cf > 0 else 0.0
    ratio_function = float(delta_function / total_cf) if total_cf > 0 else 0.0
    total_all = total_cf + delta_other

    return {
        "counts": counts,
        "delta_content": int(delta_content),
        "delta_function": int(delta_function),
        "delta_other": int(delta_other),
        "ratio_content": ratio_content,
        "ratio_function": ratio_function,
        "total_edits_cf": int(total_cf),
        "total_edits_all": int(total_all),
    }


# ==========================
# Qwen3 build + patch
# ==========================
def build_qwen3_int8_offload_once() -> Tuple[AutoTokenizer, torch.nn.Module]:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, use_fast=False, trust_remote_code=True
    )
    tokenizer = ensure_pad_token(tokenizer)

    # ✅ decoder-only：一定要 left padding
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        offload_folder=OFFLOAD_DIR,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model


# ==========================
# Generation (batch) - fixed device + OOM safer
# ==========================
@torch.no_grad()
def qwen_generate_batch(
    tokenizer,
    model,
    prompts: List[str],
    max_new_tokens: int,
) -> List[str]:
    """
    OOM safer + fix device mismatch:
      - force truncation max_length
      - left padding already set in tokenizer
      - move input_ids/attention_mask to embedding device
      - optionally disable KV cache
      - cleanup tensors after generate
    """
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(TOKEN_MAX_LENGTH),
    )
    input_ids = enc["input_ids"]
    attention_mask = enc.get("attention_mask", None)

    # ✅ embedding device（比 next(model.parameters()) 稳）
    emb_dev = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(emb_dev)
    if attention_mask is not None:
        attention_mask = attention_mask.to(emb_dev)

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if DISABLE_KV_CACHE:
        gen_kwargs["use_cache"] = False

    gen_ids = model.generate(**gen_kwargs)

    outs: List[str] = []
    if attention_mask is None:
        prompt_len = input_ids.size(1)
        for i in range(len(prompts)):
            new_part = gen_ids[i, prompt_len:]
            out = tokenizer.decode(new_part.tolist(), skip_special_tokens=True)
            outs.append((out or "").strip())
    else:
        lengths = attention_mask.sum(dim=1).tolist()
        for i in range(len(prompts)):
            l = int(lengths[i])
            new_part = gen_ids[i, l:]
            out = tokenizer.decode(new_part.tolist(), skip_special_tokens=True)
            outs.append((out or "").strip())

    # cleanup
    del enc, input_ids, attention_mask, gen_ids
    return outs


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

def chunk_list(xs: List[Any], bs: int) -> List[List[Any]]:
    if bs <= 0:
        bs = 1
    return [xs[i:i + bs] for i in range(0, len(xs), bs)]


# ==========================
# Main
# ==========================
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"[Init] Loading escape noise map: {ESCAPE_NOISE_JSON}")
    escape_map = load_escape_noise_map(ESCAPE_NOISE_JSON)

    print("[Init] Building UD parsers ...")
    ud_backend, ud_parsers = build_ud_parsers()
    print(f"[Init] UD backend = {ud_backend}")

    flores_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    print(f"[Init] Loading dataset from: {flores_path}")
    ds = load_from_disk(flores_path)

    lang_prompts: Dict[str, List[str]] = {}
    for lang in LANGS:
        pool = load_text_pool_for_label(ds, lang)
        prompts = pool[:N_PROMPTS_PER_LANG]
        if len(prompts) < N_PROMPTS_PER_LANG:
            print(f"[WARN] {lang}: only {len(prompts)} prompts available.")
        lang_prompts[lang] = prompts

    print("[Init] Loading Qwen3 once (int8+cpu-offload) ...")
    tokenizer, model = build_qwen3_int8_offload_once()

    print("[Init] Patching MLP forward (dynamic sigma activation noise) ...")
    controller, restore_map = attach_noisy_qwen_mlp_activation_patch(model, controller=None, verbose=True)

    records: Dict[str, Any] = {
        "meta": {
            "model": MODEL_NAME,
            "flores_dir": FLORES_DIR,
            "flores_split": FLORES_SPLIT,
            "langs": LANGS,
            "n_prompts_per_lang": N_PROMPTS_PER_LANG,
            "max_new_tokens": MAX_NEW_TOKENS,
            "sigma_clean": SIGMA_CLEAN,
            "n_repeat": N_REPEAT,
            "sigma_mults": SIGMA_MULTS,
            "ud_backend": ud_backend,
            "stanza_dir": STANZA_DIR,
            "escape_noise_json": ESCAPE_NOISE_JSON,
            "seed": SEED,
            "content_upos": sorted(list(CONTENT_UPOS)),
            "function_upos": sorted(list(FUNCTION_UPOS)),
            "batch_size": int(BATCH_SIZE),
            "token_max_length": int(TOKEN_MAX_LENGTH),
            "disable_kv_cache": bool(DISABLE_KV_CACHE),
            "quantization": "int8_bnb_cpu_offload",
            "offload_dir": OFFLOAD_DIR,
            "noise_injection": "patch_mlp_forward_after_activation (dynamic sigma)",
            "notes": {
                "sigma_policy": "sigma_noisy = mult * escape_noise[language]",
                "ratio_denominator": "only content+function; other UPOS excluded from ratio denominator",
            },
        },
        "per_language_escape": {},
        "records": {}
    }

    summary: Dict[str, Any] = {
        "meta": records["meta"],
        "per_language_escape": {},
        "summary": {}
    }

    for lang in LANGS:
        esc = escape_map.get(lang, None)
        if esc is None:
            esc = float(FALLBACK_ESCAPE_NOISE)
            print(f"[WARN] escape noise missing for {lang} -> fallback escape={esc}")
        records["per_language_escape"][lang] = float(esc)
        summary["per_language_escape"][lang] = float(esc)

    def maybe_empty_cache():
        if EMPTY_CACHE_EVERY_BATCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n[Run] ===== A3 sigma sweep start =====")
    for mult in SIGMA_MULTS:
        mult_key = f"{mult:.1f}x"
        print(f"\n[Run] === mult={mult_key} ===")

        records["records"].setdefault(mult_key, {})
        summary["summary"].setdefault(mult_key, {})

        for lang in LANGS:
            esc = records["per_language_escape"][lang]
            sigma_noisy = float(mult) * float(esc)
            prompts = lang_prompts[lang]
            nlp = ud_parsers[lang]

            print(f"[Run] {lang}: escape={esc:.6f}, sigma={sigma_noisy:.6f}, prompts={len(prompts)}, batch_size={BATCH_SIZE}")

            ratio_contents = []
            ratio_functions = []
            delta_contents = []
            delta_functions = []
            totals_cf = []
            totals_all = []

            records["records"][mult_key].setdefault(lang, [])
            processed = 0

            for batch in chunk_list(prompts, BATCH_SIZE):
                controller.set_sigma(float(SIGMA_CLEAN))
                clean_outs = qwen_generate_batch(tokenizer, model, batch, MAX_NEW_TOKENS)
                maybe_empty_cache()

                controller.set_sigma(float(sigma_noisy))
                noisy_outs = qwen_generate_batch(tokenizer, model, batch, MAX_NEW_TOKENS)
                maybe_empty_cache()

                for prompt, clean_out, noisy_out in zip(batch, clean_outs, noisy_outs):
                    c_tok, c_upos = ud_tokenize_pos(clean_out, nlp)
                    n_tok, n_upos = ud_tokenize_pos(noisy_out, nlp)

                    st = count_edits_content_function(c_tok, c_upos, n_tok, n_upos)

                    rc = float(st["ratio_content"])
                    rf = float(st["ratio_function"])
                    dc = float(st["delta_content"])
                    df = float(st["delta_function"])
                    tt_cf = float(st["total_edits_cf"])
                    tt_all = float(st["total_edits_all"])

                    ratio_contents.append(rc)
                    ratio_functions.append(rf)
                    delta_contents.append(dc)
                    delta_functions.append(df)
                    totals_cf.append(tt_cf)
                    totals_all.append(tt_all)

                    rec = {
                        "prompt": prompt,
                        "mult": float(mult),
                        "escape_noise": float(esc),
                        "sigma_noisy": float(sigma_noisy),
                        "clean_output": clean_out,
                        "prompt_level": {
                            "ratio_content": rc,
                            "ratio_function": rf,
                            "delta_content": dc,
                            "delta_function": df,
                            "total_edits_cf": tt_cf,
                            "total_edits_all": tt_all,
                        }
                    }

                    if SAVE_NOISY_OUTPUTS:
                        rec["noisy_outputs"] = [noisy_out]
                    if SAVE_PER_TRIAL_DETAIL:
                        rec["trial_stats"] = [st]

                    records["records"][mult_key][lang].append(rec)

                    processed += 1
                    if (processed % 10 == 0) or (processed == len(prompts)):
                        print(f"  [{lang}][{processed}/{len(prompts)}] ratio_content={rc:.3f}, total_edits_cf={tt_cf:.1f}, total_edits_all={tt_all:.1f}")

                    if processed % SAVE_EVERY_N_PROMPTS == 0:
                        save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
                        save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

            lang_sum = {
                "n_prompts": int(len(ratio_contents)),
                "escape_noise": float(esc),
                "sigma_noisy": float(sigma_noisy),

                "ratio_content_mean": float(np.mean(ratio_contents)) if ratio_contents else None,
                "ratio_content_std": float(np.std(ratio_contents)) if ratio_contents else None,

                "ratio_function_mean": float(np.mean(ratio_functions)) if ratio_functions else None,
                "ratio_function_std": float(np.std(ratio_functions)) if ratio_functions else None,

                "delta_content_mean": float(np.mean(delta_contents)) if delta_contents else None,
                "delta_content_std": float(np.std(delta_contents)) if delta_contents else None,

                "delta_function_mean": float(np.mean(delta_functions)) if delta_functions else None,
                "delta_function_std": float(np.std(delta_functions)) if delta_functions else None,

                "total_edits_cf_mean": float(np.mean(totals_cf)) if totals_cf else None,
                "total_edits_cf_std": float(np.std(totals_cf)) if totals_cf else None,

                "total_edits_all_mean": float(np.mean(totals_all)) if totals_all else None,
                "total_edits_all_std": float(np.std(totals_all)) if totals_all else None,
            }

            summary["summary"][mult_key][lang] = lang_sum

            print(f"[LangSummary][{mult_key}][{lang}] "
                  f"ratio_content={lang_sum['ratio_content_mean']:.3f}±{lang_sum['ratio_content_std']:.3f} | "
                  f"total_edits_cf={lang_sum['total_edits_cf_mean']:.1f}±{lang_sum['total_edits_cf_std']:.1f} | "
                  f"total_edits_all={lang_sum['total_edits_all_mean']:.1f}±{lang_sum['total_edits_all_std']:.1f}")

            save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
            save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

        save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
        save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    restore_patched_mlps(model, restore_map)

    save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
    save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    print("\n[Done]")
    print(f"  Records: {OUT_JSON}")
    print(f"  Summary: {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
