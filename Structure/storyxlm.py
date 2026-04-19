#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from datasets import load_from_disk

# ====== project path ======
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.common import (
    LANG_CODE_TO_LID_LABEL,
    ensure_pad_token,
    save_json_atomic,
    get_special_token_ids,
)

from utils.noisy_xlml import add_noise_to_xlmr_ffn_activations


# ==========================
# Config
# ==========================
MODEL_NAME = "xlm-roberta-large"   # XLM-R-L

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

LANGS = ["Turkish", "German", "Italian", "English", "French", "Danish", "Chinese", "Russian", "Korean"]
N_PROMPTS_PER_LANG = 100

# 对 MLM sequential pseudo-reply，这个参数仅用于 meta 记录（不会像 mGPT 那样生成 new tokens）
MAX_NEW_TOKENS = 25

SIGMA_CLEAN = 0.0

# 不再重复 noisy 生成：每个样本只生成一次
N_REPEAT = 1

# sigma multipliers: 0.1x ... 1.0x
SIGMA_MULTS = [i / 10.0 for i in range(1, 11)]

SEED = 42

OUT_DIR = "/ACL_exp/Structure/XLMR_story"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "a3_records.json")
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, "a3_summary.json")

STANZA_DIR = "/ACL_exp/stanza_resources"

# !!! 你需要把这里换成你给 XLM-R-L 估计好的 escape noise 文件
ESCAPE_NOISE_JSON = "/ACL_exp/Structure/escape_noise_xlmr.json"
FALLBACK_ESCAPE_NOISE = 0.2

# 是否保存 noisy_outputs（会让 JSON 变大）
SAVE_NOISY_OUTPUTS = True

# 是否保存每次 trial 的详细计数（会让 JSON 变大）
SAVE_PER_TRIAL_DETAIL = False

SAVE_EVERY_N_PROMPTS = 10

# 仍保留 batch 切块（但 sequential pseudo-reply 不是向量化 batch 生成，只是按块循环便于打印/保存）
BATCH_SIZE = 32


# ==========================
# POS -> content/function/other
# ==========================
CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
FUNCTION_UPOS = {"ADP", "AUX", "CCONJ", "SCONJ", "PART"}

def upos_to_cfo(upos: str) -> str:
    """
    Map UPOS -> {"content","function","other"}.
    function 只算 FUNCTION_UPOS；其他不在 content/function 的都当作 other（不计入比例分母）。
    """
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
    """
    Return tokens and UPOS tags (word-level).
    """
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
    """
    Return edit script converting a -> b.
    Each step is (op, i, j) where i refers to index in a, j refers to index in b.
    ops: M,S,D,I
    """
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
    """
    Count edited tokens by content/function.
    function 仅算 FUNCTION_UPOS；其他 UPOS 视为 other，不计入 content/function 的比例分母。

    For S (substitution): count BOTH removed clean token and inserted noisy token.
    For D: count removed clean token.
    For I: count inserted noisy token.
    """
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
# XLM-R sequential pseudo-reply (MLM)
# ==========================
@torch.no_grad()
def pseudo_reply_mlm_full_sentence_sequential(
    tokenizer,
    model,
    device: torch.device,
    text: str,
) -> str:
    """
    逐 token 做 masked prediction，得到“pseudo reply”（与参考代码一致）。
    """
    text = (text or "").strip()
    if not text:
        return ""

    enc = tokenizer(text, return_tensors="pt", truncation=True)
    input_ids = enc["input_ids"][0]  # [L]

    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    special_ids = get_special_token_ids(tokenizer)
    ids = input_ids.clone()

    for pos in range(ids.size(0)):
        if int(ids[pos].item()) in special_ids:
            continue

        masked = ids.clone()
        masked[pos] = tokenizer.mask_token_id
        masked = masked.unsqueeze(0).to(device)

        logits = model(input_ids=masked, attention_mask=attention_mask).logits
        pos_logits = logits[0, pos].float().cpu()
        pred_id = int(torch.argmax(pos_logits).item())
        ids[pos] = pred_id

    out = tokenizer.decode(ids.tolist(), skip_special_tokens=True)
    return (out or "").strip()


def xlmr_pseudo_reply_batch(
    tokenizer,
    model,
    device: torch.device,
    prompts: List[str],
) -> List[str]:
    """
    保留 batch 结构，但内部逐句跑 sequential pseudo-reply。
    """
    outs: List[str] = []
    for t in prompts:
        outs.append(pseudo_reply_mlm_full_sentence_sequential(tokenizer, model, device, t))
    return outs


def build_xlmr(device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer = ensure_pad_token(tokenizer)

    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
    model.to(device)
    model.eval()

    # 先 patch 一次（sigma=0），之后通过 add_noise_to_xlmr_ffn_activations(model, sigma) 动态改 sigma
    add_noise_to_xlmr_ffn_activations(model, 0.0)

    return tokenizer, model


# ==========================
# FLORES sampling
# ==========================
def load_text_pool_for_label(ds, label: str) -> List[str]:
    """
    汇总 FLORES 中该 language label 能匹配到的所有 sentence_* 列的文本，shuffle 后返回 pool。
    """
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Init] Loading escape noise map: {ESCAPE_NOISE_JSON}")
    escape_map = load_escape_noise_map(ESCAPE_NOISE_JSON)

    print("[Init] Building UD parsers ...")
    ud_backend, ud_parsers = build_ud_parsers()
    print(f"[Init] UD backend = {ud_backend}")

    flores_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    print(f"[Init] Loading dataset from: {flores_path}")
    ds = load_from_disk(flores_path)

    # pre-sample prompts (shared across mults)
    lang_prompts: Dict[str, List[str]] = {}
    for lang in LANGS:
        pool = load_text_pool_for_label(ds, lang)
        prompts = pool[:N_PROMPTS_PER_LANG]
        if len(prompts) < N_PROMPTS_PER_LANG:
            print(f"[WARN] {lang}: only {len(prompts)} prompts available.")
        lang_prompts[lang] = prompts

    # build model once (XLM-R)
    print("[Init] Building XLM-R model once (sigma will be set dynamically) ...")
    tokenizer, model = build_xlmr(device)

    # outputs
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
            "save_noisy_outputs": SAVE_NOISY_OUTPUTS,
            "save_per_trial_detail": SAVE_PER_TRIAL_DETAIL,
            "notes": {
                "sigma_policy": "sigma_noisy = mult * escape_noise[language]",
                "A3": "edits occur more on content vs function words (function limited to ADP/AUX/CCONJ/SCONJ/PART)",
                "edit_script": "Levenshtein shortest edit script over token strings",
                "substitution_counting": "count both removed (from clean) and inserted (to noisy)",
                "ratio_denominator": "only content+function; other UPOS excluded from ratio denominator",
                "xlmr_generation": "sequential MLM pseudo-reply by masking each position and filling with argmax token",
                "noise_injection": "add_noise_to_xlmr_ffn_activations(model, sigma) before each generation",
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

            # language-level aggregation over prompts
            ratio_contents = []
            ratio_functions = []
            delta_contents = []
            delta_functions = []
            totals_cf = []
            totals_all = []

            records["records"][mult_key].setdefault(lang, [])

            processed = 0
            for batch in chunk_list(prompts, BATCH_SIZE):

                # clean outputs
                add_noise_to_xlmr_ffn_activations(model, float(SIGMA_CLEAN))
                clean_outs = xlmr_pseudo_reply_batch(tokenizer, model, device, batch)

                # noisy outputs
                add_noise_to_xlmr_ffn_activations(model, float(sigma_noisy))
                noisy_outs = xlmr_pseudo_reply_batch(tokenizer, model, device, batch)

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

            # language-level summary for this (mult, lang)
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

    # cleanup
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
    save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    print("\n[Done]")
    print(f"  Records: {OUT_JSON}")
    print(f"  Summary: {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
