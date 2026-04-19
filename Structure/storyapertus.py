#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ====== project path ======
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.common import (
    ensure_pad_token,
    save_json_atomic,
)

from utils.common45 import (
    load_texts_from_tatoeba_csv,
)

from utils.noisy_apertus import (
    attach_noisy_apertus_mlp_activation_patch,
    restore_patched_mlps,
)

# ==========================
# Config
# ==========================
MODEL_NAME = "swiss-ai/Apertus-8B-2509"

TATOEBA_SENTENCES_CSV = "/ACL_exp/data/tatoeba/sentences.csv"

LANGS = ["Turkish", "German", "Italian", "English", "French", "Danish", "Chinese", "Russian", "Korean"]
N_PROMPTS_PER_LANG = 100

MAX_NEW_TOKENS = 25
SIGMA_CLEAN = 0.0

# 不再重复 noisy 生成：每个样本只生成一次
N_REPEAT = 1

# sigma multipliers: 0.1x ... 1.0x
SIGMA_MULTS = [i / 10.0 for i in range(1, 11)]

SEED = 42
PROMPT_MAX_LEN = 108

OUT_DIR = "/ACL_exp/Structure/Apertus_story"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "a3_records.json")
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, "a3_summary.json")

STANZA_DIR = "/ACL_exp/stanza_resources"
ESCAPE_NOISE_JSON = "/ACL_exp/Structure/escape_noise_apertus.json"
FALLBACK_ESCAPE_NOISE = 0.2

# 是否保存 noisy_outputs（会让 JSON 变大）
SAVE_NOISY_OUTPUTS = True

# 是否保存每次 trial 的详细计数（会让 JSON 变大）
SAVE_PER_TRIAL_DETAIL = False

SAVE_EVERY_N_PROMPTS = 10

# 可调 batch size
BATCH_SIZE = 8

MAX_MEMORY = {
    0: "10GiB",
    "cpu": "120GiB",
}

# ==========================
# POS -> content/function/other
# ==========================
CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
FUNCTION_UPOS = {"ADP", "AUX", "CCONJ", "SCONJ", "PART"}


def upos_to_cfo(upos: str) -> str:
    """
    Map UPOS -> {"content","function","other"}.
    注意：function 只算 FUNCTION_UPOS；其他不在 content/function 的都当作 other（不计入比例分母）。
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
    For D: i is valid, j is current pointer
    For I: j is valid, i is current pointer
    For S/M: both valid.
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
    clean_tokens: List[str],
    clean_upos: List[str],
    noisy_tokens: List[str],
    noisy_upos: List[str],
) -> Dict[str, Any]:
    """
    Count edited tokens by content/function.
    注意：function 仅算 FUNCTION_UPOS；其他 UPOS 视为 other，不计入 content/function 的比例分母。

    For S (substitution): count BOTH the removed clean token and inserted noisy token.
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
# Generation (Apertus)
# ==========================
@torch.no_grad()
def apertus_generate_batch(tokenizer, model, prompts: List[str], max_new_tokens: int) -> List[str]:
    enc = tokenizer(
        prompts,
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

    if attention_mask is None:
        prompt_lens = [input_ids.size(1)] * len(prompts)
    else:
        prompt_lens = attention_mask.sum(dim=1).tolist()

    outs: List[str] = []
    for i, L in enumerate(prompt_lens):
        new_part = gen_ids[i, int(L):]
        out = tokenizer.decode(new_part.tolist(), skip_special_tokens=True)
        outs.append((out or "").strip())
    return outs


def build_apertus_base_model_once() -> Tuple[Any, torch.nn.Module, Any, Dict[str, Any]]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    tokenizer = ensure_pad_token(tokenizer)

    offload_folder = "/ACL_exp/offload_apertus"
    os.makedirs(offload_folder, exist_ok=True)

    print(f"[Model] Loading {MODEL_NAME} | dtype={dtype} | device_map=auto | max_memory={MAX_MEMORY}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map="auto",
        max_memory=MAX_MEMORY,
        low_cpu_mem_usage=True,
        offload_folder=offload_folder,
        offload_state_dict=True,
    )
    model.eval()

    dm = getattr(model, "hf_device_map", None)
    if dm is not None:
        def _is_gpu(v) -> bool:
            if isinstance(v, int):
                return True
            return str(v).startswith("cuda")

        cpu_cnt = sum(1 for _, v in dm.items() if str(v) == "cpu")
        disk_cnt = sum(1 for _, v in dm.items() if str(v) == "disk")
        gpu_cnt = sum(1 for _, v in dm.items() if _is_gpu(v))
        print(f"[Model] hf_device_map stats: gpu={gpu_cnt}, cpu={cpu_cnt}, disk={disk_cnt}")

    print("[Model] Attaching noisy Apertus MLP patch (dynamic sigma)")
    controller, restore_map = attach_noisy_apertus_mlp_activation_patch(model, controller=None, verbose=True)

    return tokenizer, model, controller, restore_map


# ==========================
# Tatoeba sampling
# ==========================
def load_text_pool_for_label_tatoeba(lang_to_all: Dict[str, List[str]], label: str) -> List[str]:
    """
    从 Tatoeba 中读取指定语言的全部文本，shuffle 后返回。
    """
    texts = lang_to_all.get(label, [])
    texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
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

    print(f"[Init] Loading Tatoeba dataset from: {TATOEBA_SENTENCES_CSV}")
    lang_to_all_texts, lang_to_small_texts = load_texts_from_tatoeba_csv(
        csv_path=TATOEBA_SENTENCES_CSV,
        target_labels=LANGS,
        samples_per_lang_small=N_PROMPTS_PER_LANG,
        seed=SEED,
    )

    # pre-sample prompts (shared across mults)
    lang_prompts: Dict[str, List[str]] = {}
    for lang in LANGS:
        pool = load_text_pool_for_label_tatoeba(lang_to_all_texts, lang)
        prompts = pool[:N_PROMPTS_PER_LANG]
        if len(prompts) < N_PROMPTS_PER_LANG:
            print(f"[WARN] {lang}: only {len(prompts)} prompts available in Tatoeba.")
        lang_prompts[lang] = prompts
        print(f"[Init] {lang}: sampled {len(prompts)} prompts from Tatoeba")

    print("[Init] Building Apertus model once ...")
    tokenizer, model, controller, restore_map = build_apertus_base_model_once()

    records: Dict[str, Any] = {
        "meta": {
            "model": MODEL_NAME,
            "dataset": "tatoeba/sentences.csv",
            "tatoeba_sentences_csv": TATOEBA_SENTENCES_CSV,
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
            "device_map": "auto",
            "max_memory": MAX_MEMORY,
            "prompt_max_len": int(PROMPT_MAX_LEN),
            "noise_injection": "mlp_activation_post_act",
            "activation_noise": "gaussian",
            "noise_target": "ApertusMLP.act_fn output",
            "notes": {
                "sampling": "sample 100 prompts per language from Tatoeba all-text pool",
                "sigma_policy": "sigma_noisy = mult * escape_noise[language]",
                "A3": "edits occur more on content vs function words (function limited to ADP/AUX/CCONJ/SCONJ/PART)",
                "edit_script": "Levenshtein shortest edit script over token strings",
                "substitution_counting": "count both removed (from clean) and inserted (to noisy)",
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

    try:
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
                    # clean outputs
                    controller.set_sigma(float(SIGMA_CLEAN))
                    clean_outs = apertus_generate_batch(tokenizer, model, batch, MAX_NEW_TOKENS)

                    # noisy outputs
                    controller.set_sigma(float(sigma_noisy))
                    noisy_outs = apertus_generate_batch(tokenizer, model, batch, MAX_NEW_TOKENS)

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
                            print(
                                f"  [{lang}][{processed}/{len(prompts)}] "
                                f"ratio_content={rc:.3f}, total_edits_cf={tt_cf:.1f}, total_edits_all={tt_all:.1f}"
                            )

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

                print(
                    f"[LangSummary][{mult_key}][{lang}] "
                    f"ratio_content={lang_sum['ratio_content_mean']:.3f}±{lang_sum['ratio_content_std']:.3f} | "
                    f"total_edits_cf={lang_sum['total_edits_cf_mean']:.1f}±{lang_sum['total_edits_cf_std']:.1f} | "
                    f"total_edits_all={lang_sum['total_edits_all_mean']:.1f}±{lang_sum['total_edits_all_std']:.1f}"
                )

                save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
                save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

            save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
            save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

        save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
        save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

        print("\n[Done]")
        print(f"  Records: {OUT_JSON}")
        print(f"  Summary: {OUT_SUMMARY_JSON}")

    finally:
        restore_patched_mlps(model, restore_map)
        save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
        save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)
        print("[Cleanup] Restored patched MLP forwards and saved json.")


if __name__ == "__main__":
    main()