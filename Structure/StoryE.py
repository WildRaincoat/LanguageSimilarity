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
from utils.noisy_mgpt import add_activation_noise_to_gpt2_mlp


# ==========================
# Config
# ==========================
MODEL_NAME = "ai-forever/mGPT"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

# only English
LANGS = ["English"]
N_PROMPTS_PER_LANG = 100

MAX_NEW_TOKENS = 25
SIGMA_CLEAN = 0.0
N_REPEAT = 10

# sigma multipliers: 0.1x ... 1.0x
SIGMA_MULTS = [i / 10.0 for i in range(1, 11)]

SEED = 42

OUT_DIR = "/ACL_exp/Structure/mGPT_story_eng"
os.makedirs(OUT_DIR, exist_ok=True)

# you can still keep records if you want; but summary is the key output now
OUT_JSON = os.path.join(OUT_DIR, "a3_records_fine_content_en.json")
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, "a3_summary_fine_content_en.json")

STANZA_DIR = "/ACL_exp/stanza_resources"
ESCAPE_NOISE_JSON = "/ACL_exp/Structure/escape_noise_mgpt.json"
FALLBACK_ESCAPE_NOISE = 0.2

# 是否保存 noisy_outputs（会让 JSON 变大）
SAVE_NOISY_OUTPUTS = False

# 是否保存每次 trial 的详细计数（会让 JSON 变大）
SAVE_PER_TRIAL_DETAIL = False

SAVE_EVERY_N_PROMPTS = 10


# ==========================
# Content UPOS (fine-grained)
# ==========================
CONTENT_UPOS = ["NOUN", "VERB", "ADJ", "ADV", "PROPN"]
CONTENT_UPOS_SET = set(CONTENT_UPOS)


# ==========================
# UD Parser (Stanza)
# ==========================
LANG_LABEL_TO_STANZA = {
    "English": "en",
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
# operations:
#  - "M": match
#  - "S": substitute (a->b)
#  - "D": delete (a removed)
#  - "I": insert (b inserted)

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


# ==========================
# Fine-grained content edit counting
# ==========================
def _init_content_counts() -> Dict[str, int]:
    # count edited tokens by UPOS among CONTENT_UPOS only
    # keep separate op types for debugging / analysis
    d = {}
    for u in CONTENT_UPOS:
        d[f"del_{u}"] = 0
        d[f"ins_{u}"] = 0
        d[f"sub_from_{u}"] = 0
        d[f"sub_to_{u}"] = 0
    return d

def count_edits_fine_content(
    clean_tokens: List[str], clean_upos: List[str],
    noisy_tokens: List[str], noisy_upos: List[str],
) -> Dict[str, Any]:
    """
    Only count CONTENT tokens, and break down by UPOS:
      NOUN / VERB / ADJ / ADV / PROPN

    Substitution counting: count BOTH removed (from clean) and inserted (to noisy).
    """
    script = levenshtein_edit_script(clean_tokens, noisy_tokens)
    counts = _init_content_counts()

    def add(prefix: str, up: str):
        if up in CONTENT_UPOS_SET:
            counts[f"{prefix}_{up}"] += 1

    for op, i, j in script:
        if op == "M":
            continue
        if op == "D":
            if 0 <= i < len(clean_upos):
                add("del", clean_upos[i])
        elif op == "I":
            if 0 <= j < len(noisy_upos):
                add("ins", noisy_upos[j])
        elif op == "S":
            if 0 <= i < len(clean_upos):
                add("sub_from", clean_upos[i])
            if 0 <= j < len(noisy_upos):
                add("sub_to", noisy_upos[j])

    # aggregate per UPOS: delta_UPOS = del+ins+sub_from+sub_to
    delta_by_upos = {}
    for u in CONTENT_UPOS:
        delta_by_upos[u] = (
            counts[f"del_{u}"] + counts[f"ins_{u}"] +
            counts[f"sub_from_{u}"] + counts[f"sub_to_{u}"]
        )

    total_content_edits = int(sum(delta_by_upos.values()))

    # ratio per UPOS among CONTENT edits only
    ratio_by_upos = {}
    for u in CONTENT_UPOS:
        ratio_by_upos[u] = (float(delta_by_upos[u]) / float(total_content_edits)) if total_content_edits > 0 else 0.0

    return {
        "counts": counts,
        "delta_by_upos": delta_by_upos,
        "total_content_edits": total_content_edits,
        "ratio_by_upos": ratio_by_upos,
    }


# ==========================
# Generation
# ==========================
@torch.no_grad()
def mgpt_generate_batch(tokenizer, model, device, prompts: List[str], max_new_tokens: int) -> List[str]:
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
        new_part = gen_ids[i, input_ids.size(1):]
        out = tokenizer.decode(new_part.tolist(), skip_special_tokens=True)
        outs.append((out or "").strip())
    return outs

def build_mgpt(device: torch.device, sigma: float):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer = ensure_pad_token(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    add_activation_noise_to_gpt2_mlp(model, float(sigma))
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

    # pre-sample prompts
    lang_prompts: Dict[str, List[str]] = {}
    for lang in LANGS:
        pool = load_text_pool_for_label(ds, lang)
        prompts = pool[:N_PROMPTS_PER_LANG]
        if len(prompts) < N_PROMPTS_PER_LANG:
            print(f"[WARN] {lang}: only {len(prompts)} prompts available.")
        lang_prompts[lang] = prompts

    # build clean model once
    print("[Init] Building clean model (sigma=0) ...")
    tok_clean, model_clean = build_mgpt(device, SIGMA_CLEAN)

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
            "content_upos": CONTENT_UPOS,
            "save_noisy_outputs": SAVE_NOISY_OUTPUTS,
            "save_per_trial_detail": SAVE_PER_TRIAL_DETAIL,
            "notes": {
                "task": "English only; fine-grained content edits (NOUN/VERB/ADJ/ADV/PROPN)",
                "sigma_policy": "sigma_noisy = mult * escape_noise[language]",
                "edit_script": "Levenshtein shortest edit script over token strings",
                "substitution_counting": "count both removed (from clean) and inserted (to noisy)",
                "ratio_definition": "ratio_UPOS = delta_UPOS / total_content_edits (content-only denominator)",
            },
        },
        "per_language_escape": {},
        "records": {}  # records[mult_key][lang] -> list of prompt records
    }

    summary: Dict[str, Any] = {
        "meta": records["meta"],
        "per_language_escape": {},
        "summary": {}  # summary[mult_key][lang] -> language-level stats
    }

    # English escape noise
    for lang in LANGS:
        esc = escape_map.get(lang, None)
        if esc is None:
            esc = float(FALLBACK_ESCAPE_NOISE)
            print(f"[WARN] escape noise missing for {lang} -> fallback escape={esc}")
        records["per_language_escape"][lang] = float(esc)
        summary["per_language_escape"][lang] = float(esc)

    print("\n[Run] ===== Fine-grained content sigma sweep start =====")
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

            print(f"[Run] {lang}: escape={esc:.6f}, sigma={sigma_noisy:.6f}, prompts={len(prompts)}")

            tok_noisy, model_noisy = build_mgpt(device, sigma_noisy)

            # store per-prompt ratios (prompt-level = mean over trials)
            ratios_by_upos_per_prompt: Dict[str, List[float]] = {u: [] for u in CONTENT_UPOS}
            totals_content_per_prompt: List[float] = []

            records["records"][mult_key].setdefault(lang, [])

            for pi, prompt in enumerate(prompts):
                clean_out = mgpt_generate_batch(tok_clean, model_clean, device, [prompt], MAX_NEW_TOKENS)[0]
                noisy_outs = mgpt_generate_batch(tok_noisy, model_noisy, device, [prompt] * N_REPEAT, MAX_NEW_TOKENS)

                c_tok, c_upos = ud_tokenize_pos(clean_out, nlp)

                trial_stats = []
                for no in noisy_outs:
                    n_tok, n_upos = ud_tokenize_pos(no, nlp)
                    st = count_edits_fine_content(c_tok, c_upos, n_tok, n_upos)
                    trial_stats.append(st)

                # prompt-level: mean over trials
                if len(trial_stats) > 0:
                    # mean ratio per UPOS over trials
                    prompt_ratio = {}
                    for u in CONTENT_UPOS:
                        prompt_ratio[u] = float(np.mean([t["ratio_by_upos"][u] for t in trial_stats]))
                        ratios_by_upos_per_prompt[u].append(prompt_ratio[u])

                    prompt_total_content = float(np.mean([t["total_content_edits"] for t in trial_stats]))
                    totals_content_per_prompt.append(prompt_total_content)
                else:
                    prompt_ratio = {u: 0.0 for u in CONTENT_UPOS}
                    for u in CONTENT_UPOS:
                        ratios_by_upos_per_prompt[u].append(0.0)
                    prompt_total_content = 0.0
                    totals_content_per_prompt.append(0.0)

                rec = {
                    "prompt": prompt,
                    "mult": float(mult),
                    "escape_noise": float(esc),
                    "sigma_noisy": float(sigma_noisy),
                    "clean_output": clean_out,
                    "prompt_level": {
                        "ratio_by_upos_mean_over_trials": prompt_ratio,
                        "total_content_edits_mean_over_trials": prompt_total_content,
                    }
                }

                if SAVE_NOISY_OUTPUTS:
                    rec["noisy_outputs"] = noisy_outs
                if SAVE_PER_TRIAL_DETAIL:
                    rec["trial_stats"] = trial_stats

                records["records"][mult_key][lang].append(rec)

                if (pi + 1) % 10 == 0 or (pi + 1) == len(prompts):
                    show = ", ".join([f"{u}:{prompt_ratio[u]:.3f}" for u in CONTENT_UPOS])
                    print(f"  [{lang}][{pi+1}/{len(prompts)}] total_content_edits={prompt_total_content:.1f} | {show}")

                if (pi + 1) % SAVE_EVERY_N_PROMPTS == 0:
                    save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
                    save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

            # language-level summary for this (mult, lang)
            lang_sum = {
                "n_prompts": int(len(prompts)),
                "escape_noise": float(esc),
                "sigma_noisy": float(sigma_noisy),

                # mean/std of total content edits (prompt-level means)
                "total_content_edits_mean": float(np.mean(totals_content_per_prompt)) if totals_content_per_prompt else None,
                "total_content_edits_std": float(np.std(totals_content_per_prompt)) if totals_content_per_prompt else None,

                # ratio stats per UPOS
                "ratio_by_upos_mean": {u: float(np.mean(ratios_by_upos_per_prompt[u])) for u in CONTENT_UPOS},
                "ratio_by_upos_std": {u: float(np.std(ratios_by_upos_per_prompt[u])) for u in CONTENT_UPOS},
            }

            summary["summary"][mult_key][lang] = lang_sum

            show_mean = ", ".join([f"{u}:{lang_sum['ratio_by_upos_mean'][u]:.3f}" for u in CONTENT_UPOS])
            print(f"[LangSummary][{mult_key}][{lang}] total_content_edits={lang_sum['total_content_edits_mean']:.1f}±{lang_sum['total_content_edits_std']:.1f} | {show_mean}")

            # cleanup noisy model
            del model_noisy
            if device.type == "cuda":
                torch.cuda.empty_cache()

            save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
            save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

        save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
        save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    # cleanup clean model
    del model_clean
    if device.type == "cuda":
        torch.cuda.empty_cache()

    save_json_atomic(records, OUT_JSON, indent=2, ensure_ascii=False)
    save_json_atomic(summary, OUT_SUMMARY_JSON, indent=2, ensure_ascii=False)

    print("\n[Done]")
    print(f"  Records: {OUT_JSON}")
    print(f"  Summary: {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
