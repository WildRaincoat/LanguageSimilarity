#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cross-tokenizer token-overlap-min analysis on FLORES + Tatoeba.

Goal:
1) For each tokenizer/model family, compute language similarity using:
       O(i -> j) = |V_i ∩ V_j| / |V_i|
   where V_i is the top-K frequent token set of language i.

2) Only keep the symmetric MIN version:
       S_min(i, j) = min(O(i -> j), O(j -> i))

3) Compare the resulting language similarity matrices across tokenizers via RSA
   (Spearman / Pearson on upper-triangle vectors).

This version supports both:
- FLORES
- Tatoeba

Outputs:
- per-tokenizer token_overlap_min csv/png
- pairwise RSA tables (r/p) across tokenizers
- RSA heatmaps
- meta json

Notes:
- FLORES uses the 45-language set as before.
- Tatoeba loading reuses utils.common45.load_texts_from_tatoeba_csv
- For Tatoeba, only languages that are both in TARGET_LID_LABELS and in the
  tokenizer-overlap language map are kept.
"""

import os
import sys
import json
from collections import Counter, OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk
from transformers import AutoTokenizer
from scipy.stats import spearmanr, pearsonr

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.common45 import (
    TARGET_LID_LABELS,
    load_texts_from_tatoeba_csv,
)

# =========================================================
# Config
# =========================================================
FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

TATOEBA_CSV = "/ACL_exp/data/tatoeba/sentences.csv"

OUT_DIR = "/ACL_exp/tokenizer_rsa_flores_tatoeba_min_only"
os.makedirs(OUT_DIR, exist_ok=True)

TOP_K = 2000
MERGE_CHINESE = True

EXCLUDE_SPECIAL_TOKENS = True
EXCLUDE_WHITESPACE_ONLY = True

SAVE_TOPK_JSON = False
PLOT_FONTSIZE = 7

SEED = 42
SAMPLES_PER_LANG_SMALL = 100
MAX_SAMPLES_PER_LANG_ALL = 2000

TOKENIZER_SPECS = OrderedDict({
    "mGPT":    "ai-forever/mGPT",
    "mT5":     "google/mt5-xl",
    "XLM-R":   "FacebookAI/xlm-roberta-large",
    "Qwen3":   "Qwen/Qwen3-8B",
    "Apertus": "swiss-ai/Apertus-8B-2509",
})

# =========================================================
# 45-language set for FLORES
# =========================================================
LANG_TO_CODES = {
    "English":      ["eng_Latn"],
    "German":       ["deu_Latn"],
    "Danish":       ["dan_Latn"],
    "Swedish":      ["swe_Latn"],
    "Afrikaans":    ["afr_Latn"],

    "French":       ["fra_Latn"],
    "Italian":      ["ita_Latn"],
    "Spanish":      ["spa_Latn"],
    "Portuguese":   ["por_Latn"],
    "Romanian":     ["ron_Latn"],

    "Russian":      ["rus_Cyrl"],
    "Ukrainian":    ["ukr_Cyrl"],
    "Belarusian":   ["bel_Cyrl"],
    "Bulgarian":    ["bul_Cyrl"],
    "Polish":       ["pol_Latn"],

    "Greek":        ["ell_Grek"],
    "Lithuanian":   ["lit_Latn"],
    "Latvian":      ["lvs_Latn", "lav_Latn"],

    "Hindi":        ["hin_Deva"],
    "Marathi":      ["mar_Deva"],
    "Bengali":      ["ben_Beng"],
    "Persian":      ["pes_Arab"],

    "Finnish":      ["fin_Latn"],
    "Hungarian":    ["hun_Latn"],
    "Estonian":     ["est_Latn"],

    "Turkish":      ["tur_Latn"],
    "Azerbaijani":  ["azj_Latn", "aze_Latn"],
    "Uzbek":        ["uzn_Latn", "uzb_Latn"],
    "Kazakh":       ["kaz_Cyrl"],
    "Kyrgyz":       ["kir_Cyrl"],

    "Arabic":       ["arb_Arab"],

    "Indonesian":   ["ind_Latn"],
    "Malay":        ["zsm_Latn", "msa_Latn"],
    "Javanese":     ["jav_Latn"],

    "Malayalam":    ["mal_Mlym"],

    "Chinese":      ["zho_Hans", "zho_Hant"] if MERGE_CHINESE else ["zho_Hans"],
    "Chinese_Hant": [] if MERGE_CHINESE else ["zho_Hant"],

    "Burmese":      ["mya_Mymr"],
    "Japanese":     ["jpn_Jpan"],
    "Korean":       ["kor_Hang"],
    "Thai":         ["tha_Thai"],
    "Mongolian":    ["khk_Cyrl"],

    "Vietnamese":   ["vie_Latn"],
    "Swahili":      ["swh_Latn"],
    "Yoruba":       ["yor_Latn"],
    "Basque":       ["eus_Latn"],
}
LANG_TO_CODES = {k: v for k, v in LANG_TO_CODES.items() if len(v) > 0}

# Map between our display names and Tatoeba TARGET_LID_LABELS style names.
# Assumption: your common45 TARGET_LID_LABELS uses these English names as in prior code.
# If a name differs in your environment, only change this mapping.
DISPLAY_TO_TATOEBA_LABEL = {
    "English": "English",
    "German": "German",
    "Danish": "Danish",
    "Swedish": "Swedish",
    "Afrikaans": "Afrikaans",
    "French": "French",
    "Italian": "Italian",
    "Spanish": "Spanish",
    "Portuguese": "Portuguese",
    "Romanian": "Romanian",
    "Russian": "Russian",
    "Ukrainian": "Ukrainian",
    "Belarusian": "Belarusian",
    "Bulgarian": "Bulgarian",
    "Polish": "Polish",
    "Greek": "Greek",
    "Lithuanian": "Lithuanian",
    "Latvian": "Latvian",
    "Hindi": "Hindi",
    "Marathi": "Marathi",
    "Bengali": "Bengali",
    "Persian": "Persian",
    "Finnish": "Finnish",
    "Hungarian": "Hungarian",
    "Estonian": "Estonian",
    "Turkish": "Turkish",
    "Azerbaijani": "Azerbaijani",
    "Uzbek": "Uzbek",
    "Kazakh": "Kazakh",
    "Kyrgyz": "Kyrgyz",
    "Arabic": "Arabic",
    "Indonesian": "Indonesian",
    "Malay": "Malay",
    "Javanese": "Javanese",
    "Malayalam": "Malayalam",
    "Chinese": "Chinese",
    "Burmese": "Burmese",
    "Japanese": "Japanese",
    "Korean": "Korean",
    "Thai": "Thai",
    "Mongolian": "Mongolian",
    "Vietnamese": "Vietnamese",
    "Swahili": "Swahili",
    "Yoruba": "Yoruba",
    "Basque": "Basque",
}

# =========================================================
# Helpers
# =========================================================
def load_tokenizer_safely(hf_name: str):
    """
    Try fast tokenizer first.
    If it fails (e.g. protobuf missing for T5/mT5), fall back to slow tokenizer.
    """
    print(f"[INFO] Loading tokenizer from: {hf_name}")
    is_t5_family = ("t5" in hf_name.lower())

    try:
        if is_t5_family:
            tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True, legacy=True)
        else:
            tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
        print(f"[INFO] Loaded FAST tokenizer for {hf_name}")
        return tok
    except Exception as e_fast:
        print(f"[WARN] Fast tokenizer failed for {hf_name}")
        print(f"[WARN] Reason: {repr(e_fast)}")
        print(f"[INFO] Falling back to slow tokenizer...")

        if is_t5_family:
            tok = AutoTokenizer.from_pretrained(hf_name, use_fast=False, legacy=True)
        else:
            tok = AutoTokenizer.from_pretrained(hf_name, use_fast=False)

        print(f"[INFO] Loaded SLOW tokenizer for {hf_name}")
        return tok


def build_clean_to_orig_columns(ds) -> Dict[str, str]:
    sentence_cols = [c for c in ds.column_names if c.startswith("sentence_")]
    return {c.replace("sentence_", ""): c for c in sentence_cols}


def collect_texts_for_language(ds, codes: List[str], clean_to_orig: Dict[str, str]) -> List[str]:
    texts = []
    used_cols = []

    for code in codes:
        if code in clean_to_orig:
            used_cols.append(clean_to_orig[code])
        else:
            print(f"[WARN] FLORES column not found for code: {code}")

    if len(used_cols) == 0:
        return texts

    for ex in ds:
        for col in used_cols:
            t = ex.get(col, None)
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())

    return texts


def tokenize_and_count(texts: List[str], tokenizer) -> Counter:
    cnt = Counter()
    special_ids = set(getattr(tokenizer, "all_special_ids", [])) if EXCLUDE_SPECIAL_TOKENS else set()

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)

        for tid in ids:
            if tid in special_ids:
                continue

            if EXCLUDE_WHITESPACE_ONLY:
                tok = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
                if isinstance(tok, str) and tok.strip() == "":
                    continue

            cnt[int(tid)] += 1

    return cnt


def topk_token_list(counter: Counter, k: int) -> List[int]:
    return [tok for tok, _ in counter.most_common(k)]


def directional_overlap(set_i: set, set_j: set) -> float:
    if len(set_i) == 0:
        return 0.0
    return len(set_i.intersection(set_j)) / float(len(set_i))


def build_min_matrix(lang_topk_set: Dict[str, set], languages: List[str]) -> np.ndarray:
    n = len(languages)
    D = np.zeros((n, n), dtype=np.float64)
    M_min = np.zeros((n, n), dtype=np.float64)

    for i, li in enumerate(languages):
        for j, lj in enumerate(languages):
            D[i, j] = directional_overlap(lang_topk_set[li], lang_topk_set[lj])

    for i in range(n):
        for j in range(n):
            M_min[i, j] = min(D[i, j], D[j, i])

    return M_min


def upper_tri_values(M: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(M, k=1)
    return M[idx]


def rsa_two_matrices(M1: np.ndarray, M2: np.ndarray) -> Tuple[float, float, float, float]:
    v1 = upper_tri_values(M1)
    v2 = upper_tri_values(M2)

    r_s, p_s = spearmanr(v1, v2)
    r_p, p_p = pearsonr(v1, v2)
    return float(r_s), float(p_s), float(r_p), float(p_p)


def save_heatmap(M: np.ndarray, labels: List[str], out_png: str, title: str, vmin=None, vmax=None):
    plt.figure(figsize=(12, 10))
    plt.imshow(M, aspect="auto", vmin=vmin, vmax=vmax)
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=PLOT_FONTSIZE)
    plt.yticks(range(len(labels)), labels, fontsize=PLOT_FONTSIZE)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.close()


def decode_token_safe(tokenizer, tid: int) -> str:
    try:
        return tokenizer.decode([int(tid)], clean_up_tokenization_spaces=False)
    except Exception:
        return f"<ID:{tid}>"


# =========================================================
# Data loaders
# =========================================================
def load_texts_from_flores() -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    flores_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    print(f"[INFO] Loading FLORES from: {flores_path}")
    ds = load_from_disk(flores_path)

    clean_to_orig = build_clean_to_orig_columns(ds)
    print(f"[INFO] Found {len(clean_to_orig)} FLORES sentence columns.")

    lang_texts: Dict[str, List[str]] = {}
    lang_used_meta: Dict[str, List[str]] = {}

    for lang, candidate_codes in LANG_TO_CODES.items():
        found_codes = [c for c in candidate_codes if c in clean_to_orig]
        texts = collect_texts_for_language(ds, candidate_codes, clean_to_orig)

        if len(found_codes) == 0:
            print(f"[WARN] No valid FLORES columns for language: {lang}")
            continue
        if len(texts) == 0:
            print(f"[WARN] No texts collected for language: {lang}")
            continue

        lang_texts[lang] = texts
        lang_used_meta[lang] = found_codes
        print(f"[INFO] {lang:<12s} | codes={found_codes} | n_texts={len(texts)}")

    return lang_texts, lang_used_meta


def load_texts_from_tatoeba_display_names() -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Load Tatoeba texts using common45 loader, then map its labels to our display names.
    """
    print(f"[INFO] Loading Tatoeba CSV from: {TATOEBA_CSV}")
    lang_to_all, _ = load_texts_from_tatoeba_csv(
        csv_path=TATOEBA_CSV,
        target_labels=TARGET_LID_LABELS,
        samples_per_lang_small=SAMPLES_PER_LANG_SMALL,
        seed=SEED,
        min_len=1,
    )

    lang_texts: Dict[str, List[str]] = {}
    lang_used_meta: Dict[str, List[str]] = {}

    target_set = set(TARGET_LID_LABELS)

    for display_name in LANG_TO_CODES.keys():
        if display_name not in DISPLAY_TO_TATOEBA_LABEL:
            continue
        tatoeba_label = DISPLAY_TO_TATOEBA_LABEL[display_name]
        if tatoeba_label not in target_set:
            continue
        if tatoeba_label not in lang_to_all:
            continue

        texts = [x for x in lang_to_all[tatoeba_label] if isinstance(x, str) and x.strip()]
        if len(texts) == 0:
            continue

        if len(texts) > MAX_SAMPLES_PER_LANG_ALL:
            texts = texts[:MAX_SAMPLES_PER_LANG_ALL]

        lang_texts[display_name] = texts
        lang_used_meta[display_name] = [tatoeba_label]
        print(f"[INFO] {display_name:<12s} | tatoeba_label={tatoeba_label} | n_texts={len(texts)}")

    return lang_texts, lang_used_meta


# =========================================================
# Core runner
# =========================================================
def run_one_dataset(dataset_name: str,
                    lang_texts: Dict[str, List[str]],
                    lang_used_meta: Dict[str, List[str]]):
    """
    Keep original logic unchanged:
    - compute per-tokenizer token overlap min matrices
    - compare tokenizers via RSA
    - save outputs under OUT_DIR/dataset_name
    """
    out_dir = os.path.join(OUT_DIR, dataset_name.lower())
    os.makedirs(out_dir, exist_ok=True)

    languages = list(lang_texts.keys())
    if len(languages) == 0:
        raise RuntimeError(f"No languages collected for dataset={dataset_name}")

    print(f"[INFO] Final language count for {dataset_name}: {len(languages)}")
    print(f"[INFO] Languages: {languages}")

    # -----------------------------------------------------
    # 1) For each tokenizer: compute token overlap min matrix
    # -----------------------------------------------------
    model_to_matrix: Dict[str, np.ndarray] = {}
    model_topk_summary = {}

    for short_name, hf_name in TOKENIZER_SPECS.items():
        print(f"\n[INFO] [{dataset_name}] Loading tokenizer: {short_name} | {hf_name}")
        tokenizer = load_tokenizer_safely(hf_name)

        lang_topk_ids: Dict[str, List[int]] = {}
        lang_topk_set: Dict[str, set] = {}
        lang_topk_decoded: Dict[str, List[str]] = {}

        for lang in languages:
            print(f"[INFO] [{dataset_name}] [{short_name}] Tokenizing and counting: {lang}")
            cnt = tokenize_and_count(lang_texts[lang], tokenizer)
            topk_ids = topk_token_list(cnt, TOP_K)
            topk_set = set(topk_ids)

            lang_topk_ids[lang] = topk_ids
            lang_topk_set[lang] = topk_set

            if SAVE_TOPK_JSON:
                lang_topk_decoded[lang] = [decode_token_safe(tokenizer, x) for x in topk_ids]

            print(
                f"[INFO] [{dataset_name}] [{short_name}] "
                f"{lang:<12s} | unique_tokens={len(cnt)} | topk_size={len(topk_ids)}"
            )

        M_min = build_min_matrix(lang_topk_set, languages)
        model_to_matrix[short_name] = M_min

        df_min = pd.DataFrame(M_min, index=languages, columns=languages)
        csv_path = os.path.join(out_dir, f"{short_name}_token_overlap_min.csv")
        png_path = os.path.join(out_dir, f"{short_name}_token_overlap_min.png")
        df_min.to_csv(csv_path, encoding="utf-8")
        save_heatmap(
            M_min,
            languages,
            png_path,
            f"{short_name} Token Overlap MIN on {dataset_name} (Top-{TOP_K})"
        )

        if SAVE_TOPK_JSON:
            out_json = {}
            for lang in languages:
                out_json[lang] = {
                    "topk_size": len(lang_topk_ids[lang]),
                    "token_ids": [int(x) for x in lang_topk_ids[lang]],
                    "tokens_decoded": lang_topk_decoded[lang],
                }
            with open(os.path.join(out_dir, f"{short_name}_topk_tokens.json"), "w", encoding="utf-8") as f:
                json.dump(out_json, f, indent=2, ensure_ascii=False)

        model_topk_summary[short_name] = {
            "hf_name": hf_name,
            "top_k": TOP_K,
            "n_languages": len(languages),
            "matrix_csv": f"{short_name}_token_overlap_min.csv",
            "matrix_png": f"{short_name}_token_overlap_min.png",
        }

    # -----------------------------------------------------
    # 2) Pairwise RSA across tokenizers
    # -----------------------------------------------------
    model_names = list(TOKENIZER_SPECS.keys())
    k = len(model_names)

    R_s = np.zeros((k, k), dtype=np.float64)
    P_s = np.zeros((k, k), dtype=np.float64)
    R_p = np.zeros((k, k), dtype=np.float64)
    P_p = np.zeros((k, k), dtype=np.float64)

    rows = []

    for i, mi in enumerate(model_names):
        R_s[i, i] = 1.0
        R_p[i, i] = 1.0
        P_s[i, i] = 0.0
        P_p[i, i] = 0.0

        for j in range(i + 1, k):
            mj = model_names[j]
            rs, ps, rp, pp = rsa_two_matrices(model_to_matrix[mi], model_to_matrix[mj])

            R_s[i, j] = R_s[j, i] = rs
            P_s[i, j] = P_s[j, i] = ps
            R_p[i, j] = R_p[j, i] = rp
            P_p[i, j] = P_p[j, i] = pp

            rows.append({
                "model_a": mi,
                "model_b": mj,
                "dataset": dataset_name,
                "n_languages": len(languages),
                "n_pairs": int(len(upper_tri_values(model_to_matrix[mi]))),
                "spearman_r": rs,
                "spearman_p": ps,
                "pearson_r": rp,
                "pearson_p": pp,
            })

            print(
                f"[INFO] [{dataset_name}] RSA {mi} vs {mj} | "
                f"Spearman={rs:.6f} (p={ps:.3g}) | "
                f"Pearson={rp:.6f} (p={pp:.3g})"
            )

    rsa_table = pd.DataFrame(rows)
    rsa_table.to_csv(os.path.join(out_dir, "tokenizer_min_rsa_table.csv"), index=False, encoding="utf-8")

    pd.DataFrame(R_s, index=model_names, columns=model_names).to_csv(
        os.path.join(out_dir, "tokenizer_min_rsa_spearman_r.csv"), encoding="utf-8"
    )
    pd.DataFrame(P_s, index=model_names, columns=model_names).to_csv(
        os.path.join(out_dir, "tokenizer_min_rsa_spearman_p.csv"), encoding="utf-8"
    )
    pd.DataFrame(R_p, index=model_names, columns=model_names).to_csv(
        os.path.join(out_dir, "tokenizer_min_rsa_pearson_r.csv"), encoding="utf-8"
    )
    pd.DataFrame(P_p, index=model_names, columns=model_names).to_csv(
        os.path.join(out_dir, "tokenizer_min_rsa_pearson_p.csv"), encoding="utf-8"
    )

    save_heatmap(
        R_s,
        model_names,
        os.path.join(out_dir, "tokenizer_min_rsa_spearman_r.png"),
        f"RSA across tokenizers on {dataset_name} (Spearman r, token-overlap MIN)",
        vmin=0.0,
        vmax=1.0,
    )

    save_heatmap(
        R_p,
        model_names,
        os.path.join(out_dir, "tokenizer_min_rsa_pearson_r.png"),
        f"RSA across tokenizers on {dataset_name} (Pearson r, token-overlap MIN)",
        vmin=0.0,
        vmax=1.0,
    )

    meta = {
        "dataset": dataset_name,
        "n_languages": len(languages),
        "languages": languages,
        "lang_used_meta": lang_used_meta,
        "top_k": TOP_K,
        "merge_chinese": MERGE_CHINESE,
        "exclude_special_tokens": EXCLUDE_SPECIAL_TOKENS,
        "exclude_whitespace_only": EXCLUDE_WHITESPACE_ONLY,
        "tokenizers": model_topk_summary,
        "outputs": {
            "per_tokenizer_min_matrix_csv": [f"{m}_token_overlap_min.csv" for m in model_names],
            "rsa_table_csv": "tokenizer_min_rsa_table.csv",
            "rsa_spearman_r_csv": "tokenizer_min_rsa_spearman_r.csv",
            "rsa_spearman_p_csv": "tokenizer_min_rsa_spearman_p.csv",
            "rsa_pearson_r_csv": "tokenizer_min_rsa_pearson_r.csv",
            "rsa_pearson_p_csv": "tokenizer_min_rsa_pearson_p.csv",
            "rsa_spearman_r_png": "tokenizer_min_rsa_spearman_r.png",
            "rsa_pearson_r_png": "tokenizer_min_rsa_pearson_r.png",
        }
    }

    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] [{dataset_name}] Done. Saved to: {out_dir}")


# =========================================================
# Main
# =========================================================
def main():
    # FLORES
    flores_texts, flores_meta = load_texts_from_flores()
    run_one_dataset("FLORES", flores_texts, flores_meta)

    # Tatoeba
    tatoeba_texts, tatoeba_meta = load_texts_from_tatoeba_display_names()
    run_one_dataset("TATOEBA", tatoeba_texts, tatoeba_meta)

    print(f"\n[INFO] All done. Outputs saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()