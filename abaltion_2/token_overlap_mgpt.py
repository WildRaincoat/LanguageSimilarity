#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tokenizer Vocabulary Overlap Ablation on FLORES for mGPT

Definition:
    O(i -> j) = |V_i ∩ V_j| / |V_i|

where V_i is the top-K frequent token set of language i.

This is designed as a token-level ablation baseline for ABLS:
if ABLS strongly correlates with this overlap, it suggests that
ABLS may be largely driven by token overlap / tokenizer vocabulary sharing.

Outputs:
1) top-k token list per language
2) directional overlap json (nested dict, ABLS-like style)
3) symmetric matrices:
   - min
   - max
   - sum
   - avg
   - jaccard
4) csv + png + meta json
"""

import os
import json
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk
from transformers import AutoTokenizer


# =========================================================
# Config
# =========================================================
MODEL_NAME = "ai-forever/mGPT"

FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

OUT_DIR = "/ACL_exp/token_overlap_mgpt_flores45"
os.makedirs(OUT_DIR, exist_ok=True)

# top-K 高频 token 集合大小
TOP_K = 2000

# 是否把中文简繁合并成一个 Chinese
MERGE_CHINESE = True

# 是否去掉 special tokens
EXCLUDE_SPECIAL_TOKENS = True

# 是否去掉空白 token（仅在 decode 后全空白）
EXCLUDE_WHITESPACE_ONLY = True

# 热图
PLOT_FONTSIZE = 7


# =========================================================
# 45-language set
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


# =========================================================
# Helpers
# =========================================================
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

    special_ids = set(tokenizer.all_special_ids) if EXCLUDE_SPECIAL_TOKENS else set()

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


def topk_token_set(counter: Counter, k: int) -> List[int]:
    return [tok for tok, _ in counter.most_common(k)]


def directional_overlap(set_i: set, set_j: set) -> float:
    if len(set_i) == 0:
        return 0.0
    return len(set_i.intersection(set_j)) / float(len(set_i))


def jaccard_similarity(set_i: set, set_j: set) -> float:
    union = set_i.union(set_j)
    if len(union) == 0:
        return 0.0
    return len(set_i.intersection(set_j)) / float(len(union))


def save_heatmap(M: np.ndarray, labels: List[str], out_png: str, title: str):
    plt.figure(figsize=(12, 10))
    plt.imshow(M, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=PLOT_FONTSIZE)
    plt.yticks(range(len(labels)), labels, fontsize=PLOT_FONTSIZE)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.close()


def decode_token_safe(tokenizer, tid: int) -> str:
    try:
        s = tokenizer.decode([int(tid)], clean_up_tokenization_spaces=False)
        return s
    except Exception:
        return f"<ID:{tid}>"


# =========================================================
# Main
# =========================================================
def main():
    print(f"[INFO] Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    flores_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    print(f"[INFO] Loading FLORES from: {flores_path}")
    ds = load_from_disk(flores_path)

    clean_to_orig = build_clean_to_orig_columns(ds)
    print(f"[INFO] Found {len(clean_to_orig)} FLORES sentence columns.")

    # 1) collect texts
    lang_texts: Dict[str, List[str]] = {}
    lang_used_codes: Dict[str, List[str]] = {}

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
        lang_used_codes[lang] = found_codes
        print(f"[INFO] {lang:<12s} | codes={found_codes} | n_texts={len(texts)}")

    languages = list(lang_texts.keys())
    if len(languages) == 0:
        raise RuntimeError("No languages collected. Please check FLORES path and column names.")

    print(f"[INFO] Final language count: {len(languages)}")

    # 2) tokenize and count
    lang_token_counts: Dict[str, Counter] = {}
    lang_topk_ids: Dict[str, List[int]] = {}
    lang_topk_set: Dict[str, set] = {}
    lang_topk_decoded: Dict[str, List[str]] = {}

    for lang in languages:
        print(f"[INFO] Tokenizing and counting: {lang}")
        cnt = tokenize_and_count(lang_texts[lang], tokenizer)
        topk_ids = topk_token_set(cnt, TOP_K)
        topk_set = set(topk_ids)
        topk_decoded = [decode_token_safe(tokenizer, x) for x in topk_ids]

        lang_token_counts[lang] = cnt
        lang_topk_ids[lang] = topk_ids
        lang_topk_set[lang] = topk_set
        lang_topk_decoded[lang] = topk_decoded

        print(f"[INFO] {lang:<12s} | unique_tokens={len(cnt)} | topk_size={len(topk_ids)}")

    n = len(languages)

    # 3) directional overlap matrix
    D = np.zeros((n, n), dtype=np.float64)
    for i, li in enumerate(languages):
        for j, lj in enumerate(languages):
            D[i, j] = directional_overlap(lang_topk_set[li], lang_topk_set[lj])

    # 4) symmetric matrices
    M_min = np.zeros((n, n), dtype=np.float64)
    M_max = np.zeros((n, n), dtype=np.float64)
    M_sum = np.zeros((n, n), dtype=np.float64)
    M_avg = np.zeros((n, n), dtype=np.float64)
    M_jaccard = np.zeros((n, n), dtype=np.float64)

    for i, li in enumerate(languages):
        for j, lj in enumerate(languages):
            dij = D[i, j]
            dji = D[j, i]
            M_min[i, j] = min(dij, dji)
            M_max[i, j] = max(dij, dji)
            M_sum[i, j] = dij + dji
            M_avg[i, j] = 0.5 * (dij + dji)
            M_jaccard[i, j] = jaccard_similarity(lang_topk_set[li], lang_topk_set[lj])

    # 5) save top-k token info
    topk_json = {}
    for lang in languages:
        topk_json[lang] = {
            "topk_size": len(lang_topk_ids[lang]),
            "token_ids": [int(x) for x in lang_topk_ids[lang]],
            "tokens_decoded": lang_topk_decoded[lang],
        }

    with open(os.path.join(OUT_DIR, "topk_tokens_per_language.json"), "w", encoding="utf-8") as f:
        json.dump(topk_json, f, indent=2, ensure_ascii=False)

    # 6) save directional overlap as nested json (ABLS-like)
    directional_json = {}
    for i, li in enumerate(languages):
        directional_json[li] = {}
        for j, lj in enumerate(languages):
            if li == lj:
                continue
            directional_json[li][lj] = float(D[i, j])

    with open(os.path.join(OUT_DIR, "token_overlap_directional.json"), "w", encoding="utf-8") as f:
        json.dump({
            "meta": {
                "model": MODEL_NAME,
                "dataset": "FLORES",
                "split": FLORES_SPLIT,
                "top_k": TOP_K,
                "definition": "|V_i ∩ V_j| / |V_i|",
                "exclude_special_tokens": EXCLUDE_SPECIAL_TOKENS,
                "exclude_whitespace_only": EXCLUDE_WHITESPACE_ONLY,
            },
            "half_similarity": directional_json
        }, f, indent=2, ensure_ascii=False)

    # 7) save matrices as csv
    D_df = pd.DataFrame(D, index=languages, columns=languages)
    min_df = pd.DataFrame(M_min, index=languages, columns=languages)
    max_df = pd.DataFrame(M_max, index=languages, columns=languages)
    sum_df = pd.DataFrame(M_sum, index=languages, columns=languages)
    avg_df = pd.DataFrame(M_avg, index=languages, columns=languages)
    jac_df = pd.DataFrame(M_jaccard, index=languages, columns=languages)

    D_df.to_csv(os.path.join(OUT_DIR, "token_overlap_directional.csv"), encoding="utf-8")
    min_df.to_csv(os.path.join(OUT_DIR, "token_overlap_min.csv"), encoding="utf-8")
    max_df.to_csv(os.path.join(OUT_DIR, "token_overlap_max.csv"), encoding="utf-8")
    sum_df.to_csv(os.path.join(OUT_DIR, "token_overlap_sum.csv"), encoding="utf-8")
    avg_df.to_csv(os.path.join(OUT_DIR, "token_overlap_avg.csv"), encoding="utf-8")
    jac_df.to_csv(os.path.join(OUT_DIR, "token_overlap_jaccard.csv"), encoding="utf-8")

    # 8) heatmaps
    save_heatmap(
        D,
        languages,
        os.path.join(OUT_DIR, "token_overlap_directional.png"),
        f"Directional Token Overlap (Top-{TOP_K})"
    )
    save_heatmap(
        M_min,
        languages,
        os.path.join(OUT_DIR, "token_overlap_min.png"),
        f"Token Overlap MIN (Top-{TOP_K})"
    )
    save_heatmap(
        M_max,
        languages,
        os.path.join(OUT_DIR, "token_overlap_max.png"),
        f"Token Overlap MAX (Top-{TOP_K})"
    )
    save_heatmap(
        M_sum,
        languages,
        os.path.join(OUT_DIR, "token_overlap_sum.png"),
        f"Token Overlap SUM (Top-{TOP_K})"
    )
    save_heatmap(
        M_avg,
        languages,
        os.path.join(OUT_DIR, "token_overlap_avg.png"),
        f"Token Overlap AVG (Top-{TOP_K})"
    )
    save_heatmap(
        M_jaccard,
        languages,
        os.path.join(OUT_DIR, "token_overlap_jaccard.png"),
        f"Token Overlap Jaccard (Top-{TOP_K})"
    )

    # 9) meta
    meta = {
        "model_name": MODEL_NAME,
        "flores_path": flores_path,
        "flores_split": FLORES_SPLIT,
        "n_languages": len(languages),
        "languages": languages,
        "lang_used_codes": lang_used_codes,
        "top_k": TOP_K,
        "merge_chinese": MERGE_CHINESE,
        "exclude_special_tokens": EXCLUDE_SPECIAL_TOKENS,
        "exclude_whitespace_only": EXCLUDE_WHITESPACE_ONLY,
        "outputs": {
            "directional_json": "token_overlap_directional.json",
            "directional_csv": "token_overlap_directional.csv",
            "min_csv": "token_overlap_min.csv",
            "max_csv": "token_overlap_max.csv",
            "sum_csv": "token_overlap_sum.csv",
            "avg_csv": "token_overlap_avg.csv",
            "jaccard_csv": "token_overlap_jaccard.csv",
            "topk_tokens_json": "topk_tokens_per_language.json",
        }
    }

    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n[INFO] Done.")
    print(f"[INFO] Saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()