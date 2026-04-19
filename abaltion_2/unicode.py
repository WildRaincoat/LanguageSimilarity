#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unicode Block Distribution Similarity on FLORES
for the 45-language setting used in the ABLS paper.

What this script does:
1) Load FLORES from disk
2) Build a text pool for each language
3) Count Unicode block / script category distribution
4) Compute:
   - cosine similarity matrix
   - Jensen-Shannon similarity matrix (1 - JSD)
5) Save csv/json/png outputs
6) (Optional) compare with an existing ABLS matrix via Spearman correlation

This is a model-agnostic orthography baseline that matches the mGPT/FLORES setup
at the language-set level, so it can be directly compared with ABLS.

"""

import os
import sys
import json
import math
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk
from scipy.stats import spearmanr


# =========================================================
# Config
# =========================================================
FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"

OUT_DIR = "/ACL_exp/orthography_flores_mgpt45"
os.makedirs(OUT_DIR, exist_ok=True)

# 如果你已经有 ABLS 矩阵 CSV，可以填路径；否则设为 None
# 要求：行列标签都是语言名，且顺序不重要（代码会自动按交集对齐）
ABLS_MATRIX_CSV = None
# 例如:
# ABLS_MATRIX_CSV = "/ACL_exp/results/abls_mgpt_flores_45.csv"

# 是否把中文简体+繁体合并成一个 "Chinese"
# 你的论文 Table 3 是把 Chinese 作为一个语言来写的，所以默认合并
MERGE_CHINESE = True

# 是否把空格计入分布
INCLUDE_SPACE = False

# 是否把数字计入分布
INCLUDE_DIGIT = True

# 热力图字体
PLOT_FONTSIZE = 7

# =========================================================
# 45-language set (paper-aligned language names + FLORES codes)
# 注意：不同 FLORES 版本列名可能略有差异。
# 这份映射优先按 FLORES-200 常见列名写。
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
    "Latvian":      ["lvs_Latn", "lav_Latn"],  # 兼容不同版本

    "Hindi":        ["hin_Deva"],
    "Marathi":      ["mar_Deva"],
    "Bengali":      ["ben_Beng"],
    "Persian":      ["pes_Arab"],

    "Finnish":      ["fin_Latn"],
    "Hungarian":    ["hun_Latn"],
    "Estonian":     ["est_Latn"],

    "Turkish":      ["tur_Latn"],
    "Azerbaijani":  ["azj_Latn", "aze_Latn"],  # 兼容
    "Uzbek":        ["uzn_Latn", "uzb_Latn"],
    "Kazakh":       ["kaz_Cyrl"],
    "Kyrgyz":       ["kir_Cyrl"],

    "Arabic":       ["arb_Arab"],

    "Indonesian":   ["ind_Latn"],
    "Malay":        ["zsm_Latn", "msa_Latn"],  # 兼容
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

# 清理掉空 key
LANG_TO_CODES = {k: v for k, v in LANG_TO_CODES.items() if len(v) > 0}


# =========================================================
# Unicode category definition
# 这里不是严格 Unicode block 全展开，而是更适合语言学解释的“脚本/字符类”
# 这样更稳，也更容易解释实验结果。
# =========================================================
UNICODE_BUCKETS = [
    "Latin",
    "Cyrillic",
    "Greek",
    "Arabic",
    "Indic",
    "CJK",
    "Kana",
    "Hangul",
    "Thai",
    "Myanmar",
    "Other",
]


def in_ranges(cp: int, ranges: List[Tuple[int, int]]) -> bool:
    for a, b in ranges:
        if a <= cp <= b:
            return True
    return False


SCRIPT_RANGES = {
    "Latin": [
        (0x0041, 0x007A),
        (0x00C0, 0x00FF),
        (0x0100, 0x017F),
        (0x0180, 0x024F),
        (0x1E00, 0x1EFF),
        (0x2C60, 0x2C7F),
        (0xA720, 0xA7FF),
        (0xAB30, 0xAB6F),
    ],
    "Cyrillic": [
        (0x0400, 0x04FF),
        (0x0500, 0x052F),
        (0x2DE0, 0x2DFF),
        (0xA640, 0xA69F),
        (0x1C80, 0x1C8F),
    ],
    "Greek": [
        (0x0370, 0x03FF),
        (0x1F00, 0x1FFF),
    ],
    "Arabic": [
        (0x0600, 0x06FF),
        (0x0750, 0x077F),
        (0x08A0, 0x08FF),
        (0xFB50, 0xFDFF),
        (0xFE70, 0xFEFF),
    ],
    "Hebrew": [(0x0590, 0x05FF)],
    "Devanagari": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Bengali": [(0x0980, 0x09FF)],
    "Gurmukhi": [(0x0A00, 0x0A7F)],
    "Gujarati": [(0x0A80, 0x0AFF)],
    "Oriya": [(0x0B00, 0x0B7F)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Kannada": [(0x0C80, 0x0CFF)],
    "Malayalam": [(0x0D00, 0x0D7F)],
    "Thai": [(0x0E00, 0x0E7F)],
    "Lao": [(0x0E80, 0x0EFF)],
    "Myanmar": [(0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)],
    "Georgian": [(0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x2D00, 0x2D2F)],
    "Hangul": [
        (0x1100, 0x11FF),
        (0x3130, 0x318F),
        (0xA960, 0xA97F),
        (0xAC00, 0xD7AF),
        (0xD7B0, 0xD7FF),
    ],
    "Ethiopic": [(0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F)],
    "Cherokee": [(0x13A0, 0x13FF), (0xAB70, 0xABBF)],
    "Canadian_Aboriginal": [(0x1400, 0x167F), (0x18B0, 0x18FF)],
    "Ogham": [(0x1680, 0x169F)],
    "Runic": [(0x16A0, 0x16FF)],
    "Khmer": [(0x1780, 0x17FF), (0x19E0, 0x19FF)],
    "Mongolian": [(0x1800, 0x18AF)],  # 传统蒙古文；Khalkha in FLORES is Cyrillic
    "Hiragana": [(0x3040, 0x309F)],
    "Katakana": [(0x30A0, 0x30FF)],
    "Bopomofo": [(0x3100, 0x312F), (0x31A0, 0x31BF)],
    "CJK": [
        (0x2E80, 0x2EFF),
        (0x2F00, 0x2FDF),
        (0x31C0, 0x31EF),
        (0x3400, 0x4DBF),
        (0x4E00, 0x9FFF),
        (0xF900, 0xFAFF),
        (0x20000, 0x2A6DF),
        (0x2A700, 0x2B73F),
        (0x2B740, 0x2B81F),
        (0x2B820, 0x2CEAF),
        (0x2CEB0, 0x2EBEF),
        (0x30000, 0x3134F),
    ],
    "Kana_Ext": [(0x31F0, 0x31FF), (0x1B000, 0x1B0FF), (0x1B100, 0x1B12F)],
    "Fullwidth_Halfwidth": [(0xFF00, 0xFFEF)],
    "Armenian": [(0x0530, 0x058F)],
}


def unicode_bucket(ch: str) -> str:
    cp = ord(ch)
    cat = unicodedata.category(ch)

    if ch.isspace():
        return "Space"

    if cat.startswith("M"):
        return "CombiningMark"

    if cat.startswith("P"):
        return "Punctuation"

    if cat.startswith("N"):
        return "Digit"

    if cat.startswith("S"):
        return "Symbol"

    for bucket, ranges in SCRIPT_RANGES.items():
        if in_ranges(cp, ranges):
            if bucket in UNICODE_BUCKETS:
                return bucket

    if cat.startswith("L"):
        return "OtherLetter"

    return "Other"


# =========================================================
# Data loading
# =========================================================
def build_clean_to_orig_columns(ds) -> Dict[str, str]:
    sentence_cols = [c for c in ds.column_names if c.startswith("sentence_")]
    clean_to_orig = {c.replace("sentence_", ""): c for c in sentence_cols}
    return clean_to_orig


def collect_texts_for_language(ds, codes: List[str], clean_to_orig: Dict[str, str]) -> List[str]:
    texts = []
    used_cols = []

    for code in codes:
        if code in clean_to_orig:
            col = clean_to_orig[code]
            used_cols.append(col)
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


# =========================================================
# Distribution
# =========================================================
def count_buckets_in_texts(texts: List[str]) -> Counter:
    cnt = Counter()

    for text in texts:
        for ch in text:
            b = unicode_bucket(ch)

            if not INCLUDE_SPACE and b == "Space":
                continue
            if not INCLUDE_DIGIT and b == "Digit":
                continue

            cnt[b] += 1

    return cnt


def counter_to_distribution(cnt: Counter, buckets: List[str]) -> np.ndarray:
    vec = np.array([cnt.get(b, 0) for b in buckets], dtype=np.float64)
    s = vec.sum()
    if s <= 0:
        return np.zeros(len(buckets), dtype=np.float64)
    return vec / s


# =========================================================
# Similarity
# =========================================================
def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    # X: [n_lang, n_feat], row-normalized distributions
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    Xn = X / norms
    S = Xn @ Xn.T
    S = np.clip(S, -1.0, 1.0)
    return S


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return 0.5 * (kl_pm + kl_qm)


def js_similarity_matrix(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    S = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        S[i, i] = 1.0
        for j in range(i + 1, n):
            jsd = js_divergence(X[i], X[j])
            sim = 1.0 - jsd
            S[i, j] = sim
            S[j, i] = sim
    return S


def upper_tri_values(M: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(M, k=1)
    return M[idx]


# =========================================================
# Plot
# =========================================================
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


# =========================================================
# Optional comparison with ABLS
# =========================================================
def compare_with_abls(orth_df: pd.DataFrame, abls_csv: str) -> Optional[Dict[str, float]]:
    if abls_csv is None:
        return None
    if not os.path.exists(abls_csv):
        print(f"[WARN] ABLS matrix file not found: {abls_csv}")
        return None

    abls_df = pd.read_csv(abls_csv, index_col=0)

    common = [x for x in orth_df.index if x in abls_df.index and x in abls_df.columns]
    if len(common) < 3:
        print("[WARN] Too few common languages with ABLS matrix.")
        return None

    orth_sub = orth_df.loc[common, common].values
    abls_sub = abls_df.loc[common, common].values

    v1 = upper_tri_values(orth_sub)
    v2 = upper_tri_values(abls_sub)

    rho, p = spearmanr(v1, v2)
    return {
        "n_common_languages": int(len(common)),
        "spearman_rho": float(rho),
        "spearman_pvalue": float(p),
    }


# =========================================================
# Main
# =========================================================
def main():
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

    # 2) count unicode buckets
    dist_rows = []
    X = []

    raw_count_records = []
    for lang in languages:
        cnt = count_buckets_in_texts(lang_texts[lang])
        vec = counter_to_distribution(cnt, UNICODE_BUCKETS)
        X.append(vec)

        row = {"language": lang}
        for b, v in zip(UNICODE_BUCKETS, vec):
            row[b] = float(v)
        dist_rows.append(row)

        raw_record = {"language": lang}
        for b in UNICODE_BUCKETS:
            raw_record[b] = int(cnt.get(b, 0))
        raw_count_records.append(raw_record)

    X = np.stack(X, axis=0)  # [n_lang, n_feat]

    # 3) similarities
    cosine_M = cosine_sim_matrix(X)
    js_M = js_similarity_matrix(X)

    # 4) save distributions
    dist_df = pd.DataFrame(dist_rows).set_index("language")
    raw_df = pd.DataFrame(raw_count_records).set_index("language")

    dist_csv = os.path.join(OUT_DIR, "unicode_distribution_proportions.csv")
    raw_csv = os.path.join(OUT_DIR, "unicode_distribution_raw_counts.csv")
    dist_df.to_csv(dist_csv, encoding="utf-8")
    raw_df.to_csv(raw_csv, encoding="utf-8")

    # 5) save matrices
    cosine_df = pd.DataFrame(cosine_M, index=languages, columns=languages)
    js_df = pd.DataFrame(js_M, index=languages, columns=languages)

    cosine_csv = os.path.join(OUT_DIR, "orthography_cosine_similarity.csv")
    js_csv = os.path.join(OUT_DIR, "orthography_js_similarity.csv")
    cosine_df.to_csv(cosine_csv, encoding="utf-8")
    js_df.to_csv(js_csv, encoding="utf-8")

    # 6) plots
    save_heatmap(
        cosine_M,
        languages,
        os.path.join(OUT_DIR, "orthography_cosine_similarity.png"),
        "Orthography Similarity (Unicode Distribution, Cosine)"
    )
    save_heatmap(
        js_M,
        languages,
        os.path.join(OUT_DIR, "orthography_js_similarity.png"),
        "Orthography Similarity (Unicode Distribution, 1-JSD)"
    )

    # 7) optional ABLS comparison
    compare_results = {}
    if ABLS_MATRIX_CSV is not None:
        r1 = compare_with_abls(cosine_df, ABLS_MATRIX_CSV)
        r2 = compare_with_abls(js_df, ABLS_MATRIX_CSV)
        compare_results["cosine_vs_abls"] = r1
        compare_results["js_vs_abls"] = r2

        print("\n[INFO] Comparison with ABLS:")
        print(json.dumps(compare_results, indent=2, ensure_ascii=False))

    # 8) meta
    meta = {
        "flores_path": flores_path,
        "flores_split": FLORES_SPLIT,
        "n_languages": len(languages),
        "languages": languages,
        "lang_used_codes": lang_used_codes,
        "merge_chinese": MERGE_CHINESE,
        "include_space": INCLUDE_SPACE,
        "include_digit": INCLUDE_DIGIT,
        "unicode_buckets": UNICODE_BUCKETS,
        "abls_matrix_csv": ABLS_MATRIX_CSV,
        "comparison_with_abls": compare_results,
    }

    meta_json = os.path.join(OUT_DIR, "meta.json")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n[INFO] Done.")
    print(f"[INFO] Saved distribution proportions: {dist_csv}")
    print(f"[INFO] Saved raw counts:              {raw_csv}")
    print(f"[INFO] Saved cosine matrix:          {cosine_csv}")
    print(f"[INFO] Saved JS matrix:              {js_csv}")
    print(f"[INFO] Saved meta:                   {meta_json}")


if __name__ == "__main__":
    main()