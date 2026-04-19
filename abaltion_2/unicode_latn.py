#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Latin-only Unicode Block Distribution Similarity on FLORES
for the Latin-script subset of the 45-language setting used in the ABLS paper.

What this script does:
1) Load FLORES from disk
2) Keep only Latin-script languages
3) Build a text pool for each language
4) Count Unicode block / script category distribution
5) Compute:
   - cosine similarity matrix
   - Jensen-Shannon similarity matrix (1 - JSD)
6) Save csv/json/png outputs
7) (Optional) compare with an existing ABLS matrix via Spearman correlation

This experiment is designed as a control:
when all languages already share the Latin script, does orthographic similarity
still explain ABLS?
"""

import os
import json
import unicodedata
from collections import Counter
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

OUT_DIR = "/ACL_exp/orthography_flores_mgpt45_latn_only"
os.makedirs(OUT_DIR, exist_ok=True)

# 可选：如果你已经有 ABLS 的 Latin-only 矩阵 CSV，可以填路径；否则设为 None
ABLS_MATRIX_CSV = None

# 是否计入空格 / 数字
INCLUDE_SPACE = False
INCLUDE_DIGIT = True

PLOT_FONTSIZE = 8

# =========================================================
# Latin-only language set
# 只保留 45 语言集合里使用 Latin script 的语言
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

    "Polish":       ["pol_Latn"],
    "Lithuanian":   ["lit_Latn"],
    "Latvian":      ["lvs_Latn", "lav_Latn"],

    "Finnish":      ["fin_Latn"],
    "Hungarian":    ["hun_Latn"],
    "Estonian":     ["est_Latn"],

    "Turkish":      ["tur_Latn"],
    "Azerbaijani":  ["azj_Latn", "aze_Latn"],
    "Uzbek":        ["uzn_Latn", "uzb_Latn"],

    "Indonesian":   ["ind_Latn"],
    "Malay":        ["zsm_Latn", "msa_Latn"],
    "Javanese":     ["jav_Latn"],

    "Vietnamese":   ["vie_Latn"],
    "Swahili":      ["swh_Latn"],
    "Yoruba":       ["yor_Latn"],
    "Basque":       ["eus_Latn"],
}

LANG_TO_CODES = {k: v for k, v in LANG_TO_CODES.items() if len(v) > 0}


# =========================================================
# Unicode buckets
# =========================================================
UNICODE_BUCKETS = [
    "Latin",
    "Cyrillic",
    "Greek",
    "Arabic",
    "Hebrew",
    "Devanagari",
    "Bengali",
    "Gurmukhi",
    "Gujarati",
    "Oriya",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Thai",
    "Lao",
    "Myanmar",
    "Khmer",
    "Georgian",
    "Armenian",
    "Ethiopic",
    "Hangul",
    "Hiragana",
    "Katakana",
    "CJK",
    "Bopomofo",
    "Kana_Ext",
    "Fullwidth_Halfwidth",
    "Punctuation",
    "Digit",
    "Space",
    "CombiningMark",
    "Symbol",
    "OtherLetter",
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
    "Khmer": [(0x1780, 0x17FF), (0x19E0, 0x19FF)],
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
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    Xn = X / norms
    S = Xn @ Xn.T
    return np.clip(S, -1.0, 1.0)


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
            sim = 1.0 - js_divergence(X[i], X[j])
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
# Optional ABLS comparison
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

    print(f"[INFO] Final Latin-only language count: {len(languages)}")
    print(f"[INFO] Languages: {languages}")

    # save language list
    with open(os.path.join(OUT_DIR, "latin_only_languages.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n_languages": len(languages),
            "languages": languages,
            "lang_used_codes": lang_used_codes
        }, f, indent=2, ensure_ascii=False)

    # count distributions
    dist_rows = []
    raw_count_records = []
    X = []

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

    X = np.stack(X, axis=0)

    # similarity matrices
    cosine_M = cosine_sim_matrix(X)
    js_M = js_similarity_matrix(X)

    dist_df = pd.DataFrame(dist_rows).set_index("language")
    raw_df = pd.DataFrame(raw_count_records).set_index("language")

    cosine_df = pd.DataFrame(cosine_M, index=languages, columns=languages)
    js_df = pd.DataFrame(js_M, index=languages, columns=languages)

    # save csv
    dist_csv = os.path.join(OUT_DIR, "unicode_distribution_proportions_latn_only.csv")
    raw_csv = os.path.join(OUT_DIR, "unicode_distribution_raw_counts_latn_only.csv")
    cosine_csv = os.path.join(OUT_DIR, "orthography_cosine_similarity_latn_only.csv")
    js_csv = os.path.join(OUT_DIR, "orthography_js_similarity_latn_only.csv")

    dist_df.to_csv(dist_csv, encoding="utf-8")
    raw_df.to_csv(raw_csv, encoding="utf-8")
    cosine_df.to_csv(cosine_csv, encoding="utf-8")
    js_df.to_csv(js_csv, encoding="utf-8")

    # save heatmaps
    save_heatmap(
        cosine_M,
        languages,
        os.path.join(OUT_DIR, "orthography_cosine_similarity_latn_only.png"),
        "Latin-only Orthography Similarity (Unicode Distribution, Cosine)"
    )
    save_heatmap(
        js_M,
        languages,
        os.path.join(OUT_DIR, "orthography_js_similarity_latn_only.png"),
        "Latin-only Orthography Similarity (Unicode Distribution, 1-JSD)"
    )

    # optional ABLS comparison
    compare_results = {}
    if ABLS_MATRIX_CSV is not None:
        r1 = compare_with_abls(cosine_df, ABLS_MATRIX_CSV)
        r2 = compare_with_abls(js_df, ABLS_MATRIX_CSV)
        compare_results["cosine_vs_abls"] = r1
        compare_results["js_vs_abls"] = r2

        print("\n[INFO] Comparison with ABLS:")
        print(json.dumps(compare_results, indent=2, ensure_ascii=False))

    # meta
    meta = {
        "flores_path": flores_path,
        "flores_split": FLORES_SPLIT,
        "latin_only": True,
        "n_languages": len(languages),
        "languages": languages,
        "lang_used_codes": lang_used_codes,
        "include_space": INCLUDE_SPACE,
        "include_digit": INCLUDE_DIGIT,
        "unicode_buckets": UNICODE_BUCKETS,
        "abls_matrix_csv": ABLS_MATRIX_CSV,
        "comparison_with_abls": compare_results,
    }

    meta_json = os.path.join(OUT_DIR, "meta_latn_only.json")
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