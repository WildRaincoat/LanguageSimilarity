#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np


LANG_NAME_TO_ISO3: Dict[str, str] = {
    "Burmese": "mya",
    "Finnish": "fin",
    "Hungarian": "hun",
    "Romanian": "ron",
    "French": "fra",
    "Italian": "ita",
    "Portuguese": "por",
    "Spanish": "spa",
    "German": "deu",
    "Danish": "dan",
    "English": "eng",
    "Turkish": "tur",
    "Indonesian": "ind",
    "Malay": "msa",
    "Swahili": "swh",
    "Lithuanian": "lit",
    "Polish": "pol",
    "Marathi": "mar",
    "Malayalam": "mal",
    "Bengali": "ben",
    "Chinese": "zho",
    "Vietnamese": "vie",
    "Kazakh": "kaz",
    "Kyrgyz": "kir",
    "Bulgarian": "bul",
    "Russian": "rus",
    "Belarusian": "bel",
    "Ukrainian": "ukr",
    "Greek": "ell",
    "Japanese": "jpn",
    "Korean": "kor",

    # ===== 新增语言（补充，顺序一致） =====
    "Afrikaans": "afr",
    "Arabic": "arb",
    "Azerbaijani": "azj",
    "Basque": "eus",
    "Estonian": "est",
    "Hindi": "hin",
    "Javanese": "jav",
    "Latvian": "lav",
    "Mongolian": "khk",
    "Persian": "pes",
    "Swedish": "swe",
    "Thai": "tha",
    "Uzbek": "uzn",
    "Yoruba": "yor",
}
LANG_ORDER: List[str] = list(LANG_NAME_TO_ISO3.keys())


# --------------------------
# Similarity matrices
# --------------------------
def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    Xn = X / norms
    return Xn @ Xn.T


def pearson_sim_matrix(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(X, axis=1, keepdims=True)
    denom[denom == 0.0] = 1.0
    Xn = X / denom
    return Xn @ Xn.T


def build_full_similarity_dict(langs: List[str], M: np.ndarray) -> Dict[str, float]:
    fs = {}
    n = len(langs)
    for i in range(n):
        for j in range(i + 1, n):
            fs[f"{langs[i]}__{langs[j]}"] = float(M[i, j])
    return fs


def iso3_to_names(iso3_list: List[str]) -> List[str]:
    inv = {v: k for k, v in LANG_NAME_TO_ISO3.items()}
    return [inv[c] for c in iso3_list]


# --------------------------
# Debug helpers
# --------------------------
def summarize_vector(v: np.ndarray) -> Dict[str, Any]:
    v = v.astype(np.float64)
    nnz = int(np.count_nonzero(v))
    n = int(v.shape[0])
    norm = float(np.linalg.norm(v))
    v_min = float(np.min(v)) if n > 0 else 0.0
    v_max = float(np.max(v)) if n > 0 else 0.0
    v_mean = float(np.mean(v)) if n > 0 else 0.0
    v_std = float(np.std(v)) if n > 0 else 0.0
    return {
        "dim": n,
        "nonzero": nnz,
        "nonzero_ratio": float(nnz / max(n, 1)),
        "l2_norm": norm,
        "min": v_min,
        "max": v_max,
        "mean": v_mean,
        "std": v_std,
    }


def pretty_print_vector_stats(name: str, iso3: str, st: Dict[str, Any],
                             norm_eps: float, std_eps: float) -> None:
    flags = []
    if st["l2_norm"] <= norm_eps:
        flags.append("ZERO_NORM")
    if st["std"] <= std_eps:
        flags.append("NEAR_CONST")
    flag_str = (" [" + ",".join(flags) + "]") if flags else ""
    print(
        f"  - {name:12s} ({iso3}) dim={st['dim']:<5d} "
        f"nnz={st['nonzero']:<5d} ratio={st['nonzero_ratio']:.4f} "
        f"norm={st['l2_norm']:.4e} std={st['std']:.4e} "
        f"min={st['min']:.3g} max={st['max']:.3g}"
        f"{flag_str}"
    )


# --------------------------
# Load lang2vec vectors (robust)
# --------------------------
def load_lang2vec_vectors(
    iso3_list: List[str],
    feature_set: str,
    *,
    debug: bool = True,
    norm_eps: float = 1e-12,
    std_eps: float = 1e-12,
    print_topk: int = 9999,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """
    Return:
      kept_iso3: returned language codes in the same order as input (filtered by availability)
      X: stacked matrix
      dbg: debug info including missing languages + per-language vector stats
    """
    import lang2vec.lang2vec as l2v

    feats = l2v.get_features(iso3_list, feature_set)
    if feats is None or not isinstance(feats, dict) or len(feats) == 0:
        raise RuntimeError(f"Empty features for feature_set='{feature_set}'")

    def to_float_vector(raw):
        """
        将 lang2vec 返回的特征向量（可能含 '--' 等字符串缺失值）安全转成 float 向量。
        缺失/非法项一律置 0.0
        """
        if raw is None:
            return np.zeros((0,), dtype=np.float64)

        if isinstance(raw, np.ndarray):
            raw_list = raw.tolist()
        else:
            raw_list = list(raw)

        out = np.zeros((len(raw_list),), dtype=np.float64)
        for i, x in enumerate(raw_list):
            if x is None:
                out[i] = 0.0
                continue
            if isinstance(x, str):
                s = x.strip()
                if s in ("--", "", "NA", "N/A", "nan", "NaN", "None"):
                    out[i] = 0.0
                    continue
                try:
                    out[i] = float(s)
                except Exception:
                    out[i] = 0.0
                continue

            try:
                out[i] = float(x)
            except Exception:
                out[i] = 0.0

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    kept_iso3, vecs = [], []
    missing_iso3 = []
    per_lang_stats: Dict[str, Any] = {}

    # 先收集每个语言向量（原始维度可能不同）
    for code in iso3_list:
        if code not in feats:
            missing_iso3.append(code)
            continue
        v = to_float_vector(feats[code])
        kept_iso3.append(code)
        vecs.append(v)
        per_lang_stats[code] = summarize_vector(v)

    if len(vecs) == 0:
        raise RuntimeError(f"No vectors returned for feature_set='{feature_set}'")

    # 对齐维度
    max_dim = max(v.shape[0] for v in vecs)
    vecs2 = []
    for v in vecs:
        if v.shape[0] < max_dim:
            v = np.concatenate([v, np.zeros((max_dim - v.shape[0],), dtype=np.float64)], axis=0)
        vecs2.append(v)

    X = np.stack(vecs2, axis=0)

    dbg = {
        "feature_set": feature_set,
        "requested_iso3": iso3_list,
        "kept_iso3": kept_iso3,
        "missing_iso3": missing_iso3,
        "max_dim": int(max_dim),
        "per_language_stats": per_lang_stats,
        "norm_eps": float(norm_eps),
        "std_eps": float(std_eps),
    }

    if debug:
        kept_names = iso3_to_names(kept_iso3)
        missing_names = iso3_to_names(missing_iso3) if len(missing_iso3) > 0 else []

        print(f"[DEBUG] feature_set='{feature_set}'")
        print(f"[DEBUG] requested={len(iso3_list)} kept={len(kept_iso3)} missing={len(missing_iso3)} dim={max_dim}")
        if missing_iso3:
            print("[DEBUG] missing languages:")
            for n, c in zip(missing_names, missing_iso3):
                print(f"  - {n} ({c})")

        print("[DEBUG] vector stats (per kept language):")
        # 打印所有（或前 print_topk 个）
        for idx, (name, code) in enumerate(zip(kept_names, kept_iso3)):
            if idx >= print_topk:
                break
            st = per_lang_stats[code]
            pretty_print_vector_stats(name, code, st, norm_eps, std_eps)

        # 额外汇总：哪些语言向量是 0 norm / 近似常数
        zero_norm = []
        near_const = []
        for code in kept_iso3:
            st = per_lang_stats[code]
            if st["l2_norm"] <= norm_eps:
                zero_norm.append(code)
            if st["std"] <= std_eps:
                near_const.append(code)

        if zero_norm:
            print("[DEBUG][WARN] ZERO_NORM languages (their similarities often become 0):")
            for c in zero_norm:
                print(f"  - {iso3_to_names([c])[0]} ({c})")

        if near_const:
            print("[DEBUG][WARN] NEAR_CONST languages (pearson may collapse):")
            for c in near_const:
                print(f"  - {iso3_to_names([c])[0]} ({c})")

    return kept_iso3, X, dbg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="/ACL_exp/Linguistic_similarity")
    ap.add_argument("--metric", type=str, default="cosine", choices=["cosine", "pearson"])

    ap.add_argument("--gene_set", type=str, default="fam", help="genealogical feature set (default: fam)")
    ap.add_argument("--geo_set", type=str, default="geo", help="geographical feature set (default: geo)")
    ap.add_argument("--typ_set", type=str, default="syntax_wals", help="typological(WALS) feature set (default: syntax_wals)")
    ap.add_argument("--syn_set", type=str, default="syntax_average", help="syntactic feature set (default: syntax_average)")

    # ✅ 调试开关
    ap.add_argument("--debug", default=True, action="store_true", help="print detailed language/vector debug info")
    ap.add_argument("--norm_eps", type=float, default=1e-12, help="threshold for zero-norm detection")
    ap.add_argument("--std_eps", type=float, default=1e-12, help="threshold for near-constant detection")
    ap.add_argument("--print_topk", type=int, default=9999, help="print top-k kept languages for stats")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    iso3_list = [LANG_NAME_TO_ISO3[name] for name in LANG_ORDER]

    plan = [
        ("phonology_wals", "phonology_wals"),   # ✅ 新增这一行
        ("genealogical", args.gene_set),
        ("geographical", args.geo_set),
        ("typological", args.typ_set),
        ("syntactic", args.syn_set),
    ]
    print("[lang2vec] plan:", plan)
    print(f"[lang2vec] metric={args.metric}, debug={args.debug}")


    for kind, feat_set in plan:
        kept_iso3, X, dbg = load_lang2vec_vectors(
            iso3_list,
            feat_set,
            debug=args.debug,
            norm_eps=args.norm_eps,
            std_eps=args.std_eps,
            print_topk=args.print_topk,
        )
        kept_names = iso3_to_names(kept_iso3)

        M = cosine_sim_matrix(X) if args.metric == "cosine" else pearson_sim_matrix(X)
        np.fill_diagonal(M, 1.0)

        out = {
            "type": kind,
            "feature_set": feat_set,
            "metric": args.metric,
            "languages": kept_names,
            "matrix": M.tolist(),
            "full_similarity": build_full_similarity_dict(kept_names, M),
        }

        out_path = os.path.join(args.out_dir, f"lang2vec_{kind}_{args.metric}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved: {out_path} (langs={len(kept_names)}, dim={X.shape[1]})")

        # ✅ 额外保存 debug json，便于你定位“哪个语言向量全0/常数/缺失”
        dbg_path = os.path.join(args.out_dir, f"lang2vec_debug_{kind}_{args.metric}.json")
        with open(dbg_path, "w", encoding="utf-8") as f:
            json.dump(dbg, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved: {dbg_path}")

        # ✅ 如果你看到某语言和所有语言 similarity 都为 0，通常它会在这里被标记 ZERO_NORM
        # 你也可以直接查 debug json 里 per_language_stats 的 l2_norm / std / nonzero

    print("Done.")


if __name__ == "__main__":
    main()
