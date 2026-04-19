# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# import os
# import sys
# PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)
# import json
# import argparse
# from typing import Dict, List, Tuple

# import numpy as np
# import matplotlib.pyplot as plt


# # =========================
# # 1) Language codes (input)
# # =========================
# LANG_CODES_35 = [
#     "mya_Mymr",
#     "fin_Latn",
#     "hun_Latn",
#     "ron_Latn",
#     "fra_Latn",
#     "ita_Latn",
#     "por_Latn",
#     "spa_Latn",
#     "deu_Latn",
#     "dan_Latn",
#     "eng_Latn",
#     "tur_Latn",
#     "ind_Latn",
#     "zsm_Latn",
#     "swh_Latn",
#     "lit_Latn",
#     "pol_Latn",
#     "mar_Deva",
#     "mal_Mlym",
#     "tam_Taml",
#     "ben_Beng",
#     "heb_Hebr",
#     "zho_Hant",
#     "zho_Hans",
#     "vie_Latn",
#     "kaz_Cyrl",
#     "kir_Cyrl",
#     "bul_Cyrl",
#     "rus_Cyrl",
#     "bel_Cyrl",
#     "ukr_Cyrl",
#     "ell_Grek",
#     "hye_Armn",
#     "jpn_Jpan",
#     "kor_Hang",
# ]


# # =========================
# # 2) Utilities
# # =========================
# def ensure_dir(path: str):
#     os.makedirs(path, exist_ok=True)


# def load_layer_matrix(model_dir: str, layer_idx_1based: int) -> np.ndarray:
#     """
#     Load layer_XX_langsim.npy with 1-based XX (01..).
#     """
#     fn = os.path.join(model_dir, f"layer_{layer_idx_1based:02d}_langsim.npy")
#     if not os.path.exists(fn):
#         raise FileNotFoundError(f"Missing file: {fn}")
#     mat = np.load(fn)
#     return mat.astype(np.float64)


# def merge_chinese(mat_35: np.ndarray, lang_codes_35: List[str]) -> Tuple[np.ndarray, List[str]]:
#     """
#     Merge zho_Hant and zho_Hans into one 'Chinese' row/col by averaging similarities to other langs.

#     Input: 35x35
#     Output: 34x34
#     """
#     if mat_35.shape[0] != mat_35.shape[1]:
#         raise ValueError("Matrix must be square.")
#     n = mat_35.shape[0]
#     if n != len(lang_codes_35):
#         raise ValueError(f"Matrix size {n} does not match lang code length {len(lang_codes_35)}")

#     try:
#         i_hant = lang_codes_35.index("zho_Hant")
#         i_hans = lang_codes_35.index("zho_Hans")
#     except ValueError as e:
#         raise ValueError("lang_codes_35 must contain both zho_Hant and zho_Hans") from e

#     keep_indices = [i for i in range(n) if i not in (i_hant, i_hans)]

#     # New language list: replace the first Chinese slot with "Chinese"
#     # We'll insert Chinese at the position where zho_Hant was (to keep order stable).
#     chinese_pos = min(i_hant, i_hans)
#     new_langs = []
#     for i, lc in enumerate(lang_codes_35):
#         if i == chinese_pos:
#             new_langs.append("Chinese")
#         if i in (i_hant, i_hans):
#             continue
#         if i != chinese_pos:
#             new_langs.append(lc)

#     # Build new matrix 34x34
#     # We'll use a consistent mapping: new indices correspond to new_langs order.
#     # First, prepare base (without the two chinese codes)
#     base = mat_35[np.ix_(keep_indices, keep_indices)].copy()

#     # Now insert Chinese row/col
#     n_new = n - 1  # 34
#     mat_34 = np.zeros((n_new, n_new), dtype=np.float64)

#     # Determine where Chinese sits in the new index space
#     # We constructed new_langs by inserting at chinese_pos relative to original sequence.
#     # Compute its index in new_langs:
#     chinese_new_idx = new_langs.index("Chinese")

#     # Fill the non-Chinese block
#     # Indices in mat_34 excluding chinese_new_idx correspond to keep_indices in order,
#     # but with an insertion shift after chinese_new_idx.
#     non_chinese_new = [i for i in range(n_new) if i != chinese_new_idx]
#     mat_34[np.ix_(non_chinese_new, non_chinese_new)] = base

#     # Compute Chinese similarity to each kept language:
#     # sim(Chinese, k) = mean(sim(hant, k), sim(hans, k)) and symmetrize
#     for j_old, j_keep in enumerate(keep_indices):
#         sim_to = 0.5 * (mat_35[i_hant, j_keep] + mat_35[i_hans, j_keep])
#         sim_from = 0.5 * (mat_35[j_keep, i_hant] + mat_35[j_keep, i_hans])
#         sim = 0.5 * (sim_to + sim_from)

#         j_new = non_chinese_new[j_old]
#         mat_34[chinese_new_idx, j_new] = sim
#         mat_34[j_new, chinese_new_idx] = sim

#     mat_34[chinese_new_idx, chinese_new_idx] = 1.0

#     # Final symmetry guard
#     mat_34 = 0.5 * (mat_34 + mat_34.T)
#     np.fill_diagonal(mat_34, 1.0)

#     return mat_34, new_langs


# def upper_triangle_vector(mat: np.ndarray) -> np.ndarray:
#     """
#     Return upper-triangle (k=1) flattened.
#     """
#     iu = np.triu_indices(mat.shape[0], k=1)
#     return mat[iu]


# def rankdata_average_ties(x: np.ndarray) -> np.ndarray:
#     """
#     Average-rank for ties (like scipy.stats.rankdata(method='average')).
#     Ranks start at 1.
#     """
#     x = np.asarray(x)
#     order = np.argsort(x, kind="mergesort")
#     ranks = np.empty_like(order, dtype=np.float64)

#     sorted_x = x[order]
#     n = len(x)

#     i = 0
#     while i < n:
#         j = i
#         while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
#             j += 1
#         # positions i..j share the same value -> average rank
#         # rank positions are 1-based
#         avg_rank = 0.5 * ((i + 1) + (j + 1))
#         ranks[order[i:j + 1]] = avg_rank
#         i = j + 1

#     return ranks


# def spearmanr_fast(a: np.ndarray, b: np.ndarray) -> float:
#     """
#     Spearman correlation computed as Pearson correlation of ranks.
#     """
#     a = np.asarray(a, dtype=np.float64)
#     b = np.asarray(b, dtype=np.float64)
#     if a.shape != b.shape:
#         raise ValueError("Spearman inputs must have same shape.")

#     ra = rankdata_average_ties(a)
#     rb = rankdata_average_ties(b)

#     ra -= ra.mean()
#     rb -= rb.mean()

#     denom = np.sqrt((ra ** 2).sum()) * np.sqrt((rb ** 2).sum())
#     if denom == 0:
#         return float("nan")
#     return float((ra * rb).sum() / denom)


# def mean_offdiag(mat: np.ndarray) -> float:
#     """
#     Mean of off-diagonal entries (upper triangle) for a symmetric matrix.
#     """
#     v = upper_triangle_vector(mat)
#     if v.size == 0:
#         return float("nan")
#     return float(np.nanmean(v))


# def plot_heatmap(mat: np.ndarray, labels: List[str], title: str, out_path: str):
#     plt.figure(figsize=(8, 6))
#     im = plt.imshow(mat, aspect="auto")
#     plt.colorbar(im)
#     plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=9)
#     plt.yticks(range(len(labels)), labels, fontsize=9)
#     plt.title(title)
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=200)
#     plt.close()


# # =========================
# # 3) Main analysis
# # =========================
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--results_root", type=str, default="/ACL_exp/Embeddings/results",
#                         help="Directory containing model subfolders (XLM, mt5-L-enc, ...)")
#     parser.add_argument("--out_dir", type=str, default="/ACL_exp/Embeddings/analysis",
#                         help="Where to save JSON and heatmap.")
#     parser.add_argument("--num_layers", type=int, default=24,
#                         help="How many aligned layers to analyze (default 24).")
#     parser.add_argument("--qwen_name", type=str, default="Qwen2.5-1.5B",
#                         help="Subfolder name for Qwen results.")
#     parser.add_argument("--qwen_start_layer", type=int, default=5,
#                         help="Qwen layer mapping: aligned layer 1 -> this Qwen layer (default 5).")
#     args = parser.parse_args()

#     ensure_dir(args.out_dir)

#     # Model folders in your screenshot order
#     model_folders = [
#         ("mGPT", "mGPT"),
#         ("mt5-L-dec", "mt5-L-dec"),
#         ("mt5-L-enc", "mt5-L-enc"),
#         (args.qwen_name, args.qwen_name),
#         ("XLM", "XLM"),
#     ]

#     model_names = [m[0] for m in model_folders]
#     model_dirs = {name: os.path.join(args.results_root, subdir) for name, subdir in model_folders}

#     # Pre-check
#     for name in model_names:
#         if not os.path.isdir(model_dirs[name]):
#             raise FileNotFoundError(f"Model directory not found: {model_dirs[name]}")

#     L = args.num_layers
#     qwen_start = args.qwen_start_layer  # aligned layer 1 corresponds to Qwen layer qwen_start

#     per_layer_avg = []
#     best_layer = None
#     best_avg = -1e9
#     best_rsa_mat = None

#     # For each aligned layer 1..24:
#     for layer_aligned in range(1, L + 1):
#         # Load merged 34x34 similarity per model for this layer
#         merged_mats: Dict[str, np.ndarray] = {}

#         for name in model_names:
#             mdir = model_dirs[name]

#             if name == args.qwen_name:
#                 layer_file = qwen_start + (layer_aligned - 1)  # 5..28
#             else:
#                 layer_file = layer_aligned  # 1..24

#             mat = load_layer_matrix(mdir, layer_file)

#             # merge Chinese -> 34x34
#             mat34, langs34 = merge_chinese(mat, LANG_CODES_35)
#             merged_mats[name] = mat34

#         # Compute RSA matrix across models
#         n_models = len(model_names)
#         rsa = np.ones((n_models, n_models), dtype=np.float64)

#         # Precompute vectors (upper triangle) for speed
#         vecs = {name: upper_triangle_vector(merged_mats[name]) for name in model_names}

#         for i in range(n_models):
#             for j in range(i + 1, n_models):
#                 r = spearmanr_fast(vecs[model_names[i]], vecs[model_names[j]])
#                 rsa[i, j] = r
#                 rsa[j, i] = r

#         avg_rsa = mean_offdiag(rsa)
#         per_layer_avg.append(avg_rsa)

#         if avg_rsa > best_avg:
#             best_avg = avg_rsa
#             best_layer = layer_aligned
#             best_rsa_mat = rsa.copy()

#         print(f"[INFO] layer={layer_aligned:02d}  avg_RSA={avg_rsa:.6f}")

#     # Save first result: per-layer average RSA
#     out_json = {
#         "models": model_names,
#         "aligned_layers": list(range(1, L + 1)),
#         "qwen_layer_mapping": {
#             "aligned_layer_1": qwen_start,
#             "aligned_layer_24": qwen_start + (L - 1),
#         },
#         "per_layer_avg_rsa": per_layer_avg,
#         "best_layer": int(best_layer),
#         "best_layer_avg_rsa": float(best_avg),
#     }
#     json_path = os.path.join(args.out_dir, "per_layer_avg_rsa.json")
#     with open(json_path, "w", encoding="utf-8") as f:
#         json.dump(out_json, f, ensure_ascii=False, indent=2)

#     # Save second result: heatmap of best layer RSA matrix
#     heatmap_path = os.path.join(args.out_dir, f"best_layer_rsa_heatmap_layer_{best_layer:02d}.png")
#     plot_heatmap(
#         best_rsa_mat,
#         labels=model_names,
#         title=f"Model-to-Model Spearman RSA (Best Layer = {best_layer:02d}, avg={best_avg:.4f})",
#         out_path=heatmap_path,
#     )

#     # Also save best RSA matrix as .npy for convenience
#     npy_path = os.path.join(args.out_dir, f"best_layer_rsa_matrix_layer_{best_layer:02d}.npy")
#     np.save(npy_path, best_rsa_mat.astype(np.float32))

#     print(f"[DONE] Saved per-layer averages: {json_path}")
#     print(f"[DONE] Saved best-layer heatmap: {heatmap_path}")
#     print(f"[DONE] Saved best-layer RSA matrix: {npy_path}")


# if __name__ == "__main__":
#     main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import argparse
import math
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1) Language codes (input)
#    (Updated: add 16 new langs)
# =========================
LANG_CODES_51 = [
    # ===== original 35 =====
    "mya_Mymr",
    "fin_Latn",
    "hun_Latn",
    "ron_Latn",
    "fra_Latn",
    "ita_Latn",
    "por_Latn",
    "spa_Latn",
    "deu_Latn",
    "dan_Latn",
    "eng_Latn",
    "tur_Latn",
    "ind_Latn",
    "zsm_Latn",
    "swh_Latn",
    "lit_Latn",
    "pol_Latn",
    "mar_Deva",
    "mal_Mlym",
    "tam_Taml",
    "ben_Beng",
    "heb_Hebr",
    "zho_Hant",
    "zho_Hans",
    "vie_Latn",
    "kaz_Cyrl",
    "kir_Cyrl",
    "bul_Cyrl",
    "rus_Cyrl",
    "bel_Cyrl",
    "ukr_Cyrl",
    "ell_Grek",
    "hye_Armn",
    "jpn_Jpan",
    "kor_Hang",

    # ===== added 16 =====
    "afr_Latn",
    "arb_Arab",
    "azj_Latn",
    "eus_Latn",
    "est_Latn",
    "kat_Geor",
    "hin_Deva",
    "jav_Latn",
    "lvs_Latn",
    "khk_Cyrl",
    "pes_Arab",
    "swe_Latn",
    "tel_Telu",
    "tha_Thai",
    "uzn_Latn",
    "yor_Latn",
]


# =========================
# 2) Utilities
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_layer_matrix(model_dir: str, layer_idx_1based: int) -> np.ndarray:
    """
    Load layer_XX_langsim.npy with 1-based XX (01..).
    """
    fn = os.path.join(model_dir, f"layer_{layer_idx_1based:02d}_langsim.npy")
    if not os.path.exists(fn):
        raise FileNotFoundError(f"Missing file: {fn}")
    mat = np.load(fn)
    return mat.astype(np.float64)


def merge_chinese(mat: np.ndarray, lang_codes: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Merge zho_Hant and zho_Hans into one 'Chinese' row/col by averaging similarities to other langs.

    Input: NxN
    Output: (N-1)x(N-1)
    """
    if mat.shape[0] != mat.shape[1]:
        raise ValueError("Matrix must be square.")
    n = mat.shape[0]
    if n != len(lang_codes):
        raise ValueError(f"Matrix size {n} does not match lang code length {len(lang_codes)}")

    try:
        i_hant = lang_codes.index("zho_Hant")
        i_hans = lang_codes.index("zho_Hans")
    except ValueError as e:
        raise ValueError("lang_codes must contain both zho_Hant and zho_Hans") from e

    keep_indices = [i for i in range(n) if i not in (i_hant, i_hans)]

    # Insert Chinese at the earlier of the two positions to keep order stable
    chinese_pos = min(i_hant, i_hans)
    new_langs: List[str] = []
    for i, lc in enumerate(lang_codes):
        if i == chinese_pos:
            new_langs.append("Chinese")
        if i in (i_hant, i_hans):
            continue
        if i != chinese_pos:
            new_langs.append(lc)

    # Base matrix without the two Chinese codes
    base = mat[np.ix_(keep_indices, keep_indices)].copy()

    n_new = n - 1
    mat_new = np.zeros((n_new, n_new), dtype=np.float64)

    chinese_new_idx = new_langs.index("Chinese")
    non_chinese_new = [i for i in range(n_new) if i != chinese_new_idx]

    # Fill non-Chinese block
    mat_new[np.ix_(non_chinese_new, non_chinese_new)] = base

    # Chinese similarity to each kept language:
    for j_old, j_keep in enumerate(keep_indices):
        sim_to = 0.5 * (mat[i_hant, j_keep] + mat[i_hans, j_keep])
        sim_from = 0.5 * (mat[j_keep, i_hant] + mat[j_keep, i_hans])
        sim = 0.5 * (sim_to + sim_from)

        j_new = non_chinese_new[j_old]
        mat_new[chinese_new_idx, j_new] = sim
        mat_new[j_new, chinese_new_idx] = sim

    mat_new[chinese_new_idx, chinese_new_idx] = 1.0

    # Final symmetry guard
    mat_new = 0.5 * (mat_new + mat_new.T)
    np.fill_diagonal(mat_new, 1.0)

    return mat_new, new_langs


def upper_triangle_vector(mat: np.ndarray) -> np.ndarray:
    """
    Return upper-triangle (k=1) flattened.
    """
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


def rankdata_average_ties(x: np.ndarray) -> np.ndarray:
    """
    Average-rank for ties (like scipy.stats.rankdata(method='average')).
    Ranks start at 1.
    """
    x = np.asarray(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)

    sorted_x = x[order]
    n = len(x)

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    return ranks


def spearmanr_fast(a: np.ndarray, b: np.ndarray) -> float:
    """
    Spearman correlation computed as Pearson correlation of ranks.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Spearman inputs must have same shape.")

    ra = rankdata_average_ties(a)
    rb = rankdata_average_ties(b)

    ra -= ra.mean()
    rb -= rb.mean()

    denom = np.sqrt((ra ** 2).sum()) * np.sqrt((rb ** 2).sum())
    if denom == 0:
        return float("nan")
    return float((ra * rb).sum() / denom)


def mean_offdiag(mat: np.ndarray) -> float:
    """
    Mean of off-diagonal entries (upper triangle) for a symmetric matrix.
    """
    v = upper_triangle_vector(mat)
    if v.size == 0:
        return float("nan")
    return float(np.nanmean(v))


def plot_heatmap(mat: np.ndarray, labels: List[str], title: str, out_path: str):
    plt.figure(figsize=(8, 6))
    im = plt.imshow(mat, aspect="auto")
    plt.colorbar(im)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=9)
    plt.yticks(range(len(labels)), labels, fontsize=9)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def ceil_int(x: float) -> int:
    return int(math.ceil(x))


# =========================
# 3) Main analysis
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_root",
        type=str,
        default="/ACL_exp/Embeddings/results",
        help="Directory containing model subfolders (XLM, mt5-L-enc, ...)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/ACL_exp/Embeddings/analysis",
        help="Where to save JSON and heatmap.",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=24,
        help="How many aligned layers to analyze (default 24).",
    )

    # Existing Qwen (e.g., Qwen2.5-1.5B): keep your old mapping by start layer
    parser.add_argument(
        "--qwen_name",
        type=str,
        default="Qwen2.5-1.5B",
        help="Subfolder name for Qwen results (existing).",
    )
    parser.add_argument(
        "--qwen_start_layer",
        type=int,
        default=5,
        help="Qwen layer mapping: aligned layer 1 -> this Qwen layer (default 5).",
    )

    # New Qwen3-8B: 36 layers, mapped by ratio (ceil(1.5 * aligned))
    parser.add_argument(
        "--qwen3_name",
        type=str,
        default="Qwen3-8B",
        help="Subfolder name for Qwen3-8B results.",
    )
    parser.add_argument(
        "--qwen3_num_layers",
        type=int,
        default=36,
        help="How many layers Qwen3-8B has (default 36).",
    )
    parser.add_argument(
        "--qwen3_ratio",
        type=float,
        default=1.5,
        help="Mapping ratio: qwen3_layer = ceil(aligned_layer * ratio) (default 1.5).",
    )

    args = parser.parse_args()
    ensure_dir(args.out_dir)

    # Model folders in your screenshot order + add Qwen3-8B
    model_folders = [
        ("mGPT", "mGPT"),
        ("mt5-L-dec", "mt5-L-dec"),
        ("mt5-L-enc", "mt5-L-enc"),
        (args.qwen_name, args.qwen_name),
        (args.qwen3_name, args.qwen3_name),
        ("XLM", "XLM"),
    ]

    model_names = [m[0] for m in model_folders]
    model_dirs = {name: os.path.join(args.results_root, subdir) for name, subdir in model_folders}

    # Pre-check
    for name in model_names:
        if not os.path.isdir(model_dirs[name]):
            raise FileNotFoundError(f"Model directory not found: {model_dirs[name]}")

    L = args.num_layers
    qwen_start = args.qwen_start_layer  # aligned layer 1 corresponds to Qwen layer qwen_start

    per_layer_avg: List[float] = []
    best_layer = None
    best_avg = -1e9
    best_rsa_mat = None

    # For each aligned layer 1..L:
    for layer_aligned in range(1, L + 1):
        merged_mats: Dict[str, np.ndarray] = {}

        for name in model_names:
            mdir = model_dirs[name]

            if name == args.qwen_name:
                # old Qwen mapping: contiguous shift (e.g., 5..28)
                layer_file = qwen_start + (layer_aligned - 1)

            elif name == args.qwen3_name:
                # new Qwen3 mapping: proportional (ceil(1.5 * aligned))
                layer_file = ceil_int(layer_aligned * args.qwen3_ratio)
                if layer_file < 1 or layer_file > args.qwen3_num_layers:
                    raise ValueError(
                        f"Qwen3 layer mapping out of range: aligned={layer_aligned} "
                        f"-> qwen3_layer={layer_file}, but qwen3_num_layers={args.qwen3_num_layers}"
                    )

            else:
                layer_file = layer_aligned

            mat = load_layer_matrix(mdir, layer_file)

            # merge Chinese -> (N-1)x(N-1)
            mat_merged, _langs_merged = merge_chinese(mat, LANG_CODES_51)
            merged_mats[name] = mat_merged

        # Compute RSA matrix across models
        n_models = len(model_names)
        rsa = np.ones((n_models, n_models), dtype=np.float64)

        # Precompute vectors (upper triangle) for speed
        vecs = {name: upper_triangle_vector(merged_mats[name]) for name in model_names}

        for i in range(n_models):
            for j in range(i + 1, n_models):
                r = spearmanr_fast(vecs[model_names[i]], vecs[model_names[j]])
                rsa[i, j] = r
                rsa[j, i] = r

        avg_rsa = mean_offdiag(rsa)
        per_layer_avg.append(avg_rsa)

        if avg_rsa > best_avg:
            best_avg = avg_rsa
            best_layer = layer_aligned
            best_rsa_mat = rsa.copy()

        print(f"[INFO] layer={layer_aligned:02d}  avg_RSA={avg_rsa:.6f}")

    # Save per-layer average RSA
    out_json = {
        "models": model_names,
        "aligned_layers": list(range(1, L + 1)),
        "language_codes": LANG_CODES_51,
        "merge_rule": "zho_Hant + zho_Hans -> Chinese (average, then symmetrize)",
        "qwen_layer_mapping": {
            "type": "start_layer_shift",
            "aligned_layer_1": qwen_start,
            "aligned_layer_last": qwen_start + (L - 1),
        },
        "qwen3_layer_mapping": {
            "type": "ratio_ceil",
            "ratio": float(args.qwen3_ratio),
            "aligned_layer_1": 1,
            "qwen3_layer_for_aligned_1": ceil_int(1 * args.qwen3_ratio),
            "aligned_layer_last": L,
            "qwen3_layer_for_aligned_last": ceil_int(L * args.qwen3_ratio),
            "qwen3_num_layers": int(args.qwen3_num_layers),
        },
        "per_layer_avg_rsa": per_layer_avg,
        "best_layer": int(best_layer),
        "best_layer_avg_rsa": float(best_avg),
    }

    json_path = os.path.join(args.out_dir, "per_layer_avg_rsa.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    # Save best layer RSA heatmap
    heatmap_path = os.path.join(args.out_dir, f"best_layer_rsa_heatmap_layer_{best_layer:02d}.png")
    plot_heatmap(
        best_rsa_mat,
        labels=model_names,
        title=f"Model-to-Model Spearman RSA (Best Layer = {best_layer:02d}, avg={best_avg:.4f})",
        out_path=heatmap_path,
    )

    # Save best RSA matrix as .npy
    npy_path = os.path.join(args.out_dir, f"best_layer_rsa_matrix_layer_{best_layer:02d}.npy")
    np.save(npy_path, best_rsa_mat.astype(np.float32))

    print(f"[DONE] Saved per-layer averages: {json_path}")
    print(f"[DONE] Saved best-layer heatmap: {heatmap_path}")
    print(f"[DONE] Saved best-layer RSA matrix: {npy_path}")


if __name__ == "__main__":
    main()
