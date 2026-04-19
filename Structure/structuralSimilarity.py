import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from conllu import parse_incr
from tqdm import tqdm
from scipy.spatial.distance import cosine

# =========================
# 1) 配置：把你的45种语言映射到对应 UD .conllu 文件
#    你只需要改这里
# =========================
LANG2CONLLU: Dict[str, List[str]] = {
    # 示例（你要换成自己的路径）
    # "en": ["ud-treebanks-v2.1/UD_English-EWT/en_ewt-ud-train.conllu",
    #        "ud-treebanks-v2.1/UD_English-EWT/en_ewt-ud-dev.conllu",
    #        "ud-treebanks-v2.1/UD_English-EWT/en_ewt-ud-test.conllu"],
}

OUTPUT_DIR = "./structural_similarity_out"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 是否把 deprel 子类型去掉（nmod:poss -> nmod）
STRIP_DEPREL_SUBTYPE = True

# 方向编码
# head 在左：L；head 在右：R
def direction(head_id: int, dep_id: int) -> str:
    return "L" if head_id < dep_id else "R"


def iter_conllu_tokens(conllu_path: str):
    """
    逐句读 conllu，yield 每个 token dict。
    conllu.parse_incr 是流式的，不会一次性把整个文件吃进内存。
    """
    with open(conllu_path, "r", encoding="utf-8") as f:
        for sent in parse_incr(f):
            # conllu 库会把 token 作为 dict
            # sent 是 TokenList
            yield sent


def extract_dep_features_from_sentence(sent) -> List[Tuple[str, str, str, str]]:
    """
    从一个句子里提取所有依存边 feature：
    (head_upos, deprel, dep_upos, direction)
    """
    feats = []

    # 建一个 id -> token 的映射，方便找 head
    # 注意：multiword token/空节点可能导致 id 不是 int
    id2tok = {}
    for tok in sent:
        tok_id = tok.get("id", None)
        if isinstance(tok_id, int):
            id2tok[tok_id] = tok

    for tok in sent:
        tok_id = tok.get("id", None)
        if not isinstance(tok_id, int):
            # 跳过 multiword token (1-2) 和空节点 (1.1)
            continue

        head_id = tok.get("head", None)
        if not isinstance(head_id, int) or head_id == 0:
            # 跳过 root 或不合法 head
            continue

        dep_upos = tok.get("upos", None)
        head_tok = id2tok.get(head_id, None)
        head_upos = None if head_tok is None else head_tok.get("upos", None)

        deprel = tok.get("deprel", None)
        if deprel is None or dep_upos is None or head_upos is None:
            continue

        if STRIP_DEPREL_SUBTYPE:
            deprel = deprel.split(":")[0]

        dir_tag = direction(head_id, tok_id)
        feats.append((head_upos, deprel, dep_upos, dir_tag))

    return feats


def compute_language_counter(conllu_files: List[str]) -> Counter:
    """
    对一门语言（可能多个 conllu 文件）统计 feature 频次。
    """
    c = Counter()
    for path in conllu_files:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")
        for sent in iter_conllu_tokens(path):
            feats = extract_dep_features_from_sentence(sent)
            c.update(feats)
    return c


def counters_to_matrix(lang2counter: Dict[str, Counter]):
    """
    把所有语言的 Counter 转成 (langs, feature_list, matrix)
    matrix shape: [num_langs, num_features]
    """
    # 全局 feature 词表
    feat_set = set()
    for c in lang2counter.values():
        feat_set.update(c.keys())
    feat_list = sorted(feat_set)

    langs = sorted(lang2counter.keys())
    mat = np.zeros((len(langs), len(feat_list)), dtype=np.float64)

    feat_index = {f: i for i, f in enumerate(feat_list)}
    for li, lang in enumerate(langs):
        c = lang2counter[lang]
        for f, v in c.items():
            mat[li, feat_index[f]] = float(v)

    return langs, feat_list, mat


def normalize_rows_l1(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    论文描述是 normalized vector，这里用 L1 归一化（除以总计数）。
    """
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, eps)
    return mat / row_sums


def cosine_distance_matrix(mat: np.ndarray, langs: List[str]) -> pd.DataFrame:
    """
    输入已归一化的矩阵，输出 cosine distance 的 DataFrame。
    """
    n = mat.shape[0]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        dist[i, i] = 0.0
        for j in range(i + 1, n):
            d = cosine(mat[i], mat[j])  # 1 - cosine_similarity
            dist[i, j] = d
            dist[j, i] = d
    return pd.DataFrame(dist, index=langs, columns=langs)


def main():
    if not LANG2CONLLU:
        raise ValueError("Please fill LANG2CONLLU with your language -> conllu paths mapping.")

    print(f"Languages: {len(LANG2CONLLU)}")
    print("Counting dependency-link features per language...")

    lang2counter = {}
    for lang, files in tqdm(LANG2CONLLU.items(), desc="Languages"):
        lang2counter[lang] = compute_language_counter(files)

    print("Building global feature space and matrix...")
    langs, feat_list, mat = counters_to_matrix(lang2counter)

    print(f"Global feature count = {len(feat_list)} (paper reports 8607 for their setup)")

    print("Normalizing vectors (L1)...")
    mat_norm = normalize_rows_l1(mat)

    print("Computing cosine distance matrix...")
    df_dist = cosine_distance_matrix(mat_norm, langs)

    out_csv = os.path.join(OUTPUT_DIR, "structural_cosine_distance.csv")
    df_dist.to_csv(out_csv, float_format="%.6f")
    print(f"Saved distance matrix to: {out_csv}")

    # 可选：保存中间向量，方便复用
    np.savez_compressed(
        os.path.join(OUTPUT_DIR, "structural_vectors.npz"),
        langs=np.array(langs),
        feat_list=np.array([str(f) for f in feat_list]),
        mat_norm=mat_norm,
    )
    print("Saved normalized vectors to structural_vectors.npz")


if __name__ == "__main__":
    main()
