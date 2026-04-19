import os
import csv
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

from transformers import AutoTokenizer

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs):
        return x


# ==========================
# 配置区
# ==========================
MODEL_NAME = "Qwen/Qwen2.5-1.5B"

# ---- Tatoeba ----
TATOEBA_SENT_PATH = "/ACL_exp/data/tatoeba/sentences.csv"
SAMPLES_PER_LANG_TATOEBA = 3000  # 你现在用 3000

# ---- MC4（替换 PBC）----
MC4_LOCAL_DIR = "/ACL_exp/data/MC4"
SAMPLES_PER_LANG_MC4 = 7000

# ---- Flores（你已经算好的）----
FLORES_SHARED_JSON = "/ACL_exp/Models_LPD/Qwen/Flores/qwen2.5_1.5b_shared_tokens_latn.json"

# 输出目录
OUTPUT_DIR = "/ACL_exp/Models_LPD/sharedTokensCheck"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 随机种子（保证可复现）
SEED_TATOEBA = 20251
SEED_MC4 = 20252


# ==========================
# 语言集合与映射
# ==========================
TARGET_LID_LABELS = [
    "Finnish", "Hungarian", "Romanian", "French", "Italian", "Portuguese", "Spanish",
    "German", "Danish", "English", "Turkish", "Indonesian", "Malay", "Swahili",
    "Lithuanian", "Polish", "Vietnamese",
]

TARGET_TATOEBA_LANGS = [
    "fin", "hun", "ron", "fra", "ita", "por", "spa", "deu", "dan", "eng",
    "tur", "ind", "zsm", "swh", "lit", "pol", "vie",
]

TATOEBA_LANG_TO_LID_LABEL = {
    "fin": "Finnish",
    "hun": "Hungarian",
    "ron": "Romanian",
    "fra": "French",
    "ita": "Italian",
    "por": "Portuguese",
    "spa": "Spanish",
    "deu": "German",
    "dan": "Danish",
    "eng": "English",
    "tur": "Turkish",
    "ind": "Indonesian",
    "zsm": "Malay",
    "swh": "Swahili",
    "lit": "Lithuanian",
    "pol": "Polish",
    "vie": "Vietnamese",
}

TARGET_MC4_LANGS = [
    "fin_Latn", "hun_Latn", "ron_Latn", "fra_Latn", "ita_Latn", "por_Latn", "spa_Latn",
    "deu_Latn", "dan_Latn", "eng_Latn", "tur_Latn", "ind_Latn", "zsm_Latn", "swh_Latn",
    "lit_Latn", "pol_Latn", "vie_Latn",
]

MC4_LANG_TO_LID_LABEL = {
    "fin_Latn": "Finnish",
    "hun_Latn": "Hungarian",
    "ron_Latn": "Romanian",
    "fra_Latn": "French",
    "ita_Latn": "Italian",
    "por_Latn": "Portuguese",
    "spa_Latn": "Spanish",
    "deu_Latn": "German",
    "dan_Latn": "Danish",
    "eng_Latn": "English",
    "tur_Latn": "Turkish",
    "ind_Latn": "Indonesian",
    "zsm_Latn": "Malay",
    "swh_Latn": "Swahili",
    "lit_Latn": "Lithuanian",
    "pol_Latn": "Polish",
    "vie_Latn": "Vietnamese",
}


# ==========================
# reservoir sampling
# ==========================
def reservoir_update(rng: random.Random, reservoir: list, k_seen: int, item, k_target: int):
    if len(reservoir) < k_target:
        reservoir.append(item)
    else:
        j = rng.randint(0, k_seen - 1)
        if j < k_target:
            reservoir[j] = item


# ==========================
# 采样：Tatoeba
# ==========================
def sample_tatoeba_sentences(csv_path, target_langs, samples_per_lang, seed):
    rng = random.Random(seed)
    samples = {lang: [] for lang in target_langs}
    seen = {lang: 0 for lang in target_langs}

    print(f"\n[Sampling] Tatoeba: {csv_path}")
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in tqdm(reader, desc="  Scanning Tatoeba sentences.csv"):
            if len(row) < 3:
                continue
            lang = row[1].strip()
            if lang not in target_langs:
                continue
            text = row[2].strip()
            if not text:
                continue

            seen[lang] += 1
            reservoir_update(rng, samples[lang], seen[lang], text, samples_per_lang)

    print("\n[Tatoeba sampling stats]")
    for lang in target_langs:
        print(f"  {lang}: seen={seen[lang]}, sampled={len(samples[lang])}")

    lid_samples = {}
    for lang, texts in samples.items():
        lid = TATOEBA_LANG_TO_LID_LABEL.get(lang)
        if lid is None:
            continue
        lid_samples[lid] = texts
    return lid_samples


# ==========================
# 采样：MC4 JSONL
# ==========================
def _extract_text_from_json(obj):
    if not isinstance(obj, dict):
        return None
    for k in ("text", "content", "raw_content", "sentence", "body"):
        v = obj.get(k, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def sample_mc4_jsonl(mc4_dir, target_langs, samples_per_lang, seed):
    rng = random.Random(seed)

    samples = {lang: [] for lang in target_langs}
    seen = {lang: 0 for lang in target_langs}

    print(f"\n[Sampling] MC4 JSONL from: {mc4_dir}")

    for lang in target_langs:
        path = os.path.join(mc4_dir, f"{lang}.jsonl")
        if not os.path.exists(path):
            alt = os.path.join(mc4_dir, f"{lang}.json")
            if os.path.exists(alt):
                path = alt
            else:
                print(f"  [WARN] Not found: {lang}.jsonl (or .json) in {mc4_dir}")
                continue

        print(f"  Reading {lang}: {path}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"    Scanning {lang}", leave=False):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    text = _extract_text_from_json(obj)
                    if not text:
                        continue

                    seen[lang] += 1
                    reservoir_update(rng, samples[lang], seen[lang], text, samples_per_lang)

        except UnicodeDecodeError:
            print(f"  [WARN] UnicodeDecodeError: {path}, skipped.")
            continue

    print("\n[MC4 sampling stats]")
    for lang in target_langs:
        print(f"  {lang}: seen={seen[lang]}, sampled={len(samples[lang])}")

    lid_samples = {}
    for lang, texts in samples.items():
        lid = MC4_LANG_TO_LID_LABEL.get(lang)
        if lid is None:
            continue
        lid_samples[lid] = texts
    return lid_samples


# ==========================
# token过滤：只保留“Unicode Letter”
# ==========================
def _is_unicode_letter_char(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch).startswith("L")


def token_is_letter_only(token_str: str) -> bool:
    """
    - 忽略空白字符
    - 非空白字符必须全部是 Unicode Letter
    - 至少包含一个字母
    """
    if token_str is None:
        return False

    has_letter = False
    for ch in token_str:
        if ch.isspace():
            continue
        if _is_unicode_letter_char(ch):
            has_letter = True
        else:
            return False
    return has_letter


def token_id_is_letter_only(tokenizer, tid: int, _cache: dict) -> bool:
    if tid in _cache:
        return _cache[tid]
    s = tokenizer.decode([int(tid)], clean_up_tokenization_spaces=False)
    ok = token_is_letter_only(s)
    _cache[tid] = ok
    return ok


# ==========================
# 构造 shared tokens 表 + 统计首shared token比例
# ==========================
def build_shared_tokens_from_lid_samples(lid_samples, tokenizer):
    print("\n[Tokenizing & counting tokens]")
    special_ids = set(tokenizer.all_special_ids)

    lang_token_counts = {}  # lid_label -> Counter(token_id -> count)

    # 记录每一句的“句首 token id”（只记录通过 letter-only & 非 special 的）
    first_token_ids_all_sentences = []  # list[int]
    n_sentences_total = 0

    # cache
    letter_ok_cache = {}

    filtered_non_letter = 0
    kept_letter = 0

    for lid_label, texts in lid_samples.items():
        if not texts:
            continue
        counter = lang_token_counts.setdefault(lid_label, Counter())

        print(f"  Processing {lid_label}, sentences={len(texts)}")
        for text in tqdm(texts, desc=f"    Tokenizing {lid_label}", leave=False):
            n_sentences_total += 1

            encoded = tokenizer(text, add_special_tokens=False)
            input_ids = encoded.get("input_ids", [])

            # 记录句首 token（仅在满足 letter-only 且非 special 时）
            if input_ids:
                first_tid = int(input_ids[0])
                if first_tid not in special_ids and token_id_is_letter_only(tokenizer, first_tid, letter_ok_cache):
                    first_token_ids_all_sentences.append(first_tid)
                else:
                    # 句首不是 letter-only 的句子，也算进总句子数，但不记 first token id
                    pass

            for tid in input_ids:
                tid = int(tid)
                if tid in special_ids:
                    continue

                if token_id_is_letter_only(tokenizer, tid, letter_ok_cache):
                    counter[tid] += 1
                    kept_letter += 1
                else:
                    filtered_non_letter += 1

        print(f"    Unique letter-only tokens = {len(counter)}")

    # token -> lang counts
    token_to_lang_counts = defaultdict(dict)
    for lid_label, counter in lang_token_counts.items():
        for tid, cnt in counter.items():
            token_to_lang_counts[tid][lid_label] = int(cnt)

    # shared table（>=2 langs）
    shared_token_table = {
        int(tid): {"langs": counts}
        for tid, counts in token_to_lang_counts.items()
        if len(counts) >= 2
    }

    # 首 shared token 集合：shared token 中，曾经在某句句首出现过（letter-only句首）
    first_token_anywhere = set(first_token_ids_all_sentences)
    first_shared_tokens = set(tid for tid in shared_token_table.keys() if tid in first_token_anywhere)

    # 给 shared table 增加标记（不影响你后续 load_shared_table，因为它只读 langs）
    for tid in shared_token_table.keys():
        shared_token_table[tid]["is_first_token"] = (tid in first_shared_tokens)

    # 统计：有多少句子的句首属于“首 shared token”
    # 注意：first_token_ids_all_sentences 只包含“句首是 letter-only”的句子；如果句首是符号/空等，会被略过
    n_sentences_first_is_first_shared = sum(1 for tid in first_token_ids_all_sentences if tid in first_shared_tokens)

    print(f"\n  Total letter-only tokens seen: {len(token_to_lang_counts)}")
    print(f"  Shared letter-only tokens (>=2 langs): {len(shared_token_table)}")

    # 1) 首 shared token 个数 N
    n_first_shared = len(first_shared_tokens)
    print(f"  First-position shared letter-only tokens (N): {n_first_shared}")

    # 2) 句首命中比例： (#句首属于首shared token) / (总句子数)
    # 你例子里的“2*N / all”本质上就是这个统计更一般的版本：不是假设每个 token 贡献2次，而是直接数真实句子数
    ratio = (n_sentences_first_is_first_shared / n_sentences_total) if n_sentences_total > 0 else 0.0
    print(
        f"  Sentences whose first token is a first-shared token: "
        f"{n_sentences_first_is_first_shared}/{n_sentences_total} = {ratio * 100:.4f}%"
    )

    # 可选：过滤力度（不影响逻辑）
    total_scanned = kept_letter + filtered_non_letter
    if total_scanned > 0:
        print(
            f"  [Filter stats] scanned={total_scanned}, kept_letter={kept_letter}, "
            f"filtered_non_letter={filtered_non_letter} ({filtered_non_letter / total_scanned:.2%})"
        )

    # 可选：告诉你有多少句子句首是 letter-only（因为 first_token_ids_all_sentences 只记录这部分）
    if n_sentences_total > 0:
        n_first_recorded = len(first_token_ids_all_sentences)
        print(
            f"  [First token recorded (letter-only)] {n_first_recorded}/{n_sentences_total} = "
            f"{(n_first_recorded / n_sentences_total) * 100:.4f}%"
        )

    return shared_token_table


def save_shared_tokens_json(shared_table, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(shared_table, f, ensure_ascii=False, indent=2)
    print(f"[Saved] {path}")


def load_shared_table(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    table = {}
    for tid_str, obj in data.items():
        tid = int(tid_str)
        langs = obj.get("langs", {})
        table[tid] = {str(k): int(v) for k, v in langs.items()}
    return table


# ==========================
# 权重分布相似：JS + Cosine
# ==========================
def _normalize_counts_to_prob(counts, keys, eps=1e-12):
    vec = [float(counts.get(k, 0.0)) for k in keys]
    s = sum(vec)
    if s <= 0:
        n = len(keys)
        return [1.0 / n] * n if n > 0 else []
    vec = [v + eps for v in vec]
    s2 = sum(vec)
    return [v / s2 for v in vec]


def js_divergence(p, q, eps=1e-12):
    m = [(pi + qi) * 0.5 for pi, qi in zip(p, q)]

    def kl(a, b):
        out = 0.0
        for ai, bi in zip(a, b):
            ai = max(ai, eps)
            bi = max(bi, eps)
            out += ai * math.log(ai / bi)
        return out

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cosine_similarity(p, q, eps=1e-12):
    dot = sum(pi * qi for pi, qi in zip(p, q))
    np_ = math.sqrt(sum(pi * pi for pi in p))
    nq_ = math.sqrt(sum(qi * qi for qi in q))
    denom = max(np_ * nq_, eps)
    return dot / denom


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return None
    if pct <= 0:
        return sorted_vals[0]
    if pct >= 100:
        return sorted_vals[-1]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def compare_weight_distributions(table_a, table_b, token_ids):
    js_list = []
    cos_list = []

    for tid in token_ids:
        langs_a = table_a.get(tid, {})
        langs_b = table_b.get(tid, {})

        keys = sorted(set(langs_a.keys()) | set(langs_b.keys()))
        if len(keys) < 2:
            continue

        p = _normalize_counts_to_prob(langs_a, keys)
        q = _normalize_counts_to_prob(langs_b, keys)

        js_list.append(js_divergence(p, q))
        cos_list.append(cosine_similarity(p, q))

    js_sorted = sorted(js_list)
    cos_sorted = sorted(cos_list)

    def safe_mean(x):
        return (sum(x) / len(x)) if x else None

    return {
        "n_tokens_compared": len(js_list),
        "js_mean": safe_mean(js_list),
        "js_median": percentile(js_sorted, 50),
        "js_p25": percentile(js_sorted, 25),
        "js_p75": percentile(js_sorted, 75),
        "cos_mean": safe_mean(cos_list),
        "cos_median": percentile(cos_sorted, 50),
        "cos_p25": percentile(cos_sorted, 25),
        "cos_p75": percentile(cos_sorted, 75),
    }


def _fmt(x, nd=6):
    return "" if x is None else f"{x:.{nd}f}"


# ==========================
# 两两比较：集合 + 权重分布
# ==========================
def pairwise_similarity_with_weights(table_paths, output_csv):
    print("\n[Pairwise similarity: set + weight distribution]")

    name_to_table = {}
    for name, path in table_paths.items():
        print(f"  Loading {name}: {path}")
        name_to_table[name] = load_shared_table(path)
        print(f"    #shared_tokens = {len(name_to_table[name])}")

    rows = []
    names = list(name_to_table.keys())

    for name_a, name_b in combinations(names, 2):
        table_a = name_to_table[name_a]
        table_b = name_to_table[name_b]

        tokens_a = set(table_a.keys())
        tokens_b = set(table_b.keys())

        inter = tokens_a & tokens_b
        union = tokens_a | tokens_b

        a_len = len(tokens_a)
        b_len = len(tokens_b)
        inter_len = len(inter)
        union_len = len(union)

        jaccard = inter_len / union_len if union_len else 0.0
        overlap_a = inter_len / a_len if a_len else 0.0
        overlap_b = inter_len / b_len if b_len else 0.0

        wstats = compare_weight_distributions(table_a, table_b, inter)

        print(
            f"  {name_a} vs {name_b}: "
            f"|A|={a_len}, |B|={b_len}, |∩|={inter_len}, "
            f"J={jaccard:.4f}, JS_mean={_fmt(wstats['js_mean'])}, "
            f"Cos_mean={_fmt(wstats['cos_mean'])}"
        )

        rows.append([
            name_a, name_b,
            a_len, b_len,
            inter_len, union_len,
            f"{jaccard:.6f}",
            f"{overlap_a:.6f}",
            f"{overlap_b:.6f}",
            wstats["n_tokens_compared"],
            _fmt(wstats["js_mean"]),
            _fmt(wstats["js_median"]),
            _fmt(wstats["js_p25"]),
            _fmt(wstats["js_p75"]),
            _fmt(wstats["cos_mean"]),
            _fmt(wstats["cos_median"]),
            _fmt(wstats["cos_p25"]),
            _fmt(wstats["cos_p75"]),
        ])

    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "table_a", "table_b",
            "shared_tokens_a", "shared_tokens_b",
            "intersection", "union",
            "jaccard",
            "overlap_a",
            "overlap_b",
            "n_tokens_compared_on_intersection",
            "js_mean", "js_median", "js_p25", "js_p75",
            "cos_mean", "cos_median", "cos_p25", "cos_p75",
        ])
        writer.writerows(rows)

    print(f"\n[Saved] {output_csv}")
    return name_to_table


def save_three_way_common_count(name_to_table, out_path):
    names = list(name_to_table.keys())
    token_sets = [set(name_to_table[n].keys()) for n in names]
    common = set.intersection(*token_sets) if token_sets else set()

    payload = {
        "tables": names,
        "n_common_shared_tokens_all3": len(common),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[3-way common] n_common_shared_tokens_all3 = {len(common)}")
    print(f"[Saved] {out_path}")


# ==========================
# 主流程
# ==========================
def main():
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # 1) Tatoeba：抽样一次 -> shared tokens
    tatoeba_lid_samples = sample_tatoeba_sentences(
        TATOEBA_SENT_PATH, TARGET_TATOEBA_LANGS, SAMPLES_PER_LANG_TATOEBA, SEED_TATOEBA
    )
    tatoeba_shared = build_shared_tokens_from_lid_samples(tatoeba_lid_samples, tokenizer)
    tatoeba_json = os.path.join(OUTPUT_DIR, "qwen2.5_1.5b_shared_tokens_tatoeba_once.json")
    save_shared_tokens_json(tatoeba_shared, tatoeba_json)

    # 2) MC4：抽样一次 -> shared tokens
    mc4_lid_samples = sample_mc4_jsonl(
        MC4_LOCAL_DIR, TARGET_MC4_LANGS, SAMPLES_PER_LANG_MC4, SEED_MC4
    )
    mc4_shared = build_shared_tokens_from_lid_samples(mc4_lid_samples, tokenizer)
    mc4_json = os.path.join(OUTPUT_DIR, "qwen2.5_1.5b_shared_tokens_mc4_once.json")
    save_shared_tokens_json(mc4_shared, mc4_json)

    # 3) Pairwise compare: Flores + Tatoeba + MC4
    table_paths = {
        "flores": FLORES_SHARED_JSON,
        "tatoeba": tatoeba_json,
        "mc4": mc4_json,
    }

    out_csv = os.path.join(OUTPUT_DIR, "qwen2.5_shared_tokens_similarity_flores_tatoeba_mc4.csv")
    name_to_table = pairwise_similarity_with_weights(table_paths, out_csv)

    # 4) 三者共有 shared token 数目
    out_common = os.path.join(OUTPUT_DIR, "qwen2.5_shared_tokens_common_all3.json")
    save_three_way_common_count(name_to_table, out_common)


if __name__ == "__main__":
    main()
