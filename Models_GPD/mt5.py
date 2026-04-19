import os
import json
import math
import random
import unicodedata
from collections import Counter

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
)
from datasets import load_from_disk
import string


# ==========================
# 配置区
# ==========================
MODEL_NAME = "google/mt5-large"   # ✅ mT5-Base 模型

# ====== 本地 Flores 路径（按你现在的目录） ======
FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"  # 你保存的 dev split
# ==============================================

SAMPLES_PER_RUN = 100               # 每轮“样本总数”（包含 unknown）
NUM_RUNS = 5                        # 总共重复次数
SIGMA = 0.000001                        # 高斯噪声标准差（和 Qwen / XLMR 实验保持一致）
OUTPUT_DIR = "/ACL_exp/Models_GPD/results/mT5-B"  # ✅ 输出目录（你可以再改）
GPD_CSV_PATH = os.path.join(OUTPUT_DIR, "GPD.csv")
SEED_BASE = 42                      # 随机种子基数

# ====== HuggingFace 语种识别模型（XLM-V LID） ======
LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"
# ====================================================

# ====== Shared Token 表路径（注意：目前仍是 XLM-R 的 shared 表）======
SHARED_TOKENS_PATH = "/ACL_exp/Models_GPD/sharedTokens/mt5_base_shared_tokens_latn.json"
# ======================================================


# ==========================
# 工具函数：激活函数 + 噪声（新版，对齐 XLM-R 版）
# ==========================
class NoisyGELU(nn.GELU):
    """
    y = GELU(x) + N(0, sigma^2)
    对于显式 nn.GELU 模块使用。
    """
    def __init__(self, sigma: float, approximate: str = "none"):
        super().__init__(approximate=approximate)
        self.sigma = sigma

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = super().forward(input)
        if self.sigma > 0:
            noise = torch.randn_like(out) * self.sigma
            out = out + noise
        return out


class NoisySiLU(nn.SiLU):
    """
    y = SiLU(x) + N(0, sigma^2)
    主要用于兼容其他可能使用 SiLU 的模型。
    """
    def __init__(self, sigma: float):
        super().__init__()
        self.sigma = sigma

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = super().forward(input)
        if self.sigma > 0:
            noise = torch.randn_like(out) * self.sigma
            out = out + noise
        return out


def make_noisy_function(fn, sigma: float):
    """
    用于替换类似 DenseReluDense.act / act_fn 这种“函数式激活”：
    noisy(x) = fn(x) + N(0, sigma^2)
    """
    def noisy_fn(x):
        out = fn(x)
        if sigma > 0:
            noise = torch.randn_like(out) * sigma
            out = out + noise
        return out
    return noisy_fn


def _wrap_activation_module_with_noise(act_module: nn.Module, sigma: float):
    """
    给激活模块（如 GELUActivation、nn.GELU、nn.SiLU 等）打 monkey patch：
    在 forward 结果后加噪声。
    """
    if getattr(act_module, "_noisy_wrapped", False):
        return

    orig_forward = act_module.forward

    def noisy_forward(x, _orig=orig_forward, _sigma=sigma):
        out = _orig(x)
        if _sigma > 0:
            noise = torch.randn_like(out) * _sigma
            out = out + noise
        return out

    act_module.forward = noisy_forward
    act_module._noisy_wrapped = True


def add_noise_to_all_activations(module: nn.Module, sigma: float):
    """
    递归遍历整个模型：
    1）先对所有子模块递归调用本函数；
    2）对所有名字里带 act / act_fn / activation / activation_fn 的属性：
       - 如果是函数 → 替换成 noisy 函数；
       - 如果是 nn.Module → monkey patch forward；
    3）兜底：凡是子模块的类名里含 'GELU' / 'SiLU' / 'Activation' 的，也做 monkey patch。

    这样能覆盖：
    - mT5 里 FFN 的 DenseReluDense.act
    - 其它使用 GELUActivation / SiLU 等模块的地方
    """

    # 1) 先递归子模块
    for child in module.children():
        add_noise_to_all_activations(child, sigma)

    # 2) 处理模块上的激活属性
    for attr_name in dir(module):
        # 既处理 mT5 的 `.act`，也兼容其它命名方式
        if not (
            attr_name == "act"
            or attr_name.endswith("act_fn")
            or attr_name.endswith("activation")
            or attr_name.endswith("activation_fn")
        ):
            continue

        act = getattr(module, attr_name, None)
        if act is None:
            continue

        flag_name = f"_noisy_wrapped_{attr_name}"

        # 函数式激活（ACT2FN[...] 的结果）
        if callable(act) and not isinstance(act, nn.Module):
            if not getattr(module, flag_name, False):
                setattr(module, attr_name, make_noisy_function(act, sigma))
                setattr(module, flag_name, True)

        # 模块式激活
        elif isinstance(act, nn.Module):
            _wrap_activation_module_with_noise(act, sigma)
            setattr(module, flag_name, True)

    # 3) 兜底：对某些直接作为子模块出现的激活层（类名里带 GELU / SiLU / Activation）
    for name, child in list(module.named_children()):
        cls_name = child.__class__.__name__
        if any(key in cls_name for key in ["GELU", "SiLU", "Activation"]):
            _wrap_activation_module_with_noise(child, sigma)


# ==========================
# Sanity check: 检查激活噪声是否生效（mT5）
# ==========================
def sanity_check_activation_noise(model, tokenizer, device):
    """
    固定一句话 + 固定 decoder 起始 token，前向两次，检查 logits 是否有差异。
    这里直接走 mT5 的 encoder+decoder forward，而不是 generate。
    """
    model.eval()
    text = "Hello world, this is a sanity check sentence."

    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # decoder 起始 token（T5/mT5 通常是 pad_token）
    start_id = model.config.decoder_start_token_id
    decoder_input_ids = torch.tensor([[start_id]], device=device)

    with torch.no_grad():
        out1 = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
        )
        out2 = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
        )

    # 只看 decoder 最后一个位置的 logits
    logits1 = out1.logits[0, -1]
    logits2 = out2.logits[0, -1]

    allclose = torch.allclose(logits1, logits2)
    max_diff = (logits1 - logits2).abs().max().item()

    print("=== Sanity check: activation noise (mT5) ===")
    print(f"logits allclose: {allclose}")
    print(f"max abs diff: {max_diff:.6f}")
    print("any nan in logits1:", torch.isnan(logits1).any().item())
    print("any nan in logits2:", torch.isnan(logits2).any().item())


# ==========================
# 新增：加载 shared_token.json（对齐 XLM-R 版）
# ==========================
def load_shared_token_probs(path: str):
    """
    读取 shared_token.json，结构类似：
    {
      "221107": {"langs": {"Polish": 2, "Italian": 2, ...}},
      "73":     {"langs": {...}},
      ...
    }

    返回：
    {
      "221107": {"Polish": p1, "Italian": p2, ...},   # 按频次归一化后的概率
      "73":     {...},
      ...
    }
    """
    if not os.path.exists(path):
        print(f"[WARN] Shared token file not found: {path}, skip shared-token logic.")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    shared_probs = {}
    for tok_id_str, info in raw.items():
        langs = info.get("langs", {})
        total = sum(langs.values())
        if total <= 0:
            continue
        probs = {lang: cnt / total for lang, cnt in langs.items()}
        shared_probs[tok_id_str] = probs

    print(f"Loaded shared token table for {len(shared_probs)} tokens from {path}")
    return shared_probs


# ==========================
# 符号 / 数字 检测（对齐 XLM-R 版）
# ==========================
SPECIAL_SYMBOLS = set(
    "،!?,.;:()[]{}<>/\\|@#$%^&*+-_=~'\""
    "，。？！；：（）【】、《》「」『』、…1234567890"
)


def is_symbol_or_digit_only(text: str) -> bool:
    """
    如果输出只包含“标点 / 符号 / 数字”，则认为是“符号类”：symbol
    返回 True 则在统计中标记为 'symbol'，而不是 'unknown'。
    """
    t = (text or "").strip()
    if not t:
        return False

    for ch in t:
        # 数字
        if ch.isdigit():
            continue

        # 已知的符号集合
        if ch in SPECIAL_SYMBOLS:
            continue

        # 通用 Unicode 类别判断：P* = 标点, S* = 符号
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            continue

        # 出现了不是符号/数字的字符 → 不是“符号类”
        return False

    return True


# ==========================
# 工具函数：XLM-V 语言识别（对齐 XLM-R 版参数）
# ==========================
def load_lid_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    id2label = model.config.id2label
    return tokenizer, model, id2label


def _is_short_latin_fragment(text: str, max_len: int = 2) -> bool:
    """
    只把长度很短、且全部由 ASCII 拉丁字母 (A-Z / a-z) 构成的 token
    视为“短拉丁片段”。
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False

    # 出现非 ASCII 字母（æ/ø/å 等）就不触发
    if any(ch not in string.ascii_letters for ch in letters):
        return False

    return len(letters) <= max_len


def detect_language(text: str, lid_tokenizer, lid_model, id2label, device):
    """
    使用 XLM-V 语言识别模型，返回 (lang_label, prob)。

    规则（对齐 XLM-R 版）：
    1）长度 <=2 的“纯拉丁字母片段” → 'unknown'
    2）若 LID 输出 top1 与 top2 的概率差 < 0.01 → 'unknown'
    """
    text = (text or "").strip()
    if not text:
        return "unknown", 0.0

    # 规则 1：短拉丁片段
    if _is_short_latin_fragment(text, max_len=2):
        return "unknown", 0.0

    try:
        inputs = lid_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = lid_model(**inputs).logits  # [1, num_labels]

        probs = torch.softmax(logits, dim=-1)[0]
        topk = torch.topk(probs, k=min(2, probs.shape[-1]))
        top_indices = topk.indices.tolist()
        top_values = topk.values.tolist()

        top1_idx = top_indices[0]
        top1_prob = float(top_values[0])
        top1_label = id2label[top1_idx]

        if len(top_indices) > 1:
            top2_prob = float(top_values[1])
            # 规则 2：top1 - top2 < 0.01 → unknown
            if top1_prob - top2_prob < 0.01:
                return "unknown", top1_prob

        return top1_label, top1_prob
    except Exception:
        return "unknown", 0.0


# ==========================
# 工具函数：分布计算与相似度
# ==========================
def normalize_counter(counter: Counter):
    total = sum(counter.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in counter.items()}


def cosine_similarity(p: dict, q: dict, all_keys=None) -> float:
    if all_keys is None:
        all_keys = set(p.keys()) | set(q.keys())
    v1, v2 = [], []
    for k in all_keys:
        v1.append(p.get(k, 0.0))
        v2.append(q.get(k, 0.0))

    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


# ==========================
# 主逻辑：mT5 + 生成一个 token 的实验
# ==========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -------- 0. 加载语言识别模型（放在 CPU 上）--------
    print("Loading HF language identification model (XLM-V) ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_device = torch.device("cpu")
    lid_model.to(lid_device)

    # -------- 0.5 加载 shared_token 表 ----------
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_PATH)

    # -------- 1. 加载 tokenizer & mT5 模型 --------
    print("Loading tokenizer and mT5 Seq2Seq model ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    # ✅ 给所有激活函数加噪
    print(f"Adding noise (sigma={SIGMA}) to all activation functions ...")
    add_noise_to_all_activations(model, SIGMA)

    # 把模型放到设备上，并做一次 sanity check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    sanity_check_activation_noise(model, tokenizer, device)

    # -------- 2. 从本地加载 Flores 数据集 --------
    print("Loading Flores dataset from local disk ...")
    ds_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    ds = load_from_disk(ds_path)

    sentence_columns = [c for c in ds.column_names if c.startswith("sentence_")]
    if not sentence_columns:
        raise RuntimeError("No 'sentence_*' columns found in FLORES local dataset!")

    print(f"Found {len(sentence_columns)} sentence columns (languages).")

    run_distributions = []  # 每轮的语言输出分布（包括 'unknown' / 'symbol' / 具体语言）

    # -------- 3. 重复 NUM_RUNS 次实验 --------
    for run_idx in range(1, NUM_RUNS + 1):
        print(f"\n=== Run {run_idx}/{NUM_RUNS} ===")
        run_seed = SEED_BASE + run_idx
        random.seed(run_seed)

        # 随机打乱数据集
        ds_shuffled = ds.shuffle(seed=run_seed)

        jsonl_path = os.path.join(OUTPUT_DIR, f"run{run_idx}.jsonl")
        lang_counter = Counter()

        with open(jsonl_path, "w", encoding="utf-8") as f_out:
            sample_index = 0        # 本轮中“记录的样本数”（包含 unknown）
            idx_in_dataset = 0      # 打乱后数据集中的索引

            while sample_index < SAMPLES_PER_RUN and idx_in_dataset < len(ds_shuffled):
                example = ds_shuffled[idx_in_dataset]
                idx_in_dataset += 1

                # 随机选一个语言列作为输入
                lang_col = random.choice(sentence_columns)
                input_lang = lang_col.replace("sentence_", "")
                input_text = example[lang_col]

                if not isinstance(input_text, str) or not input_text.strip():
                    continue

                # 编码输入
                inputs = tokenizer(
                    input_text,
                    return_tensors="pt",
                    truncation=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                # -------- mT5 生成：生成 2 个新 token --------
                with torch.no_grad():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=20,   # 生成 2 个 token
                        do_sample=False,    # greedy
                        num_beams=1,
                    )

                gen_seq = generated_ids[0]  # (L_out,)

                # 至少要有 [pad, tok1, tok2] 三个位置
                if gen_seq.size(0) <= 2:
                    # 没有足够的生成内容，跳过
                    continue

                # 第 0 位是 decoder_start_token（pad），
                # 第 1 位通常是 <extra_id_0>，
                # 我们取第 2 位作为“第一个有意义的生成 token”
                pred_token_id = int(gen_seq[2].item())

                # 整个输出句子（仅作为上下文记录，不参与分布统计）
                full_output_text = tokenizer.decode(
                    gen_seq,
                    skip_special_tokens=True
                ).strip()

                # 只对“第 2 个生成 token”做语言识别 / shared 分配
                pred_token_text = tokenizer.decode(
                    [pred_token_id],
                    skip_special_tokens=True
                ).strip()

                if not pred_token_text:
                    # 例如生成的是 pad/eos，解码为空，跳过
                    continue

                token_id_str = str(pred_token_id)
                shared_info = shared_token_probs.get(token_id_str, None)

                if shared_info is not None:
                    # ====== 情况 1：预测 token 在 shared_token 表中 ======
                    # 按频次归一化后的概率给各语言增加 fractional 计数
                    for lang_code, weight in shared_info.items():
                        lang_counter[lang_code] += weight
                    pred_lang = "shared_token"   # 记录用的 meta 标签，不参与计数
                    pred_prob = 1.0
                else:
                    # ====== 情况 2：不在 shared_token 表中 ======
                    # 先判断是否为“符号/数字类” token
                    if is_symbol_or_digit_only(pred_token_text):
                        pred_lang = "symbol"
                        pred_prob = 0.0
                        lang_counter[pred_lang] += 1.0
                    else:
                        # 正常走 LID 流程
                        pred_lang, pred_prob = detect_language(
                            pred_token_text,
                            lid_tokenizer=lid_tokenizer,
                            lid_model=lid_model,
                            id2label=lid_id2label,
                            device=lid_device,
                        )
                        lang_counter[pred_lang] += 1.0

                record = {
                    "run": run_idx,
                    "index": sample_index,
                    "dataset_index": idx_in_dataset - 1,
                    "input_lang_field": input_lang,
                    "input_text": input_text,
                    "output_text": full_output_text,
                    "predicted_token_id": pred_token_id,
                    "predicted_token_text": pred_token_text,
                    "pred_language": pred_lang,         # 对于 shared_token 是 'shared_token'
                    "pred_probability": pred_prob,
                }

                if shared_info is not None:
                    record["shared_langs"] = shared_info

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                sample_index += 1
                if sample_index % 50 == 0 or sample_index == SAMPLES_PER_RUN:
                    print(f"  collected {sample_index}/{SAMPLES_PER_RUN} samples ...")

            if sample_index < SAMPLES_PER_RUN:
                print(
                    f"Warning: only collected {sample_index} decodable samples "
                    f"in run {run_idx} (including 'unknown')."
                )

        # 该轮的语言分布（归一化为概率，包含 'unknown' / 'symbol' 以及各具体语言）
        dist = normalize_counter(lang_counter)
        run_distributions.append(dist)
        print(f"Run {run_idx} finished, distinct predicted languages (including 'unknown'/'symbol'): {len(dist)}")

    # -------- 4. 计算平均输出分布 & 每轮与平均分布的相似度 --------
    print("\nComputing average distribution and similarities ...")
    all_langs = set()
    for dist in run_distributions:
        all_langs.update(dist.keys())

    # 平均分布
    avg_dist = {
        lang: sum(d.get(lang, 0.0) for d in run_distributions) / len(run_distributions)
        for lang in all_langs
    }

    # 每轮与平均分布的 cosine similarity
    similarities = []
    for idx, dist in enumerate(run_distributions, start=1):
        sim = cosine_similarity(dist, avg_dist, all_keys=all_langs)
        similarities.append((idx, sim))

    # -------- 5. 保存到 GPD.csv --------
    print(f"Saving GPD results to {GPD_CSV_PATH} ...")
    with open(GPD_CSV_PATH, "w", encoding="utf-8") as f_csv:
        # 第一部分：语言平均分布
        f_csv.write("type,name,value\n")
        for lang, prob in sorted(avg_dist.items(), key=lambda x: -x[1]):
            f_csv.write(f"language_prob,{lang},{prob}\n")

        # 第二部分：每轮与平均分布的相似度
        for run_idx, sim in similarities:
            f_csv.write(f"run_similarity,run{run_idx},{sim}\n")

    print("Done.")


if __name__ == "__main__":
    main()
