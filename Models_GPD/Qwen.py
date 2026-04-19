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
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from datasets import load_from_disk
import string


# ==========================
# 配置区
# ==========================
MODEL_NAME = "Qwen/Qwen2.5-1.5B"   # Qwen 模型

# ====== 本地 Flores 路径（按你现在的目录） ======
FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"      # 你保存的 dev split
# ==============================================

SAMPLES_PER_RUN = 100             # 每轮抽样数量（包含 unknown/symbol 等）
NUM_RUNS = 5                      # 总共重复次数
SIGMA = 0.00000001                     # 高斯噪声标准差（激活噪声强度）
OUTPUT_DIR = "/ACL_exp/Models_GPD/results/Qwen"
GPD_CSV_PATH = os.path.join(OUTPUT_DIR, "GPD.csv")
SEED_BASE = 42                    # 随机种子基数

# ====== HuggingFace 语种识别模型（XLM-V LID） ======
LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"

# ====== Shared Token 表路径（Qwen 专用，需你自己预先生成）=======
SHARED_TOKENS_PATH = "/ACL_exp/Models_GPD/sharedTokens/qwen2.5_1.5b_shared_tokens_latn.json"
# ======================================================


# ==========================
# 工具函数：激活函数 + 噪声
# ==========================
class NoisyGELU(nn.GELU):
    """
    y = GELU(x) + N(0, sigma^2)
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
    用于替换类似 Qwen2MLP 中的 self.act_fn（可能是 silu / swiglu / gelu 等）
    fn: 原始激活函数（callable）
    返回：包装后的 noisy 版本：fn(x) + N(0, sigma^2)
    """
    def noisy_fn(x):
        out = fn(x)
        if sigma > 0:
            noise = torch.randn_like(out) * sigma
            out = out + noise
        return out
    return noisy_fn


def add_noise_to_all_activations(module: nn.Module, sigma: float):
    """
    递归遍历整个模型，做两件事：

    1）把所有 nn.GELU / nn.SiLU 模块替换成对应的 NoisyGELU / NoisySiLU；
    2）如果某个子模块有 .act_fn 属性且是“函数式激活”，
       则把 act_fn 替换成 noisy 版本（支持 swiglu/silu/gelu 等）。

    其它所有结构（权重、Linear、LayerNorm、Attention、输入输出等）全部保持不变。
    """
    # 先递归子模块
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GELU):
            noisy = NoisyGELU(sigma=sigma, approximate=child.approximate)
            setattr(module, name, noisy)
        elif isinstance(child, nn.SiLU):
            noisy = NoisySiLU(sigma=sigma)
            setattr(module, name, noisy)
        else:
            add_noise_to_all_activations(child, sigma)

    # 再处理 .act_fn 函数式激活（例如 Qwen2MLP.act_fn）
    act_fn = getattr(module, "act_fn", None)
    if callable(act_fn) and not isinstance(act_fn, nn.Module):
        if not getattr(module, "_noisy_act_wrapped", False):
            module.act_fn = make_noisy_function(act_fn, sigma)
            module._noisy_act_wrapped = True


# ==========================
# Sanity check: 检查激活噪声是否生效
# ==========================
def sanity_check_activation_noise(model, tokenizer, device):
    """
    固定一句话，前向两次检查 logits 是否有差异。
    用于确认：add_noise_to_all_activations 是否真正生效。
    """
    model.eval()
    text = "Hello world, this is a sanity check for Qwen."

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        out1 = model(**inputs)
        out2 = model(**inputs)

    logits1 = out1.logits
    logits2 = out2.logits

    allclose = torch.allclose(logits1, logits2)
    max_diff = (logits1 - logits2).abs().max().item()
    has_nan1 = torch.isnan(logits1).any().item()
    has_nan2 = torch.isnan(logits2).any().item()

    print("=== Sanity check: activation noise (Qwen) ===")
    print(f"logits allclose: {allclose}")
    print(f"max abs diff: {max_diff}")
    print(f"any nan in logits1: {has_nan1}")
    print(f"any nan in logits2: {has_nan2}")


# ==========================
# 新增：加载 shared_token.json
# ==========================
def load_shared_token_probs(path: str):
    """
    读取 shared_token.json，结构类似：
    {
      "221107": {"langs": {"English": 2, "Polish": 2, ...}},
      "73":     {"langs": {...}},
      ...
    }

    返回：
    {
      "221107": {"English": p1, "Polish": p2, ...},   # 按频次归一化后的概率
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
# 符号 / 数字 检测
# ==========================
SPECIAL_SYMBOLS = set(
    "!?,.;:()[]{}<>/\\|@#$%^&*+-_=~'\""
    "，。？！；：（）【】、《》「」『』、…1234567890"
)


def is_symbol_or_digit_only(text: str) -> bool:
    """
    如果输出只包含“标点 / 符号 / 数字”，则认为是“符号类”：
    - 标点：.,?!、各种中英文标点
    - 数字：0-9 以及其他 Unicode 数字
    - 一些常见符号：@#$%^&* 等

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

        # 通用的 Unicode 类别判断：P* = 标点, S* = 符号
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            continue

        # 出现了不是符号/数字的字符 → 不是“符号类”
        return False

    return True


# ==========================
# 工具函数：XLM-V 语言识别
# ==========================
def load_lid_model(model_name: str):
    """
    加载 HuggingFace 上的语言识别模型（序列分类），返回：
    - tokenizer
    - model
    - id2label 映射（类别 id -> 语言标签，如 'English', 'Chinese', ...）
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    id2label = model.config.id2label
    return tokenizer, model, id2label


def _is_short_latin_fragment(text: str, max_len: int = 2) -> bool:
    """
    只把长度很短、且全部由 ASCII 拉丁字母 (A-Z / a-z) 构成的 token
    视为“短拉丁片段”。带有 æ/ø/å 等扩展拉丁字母的 token 不会被屏蔽。
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False

    # 一旦出现非 ASCII 字母（例如 æ, ø, å 等），就不触发“短拉丁片段”规则
    if any(ch not in string.ascii_letters for ch in letters):
        return False

    # 纯 ASCII 字母，且长度小于等于阈值
    return len(letters) <= max_len


def detect_language(text: str, lid_tokenizer, lid_model, id2label, device):
    """
    使用 XLM-V 语言识别模型，返回 (lang_label, prob)。

    规则：
    1）如果是长度 <=2 的“纯拉丁字母片段”，标记为 'unknown'。
    2）如果 LID 输出的 top1 与 top2 的概率差 < 0.01，也标记为 'unknown'。
    """
    text = (text or "").strip()
    if not text:
        return "unknown", 0.0

    # 规则 1：短拉丁字母片段 → unknown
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

        probs = torch.softmax(logits, dim=-1)[0]  # [num_labels]

        # 取 top2，用于判断模型是否真的有“偏好”
        topk = torch.topk(probs, k=min(2, probs.shape[-1]))
        top_indices = topk.indices.tolist()
        top_values = topk.values.tolist()

        top1_idx = top_indices[0]
        top1_prob = float(top_values[0])
        top1_label = id2label[top1_idx]

        if len(top_indices) > 1:
            top2_prob = float(top_values[1])
            # 规则 2：top1 - top2 < 0.01，则认为不确定 → unknown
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
    """
    计算两个概率分布之间的 cosine similarity。
    p, q: dict[str -> float]
    """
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
# 主逻辑
# ==========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -------- 0. 加载 XLM-V 语言识别模型（放在 CPU 上）--------
    print("Loading HF language identification model (XLM-V) ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_device = torch.device("cpu")
    lid_model.to(lid_device)

    # -------- 0.5 加载 shared_token 表 ----------
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_PATH)

    # -------- 1. 加载 tokenizer & Qwen 模型 --------
    print("Loading tokenizer and Qwen model ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # 有些 Qwen 没有 pad_token，直接用 eos 顶上
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 为了在大噪声下尽量避免 NaN，这里强制使用 float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
    )

    # ✅ 给所有激活函数加噪（GELU / SiLU / act_fn 里的 swiglu 等）
    print(f"Adding noise (sigma={SIGMA}) to all activation functions ...")
    add_noise_to_all_activations(model, SIGMA)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    # === Sanity check ===
    sanity_check_activation_noise(model, tokenizer, device)

    # -------- 2. 从本地加载 Flores 数据集 --------
    print("Loading Flores dataset from local disk ...")
    ds_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    ds = load_from_disk(ds_path)

    # 找出所有 sentence_* 列
    sentence_columns = [c for c in ds.column_names if c.startswith("sentence_")]
    if not sentence_columns:
        raise RuntimeError("No 'sentence_*' columns found in FLORES local dataset!")

    print(f"Found {len(sentence_columns)} sentence columns (languages).")

    run_distributions = []  # 保存每轮的语言输出分布（概率），包括 'unknown' / 'symbol' / 各具体语言

    # -------- 3. 重复 NUM_RUNS 次实验 --------
    for run_idx in range(1, NUM_RUNS + 1):
        print(f"\n=== Run {run_idx}/{NUM_RUNS} ===")
        run_seed = SEED_BASE + run_idx
        random.seed(run_seed)

        # 随机打乱数据集
        ds_shuffled = ds.shuffle(seed=run_seed)

        # JSONL 输出路径
        jsonl_path = os.path.join(OUTPUT_DIR, f"run{run_idx}.jsonl")
        lang_counter = Counter()

        with open(jsonl_path, "w", encoding="utf-8") as f_out:
            for i in range(SAMPLES_PER_RUN):
                example = ds_shuffled[i]

                # 随机选择一个语言列作为输入
                lang_col = random.choice(sentence_columns)
                input_lang = lang_col.replace("sentence_", "")
                input_text = example[lang_col]

                # 编码 & 推理，限制最多生成 1 个 token
                inputs = tokenizer(
                    input_text,
                    return_tensors="pt",
                    truncation=True,
                ).to(device)

                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                # 只取新生成的 token 的 id（用于 shared_token 与单 token LID）
                input_len = inputs["input_ids"].shape[1]
                gen_ids = output_ids[0, input_len:]  # 只包含新生成的部分

                if gen_ids.numel() == 0:
                    # 没生成新 token，跳过
                    continue

                pred_token_id = int(gen_ids[0].item())

                # 整段新生成文本（仅记录用，不参与统计规则）
                output_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

                # 单独把这个 token 解码出来，作为 LID 的对象
                pred_token_text = tokenizer.decode(
                    [pred_token_id],
                    skip_special_tokens=True
                ).strip()

                if not pred_token_text:
                    # 解码为空，跳过
                    continue

                token_id_str = str(pred_token_id)
                shared_info = shared_token_probs.get(token_id_str, None)

                if shared_info is not None:
                    # ====== 情况 1：预测 token 在 shared_token 表中 ======
                    # 按频次归一化后的概率给各语言增加 fractional 计数
                    for lang_name, weight in shared_info.items():
                        lang_counter[lang_name] += weight
                    pred_lang = "shared_token"   # meta 标签
                    pred_prob = 1.0
                else:
                    # ====== 情况 2：不在 shared_token 表中 ======
                    # 先判断是否为“符号/数字类” token
                    if is_symbol_or_digit_only(pred_token_text):
                        pred_lang = "symbol"
                        pred_prob = 0.0
                        lang_counter[pred_lang] += 1.0
                    else:
                        # 正常走 XLM-V LID 流程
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
                    "index": i,
                    "input_lang_field": input_lang,
                    "input_text": input_text,
                    "output_text": output_text,                 # 整段新文本
                    "predicted_token_id": pred_token_id,
                    "predicted_token_text": pred_token_text,    # 做 LID / shared 的 token
                    "pred_language": pred_lang,                 # 可能是具体语言 / 'unknown' / 'symbol' / 'shared_token'
                    "pred_probability": pred_prob,
                }

                # 如果是 shared token，额外记录共享语言分布，方便之后分析
                if shared_info is not None:
                    record["shared_langs"] = shared_info

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (i + 1) % 50 == 0:
                    print(f"  processed {i+1}/{SAMPLES_PER_RUN} samples ...")

        # 该轮的语言分布（归一化为概率）
        dist = normalize_counter(lang_counter)
        run_distributions.append(dist)
        print(
            f"Run {run_idx} finished, distinct predicted languages "
            f"(including 'unknown'/'symbol'): {len(dist)}"
        )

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

    # -------- 5. 把结果保存到 GPD.csv --------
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
