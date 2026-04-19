# import os
# import json
# import math
# import random
# import unicodedata
# from collections import Counter

# import torch
# import torch.nn as nn
# from transformers import (
#     AutoTokenizer,
#     AutoModelForCausalLM,
#     AutoModelForSequenceClassification,
# )
# from datasets import load_from_disk
# import string


# # ==========================
# # 配置区
# # ==========================
# MODEL_NAME = "meta-llama/Llama-3.2-3B"   # Llama 3.2 3B base 模型

# # ====== 本地 Flores 路径（按你现在的目录） ======
# FLORES_DIR = "/ACL_exp/data/flores"
# FLORES_SPLIT = "flores_all_dev"         # 你保存的 dev split
# # ==============================================

# SAMPLES_PER_RUN = 500                   # 每轮抽取的样本数（包括 unknown）
# NUM_RUNS = 5                            # 总共重复次数
# SIGMA = 1000                            # 高斯噪声标准差
# OUTPUT_DIR = "/ACL_exp/Models_GPD/results/llama"  # 输出目录
# GPD_CSV_PATH = os.path.join(OUTPUT_DIR, "GPD.csv")
# SEED_BASE = 42                          # 随机种子基数

# # ====== HuggingFace 语种识别模型 ======
# # 使用 XLM-V base 上微调的语言识别模型，对短文本表现较好
# LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"
# # ====================================================


# # ==========================
# # 工具函数：激活函数 + 噪声
# # ==========================
# class NoisyGELU(nn.GELU):
#     """
#     y = GELU(x) + N(0, sigma^2)
#     """
#     def __init__(self, sigma: float, approximate: str = "none"):
#         super().__init__(approximate=approximate)
#         self.sigma = sigma

#     def forward(self, input: torch.Tensor) -> torch.Tensor:
#         out = super().forward(input)
#         if self.sigma > 0:
#             noise = torch.randn_like(out) * self.sigma
#             out = out + noise
#         return out


# class NoisySiLU(nn.SiLU):
#     """
#     y = SiLU(x) + N(0, sigma^2)
#     """
#     def __init__(self, sigma: float):
#         super().__init__()
#         self.sigma = sigma

#     def forward(self, input: torch.Tensor) -> torch.Tensor:
#         out = super().forward(input)
#         if self.sigma > 0:
#             noise = torch.randn_like(out) * self.sigma
#             out = out + noise
#         return out


# def make_noisy_function(fn, sigma: float):
#     """
#     用于替换类似 LlamaMLP / Qwen2MLP 中的 self.act_fn（可能是 silu / swiglu / gelu 等）
#     fn: 原始激活函数（callable）
#     返回：包装后的 noisy 版本：fn(x) + N(0, sigma^2)
#     """
#     def noisy_fn(x):
#         out = fn(x)
#         if sigma > 0:
#             noise = torch.randn_like(out) * sigma
#             out = out + noise
#         return out
#     return noisy_fn


# def add_noise_to_all_activations(module: nn.Module, sigma: float):
#     """
#     递归遍历整个模型，做两件事：

#     1）把所有 nn.GELU / nn.SiLU 模块替换成对应的 NoisyGELU / NoisySiLU；
#     2）如果某个子模块有 .act_fn 属性且是“函数式激活”，
#        则把 act_fn 替换成 noisy 版本（支持 swiglu/silu/gelu 等）。

#     其它所有结构（权重、Linear、LayerNorm、Attention、输入输出等）全部保持不变。
#     """
#     # 先递归子模块
#     for name, child in list(module.named_children()):
#         # 情况 1：模块本身是显式的 GELU / SiLU
#         if isinstance(child, nn.GELU):
#             noisy = NoisyGELU(sigma=sigma, approximate=child.approximate)
#             setattr(module, name, noisy)
#         elif isinstance(child, nn.SiLU):
#             noisy = NoisySiLU(sigma=sigma)
#             setattr(module, name, noisy)
#         else:
#             # 递归深入
#             add_noise_to_all_activations(child, sigma)

#     # 情况 2：模块内部通过 .act_fn 字段保存激活函数（比如 LlamaMLP / Qwen2MLP）
#     act_fn = getattr(module, "act_fn", None)
#     # 如果 act_fn 是 nn.Module（子模块），已经在上面通过 named_children 替换了
#     # 只有当 act_fn 是“普通函数式激活”时，才在这里 wrap 成 noisy 函数
#     if callable(act_fn) and not isinstance(act_fn, nn.Module):
#         if not getattr(module, "_noisy_act_wrapped", False):
#             module.act_fn = make_noisy_function(act_fn, sigma)
#             module._noisy_act_wrapped = True


# # ==========================
# # 工具函数：语种识别（基于 XLM-V 语言识别模型）
# # ==========================

# # 新增：常见“纯符号输出”集合
# SPECIAL_SYMBOLS = set(
#     "!?,.;:()[]{}<>/\\|@#$%^&*+-_=~'\""
#     "，。？！；：（）【】、《》「」『』、…"
# )

# def is_symbol_only(text: str) -> bool:
#     """
#     如果输出只包含常见符号（不含字母数字），则认为是纯符号输出。
#     例如：'!'、'??'、'...'、'？！' 等。
#     """
#     t = (text or "").strip()
#     if not t:
#         return False
#     # 只要有一个不是符号，就返回 False
#     return all(ch in SPECIAL_SYMBOLS for ch in t)


# def load_lid_model(model_name: str):
#     """
#     加载 HuggingFace 上的语言识别模型（序列分类），返回：
#     - tokenizer
#     - model
#     - id2label 映射（类别 id -> 语言标签，如 'English', 'Chinese', ...）
#     """
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModelForSequenceClassification.from_pretrained(model_name)
#     model.eval()
#     id2label = model.config.id2label
#     return tokenizer, model, id2label


# def _is_short_latin_fragment(text: str, max_len: int = 3) -> bool:
#     """
#     只把长度很短、且全部由 ASCII 拉丁字母 (A-Z / a-z) 构成的 token
#     视为“短拉丁片段”。带有 æ/ø/å 等扩展拉丁字母的 token 不会被屏蔽。
#     """
#     letters = [ch for ch in text if ch.isalpha()]
#     if not letters:
#         return False

#     # 一旦出现非 ASCII 字母（例如 æ, ø, å 等），就不触发“短拉丁片段”规则
#     if any(ch not in string.ascii_letters for ch in letters):
#         return False

#     # 纯 ASCII 字母，且长度小于等于阈值
#     return len(letters) <= max_len


# def detect_language(text: str, lid_tokenizer, lid_model, id2label, device):
#     """
#     使用 HuggingFace 语言识别模型，返回 (lang_label, prob)。

#     额外加入两条规则：
#     1）如果是长度 <=3 的“纯拉丁字母片段”，标记为 'unknown'。
#     2）如果 LID 输出的 top1 与 top2 的概率差 < 0.2，也标记为 'unknown'。

#     - lang_label: 预测的语言标签字符串，如 'English', 'Chinese'，无法可靠识别则为 'unknown'
#     - prob:       对应的 softmax 概率（float，若为 unknown 则为该 top1 概率或 0.0）
#     """
#     text = (text or "").strip()
#     if not text:
#         # 空输出：直接视为 unknown
#         return "unknown", 0.0

#     # 规则 1：短拉丁字母片段 → unknown
#     if _is_short_latin_fragment(text, max_len=3):
#         return "unknown", 0.0

#     try:
#         inputs = lid_tokenizer(
#             text,
#             return_tensors="pt",
#             truncation=True,
#         )
#         inputs = {k: v.to(device) for k, v in inputs.items()}

#         with torch.no_grad():
#             logits = lid_model(**inputs).logits  # [1, num_labels]

#         probs = torch.softmax(logits, dim=-1)[0]      # [num_labels]

#         # 取 top2，用于判断模型是否真的有“偏好”
#         topk = torch.topk(probs, k=min(2, probs.shape[-1]))
#         top_indices = topk.indices.tolist()
#         top_values = topk.values.tolist()

#         top1_idx = top_indices[0]
#         top1_prob = float(top_values[0])
#         top1_label = id2label[top1_idx]

#         if len(top_indices) > 1:
#             top2_prob = float(top_values[1])
#             # 规则 2：top1 - top2 < 0.2，则认为不确定 → unknown
#             if top1_prob - top2_prob < 0.2:
#                 return "unknown", top1_prob

#         return top1_label, top1_prob
#     except Exception:
#         # 若中间报错，保守返回 unknown
#         return "unknown", 0.0


# # ==========================
# # 工具函数：分布计算与相似度
# # ==========================
# def normalize_counter(counter: Counter):
#     total = sum(counter.values())
#     if total == 0:
#         return {}
#     return {k: v / total for k, v in counter.items()}


# def cosine_similarity(p: dict, q: dict, all_keys=None) -> float:
#     """
#     计算两个概率分布之间的 cosine similarity。
#     p, q: dict[str -> float]
#     """
#     if all_keys is None:
#         all_keys = set(p.keys()) | set(q.keys())
#     v1, v2 = [], []
#     for k in all_keys:
#         v1.append(p.get(k, 0.0))
#         v2.append(q.get(k, 0.0))

#     dot = sum(a * b for a, b in zip(v1, v2))
#     norm1 = math.sqrt(sum(a * a for a in v1))
#     norm2 = math.sqrt(sum(b * b for b in v2))
#     if norm1 == 0 or norm2 == 0:
#         return 0.0
#     return dot / (norm1 * norm2)


# # ==========================
# # 主逻辑
# # ==========================
# def main():
#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     # -------- 0. 加载语言识别模型（放在 CPU 上，避免挤占 Llama 的显存）--------
#     print("Loading HF language identification model (XLM-V) ...")
#     lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
#     lid_device = torch.device("cpu")
#     lid_model.to(lid_device)

#     # -------- 1. 加载 tokenizer & Llama 模型 --------
#     print("Loading tokenizer and Llama model ...")
#     tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
#     # Llama 一般也没有 pad_token，用 eos 顶上没问题
#     if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
#         tokenizer.pad_token_id = tokenizer.eos_token_id

#     model = AutoModelForCausalLM.from_pretrained(
#         MODEL_NAME,
#         torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     )

#     # ✅ 给所有激活函数加噪（GELU / SiLU / act_fn 里的 silu/swiglu 等）
#     print(f"Adding noise (sigma={SIGMA}) to all activation functions ...")
#     add_noise_to_all_activations(model, SIGMA)

#     # -------- 2. 从本地加载 Flores 数据集 --------
#     print("Loading Flores dataset from local disk ...")
#     ds_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
#     ds = load_from_disk(ds_path)

#     # 找出所有 sentence_* 列
#     sentence_columns = [c for c in ds.column_names if c.startswith("sentence_")]
#     if not sentence_columns:
#         raise RuntimeError("No 'sentence_*' columns found in FLORES local dataset!")

#     print(f"Found {len(sentence_columns)} sentence columns (languages).")

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model.to(device)
#     model.eval()

#     run_distributions = []  # 保存每轮的语言输出分布（概率），包括 'unknown'

#     # -------- 3. 重复 NUM_RUNS 次实验 --------
#     for run_idx in range(1, NUM_RUNS + 1):
#         print(f"\n=== Run {run_idx}/{NUM_RUNS} ===")
#         run_seed = SEED_BASE + run_idx
#         random.seed(run_seed)

#         # 随机打乱数据集，然后取前 SAMPLES_PER_RUN 个样本
#         ds_shuffled = ds.shuffle(seed=run_seed)
#         num_samples = min(SAMPLES_PER_RUN, len(ds_shuffled))
#         if num_samples < SAMPLES_PER_RUN:
#             print(
#                 f"Warning: dataset only has {num_samples} samples, "
#                 f"less than SAMPLES_PER_RUN={SAMPLES_PER_RUN}."
#             )

#         # JSONL 输出路径
#         jsonl_path = os.path.join(OUTPUT_DIR, f"run{run_idx}.jsonl")
#         lang_counter = Counter()

#         with open(jsonl_path, "w", encoding="utf-8") as f_out:
#             for sample_index in range(num_samples):
#                 example = ds_shuffled[sample_index]

#                 # 随机选择一个语言列作为输入
#                 lang_col = random.choice(sentence_columns)
#                 input_lang = lang_col.replace("sentence_", "")

#                 # 编码 & 推理，限制最多生成 1 个 token
#                 # （只看下一个 token 的语言倾向）
#                 inputs = tokenizer(
#                     example[lang_col],
#                     return_tensors="pt",
#                     truncation=True,
#                 ).to(device)

#                 with torch.no_grad():
#                     output_ids = model.generate(
#                         **inputs,
#                         max_new_tokens=1,
#                         do_sample=False,
#                         pad_token_id=tokenizer.pad_token_id,
#                         eos_token_id=tokenizer.eos_token_id,
#                     )

#                 # 只取新生成的 token 对应的文本
#                 input_len = inputs["input_ids"].shape[1]
#                 gen_ids = output_ids[0, input_len:]
#                 output_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

#                 # ========= 新增 filter 规则 =========
#                 # 如果输出是纯符号（如 !, ?, ..., ？！ 等），直接标记为 unknown
#                 if is_symbol_only(output_text):
#                     pred_lang, pred_prob = "unknown", 0.0
#                 else:
#                     # 使用 HF 语言识别模型检测输出语言（含短拉丁片段 & top1-top2 < 0.2 规则）
#                     pred_lang, pred_prob = detect_language(
#                         output_text,
#                         lid_tokenizer=lid_tokenizer,
#                         lid_model=lid_model,
#                         id2label=lid_id2label,
#                         device=lid_device,
#                     )
#                 # ====================================

#                 # 所有样本（包含 unknown）都计入统计
#                 lang_counter[pred_lang] += 1

#                 record = {
#                     "run": run_idx,
#                     "index": sample_index,           # 本轮中的样本索引（0~num_samples-1）
#                     "dataset_index": sample_index,   # 在 shuffle 后数据集里的索引
#                     "input_lang_field": input_lang,
#                     "output_text": output_text,
#                     "pred_language": pred_lang,      # HF LID 预测结果（如 'English'）
#                     "pred_probability": pred_prob,   # softmax 概率（或 top1 概率）
#                 }
#                 f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

#                 if (sample_index + 1) % 50 == 0 or (sample_index + 1) == num_samples:
#                     print(f"  processed {sample_index + 1}/{num_samples} samples ...")

#         # 该轮的语言分布（归一化为概率）
#         dist = normalize_counter(lang_counter)
#         run_distributions.append(dist)
#         print(
#             f"Run {run_idx} finished, distinct predicted languages "
#             f"(including 'unknown'): {len(dist)}"
#         )

#     # -------- 4. 计算平均输出分布 & 每轮与平均分布的相似度 --------
#     print("\nComputing average distribution and similarities ...")
#     all_langs = set()
#     for dist in run_distributions:
#         all_langs.update(dist.keys())

#     # 平均分布
#     avg_dist = {
#         lang: sum(d.get(lang, 0.0) for d in run_distributions) / len(run_distributions)
#         for lang in all_langs
#     }

#     # 每轮与平均分布的 cosine similarity
#     similarities = []
#     for idx, dist in enumerate(run_distributions, start=1):
#         sim = cosine_similarity(dist, avg_dist, all_keys=all_langs)
#         similarities.append((idx, sim))

#     # -------- 5. 把结果保存到 GPD.csv --------
#     print(f"Saving GPD results to {GPD_CSV_PATH} ...")
#     with open(GPD_CSV_PATH, "w", encoding="utf-8") as f_csv:
#         # 第一部分：语言平均分布
#         f_csv.write("type,name,value\n")
#         for lang, prob in sorted(avg_dist.items(), key=lambda x: -x[1]):
#             f_csv.write(f"language_prob,{lang},{prob}\n")

#         # 第二部分：每轮与平均分布的相似度
#         for run_idx, sim in similarities:
#             f_csv.write(f"run_similarity,run{run_idx},{sim}\n")

#     print("Done.")


# if __name__ == "__main__":
#     main()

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
MODEL_NAME = "meta-llama/Llama-3.2-3B"   # Llama 3.2 3B base 模型

# ====== 本地 Flores 路径（按你现在的目录） ======
FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"         # 你保存的 dev split
# ==============================================

SAMPLES_PER_RUN = 500                   # 每轮抽取的样本数（包括 unknown）
NUM_RUNS = 5                            # 总共重复次数
SIGMA = 1000                            # 高斯噪声标准差
OUTPUT_DIR = "/ACL_exp/Models_GPD/results/llama"  # 输出目录
GPD_CSV_PATH = os.path.join(OUTPUT_DIR, "GPD.csv")
SEED_BASE = 42                          # 随机种子基数

# ====== HuggingFace 语种识别模型 ======
LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"
# ====================================================

# ====== Shared Token 表路径（请根据你的实际路径修改）=======
SHARED_TOKENS_PATH = "/ACL_exp/Models_GPD/llama_3.2_3b_shared_tokens_latn.json"
# ======================================================


# ==========================
# 工具函数：激活函数 + 噪声（和 XLM-R 脚本保持同一种写法）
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
    用于替换类似 LlamaMLP 中的 self.act_fn（可能是 silu / swiglu 等）：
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
    2）对所有名字里带 act_fn / activation / activation_fn 的属性：
       - 如果是函数 → 替换成 noisy 函数；
       - 如果是 nn.Module → monkey patch forward；
    3）兜底：凡是子模块的类名里含 'GELU' / 'SiLU' / 'Activation' 的，也做 monkey patch。
    """

    # 1) 先递归子模块
    for child in module.children():
        add_noise_to_all_activations(child, sigma)

    # 2) 处理模块上的激活属性
    for attr_name in dir(module):
        if not (
            attr_name.endswith("act_fn")
            or attr_name.endswith("activation")
            or attr_name.endswith("activation_fn")
        ):
            continue

        act = getattr(module, attr_name, None)
        if act is None:
            continue

        flag_name = f"_noisy_wrapped_{attr_name}"

        # 函数式激活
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
# Sanity check: 检查激活噪声是否生效（针对 CausalLM）
# ==========================
def sanity_check_activation_noise(model, tokenizer, device):
    """
    固定一句话，前向两次，检查最后一个位置的 logits 是否有差异。
    """
    model.eval()
    text = "Hello world, this is a sanity check sentence."

    enc = tokenizer(text, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out1 = model(**enc)
        out2 = model(**enc)

    logits1 = out1.logits[0, -1]
    logits2 = out2.logits[0, -1]

    allclose = torch.allclose(logits1, logits2)
    max_diff = (logits1 - logits2).abs().max().item()

    print("=== Sanity check: activation noise (Llama) ===")
    print(f"logits allclose: {allclose}")
    print(f"max abs diff: {max_diff:.6f}")


# ==========================
# 新增：加载 shared_token.json
# ==========================
def load_shared_token_probs(path: str):
    """
    读取 shared_token.json，结构类似：
    {
      "221107": {"langs": {"Finnish": 2, "Polish": 2, ...}},
      "73":     {"langs": {...}},
      ...
    }

    返回：
    {
      "221107": {"Finnish": p1, "Polish": p2, ...},   # 按频次归一化后的概率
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
# 符号 / 数字 检测（与 XLM-R 脚本保持一致）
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
# 工具函数：XLM-V 语言识别（与 XLM-R 脚本参数对齐）
# ==========================
def load_lid_model(model_name: str):
    """
    加载 HuggingFace 上的语言识别模型（序列分类），返回：
    - tokenizer
    - model
    - id2label 映射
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

    if any(ch not in string.ascii_letters for ch in letters):
        return False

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

        topk = torch.topk(probs, k=min(2, probs.shape[-1]))
        top_indices = topk.indices.tolist()
        top_values = topk.values.tolist()

        top1_idx = top_indices[0]
        top1_prob = float(top_values[0])
        top1_label = id2label[top1_idx]

        if len(top_indices) > 1:
            top2_prob = float(top_values[1])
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

    # -------- 0. 加载语言识别模型（CPU）--------
    print("Loading HF language identification model (XLM-V) ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_device = torch.device("cpu")
    lid_model.to(lid_device)

    # -------- 0.5 加载 shared_token 表 ----------
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_PATH)

    # -------- 1. 加载 tokenizer & Llama 模型 --------
    print("Loading tokenizer and Llama model ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    print(f"Adding noise (sigma={SIGMA}) to all activation functions ...")
    add_noise_to_all_activations(model, SIGMA)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    # 激活噪声 sanity check
    sanity_check_activation_noise(model, tokenizer, device)

    # -------- 2. 从本地加载 Flores 数据集 --------
    print("Loading Flores dataset from local disk ...")
    ds_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    ds = load_from_disk(ds_path)

    sentence_columns = [c for c in ds.column_names if c.startswith("sentence_")]
    if not sentence_columns:
        raise RuntimeError("No 'sentence_*' columns found in FLORES local dataset!")

    print(f"Found {len(sentence_columns)} sentence columns (languages).")

    run_distributions = []  # 保存每轮的语言输出分布（概率）

    # -------- 3. 重复 NUM_RUNS 次实验 --------
    for run_idx in range(1, NUM_RUNS + 1):
        print(f"\n=== Run {run_idx}/{NUM_RUNS} ===")
        run_seed = SEED_BASE + run_idx
        random.seed(run_seed)

        ds_shuffled = ds.shuffle(seed=run_seed)
        num_samples = min(SAMPLES_PER_RUN, len(ds_shuffled))
        if num_samples < SAMPLES_PER_RUN:
            print(
                f"Warning: dataset only has {num_samples} samples, "
                f"less than SAMPLES_PER_RUN={SAMPLES_PER_RUN}."
            )

        jsonl_path = os.path.join(OUTPUT_DIR, f"run{run_idx}.jsonl")
        lang_counter = Counter()

        with open(jsonl_path, "w", encoding="utf-8") as f_out:
            for sample_index in range(num_samples):
                example = ds_shuffled[sample_index]

                # 随机选择一个语言列作为输入
                lang_col = random.choice(sentence_columns)
                input_lang = lang_col.replace("sentence_", "")
                input_text = example[lang_col]

                # 编码输入
                inputs = tokenizer(
                    input_text,
                    return_tensors="pt",
                    truncation=True,
                ).to(device)

                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=1,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                input_len = inputs["input_ids"].shape[1]
                gen_ids = output_ids[0, input_len:]

                if gen_ids.numel() == 0:
                    # 没有真正生成新 token，跳过这条样本
                    continue

                # 只看第一个新 token
                pred_token_id = int(gen_ids[0].item())
                pred_token_text = tokenizer.decode(
                    [pred_token_id],
                    skip_special_tokens=True
                ).strip()

                # 整个生成片段（其实这里只有 1 个 token，但记录起来方便 debug）
                full_output_text = tokenizer.decode(
                    gen_ids,
                    skip_special_tokens=True
                ).strip()

                # 如果 token 解码为空（空格等），跳过，不计入统计
                if not pred_token_text:
                    continue

                token_id_str = str(pred_token_id)
                shared_info = shared_token_probs.get(token_id_str, None)

                if shared_info is not None:
                    # 情况 1：在 shared_token 表中 → 按比例分摊到各语言
                    for lang_code, weight in shared_info.items():
                        lang_counter[lang_code] += weight
                    pred_lang = "shared_token"
                    pred_prob = 1.0
                else:
                    # 情况 2：不在 shared_token 表中
                    if is_symbol_or_digit_only(pred_token_text):
                        # 符号/数字类 → 记到 'symbol'
                        pred_lang = "symbol"
                        pred_prob = 0.0
                        lang_counter[pred_lang] += 1.0
                    else:
                        # 正常用 XLM-V 做 LID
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
                    "dataset_index": sample_index,
                    "input_lang_field": input_lang,
                    "output_text": full_output_text,
                    "predicted_token_id": pred_token_id,
                    "predicted_token_text": pred_token_text,
                    "pred_language": pred_lang,
                    "pred_probability": pred_prob,
                }
                if shared_info is not None:
                    record["shared_langs"] = shared_info

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (sample_index + 1) % 50 == 0 or (sample_index + 1) == num_samples:
                    print(f"  processed {sample_index + 1}/{num_samples} samples ...")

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

    avg_dist = {
        lang: sum(d.get(lang, 0.0) for d in run_distributions) / len(run_distributions)
        for lang in all_langs
    }

    similarities = []
    for idx, dist in enumerate(run_distributions, start=1):
        sim = cosine_similarity(dist, avg_dist, all_keys=all_langs)
        similarities.append((idx, sim))

    # -------- 5. 保存到 GPD.csv --------
    print(f"Saving GPD results to {GPD_CSV_PATH} ...")
    with open(GPD_CSV_PATH, "w", encoding="utf-8") as f_csv:
        f_csv.write("type,name,value\n")
        for lang, prob in sorted(avg_dist.items(), key=lambda x: -x[1]):
            f_csv.write(f"language_prob,{lang},{prob}\n")

        for run_idx, sim in similarities:
            f_csv.write(f"run_similarity,run{run_idx},{sim}\n")

    print("Done.")


if __name__ == "__main__":
    main()
