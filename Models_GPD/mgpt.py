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
import types  # ✅ 用于给 GPT2MLP 动态绑定新的 forward 方法

# ✅ 直接导入 GPT2MLP 类，mGPT 就是基于 GPT2 架构的
from transformers.models.gpt2.modeling_gpt2 import GPT2MLP


# ==========================
# 配置区
# ==========================
MODEL_NAME = "ai-forever/mGPT"   # mGPT 模型

# ====== 本地 Flores 路径（按你现在的目录） ======
FLORES_DIR = "/ACL_exp/data/flores"
FLORES_SPLIT = "flores_all_dev"         # 你保存的 dev split

SAMPLES_PER_RUN = 500                   # 每轮抽取的样本数（包括 unknown / symbol）
NUM_RUNS = 5                            # 总共重复次数
SIGMA = 0.0000000000000000001                            # 高斯噪声标准差（activation / MLP 输出上的噪声强度）
OUTPUT_DIR = "/ACL_exp/Models_GPD/results/mgpt"  # 输出目录
GPD_CSV_PATH = os.path.join(OUTPUT_DIR, "GPD.csv")
SEED_BASE = 42                          # 随机种子基数

# ====== HuggingFace 语种识别模型 ======
LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"

# ====== Shared Token 表路径（按你的实际路径改）=======
SHARED_TOKENS_PATH = "/ACL_exp/Models_GPD/sharedTokens/xlmr_large_shared_tokens_latn.json"
# ======================================================


# ==========================
# 工具函数：在 GPT2MLP 的输出上加噪（更稳、更不易炸）
# ==========================
def add_activation_noise_to_gpt2_mlp(model: nn.Module, sigma: float):
    """
    找到所有 GPT2MLP block，重写它们的 forward：

        h = MLP_orig(x)
        h = h + N(0, sigma^2)

    这样等价于在 FFN 的非线性子层输出上加噪声。
    """
    if sigma <= 0:
        print("[NoisyGPT2MLP] sigma <= 0, 不注入任何噪声。")
        return

    wrapped_cnt = 0

    for module in model.modules():
        if not isinstance(module, GPT2MLP):
            continue

        # 防止重复 wrap
        if getattr(module, "_noisy_mlp_wrapped", False):
            continue

        orig_forward = module.forward

        def noisy_forward(self, hidden_states, *args, **kwargs):
            out = orig_forward(hidden_states, *args, **kwargs)
            if sigma > 0:
                noise = torch.randn_like(out) * sigma
                out = out + noise
            return out

        module.forward = types.MethodType(noisy_forward, module)
        module._noisy_mlp_wrapped = True
        wrapped_cnt += 1

    print(f"[NoisyGPT2MLP] wrapped {wrapped_cnt} GPT2MLP blocks with sigma={sigma}.")


# ==========================
# Sanity check：同一个输入两次前向，看 logits 是否不同
# ==========================
def sanity_check_noise(model, tokenizer, device):
    print("=== sanity check: same input twice ===")
    test_text = "Hello world"
    inputs_test = tokenizer(test_text, return_tensors="pt").to(device)

    with torch.no_grad():
        out1 = model(**inputs_test)
        out2 = model(**inputs_test)

    logits1 = out1.logits
    logits2 = out2.logits

    print("logits allclose:", torch.allclose(logits1, logits2))
    diff = (logits1 - logits2).abs()
    print("max abs diff:", diff.max().item())
    print("any nan in logits1:", torch.isnan(logits1).any().item())
    print("any nan in logits2:", torch.isnan(logits2).any().item())


# ==========================
# 新增：加载 shared_token.json
# ==========================
def load_shared_token_probs(path: str):
    """
    读取 shared_token.json，结构类似：
    {
      "221107": {"langs": {"Finnish": 2, "Polish": 2, ...}},
      ...
    }

    返回（按频次归一化）：
    {
      "221107": {"Finnish": p1, "Polish": p2, ...},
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
# 符号 / 数字 检测（symbol 类）
# ==========================
SPECIAL_SYMBOLS = set(
    "!?,.;:()[]{}<>/\\|@#$%^&*+-_=~'\""
    "，。？！；：（）【】、《》「」『』、…1234567890"
)

def is_symbol_or_digit_only(text: str) -> bool:
    """
    如果 token 只包含“标点 / 符号 / 数字”，则认为是 symbol。
    """
    t = (text or "").strip()
    if not t:
        return False

    for ch in t:
        if ch.isdigit():
            continue
        if ch in SPECIAL_SYMBOLS:
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            continue
        return False

    return True


# ==========================
# 工具函数：XLM-V LID
# ==========================
def load_lid_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    id2label = model.config.id2label
    return tokenizer, model, id2label


def _is_short_latin_fragment(text: str, max_len: int = 2) -> bool:
    """
    规则：长度 <=2 的纯 ASCII 拉丁字母片段 → unknown
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    if any(ch not in string.ascii_letters for ch in letters):
        return False
    return len(letters) <= max_len


def detect_language(text: str, lid_tokenizer, lid_model, id2label, device):
    """
    规则：
    1) 短拉丁片段 (<=2) -> unknown
    2) top1 - top2 < 0.01 -> unknown
    """
    text = (text or "").strip()
    if not text:
        return "unknown", 0.0

    if _is_short_latin_fragment(text, max_len=2):
        return "unknown", 0.0

    try:
        inputs = lid_tokenizer(text, return_tensors="pt", truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = lid_model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)[0]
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

    # -------- 0. LID 模型（CPU）--------
    print("Loading HF language identification model (XLM-V) ...")
    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_device = torch.device("cpu")
    lid_model.to(lid_device)

    # -------- 0.5 shared token 表 --------
    shared_token_probs = load_shared_token_probs(SHARED_TOKENS_PATH)

    # -------- 1. 加载 tokenizer & mGPT（float32）--------
    print("Loading tokenizer and mGPT model ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    # GPT2MLP 输出上加噪
    print(f"Injecting activation noise into GPT2MLP blocks: output + N(0, {SIGMA}^2) ...")
    add_activation_noise_to_gpt2_mlp(model, SIGMA)

    # ======== Sanity check ========
    sanity_check_noise(model, tokenizer, device)
    # =============================

    # -------- 2. FLORES 数据集 --------
    print("Loading Flores dataset from local disk ...")
    ds_path = os.path.join(FLORES_DIR, FLORES_SPLIT)
    ds = load_from_disk(ds_path)

    sentence_columns = [c for c in ds.column_names if c.startswith("sentence_")]
    if not sentence_columns:
        raise RuntimeError("No 'sentence_*' columns found in FLORES local dataset!")

    print(f"Found {len(sentence_columns)} sentence columns (languages).")

    run_distributions = []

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

                lang_col = random.choice(sentence_columns)
                input_lang = lang_col.replace("sentence_", "")
                input_text = example[lang_col]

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

                input_len = inputs["input_ids"].shape[1]
                gen_ids = output_ids[0, input_len:]

                if gen_ids.numel() == 0:
                    continue

                # 只看第一个新 token
                pred_token_id = int(gen_ids[0].item())
                pred_token_text = tokenizer.decode(
                    [pred_token_id],
                    skip_special_tokens=True
                ).strip()

                # 生成片段（目前只有 1 个 token，但这样记录更统一）
                full_output_text = tokenizer.decode(
                    gen_ids,
                    skip_special_tokens=True
                ).strip()

                # 可能 decode 成空（比如纯空格），这种就跳过
                if not pred_token_text:
                    continue

                token_id_str = str(pred_token_id)
                shared_info = shared_token_probs.get(token_id_str, None)

                if shared_info is not None:
                    # ✅ 新逻辑：shared token -> 对所有共享语言“均分”
                    shared_langs = list(shared_info.keys())
                    k = len(shared_langs)

                    if k > 0:
                        w = 1.0 / k
                        for lang_name in shared_langs:
                            lang_counter[lang_name] += w

                    pred_lang = "shared_token"
                    pred_prob = 1.0
                else:
                    # 情况 2：非 shared token
                    if is_symbol_or_digit_only(pred_token_text):
                        pred_lang = "symbol"
                        pred_prob = 0.0
                        lang_counter[pred_lang] += 1.0
                    else:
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
                    # 仍然把 shared_langs 记下来（这里记录的是原表的概率分布，方便你对照）
                    record["shared_langs"] = shared_info
                    # 同时也记录一下本次使用的 uniform 权重
                    record["shared_uniform_weight"] = (1.0 / len(shared_info)) if len(shared_info) > 0 else 0.0

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (sample_index + 1) % 50 == 0 or (sample_index + 1) == num_samples:
                    print(f"  processed {sample_index + 1}/{num_samples} samples ...")

        dist = normalize_counter(lang_counter)
        run_distributions.append(dist)
        print(
            f"Run {run_idx} finished, distinct predicted languages "
            f"(including 'unknown'/'symbol'): {len(dist)}"
        )

    # -------- 4. 平均分布 & 相似度 --------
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
