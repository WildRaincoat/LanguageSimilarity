
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified XLM-R Large fine-tuning + zero-shot transfer evaluation for:
  1) POS Tagging
  2) Dependency Parsing

Tasks:
  --task pos
  --task dep

Features:
  - 8 languages: da, it, ja, sw, zh, ml, bn, my
  - train one source-language model at a time
  - evaluate on all 8 target languages
  - robust resume:
      * source-level training resume from last checkpoint
      * skip finished sources
      * skip finished eval entries already saved in CSV
  - outputs:
      * models under {output_root}/{task}/{src}/
      * transfer results CSV/JSON under {output_root}/{task}/

Notes:
  - Dataset: Hugging Face UD
  - For dep parsing:
      * metric = UAS / LAS
      * parser = XLM-R encoder + arc scorer + relation classifier
"""

import os
import re
import gc
import csv
import json
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset, disable_progress_bar, get_dataset_config_names
disable_progress_bar()

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModel,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
from transformers.trainer_utils import get_last_checkpoint

from safetensors.torch import load_file


# =========================================================
# 0) environment
# =========================================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"


# =========================================================
# 1) constants
# =========================================================
MODEL_NAME = "xlm-roberta-large"
UD_DATASET_NAME = "universal-dependencies/universal_dependencies"

SOURCE_LANG_META = {
    "da": {"lang_code": "dan_Latn", "lang_label": "Danish"},
    "it": {"lang_code": "ita_Latn", "lang_label": "Italian"},
    "ja": {"lang_code": "jpn_Jpan", "lang_label": "Japanese"},
    "sw": {"lang_code": "swh_Latn", "lang_label": "Swahili"},
    "zh": {"lang_code": "zho_Hans", "lang_label": "Chinese"},
}

SOURCE_LANGS = list(SOURCE_LANG_META.keys())

# target language metadata：先放你希望映射到论文语言名的语言
TARGET_LANG_META = {
    "da": {"lang_code": "dan_Latn", "lang_label": "Danish"},
    "it": {"lang_code": "ita_Latn", "lang_label": "Italian"},
    "ja": {"lang_code": "jpn_Jpan", "lang_label": "Japanese"},
    "sw": {"lang_code": "swh_Latn", "lang_label": "Swahili"},
    "zh": {"lang_code": "zho_Hans", "lang_label": "Chinese"},
    "en": {"lang_code": "eng_Latn", "lang_label": "English"},
    "de": {"lang_code": "deu_Latn", "lang_label": "German"},
    "fr": {"lang_code": "fra_Latn", "lang_label": "French"},
    "es": {"lang_code": "spa_Latn", "lang_label": "Spanish"},
    "pt": {"lang_code": "por_Latn", "lang_label": "Portuguese"},
    "fi": {"lang_code": "fin_Latn", "lang_label": "Finnish"},
    "hu": {"lang_code": "hun_Latn", "lang_label": "Hungarian"},
    "ro": {"lang_code": "ron_Latn", "lang_label": "Romanian"},
    "ko": {"lang_code": "kor_Hang", "lang_label": "Korean"},
    "el": {"lang_code": "ell_Grek", "lang_label": "Greek"},
    "ru": {"lang_code": "rus_Cyrl", "lang_label": "Russian"},
    "tr": {"lang_code": "tur_Latn", "lang_label": "Turkish"},
    "id": {"lang_code": "ind_Latn", "lang_label": "Indonesian"},
    "ms": {"lang_code": "zsm_Latn", "lang_label": "Malay"},
    "pl": {"lang_code": "pol_Latn", "lang_label": "Polish"},
    "vi": {"lang_code": "vie_Latn", "lang_label": "Vietnamese"},
    "uk": {"lang_code": "ukr_Cyrl", "lang_label": "Ukrainian"},
    "bg": {"lang_code": "bul_Cyrl", "lang_label": "Bulgarian"},
    "be": {"lang_code": "bel_Cyrl", "lang_label": "Belarusian"},
    "kk": {"lang_code": "kaz_Cyrl", "lang_label": "Kazakh"},
    "ky": {"lang_code": "kir_Cyrl", "lang_label": "Kyrgyz"},
}

# 尝试优先选择的 UD treebank config；如果将来名字变化，脚本会自动 fallback
UD_CONFIG_CANDIDATES = {
    "da": ["da_ddt"],
    "it": ["it_isdt", "it_vit"],
    "ja": ["ja_gsd"],
    "sw": ["swl_sslc", "swl_mwtt", "swl_yal", "swl"],
    "zh": ["zh_gsd", "zh_hk", "zh_cfl"],
    "ml": ["ml_ttb"],
    "bn": ["bn_bru"],
    "my": ["my_ucsy", "my_mstb", "my"],
}

RESULT_FIELDNAMES = {
    "pos": [
        "task",
        "source",
        "target_lang_code",
        "target_lang_label",
        "target_ud_config",
        "setting",
        "metric",
        "value",
        "status",
    ],
    "dep": [
        "task",
        "source",
        "target_lang_code",
        "target_lang_label",
        "target_ud_config",
        "setting",
        "metric",
        "value",
        "status",
    ],
}


# =========================================================
# 2) generic utils
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def hard_free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARN] torch.cuda.empty_cache() failed: {e}")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def read_json(path: str, default=None):
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_records_csv_json(records: List[Dict[str, Any]], csv_path: str, json_path: str, fieldnames: List[str]):
    ensure_dir(os.path.dirname(csv_path))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

def load_existing_result_index(csv_path: str) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """
    key = (source, target_ud_config, metric)
    """
    idx = {}
    if not os.path.isfile(csv_path):
        return idx
    import pandas as pd
    df = pd.read_csv(csv_path)
    required = {"source", "target_ud_config", "metric", "status"}
    if not required.issubset(df.columns):
        return idx
    for _, row in df.iterrows():
        src = str(row["source"]).strip()
        tgt = str(row["target_ud_config"]).strip()
        metric = str(row["metric"]).strip()
        idx[(src, tgt, metric)] = row.to_dict()
    return idx

def make_result_record(task: str, source: str, target_lang: str, target_ud_config: str,
                       metric: str, value: Optional[float], status: str) -> Dict[str, Any]:
    meta = TARGET_LANG_META.get(target_lang, {"lang_code": target_lang, "lang_label": target_lang})
    return {
        "task": task,
        "source": source,
        "target_lang_code": meta["lang_code"],
        "target_lang_label": meta["lang_label"],
        "target_ud_config": target_ud_config,
        "setting": "zero-shot",
        "metric": metric,
        "value": value,
        "status": status,
    }

def append_or_replace_record(records: List[Dict[str, Any]], rec: Dict[str, Any]):
    key = (rec["source"], rec["target_ud_config"], rec["metric"])
    for i, old in enumerate(records):
        old_key = (old["source"], old["target_ud_config"], old["metric"])
        if old_key == key:
            records[i] = rec
            return
    records.append(rec)

def detect_last_checkpoint_if_any(output_dir: str) -> Optional[str]:
    if not os.path.isdir(output_dir):
        return None
    last_ckpt = get_last_checkpoint(output_dir)
    return last_ckpt

def mark_training_done(model_dir: str, extra: Optional[Dict[str, Any]] = None):
    payload = {"done": True}
    if extra:
        payload.update(extra)
    write_json(os.path.join(model_dir, "TRAIN_DONE.json"), payload)

def is_training_done(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(model_dir, "TRAIN_DONE.json"))

def try_get_available_ud_configs() -> List[str]:
    try:
        return get_dataset_config_names(
            UD_DATASET_NAME,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"[WARN] failed to get config list for {UD_DATASET_NAME}: {e}")
        return []

def resolve_ud_config_for_lang(lang: str, available_configs: List[str]) -> Optional[str]:
    """
    优先用候选表；否则做 prefix/substring fallback。
    """
    candidates = UD_CONFIG_CANDIDATES.get(lang, [])
    avail_set = set(available_configs)

    for c in candidates:
        if c in avail_set:
            return c

    # fallback 1: 前缀匹配 lang_
    pat = re.compile(rf"^{re.escape(lang)}[_-]")
    prefix_hits = [x for x in available_configs if pat.search(x)]
    if len(prefix_hits) == 1:
        return prefix_hits[0]
    if len(prefix_hits) > 1:
        # 优先 gsd / 常见树库
        for pref in ["gsd", "isdt", "ddt", "ttb", "bru", "ucsy", "ssc", "mwtt", "yal", "vit"]:
            for x in prefix_hits:
                if pref in x:
                    return x
        return prefix_hits[0]

    # fallback 2: 包含 lang
    contain_hits = [x for x in available_configs if lang in x]
    if len(contain_hits) > 0:
        return contain_hits[0]

    return None

def safe_load_ud(config_name: str):
    try:
        return load_dataset(
            UD_DATASET_NAME,
            config_name,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"[WARN] failed to load UD config={config_name}: {e}")
        return None

def find_field(example_features, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in example_features:
            return c
    return None


# =========================================================
# 3) POS helpers
# =========================================================
def get_pos_label_info(ds_train) -> Tuple[List[str], Dict[str, int], Dict[int, str], str]:
    """
    返回:
      labels, label2id, id2label, pos_field_name
    """
    feat_names = ds_train.features.keys()
    pos_field = find_field(feat_names, ["upos", "pos_tags", "upos_tags", "xpos"])
    if pos_field is None:
        raise ValueError(f"Cannot find POS field in train features: {list(feat_names)}")

    feat = ds_train.features[pos_field]

    # 常见情况：Sequence(ClassLabel)
    label_names = None
    try:
        if hasattr(feat, "feature") and hasattr(feat.feature, "names"):
            label_names = list(feat.feature.names)
    except Exception:
        label_names = None

    if label_names is None:
        vals = set()
        for ex in ds_train:
            for v in ex[pos_field]:
                vals.add(str(v))
        label_names = sorted(vals)

    label2id = {x: i for i, x in enumerate(label_names)}
    id2label = {i: x for x, i in label2id.items()}
    return label_names, label2id, id2label, pos_field

def build_pos_tokenize_fn(tokenizer, pos_field: str, label2id: Dict[str, int], max_length: int):
    def tokenize_fn(examples):
        tokenized = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )

        labels = []
        for i, word_labels in enumerate(examples[pos_field]):
            word_ids = tokenized.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    raw = word_labels[word_idx]
                    lab = raw if isinstance(raw, str) else str(raw)
                    if not isinstance(raw, str) and lab not in label2id:
                        # 如果原始是 int，且 ClassLabel names 被拿到，优先直接用 int
                        try:
                            lab_id = int(raw)
                        except Exception:
                            lab_id = label2id[lab]
                    else:
                        lab_id = label2id[lab]
                    label_ids.append(lab_id)
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)

        tokenized["labels"] = labels
        return tokenized
    return tokenize_fn

def compute_pos_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    correct, total = 0, 0
    for pseq, lseq in zip(preds, labels):
        for p, l in zip(pseq, lseq):
            if int(l) == -100:
                continue
            total += 1
            if int(p) == int(l):
                correct += 1
    acc = (correct / total) if total > 0 else 0.0
    return {"upos_acc": float(acc)}


# =========================================================
# 4) Dependency parsing model
# =========================================================
class Biaffine(nn.Module):
    def __init__(self, in1_features: int, in2_features: int, out_features: int = 1,
                 bias_x: bool = True, bias_y: bool = True):
        super().__init__()
        self.in1_features = in1_features + int(bias_x)
        self.in2_features = in2_features + int(bias_y)
        self.out_features = out_features
        self.bias_x = bias_x
        self.bias_y = bias_y
        self.weight = nn.Parameter(torch.empty(out_features, self.in1_features, self.in2_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, y):
        # x: [B, Lx, Dx], y: [B, Ly, Dy]
        if self.bias_x:
            ones = torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
            x = torch.cat([x, ones], dim=-1)
        if self.bias_y:
            ones = torch.ones(*y.shape[:-1], 1, dtype=y.dtype, device=y.device)
            y = torch.cat([y, ones], dim=-1)
        # out: [B, O, Lx, Ly]
        s = torch.einsum("bxi,oij,byj->boxy", x, self.weight, y)
        return s

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.33):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.act(self.linear(x)))

class XLMRDependencyParser(nn.Module):
    """
    XLM-R encoder + arc scorer + rel classifier

    Inputs:
      input_ids, attention_mask
      word_starts: [B, W]  每个词首 subword 的 token 位置，pad 用 0
      dep_mask:    [B, W]  1=有效词, 0=pad 或被截断后无效
      head_labels: [B, W]  gold head index, root=0, pad=-100
      rel_labels:  [B, W]  gold relation id, pad=-100
    """
    def __init__(self, model_name: str, num_rels: int,
                 hidden_dropout: float = 0.33, mlp_dim: int = 512):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size

        self.arc_dep = MLP(h, mlp_dim, hidden_dropout)
        self.arc_head = MLP(h, mlp_dim, hidden_dropout)

        self.rel_dep = MLP(h, mlp_dim, hidden_dropout)
        self.rel_head = MLP(h, mlp_dim, hidden_dropout)

        self.arc_biaffine = Biaffine(mlp_dim, mlp_dim, out_features=1)
        self.rel_classifier = nn.Sequential(
            nn.Linear(mlp_dim * 2, mlp_dim),
            nn.ReLU(),
            nn.Dropout(hidden_dropout),
            nn.Linear(mlp_dim, num_rels),
        )

        self.root = nn.Parameter(torch.zeros(1, 1, h))
        nn.init.normal_(self.root, std=0.02)

        self.num_rels = num_rels

    def gather_word_reps(self, sequence_output, word_starts):
        # sequence_output: [B, T, H], word_starts: [B, W]
        B, T, H = sequence_output.shape
        idx = word_starts.unsqueeze(-1).expand(B, word_starts.size(1), H)
        return torch.gather(sequence_output, dim=1, index=idx)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        word_starts=None,
        dep_mask=None,
        head_labels=None,
        rel_labels=None,
        **kwargs
    ):
        enc = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = enc.last_hidden_state  # [B, T, H]

        word_repr = self.gather_word_reps(seq, word_starts)  # [B, W, H]
        B, W, H = word_repr.shape

        root = self.root.expand(B, 1, H)
        head_repr_full = torch.cat([root, word_repr], dim=1)   # [B, W+1, H]
        dep_repr = word_repr                                   # [B, W, H]

        arc_dep = self.arc_dep(dep_repr)
        arc_head = self.arc_head(head_repr_full)

        # [B, 1, W, W+1] -> [B, W, W+1]
        arc_logits = self.arc_biaffine(arc_dep, arc_head).squeeze(1)

        rel_dep = self.rel_dep(dep_repr)
        rel_head_full = self.rel_head(head_repr_full)

        # 训练时用 gold head；评估/预测时用 pred head
        if head_labels is not None:
            safe_heads = head_labels.clone()
            safe_heads = safe_heads.masked_fill(safe_heads < 0, 0)
            gather_idx = safe_heads.unsqueeze(-1).expand(B, W, rel_head_full.size(-1))
            chosen_head_repr = torch.gather(rel_head_full, 1, gather_idx)
        else:
            pred_heads = arc_logits.argmax(-1)
            gather_idx = pred_heads.unsqueeze(-1).expand(B, W, rel_head_full.size(-1))
            chosen_head_repr = torch.gather(rel_head_full, 1, gather_idx)

        rel_pair = torch.cat([rel_dep, chosen_head_repr], dim=-1)   # [B, W, 2D]
        rel_logits = self.rel_classifier(rel_pair)                  # [B, W, R]

        loss = None
        if head_labels is not None and rel_labels is not None and dep_mask is not None:
            valid = (dep_mask > 0) & (head_labels >= 0) & (rel_labels >= 0)

            if valid.any():
                arc_loss = F.cross_entropy(
                    arc_logits[valid], head_labels[valid], reduction="mean"
                )
                rel_loss = F.cross_entropy(
                    rel_logits[valid], rel_labels[valid], reduction="mean"
                )
                loss = arc_loss + rel_loss
            else:
                loss = arc_logits.sum() * 0.0

        outputs = {
            "loss": loss,
            "arc_logits": arc_logits,
            "rel_logits": rel_logits,
            "dep_mask_out": dep_mask.float() if dep_mask is not None else None,
        }
        return outputs


# =========================================================
# 5) Dependency parsing preprocessing / collator / metrics
# =========================================================
def get_dep_label_info(ds_train) -> Tuple[List[str], Dict[str, int], Dict[int, str], str, str]:
    feat_names = ds_train.features.keys()
    head_field = find_field(feat_names, ["head", "heads"])
    rel_field = find_field(feat_names, ["deprel", "dep_rel", "deprels"])
    if head_field is None or rel_field is None:
        raise ValueError(f"Cannot find dependency fields in train features: {list(feat_names)}")

    feat = ds_train.features[rel_field]
    rel_names = None
    try:
        if hasattr(feat, "feature") and hasattr(feat.feature, "names"):
            rel_names = list(feat.feature.names)
    except Exception:
        rel_names = None

    if rel_names is None:
        vals = set()
        for ex in ds_train:
            for v in ex[rel_field]:
                vals.add(str(v))
        rel_names = sorted(vals)

    rel2id = {x: i for i, x in enumerate(rel_names)}
    id2rel = {i: x for x, i in rel2id.items()}
    return rel_names, rel2id, id2rel, head_field, rel_field

def build_dep_tokenize_fn(tokenizer, head_field: str, rel_field: str,
                          rel2id: Dict[str, int], max_length: int):
    def tokenize_fn(examples):
        tokenized = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )

        batch_word_starts = []
        batch_dep_mask = []
        batch_head_labels = []
        batch_rel_labels = []

        for i in range(len(examples["tokens"])):
            word_ids = tokenized.word_ids(batch_index=i)
            heads = examples[head_field][i]
            rels = examples[rel_field][i]

            word_starts = []
            prev = None
            for tok_pos, wid in enumerate(word_ids):
                if wid is None:
                    continue
                if wid != prev:
                    word_starts.append(tok_pos)
                prev = wid

            kept_words = len(word_starts)
            dep_mask = []
            head_labels = []
            rel_labels = []

            for wid in range(kept_words):
                if wid >= len(heads) or wid >= len(rels):
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                gold_head = heads[wid]
                gold_rel = rels[wid]

                if gold_head is None:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                gold_head_str = str(gold_head).strip()
                if gold_head_str in {"", "_", "None", "none", "null", "Null", "nan"}:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                try:
                    gold_head_int = int(gold_head_str)
                except Exception:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                if gold_rel is None:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                gold_rel_str = str(gold_rel).strip()
                if gold_rel_str in {"", "_", "None", "none", "null", "Null", "nan"}:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                if gold_head_int > kept_words:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                # 关键修改：只接受 source label space 中存在的 relation
                if gold_rel_str not in rel2id:
                    dep_mask.append(0)
                    head_labels.append(-100)
                    rel_labels.append(-100)
                    continue

                rel_id = rel2id[gold_rel_str]

                dep_mask.append(1)
                head_labels.append(gold_head_int)
                rel_labels.append(rel_id)

            batch_word_starts.append(word_starts)
            batch_dep_mask.append(dep_mask)
            batch_head_labels.append(head_labels)
            batch_rel_labels.append(rel_labels)

        tokenized["word_starts"] = batch_word_starts
        tokenized["dep_mask"] = batch_dep_mask
        tokenized["head_labels"] = batch_head_labels
        tokenized["rel_labels"] = batch_rel_labels
        return tokenized

    return tokenize_fn

@dataclass
class DependencyDataCollator:
    tokenizer: Any
    max_words: int
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        base_features = []
        for f in features:
            base_features.append({
                "input_ids": f["input_ids"],
                "attention_mask": f["attention_mask"],
            })

        batch = self.tokenizer.pad(
            base_features,
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        max_words = self.max_words

        def pad_or_truncate(vals, pad_value):
            if len(vals) >= max_words:
                return vals[:max_words]
            return vals + [pad_value] * (max_words - len(vals))

        word_starts = torch.tensor(
            [pad_or_truncate(f["word_starts"], 0) for f in features],
            dtype=torch.long
        )
        dep_mask = torch.tensor(
            [pad_or_truncate(f["dep_mask"], 0) for f in features],
            dtype=torch.long
        )
        head_labels = torch.tensor(
            [pad_or_truncate(f["head_labels"], -100) for f in features],
            dtype=torch.long
        )
        rel_labels = torch.tensor(
            [pad_or_truncate(f["rel_labels"], -100) for f in features],
            dtype=torch.long
        )

        batch["word_starts"] = word_starts
        batch["dep_mask"] = dep_mask
        batch["head_labels"] = head_labels
        batch["rel_labels"] = rel_labels
        return batch

def compute_dep_metrics(eval_pred):
    """
    predictions = (arc_logits, rel_logits, dep_mask_out)
    label_ids    = (head_labels, rel_labels, dep_mask)
    """
    preds = eval_pred.predictions
    labels = eval_pred.label_ids

    if not isinstance(preds, (list, tuple)) or len(preds) < 2:
        return {"uas": 0.0, "las": 0.0}

    if not isinstance(labels, (list, tuple)) or len(labels) < 2:
        return {"uas": 0.0, "las": 0.0}

    arc_logits = preds[0]
    rel_logits = preds[1]

    head_labels = labels[0]
    rel_labels = labels[1]
    dep_mask = labels[2] if len(labels) > 2 else None

    pred_heads = arc_logits.argmax(-1)
    pred_rels = rel_logits.argmax(-1)

    total = 0
    correct_head = 0
    correct_las = 0

    B, W = head_labels.shape
    for b in range(B):
        for w in range(W):
            if dep_mask is not None and int(dep_mask[b][w]) <= 0:
                continue
            if int(head_labels[b][w]) < 0 or int(rel_labels[b][w]) < 0:
                continue
            total += 1
            if int(pred_heads[b][w]) == int(head_labels[b][w]):
                correct_head += 1
                if int(pred_rels[b][w]) == int(rel_labels[b][w]):
                    correct_las += 1

    uas = (correct_head / total) if total > 0 else 0.0
    las = (correct_las / total) if total > 0 else 0.0
    return {"uas": float(uas), "las": float(las)}


# =========================================================
# 6) dataset preparation
# =========================================================
def prepare_pos_datasets(ds, tokenizer, max_length: int):
    train_ds = ds["train"]
    dev_ds = ds["validation"] if "validation" in ds else ds["dev"]
    test_ds = ds["test"]

    label_names, label2id, id2label, pos_field = get_pos_label_info(train_ds)
    tok_fn = build_pos_tokenize_fn(tokenizer, pos_field, label2id, max_length)

    train_tok = train_ds.map(tok_fn, batched=True, remove_columns=train_ds.column_names)
    dev_tok = dev_ds.map(tok_fn, batched=True, remove_columns=dev_ds.column_names)
    test_tok = test_ds.map(tok_fn, batched=True, remove_columns=test_ds.column_names)

    meta = {
        "label_names": label_names,
        "label2id": label2id,
        "id2label": id2label,
        "pos_field": pos_field,
    }
    return train_tok, dev_tok, test_tok, meta

def prepare_dep_datasets(ds, tokenizer, max_length: int, rel2id: Optional[Dict[str, int]] = None):
    train_ds = ds["train"]
    dev_ds = ds["validation"] if "validation" in ds else (ds["dev"] if "dev" in ds else None)
    test_ds = ds["test"]

    if rel2id is None:
        rel_names, rel2id, id2rel, head_field, rel_field = get_dep_label_info(train_ds)
    else:
        feat_names = train_ds.features.keys()
        head_field = find_field(feat_names, ["head", "heads"])
        rel_field = find_field(feat_names, ["deprel", "dep_rel", "deprels"])
        if head_field is None or rel_field is None:
            raise ValueError(f"Cannot find dependency fields in train features: {list(feat_names)}")
        rel_names = [None] * len(rel2id)
        id2rel = {v: k for k, v in rel2id.items()}

    tok_fn = build_dep_tokenize_fn(tokenizer, head_field, rel_field, rel2id, max_length)

    train_tok = train_ds.map(tok_fn, batched=True, remove_columns=train_ds.column_names)
    dev_tok = dev_ds.map(tok_fn, batched=True, remove_columns=dev_ds.column_names) if dev_ds is not None else None
    test_tok = test_ds.map(tok_fn, batched=True, remove_columns=test_ds.column_names)

    meta = {
        "rel_names": rel_names,
        "rel2id": rel2id,
        "id2rel": id2rel,
        "head_field": head_field,
        "rel_field": rel_field,
    }
    return train_tok, dev_tok, test_tok, meta


# =========================================================
# 7) training
# =========================================================
def train_one_source_pos(
    src_lang: str,
    src_config: str,
    output_root: str,
    tokenizer_name: str,
    args
):
    model_dir = os.path.join(output_root, "pos", src_lang)
    ensure_dir(model_dir)

    if is_training_done(model_dir):
        print(f"[POS][{src_lang}] training already done -> skip")
        return model_dir

    ds = safe_load_ud(src_config)
    if ds is None:
        raise RuntimeError(f"Cannot load UD config for POS training: {src_config}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    train_tok, dev_tok, _, meta = prepare_pos_datasets(ds, tokenizer, args.max_length)

    model = AutoModelForTokenClassification.from_pretrained(
        tokenizer_name,
        num_labels=len(meta["label_names"]),
        id2label=meta["id2label"],
        label2id=meta["label2id"],
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    last_ckpt = detect_last_checkpoint_if_any(model_dir)

    train_args = TrainingArguments(
        output_dir=model_dir,
        overwrite_output_dir=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="upos_acc",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch,
        per_device_eval_batch_size=args.eval_batch,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=torch.cuda.is_available(),
        report_to="none",
        disable_tqdm=True,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_tok,
        eval_dataset=dev_tok,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_pos_metrics,
    )

    print(f"[POS][{src_lang}] training ... resume_from={last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    write_json(os.path.join(model_dir, "task_meta.json"), {
        "task": "pos",
        "source_lang": src_lang,
        "source_ud_config": src_config,
        "label_names": meta["label_names"],
        "pos_field": meta["pos_field"],
    })
    mark_training_done(model_dir)
    return model_dir

def train_one_source_dep(
    src_lang: str,
    src_config: str,
    output_root: str,
    tokenizer_name: str,
    args
):
    model_dir = os.path.join(output_root, "dep", src_lang)
    ensure_dir(model_dir)

    if is_training_done(model_dir):
        print(f"[DEP][{src_lang}] training already done -> skip")
        return model_dir

    ds = safe_load_ud(src_config)
    if ds is None:
        raise RuntimeError(f"Cannot load UD config for DEP training: {src_config}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    train_tok, dev_tok, _, meta = prepare_dep_datasets(ds, tokenizer, args.max_length)

    model = XLMRDependencyParser(
        model_name=tokenizer_name,
        num_rels=len(meta["rel_names"]),
        hidden_dropout=args.dep_dropout,
        mlp_dim=args.dep_mlp_dim,
    )

    data_collator = DependencyDataCollator(
        tokenizer=tokenizer,
        max_words=args.max_length,
    )
    last_ckpt = detect_last_checkpoint_if_any(model_dir)

    train_args = TrainingArguments(
        output_dir=model_dir,
        overwrite_output_dir=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="las",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch,
        per_device_eval_batch_size=args.eval_batch,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=torch.cuda.is_available(),
        report_to="none",
        disable_tqdm=True,
        seed=args.seed,
        label_names=["head_labels", "rel_labels", "dep_mask"],
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_tok,
        eval_dataset=dev_tok,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_dep_metrics,
    )

    print(f"[DEP][{src_lang}] training ... resume_from={last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    # 保存完整 checkpoint 目录下最优权重已经被 load_best_model_at_end 恢复
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    write_json(os.path.join(model_dir, "task_meta.json"), {
        "task": "dep",
        "source_lang": src_lang,
        "source_ud_config": src_config,
        "rel_names": meta["rel_names"],
        "head_field": meta["head_field"],
        "rel_field": meta["rel_field"],
    })
    mark_training_done(model_dir)
    return model_dir


# =========================================================
# 8) evaluation
# =========================================================
def evaluate_pos_model_on_target(model_dir: str, target_lang: str, target_config: str, output_root: str, args):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)

    ds = safe_load_ud(target_config)
    if ds is None:
        return [make_result_record("pos", os.path.basename(model_dir), target_lang, target_config,
                                   "upos_acc", None, "skipped_load_failed")]

    _, _, test_tok, _ = prepare_pos_datasets(ds, tokenizer, args.max_length)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    eval_args = TrainingArguments(
        output_dir=os.path.join(output_root, "pos", "_tmp_eval"),
        per_device_eval_batch_size=args.eval_batch,
        disable_tqdm=True,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=test_tok,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_pos_metrics,
    )
    m = trainer.evaluate()
    val = float(m.get("eval_upos_acc", 0.0))
    src = os.path.basename(model_dir)
    return [make_result_record("pos", src, target_lang, target_config, "upos_acc", val, "ok")]

def evaluate_dep_model_on_target(model_dir: str, target_lang: str, target_config: str, output_root: str, args):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    meta = read_json(os.path.join(model_dir, "task_meta.json"), default={})
    rel_names = meta.get("rel_names", None)
    if rel_names is None:
        raise RuntimeError(f"Missing rel_names in {model_dir}/task_meta.json")

    rel2id = {x: i for i, x in enumerate(rel_names)}

    model = XLMRDependencyParser(
        model_name=MODEL_NAME,
        num_rels=len(rel_names),
        hidden_dropout=args.dep_dropout,
        mlp_dim=args.dep_mlp_dim,
    )

    state = None
    safe_path = os.path.join(model_dir, "model.safetensors")
    bin_path = os.path.join(model_dir, "pytorch_model.bin")

    if os.path.isfile(safe_path):
        state = load_file(safe_path)
    elif os.path.isfile(bin_path):
        state = torch.load(bin_path, map_location="cpu")
    else:
        raise RuntimeError(f"No model weights found in {model_dir}")
    model.load_state_dict(state, strict=False)

    ds = safe_load_ud(target_config)
    if ds is None:
        src = os.path.basename(model_dir)
        return [
            make_result_record("dep", src, target_lang, target_config, "uas", None, "skipped_load_failed"),
            make_result_record("dep", src, target_lang, target_config, "las", None, "skipped_load_failed"),
        ]

    _, _, test_tok, _ = prepare_dep_datasets(
        ds,
        tokenizer,
        args.max_length,
        rel2id=rel2id,   # 关键
    )

    data_collator = DependencyDataCollator(
        tokenizer=tokenizer,
        max_words=args.max_length,
    )
    eval_args = TrainingArguments(
        output_dir=os.path.join(output_root, "dep", "_tmp_eval"),
        per_device_eval_batch_size=args.eval_batch,
        disable_tqdm=True,
        report_to="none",
        fp16=torch.cuda.is_available(),
        label_names=["head_labels", "rel_labels", "dep_mask"],
    )

    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=test_tok,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_dep_metrics,
    )
    m = trainer.evaluate()
    uas = float(m.get("eval_uas", 0.0))
    las = float(m.get("eval_las", 0.0))
    src = os.path.basename(model_dir)
    return [
        make_result_record("dep", src, target_lang, target_config, "uas", uas, "ok"),
        make_result_record("dep", src, target_lang, target_config, "las", las, "ok"),
    ]

# =========================================================
# 9) orchestrator
# =========================================================
def run_task_pos(source_configs: Dict[str, str], target_configs: Dict[str, str], output_root: str, args):
    task_root = os.path.join(output_root, "pos")
    ensure_dir(task_root)
    results_csv = os.path.join(task_root, "pos_transfer_results.csv")
    results_json = os.path.join(task_root, "pos_transfer_results.json")

    existing_idx = load_existing_result_index(results_csv)
    existing_records = read_json(results_json, default=[])
    if not isinstance(existing_records, list):
        existing_records = []

    # train source models only
    for src_lang in SOURCE_LANGS:
        src_config = source_configs[src_lang]
        train_one_source_pos(src_lang, src_config, output_root, MODEL_NAME, args)
        hard_free_gpu()

    # evaluate: source = SOURCE_LANGS, target = all resolved target_configs
    records = existing_records[:]
    for src_lang in SOURCE_LANGS:
        model_dir = os.path.join(output_root, "pos", src_lang)

        for tgt_lang, tgt_config in target_configs.items():
            key = (src_lang, tgt_config, "upos_acc")

            if key in existing_idx and str(existing_idx[key].get("status", "")).strip().lower() == "ok":
                print(f"[POS] skip cached eval: {src_lang} -> {tgt_lang}")
                continue

            try:
                new_recs = evaluate_pos_model_on_target(
                    model_dir=model_dir,
                    target_lang=tgt_lang,
                    target_config=tgt_config,
                    output_root=output_root,
                    args=args,
                )
            except Exception as e:
                print(f"[POS][ERROR] {src_lang} -> {tgt_lang}: {e}")
                new_recs = [
                    make_result_record(
                        "pos", src_lang, tgt_lang, tgt_config,
                        "upos_acc", None, "failed_eval"
                    )
                ]

            for rec in new_recs:
                append_or_replace_record(records, rec)

            save_records_csv_json(
                records,
                results_csv,
                results_json,
                RESULT_FIELDNAMES["pos"],
            )
            hard_free_gpu()

    print(f"[POS] done -> {results_csv}")


def run_task_dep(source_configs: Dict[str, str], target_configs: Dict[str, str], output_root: str, args):
    task_root = os.path.join(output_root, "dep")
    ensure_dir(task_root)
    results_csv = os.path.join(task_root, "dep_transfer_results.csv")
    results_json = os.path.join(task_root, "dep_transfer_results.json")

    existing_idx = load_existing_result_index(results_csv)
    existing_records = read_json(results_json, default=[])
    if not isinstance(existing_records, list):
        existing_records = []

    # train source models only
    for src_lang in SOURCE_LANGS:
        src_config = source_configs[src_lang]
        train_one_source_dep(src_lang, src_config, output_root, MODEL_NAME, args)
        hard_free_gpu()

    # evaluate: source = SOURCE_LANGS, target = all resolved target_configs
    records = existing_records[:]
    for src_lang in SOURCE_LANGS:
        model_dir = os.path.join(output_root, "dep", src_lang)

        for tgt_lang, tgt_config in target_configs.items():
            key_u = (src_lang, tgt_config, "uas")
            key_l = (src_lang, tgt_config, "las")

            ok_u = key_u in existing_idx and str(existing_idx[key_u].get("status", "")).strip().lower() == "ok"
            ok_l = key_l in existing_idx and str(existing_idx[key_l].get("status", "")).strip().lower() == "ok"

            if ok_u and ok_l:
                print(f"[DEP] skip cached eval: {src_lang} -> {tgt_lang}")
                continue

            try:
                new_recs = evaluate_dep_model_on_target(
                    model_dir=model_dir,
                    target_lang=tgt_lang,
                    target_config=tgt_config,
                    output_root=output_root,
                    args=args,
                )
            except Exception as e:
                print(f"[DEP][ERROR] {src_lang} -> {tgt_lang}: {e}")
                new_recs = [
                    make_result_record(
                        "dep", src_lang, tgt_lang, tgt_config,
                        "uas", None, "failed_eval"
                    ),
                    make_result_record(
                        "dep", src_lang, tgt_lang, tgt_config,
                        "las", None, "failed_eval"
                    ),
                ]

            for rec in new_recs:
                append_or_replace_record(records, rec)

            save_records_csv_json(
                records,
                results_csv,
                results_json,
                RESULT_FIELDNAMES["dep"],
            )
            hard_free_gpu()

    print(f"[DEP] done -> {results_csv}")


# =========================================================
# 10) main
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True, choices=["pos", "dep"])
    ap.add_argument("--output_root", type=str, default="/ACL_exp/LS_Downstream/XLM-UD")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)

    ap.add_argument("--train_batch", type=int, default=8)
    ap.add_argument("--eval_batch", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--logging_steps", type=int, default=50)

    # dep-specific
    ap.add_argument("--dep_mlp_dim", type=int, default=512)
    ap.add_argument("--dep_dropout", type=float, default=0.33)

    args = ap.parse_args()
    ensure_dir(args.output_root)
    set_seed(args.seed)

    print("=" * 80)
    print("[INFO] resolving UD configs")
    print("=" * 80)
    available_configs = try_get_available_ud_configs()
    if len(available_configs) == 0:
        raise RuntimeError("Cannot fetch UD config list from Hugging Face.")

    # 1) source configs：只解析 finetune 用的 5 个
    source_configs = {}
    for lang in SOURCE_LANGS:
        cfg = resolve_ud_config_for_lang(lang, available_configs)
        if cfg is None:
            raise RuntimeError(f"Cannot resolve UD config for source language: {lang}")
        source_configs[lang] = cfg
        print(f"[SRC] {lang:>2s} -> {cfg}")

    target_configs = {}
    for lang in TARGET_LANG_META.keys():
        cfg = resolve_ud_config_for_lang(lang, available_configs)
        if cfg is None:
            print(f"[WARN] Cannot resolve UD config for target language: {lang}, skip it.")
            continue
        target_configs[lang] = cfg
        print(f"[TGT] {lang:>2s} -> {cfg}")

    write_json(os.path.join(args.output_root, "resolved_source_ud_configs.json"), source_configs)
    write_json(os.path.join(args.output_root, "resolved_target_ud_configs.json"), target_configs)

    resolved_configs = {
        "source_configs": source_configs,
        "target_configs": target_configs,
    }
    write_json(os.path.join(args.output_root, "resolved_ud_configs.json"), resolved_configs)

    if args.task == "pos":
        run_task_pos(source_configs, target_configs, args.output_root, args)
    else:
        run_task_dep(source_configs, target_configs, args.output_root, args)

    print("\n[DONE]")


if __name__ == "__main__":
    main()