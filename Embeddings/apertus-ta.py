#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute layer-wise language similarity matrices from Tatoeba using swiss-ai/Apertus-8B-2509 (decoder-only).

For each sentence index i (pseudo-parallel across languages):
  - Extract sentence embedding for each language at each transformer layer
    (mean pooling over non-pad tokens).
  - For each layer, compute cosine similarity for all language pairs on the SAME sentence index.
  - Accumulate sums and counts per (layer, lang_a, lang_b).
  - Final similarity(layer, a, b) = mean over sentences of cos(sim_i).

Features:
  - Debug mode: subset of languages + subset of sentences.
  - Streaming saving + resume from checkpoints.
  - Extend mode: if language set expands later, only compute pairs that involve new languages.

Note:
  - Experimental logic is kept the same as the Apertus-FLORES script.
  - Only the dataset source is changed from FLORES to Tatoeba, following your Tatoeba reference script.
  - Tatoeba CSV is not strictly parallel; we build a pseudo-parallel Dataset by aligning
    per-language samples by index.
"""

import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import time
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset

# --------------------------
# Your project common
# --------------------------
from utils.common45 import (
    TARGET_LID_LABELS,
)

# Tatoeba loader
try:
    from utils.common45 import load_texts_from_tatoeba_csv  # type: ignore
except Exception:
    try:
        from utils.common import load_texts_from_tatoeba_csv  # type: ignore
    except Exception as e:
        raise ImportError(
            "Cannot import load_texts_from_tatoeba_csv from utils.common45 or utils.common. "
            "Please ensure this function exists in your utils."
        ) from e

# --------------------------
# Config defaults
# --------------------------
MODEL_NAME = "swiss-ai/Apertus-8B-2509"
TATOEBA_CSV = "/ACL_exp/data/tatoeba/sentences.csv"
DEFAULT_OUT_DIR = "/ACL_exp/Embeddings/results/Apertus_Tatoeba"

MAX_MEMORY = {
    0: "13GiB",
    "cpu": "120GiB",
}


# --------------------------
# Utilities
# --------------------------
def atomic_save_npz(path: str, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)

def atomic_save_json(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def cosine_sim_matrix(x: torch.Tensor) -> torch.Tensor:
    x = torch.nn.functional.normalize(x, p=2, dim=-1)
    return x @ x.transpose(0, 1)

def mean_pool_hidden(hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    mask = attn_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom

def get_hidden_size_from_config(cfg) -> int:
    for attr in ("hidden_size", "n_embd", "d_model"):
        v = getattr(cfg, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    raise ValueError("Cannot determine hidden size from model.config (hidden_size / n_embd / d_model).")

def get_parallel_texts(ds: Dataset, idx: int, lang_codes: List[str]) -> List[str]:
    row = ds[idx]
    if all(lc in ds.column_names for lc in lang_codes):
        return [row[lc] for lc in lang_codes]
    raise ValueError(
        "Unrecognized Tatoeba-parallel schema. Expected Dataset columns per language label. "
        f"Available columns (first 30): {ds.column_names[:30]}"
    )

def ensure_pad_token(tokenizer):
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no pad_token_id and no eos_token_id; cannot pad.")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def get_model_input_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")

def build_pseudo_parallel_tatoeba_dataset(
    tatoeba_csv: str,
    lang_codes: List[str],
    seed: int,
    min_len: int,
    max_sents_per_lang: int,
) -> Dataset:
    """
    Load Tatoeba CSV (non-parallel) and build a pseudo-parallel Dataset by aligning
    each language's sample list by index.

    Returns a HuggingFace Dataset with columns = lang_codes, rows = aligned sentence indices.
    """
    print(f"[INFO] Loading Tatoeba CSV from: {tatoeba_csv}")

    lang_to_all, _lang_to_small = load_texts_from_tatoeba_csv(
        csv_path=tatoeba_csv,
        target_labels=lang_codes,
        samples_per_lang_small=0,
        seed=seed,
        min_len=min_len,
    )

    for lab in lang_codes:
        if lab not in lang_to_all:
            lang_to_all[lab] = []

    for lab in lang_codes:
        if max_sents_per_lang > 0 and len(lang_to_all[lab]) > max_sents_per_lang:
            lang_to_all[lab] = lang_to_all[lab][:max_sents_per_lang]

    lengths = {lab: len(lang_to_all[lab]) for lab in lang_codes}
    min_common = min(lengths.values()) if lengths else 0

    print("[INFO] Tatoeba samples per language (after cap):")
    for lab in lang_codes:
        print(f"  - {lab}: {lengths[lab]}")

    if min_common <= 0:
        raise ValueError(
            "No usable samples found to build pseudo-parallel dataset. "
            "Please check your Tatoeba CSV path and language labels."
        )

    print(f"[INFO] Building pseudo-parallel dataset: aligned_len={min_common}")

    data_dict = {lab: lang_to_all[lab][:min_common] for lab in lang_codes}
    ds = Dataset.from_dict(data_dict)
    return ds


@dataclass
class Checkpoint:
    version: int
    model_name: str
    tatoeba_csv: str
    lang_codes: List[str]
    num_layers: int
    processed_sentences: int
    total_sentences: int
    mode: str  # "base" or "extend"
    base_lang_codes: List[str]  # for extend bookkeeping


def load_checkpoint(ckpt_json_path: str, ckpt_npz_path: str) -> Tuple[Optional[Checkpoint], Optional[dict]]:
    if not (os.path.exists(ckpt_json_path) and os.path.exists(ckpt_npz_path)):
        return None, None
    with open(ckpt_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    ckpt = Checkpoint(**meta)
    data = np.load(ckpt_npz_path)
    arrays = {k: data[k] for k in data.files}
    return ckpt, arrays


def init_or_expand_state(
    out_dir: str,
    model_name: str,
    tatoeba_csv: str,
    lang_codes: List[str],
    num_layers: int,
    total_sentences: int,
) -> Tuple[Checkpoint, Dict[str, np.ndarray], Dict[str, any]]:

    os.makedirs(out_dir, exist_ok=True)
    ckpt_json = os.path.join(out_dir, "ckpt_meta.json")
    ckpt_npz  = os.path.join(out_dir, "ckpt_state.npz")

    old_ckpt, old_state = load_checkpoint(ckpt_json, ckpt_npz)

    n = len(lang_codes)
    plan: Dict[str, any] = {}

    if old_ckpt is None:
        sums = np.zeros((num_layers, n, n), dtype=np.float64)
        counts = np.zeros((n, n), dtype=np.int64)

        ckpt = Checkpoint(
            version=1,
            model_name=model_name,
            tatoeba_csv=tatoeba_csv,
            lang_codes=lang_codes,
            num_layers=num_layers,
            processed_sentences=0,
            total_sentences=total_sentences,
            mode="base",
            base_lang_codes=lang_codes[:],
        )
        state = {"sums": sums, "counts": counts}
        plan["update_mask"] = np.ones((n, n), dtype=bool)
        return ckpt, state, plan

    if old_ckpt.model_name != model_name:
        raise ValueError(f"Checkpoint model_name={old_ckpt.model_name} != current {model_name}")
    if old_ckpt.tatoeba_csv != tatoeba_csv:
        raise ValueError("Checkpoint Tatoeba source differs from current settings.")
    if old_ckpt.num_layers != num_layers:
        raise ValueError(f"Checkpoint num_layers={old_ckpt.num_layers} != current {num_layers}")

    old_langs = old_ckpt.lang_codes

    if old_langs == lang_codes:
        ckpt = old_ckpt
        state = {"sums": old_state["sums"], "counts": old_state["counts"]}
        plan["update_mask"] = np.ones((n, n), dtype=bool)
        return ckpt, state, plan

    if not set(old_langs).issubset(set(lang_codes)):
        raise ValueError(
            "Language set in current run is not a superset of checkpoint languages. "
            "To avoid mixing results, please start a new out_dir."
        )

    sums_new = np.zeros((num_layers, n, n), dtype=np.float64)
    counts_new = np.zeros((n, n), dtype=np.int64)

    idx_new = {lc: i for i, lc in enumerate(lang_codes)}
    old_to_new = [idx_new[lc] for lc in old_langs]

    sums_old = old_state["sums"]
    counts_old = old_state["counts"]

    for oi, ni in enumerate(old_to_new):
        for oj, nj in enumerate(old_to_new):
            sums_new[:, ni, nj] = sums_old[:, oi, oj]
            counts_new[ni, nj] = counts_old[oi, oj]

    old_set = set(old_langs)
    new_set = set(lang_codes) - old_set
    new_idx = [idx_new[lc] for lc in lang_codes if lc in new_set]

    new_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if (i in new_idx) or (j in new_idx):
                if i != j:
                    new_mask[i, j] = True

    processed = old_ckpt.processed_sentences
    start_sentence = processed if processed < old_ckpt.total_sentences else 0
    mode = "extend"

    ckpt = Checkpoint(
        version=old_ckpt.version,
        model_name=model_name,
        tatoeba_csv=tatoeba_csv,
        lang_codes=lang_codes,
        num_layers=num_layers,
        processed_sentences=start_sentence,
        total_sentences=total_sentences,
        mode=mode,
        base_lang_codes=old_langs[:],
    )
    state = {"sums": sums_new, "counts": counts_new}
    plan["update_mask"] = new_mask
    plan["new_lang_codes"] = sorted(list(new_set))
    return ckpt, state, plan


def save_checkpoint(out_dir: str, ckpt: Checkpoint, state: Dict[str, np.ndarray]):
    ckpt_json = os.path.join(out_dir, "ckpt_meta.json")
    ckpt_npz  = os.path.join(out_dir, "ckpt_state.npz")
    atomic_save_json(ckpt_json, ckpt.__dict__)
    atomic_save_npz(ckpt_npz, sums=state["sums"], counts=state["counts"])


def save_layer_matrices(out_dir: str, lang_codes: List[str], sums: np.ndarray, counts: np.ndarray):
    os.makedirs(out_dir, exist_ok=True)
    n_layers = sums.shape[0]
    n = len(lang_codes)

    denom = counts.astype(np.float64)
    denom = np.where(denom <= 0, np.nan, denom)

    sims = np.zeros((n_layers, n, n), dtype=np.float32)
    for l in range(n_layers):
        mat = sums[l] / denom
        np.fill_diagonal(mat, 1.0)
        mat = (mat + mat.T) / 2.0
        sims[l] = mat.astype(np.float32)

    atomic_save_npz(os.path.join(out_dir, "layerwise_langsim.npz"), sims=sims)
    atomic_save_json(os.path.join(out_dir, "lang_codes.json"), {"lang_codes": lang_codes})
    for l in range(n_layers):
        np.save(os.path.join(out_dir, f"layer_{l:02d}_langsim.npy"), sims[l])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tatoeba_csv", type=str, default=TATOEBA_CSV)
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)

    # Saving / resume
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N sentence steps.")
    parser.add_argument("--log_every", type=int, default=5)

    # Debug
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug_max_langs", type=int, default=4)
    parser.add_argument("--debug_max_sents", type=int, default=20)

    # Compute
    parser.add_argument("--max_len", type=int, default=256)

    # Keep original interface; for Apertus auto-offload loading, these are not used to move model manually.
    parser.add_argument("--batch_langs", type=int, default=4,
                        help="How many languages to forward per batch (memory control).")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Tatoeba sampling controls
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_len", type=int, default=1)
    parser.add_argument("--max_sents_per_lang", type=int, default=2000,
                        help="Cap per-language samples before alignment. Use <=0 for no cap (not recommended).")

    # Optional: store embeddings (disabled by default)
    parser.add_argument("--save_embeddings", action="store_true",
                        help="If enabled, saves pooled embeddings per sentence per layer (VERY LARGE).")
    args = parser.parse_args()

    # --------------------------
    # Language set
    # --------------------------
    lang_codes = list(TARGET_LID_LABELS)
    if args.debug:
        lang_codes = lang_codes[: args.debug_max_langs]

    # --------------------------
    # Load Tatoeba -> pseudo-parallel Dataset
    # --------------------------
    ds = build_pseudo_parallel_tatoeba_dataset(
        tatoeba_csv=args.tatoeba_csv,
        lang_codes=lang_codes,
        seed=args.seed,
        min_len=args.min_len,
        max_sents_per_lang=args.max_sents_per_lang,
    )

    total_sentences = len(ds)
    if args.debug:
        total_sentences = min(total_sentences, args.debug_max_sents)

    # --------------------------
    # Load model/tokenizer
    # Follow the Apertus loading style from your second script
    # --------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer = ensure_pad_token(tokenizer)

    dtype = torch.bfloat16
    print(f"[Model] Loading {args.model_name} | dtype={dtype} | device_map=auto | max_memory={MAX_MEMORY}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        max_memory=MAX_MEMORY,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()

    dm = getattr(model, "hf_device_map", None)
    if dm is not None:
        cpu_cnt = sum(1 for _, v in dm.items() if v == "cpu")
        disk_cnt = sum(1 for _, v in dm.items() if v == "disk")
        gpu_cnt = sum(1 for _, v in dm.items() if str(v).startswith("cuda"))
        print(f"[Model] hf_device_map stats: gpu={gpu_cnt}, cpu={cpu_cnt}, disk={disk_cnt}")

    hidden_size = get_hidden_size_from_config(model.config)
    input_device = get_model_input_device(model)

    # Determine number of hidden states
    with torch.inference_mode():
        dummy = tokenizer(["hello"], return_tensors="pt", padding=True, truncation=True, max_length=16)
        dummy = {k: v.to(input_device) for k, v in dummy.items()}
        out = model(**dummy, output_hidden_states=True)
        if out.hidden_states is None:
            raise RuntimeError("Model did not return hidden_states. Check transformers version / trust_remote_code.")
        num_layers = len(out.hidden_states)

    print(f"[INFO] Model: {args.model_name}")
    print(f"[INFO] Hidden-states tensors: {num_layers} (includes embedding state at index 0 if model returns it)")
    print(f"[INFO] Dataset: Tatoeba (pseudo-parallel from {args.tatoeba_csv})")
    print(f"[INFO] Sentences(aligned): {len(ds)}  |  will run: {total_sentences}")
    print(f"[INFO] Languages: {len(lang_codes)} -> {lang_codes}")
    print(f"[INFO] Output dir: {args.out_dir}")

    # --------------------------
    # Init / resume / extend
    # --------------------------
    ckpt, state, plan = init_or_expand_state(
        out_dir=args.out_dir,
        model_name=args.model_name,
        tatoeba_csv=args.tatoeba_csv,
        lang_codes=lang_codes,
        num_layers=num_layers,
        total_sentences=total_sentences,
    )

    update_mask = plan["update_mask"]
    if ckpt.mode == "extend":
        new_langs = plan.get("new_lang_codes", [])
        print(f"[INFO] EXTEND mode: new languages detected: {new_langs}")
        print(f"[INFO] Will update only pairs involving new languages; start_sentence={ckpt.processed_sentences}")

    sums = state["sums"]
    counts = state["counts"]

    n = len(lang_codes)
    start_idx = ckpt.processed_sentences
    end_idx = total_sentences

    emb_dir = os.path.join(args.out_dir, "embeddings") if args.save_embeddings else None
    if emb_dir:
        os.makedirs(emb_dir, exist_ok=True)

    # --------------------------
    # Main loop
    # --------------------------
    t0 = time.time()
    for sent_idx in range(start_idx, end_idx):
        texts = get_parallel_texts(ds, sent_idx, lang_codes)

        layer_buffers = [torch.empty((n, hidden_size), dtype=torch.float32) for _ in range(num_layers)]

        offset = 0
        while offset < n:
            chunk_texts = texts[offset: offset + args.batch_langs]
            bsz = len(chunk_texts)

            enc = tokenizer(
                chunk_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_len,
            )

            if "attention_mask" not in enc:
                enc["attention_mask"] = (enc["input_ids"] != tokenizer.pad_token_id).long()

            enc = {k: v.to(input_device) for k, v in enc.items()}

            with torch.inference_mode():
                out = model(**enc, output_hidden_states=True)
                hs = out.hidden_states
                attn = enc["attention_mask"]

                for l in range(num_layers):
                    pooled = mean_pool_hidden(hs[l], attn)
                    pooled = pooled.float().detach().cpu()
                    layer_buffers[l][offset: offset + bsz, :] = pooled

            offset += bsz

        if emb_dir:
            emb_np = torch.stack(layer_buffers, dim=0).numpy().astype(np.float16)
            atomic_save_npz(os.path.join(emb_dir, f"sent_{sent_idx:06d}.npz"), emb=emb_np)

        for l in range(num_layers):
            X = layer_buffers[l]
            sim = cosine_sim_matrix(X).numpy()
            sums[l][update_mask] += sim[update_mask]

        counts[update_mask] += 1
        ckpt.processed_sentences = sent_idx + 1

        if (sent_idx + 1) % args.log_every == 0:
            elapsed = time.time() - t0
            speed = (sent_idx + 1 - start_idx) / max(elapsed, 1e-9)
            print(f"[INFO] sent={sent_idx+1}/{end_idx}  speed={speed:.2f} sent/s  mode={ckpt.mode}")

        if (sent_idx + 1) % args.save_every == 0:
            save_checkpoint(args.out_dir, ckpt, {"sums": sums, "counts": counts})
            print(f"[INFO] checkpoint saved at sentence {sent_idx+1}")

    save_checkpoint(args.out_dir, ckpt, {"sums": sums, "counts": counts})
    print("[INFO] final checkpoint saved.")

    save_layer_matrices(args.out_dir, lang_codes, sums, counts)
    print("[INFO] layer-wise similarity matrices saved.")
    print(f"[INFO] Output: {args.out_dir}")


if __name__ == "__main__":
    main()