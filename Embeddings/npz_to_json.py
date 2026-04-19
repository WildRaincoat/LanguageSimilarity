#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert layer-wise language similarity results (prefer .npy per layer) into JSON.

Input directory should contain:
  - lang_codes.json                       ({"lang_codes": [...]})
  - layer_00_langsim.npy, layer_01_...    (preferred)
    OR layerwise_langsim.npz (key 'sims') (fallback)

Output:
  - full_similarity.json (default: one layer)
  - layerwise_full_similarity.json (optional, all layers)

Key format:
  "Belarusian__German": 0.52

Notes:
  - Language display name is taken from utils.common.LANG_CODE_TO_LID_LABEL (preferred),
    otherwise fallback to lang code itself.
"""

import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import re
import json
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np

# Prefer your project's mapping for English language names
try:
    from utils.common import LANG_CODE_TO_LID_LABEL
except Exception:
    LANG_CODE_TO_LID_LABEL = {}

def atomic_save_json(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def load_lang_codes(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if "lang_codes" not in obj or not isinstance(obj["lang_codes"], list):
        raise ValueError(f"Invalid schema in {path}, expected {{'lang_codes': [...]}}")
    return obj["lang_codes"]

def lang_display_name(lang_code: str) -> str:
    """
    Return English-ish display name for JSON keys, e.g. Belarusian, German.
    Uses your project's mapping if available.
    """
    name = LANG_CODE_TO_LID_LABEL.get(lang_code, lang_code)
    return str(name)

def matrix_to_pairdict(mat: np.ndarray, lang_codes: List[str]) -> Dict[str, float]:
    """
    Convert [N,N] matrix to {"LangA__LangB": value, ...} using i<j.
    """
    n = len(lang_codes)
    out: Dict[str, float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            a = lang_display_name(lang_codes[i])
            b = lang_display_name(lang_codes[j])
            out[f"{a}__{b}"] = float(mat[i, j])
    return out

def find_layer_npy_files(in_dir: str) -> List[Tuple[int, str]]:
    """
    Find files like layer_07_langsim.npy and return sorted list [(7, path), ...]
    """
    pat = re.compile(r"^layer_(\d+)_langsim\.npy$")
    found = []
    for fn in os.listdir(in_dir):
        m = pat.match(fn)
        if m:
            layer = int(m.group(1))
            found.append((layer, os.path.join(in_dir, fn)))
    found.sort(key=lambda x: x[0])
    return found

def load_sims_from_dir(in_dir: str) -> Tuple[np.ndarray, str]:
    """
    Returns:
      sims: np.ndarray [L,N,N]
      source: "npy" or "npz"
    """
    # 1) Prefer per-layer .npy
    layer_files = find_layer_npy_files(in_dir)
    if layer_files:
        mats = []
        layers = []
        for l, path in layer_files:
            mat = np.load(path)
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                raise ValueError(f"Bad matrix shape in {path}: {mat.shape}, expected [N,N]")
            mats.append(mat)
            layers.append(l)

        # Allow non-contiguous layers, but we’ll just stack in file order
        sims = np.stack(mats, axis=0)  # [L,N,N] where L=len(files)
        return sims, "npy"

    # 2) Fallback: layerwise_langsim.npz
    npz_path = os.path.join(in_dir, "layerwise_langsim.npz")
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        if "sims" not in data.files:
            raise KeyError(f"{npz_path} has no key 'sims'. Keys={data.files}")
        sims = data["sims"]
        if sims.ndim != 3 or sims.shape[1] != sims.shape[2]:
            raise ValueError(f"Bad sims shape in {npz_path}: {sims.shape}, expected [L,N,N]")
        return sims, "npz"

    raise FileNotFoundError(
        f"No layer_XX_langsim.npy files found AND no layerwise_langsim.npz found in: {in_dir}"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, required=True,
                        help="Directory containing layer_XX_langsim.npy or layerwise_langsim.npz, and lang_codes.json")
    parser.add_argument("--lang_codes_name", type=str, default="lang_codes.json")
    parser.add_argument("--export_layer", type=int, default=-1,
                        help="Layer index to export. Default -1 means last layer in loaded sims array.")
    parser.add_argument("--export_all_layers", action="store_true",
                        help="Export all layers to layerwise_full_similarity.json (big).")
    parser.add_argument("--out_name", type=str, default="full_similarity.json",
                        help="Output JSON filename for single-layer export.")
    args = parser.parse_args()

    in_dir = args.in_dir
    lang_codes_path = os.path.join(in_dir, args.lang_codes_name)
    if not os.path.exists(lang_codes_path):
        raise FileNotFoundError(lang_codes_path)

    lang_codes = load_lang_codes(lang_codes_path)
    sims, source = load_sims_from_dir(in_dir)

    L, N1, N2 = sims.shape
    if N1 != N2:
        raise ValueError(f"sims must be [L,N,N], got {sims.shape}")
    if len(lang_codes) != N1:
        raise ValueError(f"lang_codes length {len(lang_codes)} != sims N {N1}")

    export_layer = args.export_layer
    if export_layer < 0:
        export_layer = L + export_layer  # -1 => last
    if export_layer < 0 or export_layer >= L:
        raise ValueError(f"--export_layer out of range: {export_layer}, total loaded layers={L}")

    lang_names = [lang_display_name(lc) for lc in lang_codes]

    if args.export_all_layers:
        layers_obj = {}
        for l in range(L):
            layers_obj[f"layer_{l:02d}"] = matrix_to_pairdict(sims[l], lang_codes)
        out = {
            "source": source,
            "num_layers": int(L),
            "lang_codes": lang_codes,
            "lang_names": lang_names,
            "layers": layers_obj,
        }
        out_path = os.path.join(in_dir, "layerwise_full_similarity.json")
        atomic_save_json(out_path, out)
        print(f"[OK] Saved: {out_path}")
    else:
        out = {
            "source": source,
            "layer": int(export_layer),
            "num_layers": int(L),
            "lang_codes": lang_codes,
            "lang_names": lang_names,
            "full_similarity": matrix_to_pairdict(sims[export_layer], lang_codes),
        }
        out_path = os.path.join(in_dir, args.out_name)
        atomic_save_json(out_path, out)
        print(f"[OK] Saved: {out_path}")

if __name__ == "__main__":
    main()
