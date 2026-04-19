# utils/noisy_apertus.py
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Callable

import torch
import torch.nn as nn


# =========================================================
# Dynamic sigma controller (same API as noisy_qwen3)
# =========================================================
@dataclass
class NoiseController:
    """
    Runtime-controllable noise knob.

    - set_sigma(): change noise scale without reloading model
    - set_enabled(): enable/disable noise quickly
    """
    sigma: float = 0.0
    enabled: bool = True

    def set_sigma(self, sigma: float) -> None:
        self.sigma = float(sigma)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)


# =========================================================
# Identify Apertus MLP blocks
# =========================================================
def _is_mlp_like_module(module_name: str, module: nn.Module) -> bool:
    """
    Conservative matcher for Apertus:
      - name contains ".mlp" (typical: model.layers.{i}.mlp)
      - or class name contains "MLP"
    """
    n = (module_name or "").lower()
    cls = module.__class__.__name__.lower()
    name_hit = ".mlp" in n or n.endswith("mlp") or "mlp" in n
    cls_hit = "mlp" in cls
    return name_hit or cls_hit


def _has_apertus_style_mlp_fields(m: nn.Module) -> bool:
    """
    Apertus log shows:
      ApertusMLP has: up_proj, down_proj, act_fn
    (No gate_proj in your log.)
    """
    return hasattr(m, "up_proj") and hasattr(m, "down_proj") and hasattr(m, "act_fn")


def _get_apertus_mlp_parts(m: nn.Module):
    """
    Return (up_proj, down_proj, act_fn) for ApertusMLP.
    """
    up = getattr(m, "up_proj", None)
    down = getattr(m, "down_proj", None)
    act_fn = getattr(m, "act_fn", None)
    return up, down, act_fn


# =========================================================
# Patch logic (noise after activation)
# =========================================================
def attach_noisy_apertus_mlp_activation_patch(
    model: nn.Module,
    controller: Optional[NoiseController] = None,
    verbose: bool = True,
) -> Tuple[NoiseController, Dict[str, Callable]]:
    """
    Patch ApertusMLP forward to inject noise RIGHT AFTER activation.

    Since ApertusMLP in your log has fields:
      - up_proj (Linear)
      - down_proj (Linear)
      - act_fn (XIELUActivation)

    We patch:
      y = down_proj( act_fn( up_proj(x) ) + N(0, sigma^2) )

    Notes:
      - We do NOT touch weights (safe for cpu-offload / mixed device_map).
      - Noise is added in the same dtype/device as activation tensor.
      - Sigma is controlled dynamically via controller.set_sigma().

    Returns:
      controller, restore_map (module_name -> original_forward)
    """
    if controller is None:
        controller = NoiseController(sigma=0.0, enabled=True)

    restore: Dict[str, Callable] = {}
    patched = 0
    skipped = 0

    for name, m in model.named_modules():
        if not _is_mlp_like_module(name, m):
            continue
        if not _has_apertus_style_mlp_fields(m):
            skipped += 1
            continue

        up, down, act_fn = _get_apertus_mlp_parts(m)
        if up is None or down is None or (not callable(act_fn)):
            skipped += 1
            continue

        # Prevent double patch
        if getattr(m, "_noisy_mlp_patched", False):
            continue

        orig_forward = m.forward
        restore[name] = orig_forward

        def make_forward(orig_fwd, up_proj, down_proj, act, ctrl: NoiseController):
            def forward_patched(*args, **kwargs):
                """
                Most HF MLP forward signature: forward(hidden_states)
                We'll try to grab input tensor from args[0] or kwargs["hidden_states"].
                """
                if len(args) >= 1:
                    x = args[0]
                    rest_args = args[1:]
                else:
                    x = kwargs.get("hidden_states", None)
                    rest_args = ()

                if x is None or (not torch.is_tensor(x)):
                    # Fall back to original if we can't locate hidden_states
                    return orig_fwd(*args, **kwargs)

                # Compute
                z = up_proj(x)
                a = act(z)

                if ctrl.enabled and ctrl.sigma > 0.0:
                    # Match dtype/device; don't force float32 unless user wants
                    a = a + torch.randn_like(a) * a.new_tensor(ctrl.sigma)

                y = down_proj(a)

                # Preserve potential extra behavior? (ApertusMLP typically returns tensor only)
                return y

            return forward_patched

        m.forward = make_forward(orig_forward, up, down, act_fn, controller)
        setattr(m, "_noisy_mlp_patched", True)
        patched += 1

    if verbose:
        print(f"[NoisyApertus] Patched MLP blocks: {patched}, skipped_mlp_like: {skipped}")

    return controller, restore


def restore_patched_mlps(model: nn.Module, restore_map: Dict[str, Callable]) -> None:
    """
    Restore original forward methods for patched MLP modules.
    """
    name_to_module = dict(model.named_modules())
    restored = 0
    for name, orig_forward in restore_map.items():
        m = name_to_module.get(name, None)
        if m is None:
            continue
        try:
            m.forward = orig_forward
            setattr(m, "_noisy_mlp_patched", False)
            restored += 1
        except Exception:
            pass
    print(f"[NoisyApertus] Restored patched MLP blocks: {restored}")