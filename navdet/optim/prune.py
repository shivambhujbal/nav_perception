"""Magnitude pruning of Conv2d weights that survives fine-tuning.

Two patterns:
  * unstructured  - global L1, any sparsity level. Shrinks the compressed model;
                    no speed-up on dense hardware.
  * 2:4           - in every group of 4 input-channel weights keep the 2 largest.
                    This is the pattern Ampere/Orin sparse tensor cores accelerate
                    (TensorRT: trtexec --sparsity=enable).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _convs(model: nn.Module, skip_head: bool = True):
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if m.groups != 1:          # depthwise convs are tiny and fragile
                continue
            if skip_head and ".dfl" in name:  # fixed DFL projection
                continue
            yield name, m


def unstructured_masks(model: nn.Module, amount: float) -> Dict[str, torch.Tensor]:
    convs = list(_convs(model))
    allw = torch.cat([m.weight.detach().abs().flatten() for _, m in convs])
    k = int(amount * allw.numel())
    thr = allw.kthvalue(k).values if k > 0 else allw.min() - 1
    return {f"{n}.weight": (m.weight.detach().abs() > thr).float() for n, m in convs}


def two_four_masks(model: nn.Module) -> Dict[str, torch.Tensor]:
    masks = {}
    for n, m in _convs(model):
        w = m.weight.detach()
        o, i, kh, kw = w.shape
        if i % 4:
            continue
        g = w.permute(0, 2, 3, 1).reshape(-1, 4).abs()          # groups of 4 along input channels
        keep = torch.zeros_like(g).scatter_(1, g.topk(2, dim=1).indices, 1.0)
        masks[f"{n}.weight"] = keep.reshape(o, kh, kw, i).permute(0, 3, 1, 2).contiguous()
    return masks


@torch.no_grad()
def apply_masks(model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    for name, mask in masks.items():
        p = params.get(name)
        if p is not None:
            if mask.device != p.device:
                masks[name] = mask = mask.to(p.device)
            p.mul_(mask.to(p.dtype))


def sparsity(model: nn.Module) -> float:
    z = t = 0
    for _, m in _convs(model, skip_head=False):
        z += int((m.weight == 0).sum())
        t += m.weight.numel()
    return z / max(t, 1)
