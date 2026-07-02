"""Grad-CAM for the Zoobot / ConvNeXt ring classifier.

Highlights the image regions that drove a prediction, so a reviewer can
confirm the model looked at a real ring structure and not at noise or a
neighbouring source. Adds interpretability / scientific trust to each call.

Tuned for timm ConvNeXt (the Zoobot encoder): the default target layer is the
last stage, whose activation is (B, C, H, W).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _default_target_layer(model):
    """Last convolutional stage of a timm ConvNeXt, with a generic fallback."""
    if hasattr(model, "stages"):
        return model.stages[-1]
    last_conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("No se encontró una capa objetivo para Grad-CAM.")
    return last_conv


def gradcam(model, input_tensor, target_class=1, target_layer=None):
    """Return a normalised [0, 1] Grad-CAM heatmap of shape (H, W).

    `input_tensor` is a single preprocessed image as (1, 3, H, W).
    """
    model.eval()
    target_layer = target_layer or _default_target_layer(model)

    captured = {}

    def forward_hook(_module, _inp, output):
        captured["activations"] = output.detach()

    def backward_hook(_module, _grad_in, grad_out):
        captured["gradients"] = grad_out[0].detach()

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)
    try:
        x = input_tensor.clone().requires_grad_(True)
        logits = model(x)
        score = logits[:, target_class].sum()
        model.zero_grad(set_to_none=True)
        score.backward()

        activations = captured["activations"]          # (B, C, H, W)
        gradients = captured["gradients"]               # (B, C, H, W)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:],
                            mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    cam = cam - cam.min()
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def overlay(rgb_uint8, heatmap, alpha=0.45):
    """Blend a Grad-CAM heatmap over an RGB uint8 image. Returns uint8 (H, W, 3)."""
    from matplotlib import cm

    colored = cm.jet(np.asarray(heatmap, dtype=np.float64))[..., :3]
    base = np.asarray(rgb_uint8, dtype=np.float64) / 255.0
    blended = (1.0 - alpha) * base + alpha * colored
    return (np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8)
