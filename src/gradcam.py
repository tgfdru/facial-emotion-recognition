"""Grad-CAM: highlight the face regions that drove the model's prediction."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def grad_cam(img_tensor: torch.Tensor, model: nn.Module, target_layer: nn.Module | None = None,
             class_idx: int | None = None):
    """Return (heatmap in [0,1] at input resolution, class index) for one image (1,3,H,W).

    target_layer defaults to model.gradcam_layer (conv3 for v1, last conv for v2).
    class_idx defaults to the predicted class.
    """
    model.eval()
    target_layer = target_layer or model.gradcam_layer
    store = {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        with torch.enable_grad():
            out = model(img_tensor)
            idx = int(out.argmax(1)) if class_idx is None else class_idx
            model.zero_grad()
            out[0, idx].backward()
    finally:
        h1.remove(); h2.remove()

    acts, grads = store["act"].detach()[0], store["grad"].detach()[0]   # (C,h,w)
    weights = grads.mean(dim=(1, 2))                                  # GAP of gradients
    cam = F.relu((weights[:, None, None] * acts).sum(0))
    cam = F.interpolate(cam[None, None], size=img_tensor.shape[-2:], mode="bilinear",
                        align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-10)
    return cam.cpu().numpy().astype(np.float32), idx
