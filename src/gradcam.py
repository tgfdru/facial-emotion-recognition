"""Grad-CAM: highlight the face regions that drove the model's prediction."""
import numpy as np
import torch
import torch.nn as nn


def grad_cam(img_tensor: torch.Tensor, model: nn.Module, target_layer: nn.Module, class_idx: int = None):
    """Return (heatmap in [0, 1], predicted class index) for a single image tensor (1, 3, H, W).

    A tensor hook is used instead of a module backward hook, so it also works on blocks that
    contain in-place ReLUs (e.g. ResNet layer4)."""
    model.eval()
    store = {}

    def fwd_hook(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    with torch.enable_grad():
        output = model(img_tensor.requires_grad_(True))
        pred_class = output.argmax(dim=1).item()
        target = pred_class if class_idx is None else class_idx
        model.zero_grad()
        output[0, target].backward()
    handle.remove()

    acts = store["act"].detach().cpu().numpy()[0]
    grads = store["grad"].detach().cpu().numpy()[0]
    weights = grads.mean(axis=(1, 2))  # global-average-pooled gradients per channel

    cam = np.maximum((weights[:, None, None] * acts).sum(axis=0), 0)
    cam = cam / (cam.max() + 1e-10)
    return cam.astype(np.float32), pred_class
