"""Dataset loading with a stratified 70/15/15 train/val/test split.

Why two ImageFolder objects: torch's random_split shares one transform across
splits, so augmentation would leak into val/test. Here the *indices* are split
once (stratified, seeded, saved to disk) and each split wraps a dataset object
with its own transform.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .model import IMG_SIZE


def get_transforms(augment: bool):
    """Eval: resize + tensor. Train (v2 recipe): light, face-safe augmentation."""
    if not augment:
        return transforms.Compose([transforms.Resize(IMG_SIZE), transforms.ToTensor()])
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),          # expressions are ~symmetric
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),  # occlusion robustness
    ])


def stratified_split(targets, seed: int = 42, val: float = 0.15, test: float = 0.15):
    """Return (train_idx, val_idx, test_idx) with class proportions preserved."""
    idx = np.arange(len(targets))
    tr, tmp = train_test_split(idx, test_size=val + test, stratify=targets,
                               random_state=seed)
    va, te = train_test_split(tmp, test_size=test / (val + test),
                              stratify=np.asarray(targets)[tmp], random_state=seed)
    return tr, va, te


def build_splits(data_dir: str, split_file: str = "splits.json", seed: int = 42,
                 augment_train: bool = True):
    """Create (or reload) the fixed split and return three Subset datasets.

    The split is saved so v1 and v2 are trained/evaluated on identical images,
    and so the test set is never silently reshuffled between runs.
    """
    base = datasets.ImageFolder(data_dir)
    targets = base.targets
    p = Path(split_file)
    if p.exists():
        s = json.loads(p.read_text())
        tr, va, te = map(np.array, (s["train"], s["val"], s["test"]))
        assert s["n"] == len(targets), "dataset changed since split was saved"
    else:
        tr, va, te = stratified_split(targets, seed)
        p.write_text(json.dumps({"n": len(targets), "seed": seed, "train": tr.tolist(),
                                 "val": va.tolist(), "test": te.tolist()}))
    # leakage guard: the three index sets must be disjoint
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))

    train_ds = datasets.ImageFolder(data_dir, transform=get_transforms(augment_train))
    eval_ds = datasets.ImageFolder(data_dir, transform=get_transforms(False))
    return (Subset(train_ds, tr), Subset(eval_ds, va), Subset(eval_ds, te),
            base.classes, np.asarray(targets))


def class_weights(targets: np.ndarray, train_idx, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights from the TRAIN split only: w_c = N / (K * n_c)."""
    counts = np.bincount(targets[train_idx], minlength=n_classes)
    return torch.tensor(len(train_idx) / (n_classes * counts), dtype=torch.float32)


def make_loaders(train_ds, val_ds, test_ds, batch: int = 128, workers: int = 2):
    """Colab T4 runtimes expose 2 CPU cores -> 2 workers (the original 4 warned)."""
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=workers > 0)
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **kw),
            DataLoader(val_ds, shuffle=False, **kw),
            DataLoader(test_ds, shuffle=False, **kw))
