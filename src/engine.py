"""Training / evaluation engine shared by v1 and v2.

Key fixes vs. the original notebook:
  * EarlyStopping stores copy.deepcopy(model.state_dict()). The old
    `state_dict().copy()` is a *shallow* dict copy whose tensors alias the live
    parameters, so the "best" weights silently became the last-epoch weights.
  * Best weights are ALWAYS restored after the loop (the old code restored them
    only when early stopping fired, i.e. never if all 30 epochs ran).
  * Model selection uses the validation split only; the test split is evaluated
    exactly once, by the caller, after training is finished.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class Recipe:
    """Training hyper-parameters. v1 = original recipe, v2 = improved recipe."""
    optimizer: str = "adam"          # "adam" | "adamw"
    lr: float = 1e-3                 # Adam lr, or OneCycle max_lr for AdamW
    weight_decay: float = 0.0
    onecycle: bool = False
    class_weighted: bool = False
    epochs: int = 30
    patience: int = 5
    monitor: str = "val_loss"        # "val_loss" (lower) | "val_macro_f1" (higher)
    amp: bool = True                 # mixed precision on the T4


RECIPES = {
    "v1": Recipe(),
    "v2": Recipe(optimizer="adamw", lr=3e-3, weight_decay=5e-4, onecycle=True,
                 class_weighted=True, epochs=30, patience=7, monitor="val_macro_f1"),
}


class EarlyStopping:
    """Tracks the best monitored value and keeps a DEEP copy of the best weights."""

    def __init__(self, patience: int, mode: str = "min"):
        self.patience, self.mode = patience, mode
        self.best, self.best_state, self.best_epoch = None, None, -1
        self.counter, self.should_stop = 0, False

    def _improved(self, v: float) -> bool:
        if self.best is None:
            return True
        return v < self.best if self.mode == "min" else v > self.best

    def step(self, value: float, model: nn.Module, epoch: int) -> bool:
        if self._improved(value):
            self.best, self.best_epoch, self.counter = value, epoch, 0
            self.best_state = copy.deepcopy(model.state_dict())  # <- the fix
            return True
        self.counter += 1
        self.should_stop = self.counter >= self.patience
        return False

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


@torch.no_grad()
def predict(model, loader, device, amp=True):
    """Return (y_true, y_pred, probs, mean unweighted CE loss)."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    ys, ps, probs, loss_sum = [], [], [], 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        loss_sum += ce(logits, y).item()
        pr = logits.softmax(1)
        ys.append(y.cpu()); ps.append(pr.argmax(1).cpu()); probs.append(pr.cpu())
    y_true, y_pred = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y_true, y_pred, torch.cat(probs).numpy(), loss_sum / len(y_true)


def summarize(y_true, y_pred) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}


def fit(model, train_loader, val_loader, recipe: Recipe, device,
        class_w: torch.Tensor | None = None, ckpt_path: str | None = None,
        extra_ckpt: dict | None = None, log=print):
    """Train with the given recipe; return (model with best weights, history)."""
    model.to(device)
    crit = nn.CrossEntropyLoss(
        weight=class_w.to(device) if (recipe.class_weighted and class_w is not None) else None)

    if recipe.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    sched = (torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=recipe.lr, epochs=recipe.epochs,
                steps_per_epoch=len(train_loader), pct_start=0.3)
             if recipe.onecycle else None)
    scaler = torch.amp.GradScaler(enabled=recipe.amp and device.type == "cuda")

    mode = "min" if recipe.monitor == "val_loss" else "max"
    stopper = EarlyStopping(recipe.patience, mode)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr")}

    for ep in range(1, recipe.epochs + 1):
        t0 = time.time()
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()                      # OneCycle steps per batch
            tot += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)

        yv, pv, _, vloss = predict(model, val_loader, device, recipe.amp)
        m = summarize(yv, pv)
        hist["train_loss"].append(tot / n); hist["train_acc"].append(correct / n)
        hist["val_loss"].append(vloss); hist["val_acc"].append(m["accuracy"])
        hist["val_macro_f1"].append(m["macro_f1"]); hist["lr"].append(opt.param_groups[0]["lr"])

        value = vloss if recipe.monitor == "val_loss" else m["macro_f1"]
        improved = stopper.step(value, model, ep)
        if improved and ckpt_path:
            torch.save({"model_state_dict": stopper.best_state, "epoch": ep,
                        recipe.monitor: value, **(extra_ckpt or {})}, ckpt_path)
        log(f"ep {ep:02d} | train {tot/n:.4f}/{correct/n:.3f} | val {vloss:.4f}/"
            f"{m['accuracy']:.3f} F1 {m['macro_f1']:.3f} | {time.time()-t0:.0f}s"
            f"{'  *best*' if improved else ''}")
        if stopper.should_stop:
            log(f"early stop at epoch {ep}; best epoch {stopper.best_epoch}")
            break

    stopper.restore(model)  # always restore best weights
    hist["best_epoch"] = stopper.best_epoch
    return model, hist
