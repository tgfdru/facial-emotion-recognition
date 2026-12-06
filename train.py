"""Train and compare v1 (original) vs v2 (improved) on one fixed 70/15/15 split.

Protocol
  1. Stratified split saved to splits.json (identical images for both models).
  2. Each model is trained and selected on the VALIDATION split only.
  3. After both are finished, each is evaluated on the TEST split exactly once.

Outputs (outputs/):
  best_v1.pth, best_v2.pth   checkpoints (with arch + class_names)
  results.json               val/test accuracy, macro-F1, per-class report, params, epochs
  history_v1.json, history_v2.json
  fig_curves.png, fig_confusion.png, fig_gradcam.png

Usage (Colab):  python train.py --data_dir /path/to/Data
Smoke test:     python train.py --data_dir tiny_data --epochs 1 --batch 8 --workers 0
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.data import build_splits, class_weights, make_loaders
from src.engine import RECIPES, fit, predict, summarize
from src.gradcam import grad_cam
from src.model import build_model, count_params


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--models", default="v1,v2", help="comma list of v1,v2")
    ap.add_argument("--recipe", default=None, choices=["v1", "v2"],
                    help="force one recipe for all models (e.g. --models v1 --recipe v2 "
                         "isolates the effect of the recipe from the architecture)")
    ap.add_argument("--epochs", type=int, default=None, help="override recipe epochs")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    results, hists, test_preds = {}, {}, {}
    for arch in args.models.split(","):
        set_seed(args.seed)
        rname = args.recipe or arch
        recipe = copy.deepcopy(RECIPES[rname])
        if args.epochs:
            recipe.epochs = args.epochs
        # v1 keeps its original recipe: no augmentation; v2 uses augmentation
        train_ds, val_ds, test_ds, classes, targets = build_splits(
            args.data_dir, split_file=str(out / "splits.json"), seed=args.seed,
            augment_train=(rname == "v2"))
        tl, vl, te = make_loaders(train_ds, val_ds, test_ds, args.batch, args.workers)
        cw = class_weights(targets, train_ds.indices, len(classes))
        model = build_model(arch, len(classes))
        print(f"\n=== {arch}: {count_params(model):,} params | train {len(train_ds)} "
              f"val {len(val_ds)} test {len(test_ds)} | class weights {cw.numpy().round(2)}")

        model, hist = fit(model, tl, vl, recipe, device, class_w=cw,
                          ckpt_path=str(out / f"best_{arch}.pth"),
                          extra_ckpt={"arch": arch, "class_names": classes})
        hists[arch] = hist
        yv, pv, _, vloss = predict(model, vl, device)

        # ---- the single test-set evaluation for this model ----
        yt, pt, _, tloss = predict(model, te, device)
        test_preds[arch] = (yt, pt)
        results[arch] = {
            "params": count_params(model), "best_epoch": hist["best_epoch"],
            "epochs_run": len(hist["val_loss"]),
            "val": {**summarize(yv, pv), "loss": vloss},
            "test": {**summarize(yt, pt), "loss": tloss,
                     "per_class": classification_report(yt, pt, target_names=classes,
                                                        output_dict=True, zero_division=0)},
            "confusion_test": confusion_matrix(yt, pt).tolist(),
        }
        (out / f"history_{arch}.json").write_text(json.dumps(hist, indent=1))
        print(f"[{arch}] VAL acc {results[arch]['val']['accuracy']:.4f} "
              f"F1 {results[arch]['val']['macro_f1']:.4f} | TEST acc "
              f"{results[arch]['test']['accuracy']:.4f} F1 {results[arch]['test']['macro_f1']:.4f}")
        print(classification_report(yt, pt, target_names=classes, digits=4, zero_division=0))

    results["classes"] = classes
    (out / "results.json").write_text(json.dumps(results, indent=2))

    # ---------------- figures ----------------
    archs = list(hists)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for a in archs:
        h = hists[a]
        ax[0].plot(h["train_loss"], label=f"{a} train"); ax[0].plot(h["val_loss"], "--", label=f"{a} val")
        ax[1].plot(h["train_acc"], label=f"{a} train"); ax[1].plot(h["val_acc"], "--", label=f"{a} val")
        ax[2].plot(h["val_macro_f1"], label=f"{a} val")
    for a_, t in zip(ax, ["loss", "accuracy", "macro-F1"]):
        a_.set_title(t); a_.set_xlabel("epoch"); a_.legend(); a_.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out / "fig_curves.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, len(archs), figsize=(6 * len(archs), 5))
    ax = np.atleast_1d(ax)
    for a_, a in zip(ax, archs):
        cm = confusion_matrix(*test_preds[a], normalize="true")
        im = a_.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        a_.set_xticks(range(len(classes)), classes, rotation=45); a_.set_yticks(range(len(classes)), classes)
        for i in range(len(classes)):
            for j in range(len(classes)):
                a_.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > .5 else "black", fontsize=8)
        a_.set_title(f"{a} test (row-normalised)"); a_.set_xlabel("pred"); a_.set_ylabel("true")
    plt.tight_layout(); plt.savefig(out / "fig_confusion.png", dpi=150); plt.close()

    # Grad-CAM: one test image per class, both models side by side
    _, _, test_ds, _, _ = build_splits(args.data_dir, split_file=str(out / "splits.json"),
                                       augment_train=False)
    picks, seen = [], set()
    for k, gi in enumerate(test_ds.indices):
        c = targets[gi]
        if c not in seen:
            seen.add(c); picks.append(k)
        if len(seen) == len(classes):
            break
    models = {a: build_model(a, len(classes)).to(device) for a in archs}
    for a, m in models.items():
        m.load_state_dict(torch.load(out / f"best_{a}.pth", map_location=device)["model_state_dict"])
        m.eval()
    fig, ax = plt.subplots(len(archs), len(picks), figsize=(3 * len(picks), 3.2 * len(archs)))
    ax = np.array(ax).reshape(len(archs), len(picks))
    for j, k in enumerate(picks):
        x, y = test_ds[k]
        img = x.permute(1, 2, 0).numpy()
        for i, a in enumerate(archs):
            cam, p = grad_cam(x[None].to(device), models[a])
            ax[i, j].imshow(img); ax[i, j].imshow(cam, cmap="jet", alpha=0.4)
            ax[i, j].set_title(f"{a} | true {classes[y]}\npred {classes[p]}", fontsize=9)
            ax[i, j].axis("off")
    plt.tight_layout(); plt.savefig(out / "fig_gradcam.png", dpi=150); plt.close()
    print("saved outputs to", out.resolve())


if __name__ == "__main__":
    main()
