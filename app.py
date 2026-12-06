"""Gradio demo: upload a photo or use the webcam to get the predicted emotion,
class probabilities and a Grad-CAM overlay.

Usage:
    python app.py --checkpoint outputs/best_v2.pth          # arch read from checkpoint
    python app.py --checkpoint best_model.pth --arch v1     # old v1 checkpoint
"""
import argparse

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.gradcam import grad_cam
from src.model import IMG_SIZE, load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([transforms.Resize(IMG_SIZE), transforms.ToTensor()])
model, class_names = None, None  # set in main()


def predict_emotion(img: np.ndarray):
    if img is None:
        return "No image", {}, None
    pil = Image.fromarray(img).convert("RGB")
    x = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    pred_label = class_names[int(np.argmax(probs))]

    # Grad-CAM (already upsampled to 128x128), resized to the original photo
    cam, _ = grad_cam(x, model)
    cam_arr = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(pil.size))
    heatmap = (plt.cm.jet(cam_arr / 255.0)[..., :3] * 255).astype(np.uint8)
    overlay = (0.6 * np.array(pil, dtype=np.float32) + 0.4 * heatmap).astype(np.uint8)
    return pred_label, {c: float(p) for c, p in zip(class_names, probs)}, overlay


def build_demo() -> gr.Interface:
    return gr.Interface(
        fn=predict_emotion,
        inputs=gr.Image(sources=["webcam", "upload"], type="numpy", label="Image / Webcam"),
        outputs=[gr.Label(label="Predicted Emotion"), gr.Label(label="Probabilities"),
                 gr.Image(label="Grad-CAM")],
        title="Human Face Emotion Recognition",
    )


def main() -> None:
    global model, class_names
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/best_v2.pth")
    parser.add_argument("--arch", default=None, choices=["v1", "v2"],
                        help="only needed for old checkpoints without an 'arch' key")
    args = parser.parse_args()
    model, class_names = load_model(args.checkpoint, device, args.arch)
    build_demo().launch()


if __name__ == "__main__":
    main()
