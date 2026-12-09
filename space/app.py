"""Live demo for the Deep Learning course project.

Tab 1 (Part A): a CNN predicts the emotion of a face photo (upload or webcam).
Tab 2 (Part B): an LSTM forecasts the next day's minimum temperature in Melbourne
                from the previous 90 days.

Both models are the final models reported in the project, loaded from saved weights.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import gradio as gr
import spaces  # Hugging Face ZeroGPU hardware needs at least one @spaces.GPU function at startup
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import cv2

torch.set_grad_enabled(False)

@spaces.GPU
def _gpu_placeholder():
    """Never called: both models are small and run on the CPU, so visitors use no GPU quota."""
    return None

# ----------------------------------------------------------------- Part A: CNN
class EmotionCNN(nn.Module):
    """3 x [Conv 3x3 -> ReLU -> MaxPool 2x2] -> Flatten -> FC 256 -> Dropout -> FC 5 (same as PartA_CNN.ipynb)."""
    def __init__(self, filters=(32, 64, 128), dropout=0.3, img=48, n_classes=5):
        super().__init__()
        layers, c_in = [], 3
        for f in filters:
            layers += [nn.Conv2d(c_in, f, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = f
        self.features = nn.Sequential(*layers)
        side = img // 2 ** len(filters)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(c_in * side * side, 256), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

class EmotionCNNv2(nn.Module):
    """Final model (E6): 4 x [(Conv 3x3 -> BN -> ReLU) x 2 -> MaxPool -> Dropout2d] -> FC 256 -> BN -> ReLU -> Dropout -> FC 5."""
    def __init__(self, filters=(32, 64, 128, 256), dropout=0.5, fc=256, img=48, n_classes=5):
        super().__init__()
        layers, c_in = [], 3
        for f in filters:
            layers += [nn.Conv2d(c_in, f, 3, padding=1, bias=False), nn.BatchNorm2d(f), nn.ReLU(),
                       nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f), nn.ReLU(),
                       nn.MaxPool2d(2), nn.Dropout2d(0.1)]
            c_in = f
        self.features = nn.Sequential(*layers)
        side = img // 2 ** len(filters)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(c_in * side * side, fc), nn.BatchNorm1d(fc), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(fc, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

ckA = torch.load("partA_cnn.pth", map_location="cpu", weights_only=True)
IMG, CLASSES = ckA["img"], ckA["classes"]
MEAN = torch.tensor(ckA["mean"]).view(1, 3, 1, 1)   # training-set statistics
STD = torch.tensor(ckA["std"]).view(1, 3, 1, 1)
if ckA.get("arch") == "v2":
    cnn = EmotionCNNv2(img=IMG, n_classes=len(CLASSES))
else:
    cnn = EmotionCNN(ckA["filters"], ckA["dropout"], IMG, len(CLASSES))
TTA = ckA.get("tta", False)                          # average the photo and its mirror image
cnn.load_state_dict(ckA["state_dict"])
cnn.eval()

# The training photos are tight face crops in grey tones. A phone or webcam photo shows the
# whole scene in colour, so it is first reduced to the face and converted to grey, like the data.
FACE_DETECTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_face(image):
    """Return (face crop as a grey 3-channel PIL image, whether a face was found)."""
    gray = np.asarray(image.convert("L"))
    faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return Image.fromarray(gray).convert("RGB"), False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])        # largest face
    if w > 0.5 * gray.shape[1]:                                # already a close-up: keep it whole
        return Image.fromarray(gray).convert("RGB"), True
    x0, y0, x1, y1 = x, y, x + w, y + h                        # detector box matches the training crops best
    return Image.fromarray(gray[y0:y1, x0:x1]).convert("RGB"), True

def predict_photo(image):
    """PIL image -> ({class: probability}, the face the model saw, a note)."""
    if image is None:
        return {}, None, ""
    face, found = crop_face(image)
    x = np.asarray(face.resize((IMG, IMG), Image.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)          # [1, 3, 48, 48]
    x = (x - MEAN) / STD                                           # same normalisation as training
    probs = cnn(x).softmax(1)
    if TTA:
        probs = (probs + cnn(x.flip(3)).softmax(1)) / 2
    probs = probs[0]
    note = "Face found and cropped." if found else "No face found: the whole photo was used, so the result is unreliable. Try a closer, front-facing photo."
    return {c: float(p) for c, p in zip(CLASSES, probs)}, face.resize((144, 144), Image.NEAREST), note

# ---------------------------------------------------------------- Part B: LSTM
class SeqRegressor(nn.Module):
    """[B, T, 1] -> 2-layer LSTM -> last time step -> Linear -> [B] (same as PartB_LSTM.ipynb)."""
    def __init__(self, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(1, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.head = nn.Linear(hidden, 1)          # no output activation: regression

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)

ckB = torch.load("partB_lstm.pth", map_location="cpu", weights_only=True)
MU, SIGMA, T = ckB["mu"], ckB["sigma"], ckB["T"]
lstm = SeqRegressor(ckB["hidden"], ckB["layers"], ckB["dropout"])
lstm.load_state_dict(ckB["state_dict"])
lstm.eval()

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
raw = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Temp"].astype(float)
series = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="D")).interpolate(method="time")
FIRST = series.index[T]                         # first day with a full 90-day history
LAST = series.index[-1] + pd.Timedelta(days=1)  # 1 Jan 1991: after the data end

def forecast_next(last_window):
    """Last T temperatures in deg C (oldest first) -> next-day forecast in deg C."""
    x = torch.tensor((np.asarray(last_window, dtype=np.float32) - MU) / SIGMA).view(1, T, 1)
    return float(lstm(x).item() * SIGMA + MU)

def forecast_for(date_text):
    """Forecast the minimum temperature for a chosen date from the 90 days before it."""
    try:
        day = pd.Timestamp(date_text)
    except Exception:
        return "Enter a date as YYYY-MM-DD.", None
    if day < FIRST or day > LAST:
        return f"Choose a date between {FIRST.date()} and {LAST.date()}.", None
    history = series[day - pd.Timedelta(days=T): day - pd.Timedelta(days=1)]
    pred = forecast_next(history.values)
    true = series.get(day)
    split = "test year (unseen in training)" if day.year >= 1989 else "training/validation years"
    text = f"Forecast for {day.date()}: {pred:.2f} °C"
    text += f"\nTrue value: {true:.2f} °C (error {pred - true:+.2f} °C), {split}" if true is not None else "\nTrue value: unknown (after the data end)"

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(history.index, history.values, lw=1.2, label=f"last {T} days (input)")
    ax.scatter([day], [pred], color="#C8601E", zorder=3, s=50, label="LSTM forecast")
    if true is not None:
        ax.scatter([day], [true], color="#14213D", marker="x", zorder=3, s=60, label="true value")
    ax.set_ylabel("min temperature (°C)"); ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=.3)
    fig.autofmt_xdate(); fig.tight_layout()
    return text, fig

# ------------------------------------------------------------------------ UI
with gr.Blocks(title="Deep Learning Course Project: CNN and LSTM") as demo:
    gr.Markdown("# Deep Learning Course Project\n"
                "Nader Al-Shehri · Ali Sultan Mohammed Al-Harthi · Adel Saleh Al-Khathami · Dr. Khalid Al-Harthi")
    with gr.Tab("Part A: Face emotion (CNN)"):
        gr.Markdown("Upload a face photo or use the webcam. The face is detected and cropped, then the CNN "
                    "(test accuracy 72.7%, 5 classes) returns the probability of each emotion. Works best with one clear, front-facing face.")
        with gr.Row():
            img_in = gr.Image(type="pil", sources=["upload", "webcam"], label="Face photo")
            with gr.Column():
                label_out = gr.Label(num_top_classes=5, label="Predicted emotion")
                with gr.Row():
                    face_out = gr.Image(label="What the model sees (48×48 face)", height=160)
                    note_out = gr.Textbox(label="Face detection", lines=3)
        gr.Button("Predict", variant="primary").click(predict_photo, img_in, [label_out, face_out, note_out])
    with gr.Tab("Part B: Temperature forecast (LSTM)"):
        gr.Markdown(f"Pick a date between {FIRST.date()} and {LAST.date()}. The LSTM (test RMSE 2.177 °C) "
                    f"forecasts that night's minimum temperature in Melbourne from the previous {T} days.")
        date_in = gr.Textbox(value="1990-07-15", label="Date (YYYY-MM-DD)")
        btn = gr.Button("Forecast", variant="primary")
        text_out = gr.Textbox(label="Result", lines=2)
        plot_out = gr.Plot(label="Input window and forecast")
        btn.click(forecast_for, date_in, [text_out, plot_out])
        gr.Examples(["1990-07-15", "1989-11-23", "1991-01-01"], date_in)

if __name__ == "__main__":
    demo.launch()
