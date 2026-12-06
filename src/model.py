"""Models for 5-class facial expression recognition.

EmotionNet   (v1): original 3-block CNN, Flatten + FC head (~3.3M params, most in fc1).
EmotionNetV2 (v2): 4 blocks of [Conv-BN-ReLU] x2 + MaxPool, Global Average Pooling
                   head (~1.2M params). BN stabilises training; GAP removes the huge
                   flatten layer, which cuts overfitting and makes Grad-CAM cleaner.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise"]
IMG_SIZE = (128, 128)


# --------------------------------------------------------------------------- v1
class EmotionNet(nn.Module):
    """Original model, kept unchanged so v1 checkpoints still load."""

    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, 3)
        self.pool3 = nn.MaxPool2d(2, 2)
        # 128x128 input -> 128 channels of 14x14 after three conv/pool blocks
        self.fc1 = nn.Linear(128 * 14 * 14, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = self.pool3(torch.relu(self.conv3(x)))
        x = x.flatten(1)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc2(x)  # raw logits; CrossEntropyLoss applies softmax

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.conv3


# --------------------------------------------------------------------------- v2
def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    """3x3 conv (no bias: BN supplies the shift) -> BatchNorm -> ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class EmotionNetV2(nn.Module):
    """[CBR x2 + MaxPool] x4 -> GAP -> Dropout -> Linear.

    Shapes for a 128x128 input:
      [B,3,128,128] -> [B,32,64,64] -> [B,64,32,32] -> [B,128,16,16] -> [B,256,8,8]
      -> GAP -> [B,256] -> [B,num_classes]
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES),
                 widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        blocks, c_in = [], 3
        for w in widths:
            blocks.append(nn.Sequential(conv_bn_relu(c_in, w), conv_bn_relu(w, w),
                                        nn.MaxPool2d(2)))
            c_in = w
        self.features = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gap(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))

    @property
    def gradcam_layer(self) -> nn.Module:
        # last conv of the last block (before its BN/ReLU): 8x8 spatial map
        return self.features[-1][1][0]


ARCHS = {"v1": EmotionNet, "v2": EmotionNetV2}


def build_model(arch: str, num_classes: int = len(CLASS_NAMES)) -> nn.Module:
    return ARCHS[arch](num_classes)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_model(checkpoint_path: str, device: torch.device, arch: str | None = None):
    """Load a checkpoint saved by this repo. New checkpoints store 'arch' and
    'class_names'; old v1 checkpoints (no 'arch' key) fall back to v1."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    arch = arch or ckpt.get("arch", "v1")
    names = ckpt.get("class_names", CLASS_NAMES)
    model = build_model(arch, len(names)).to(device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    return model, names
