"""Model definitions for 5-class facial expression recognition.

* EmotionNet    - original 3-block baseline CNN (v1), kept for comparison and old checkpoints.
* EmotionNetV2  - improved from-scratch CNN: double conv blocks, BatchNorm, spatial dropout,
                  global average pooling (v2, default).
* resnet18      - optional ImageNet-pretrained ResNet-18 fine-tuned on the same data (transfer learning).
"""
import torch
import torch.nn as nn
from torchvision import models, transforms

CLASS_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise"]

# Input settings per architecture: image size and normalisation statistics.
ARCH_CONFIG = {
    "emotionnet": {"img_size": (128, 128), "mean": None, "std": None},
    "emotionnet_v2": {"img_size": (96, 96), "mean": [0.5] * 3, "std": [0.5] * 3},
    "resnet18": {"img_size": (112, 112), "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}
IMG_SIZE = ARCH_CONFIG["emotionnet"]["img_size"]  # backward compatibility


# ---------------------------------------------------------------------------
# v1 baseline (unchanged so old checkpoints still load)
# ---------------------------------------------------------------------------
class EmotionNet(nn.Module):
    """Conv(32) -> Conv(64) -> Conv(128), each followed by ReLU + 2x2 max-pool,
    then FC(128) with Dropout(0.5) and a linear classifier head."""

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

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.conv3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = self.pool3(torch.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc2(x)  # raw logits; CrossEntropyLoss applies softmax


# ---------------------------------------------------------------------------
# v2 improved CNN
# ---------------------------------------------------------------------------
def conv_block(c_in: int, c_out: int, drop: float) -> nn.Sequential:
    """[Conv3x3 -> BN -> ReLU] x2 -> MaxPool 2x2 -> Dropout2d.
    Two stacked 3x3 convs see a 5x5 region with fewer parameters; BatchNorm stabilises
    and speeds up training; spatial dropout regularises whole feature maps."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(drop),
    )


class EmotionNetV2(nn.Module):
    """4 conv blocks (32-64-128-256) -> global average pooling -> Dropout -> FC.
    96x96 input -> 6x6x256 feature map -> 256-d vector -> class logits."""

    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, 0.05),
            conv_block(32, 64, 0.10),
            conv_block(64, 128, 0.15),
            conv_block(128, 256, 0.20),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # replaces the huge flatten->FC layer of v1
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    @property
    def gradcam_layer(self) -> nn.Module:
        # last conv layer of the last block (before pooling)
        return self.features[-1][3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


# ---------------------------------------------------------------------------
# Transfer learning option
# ---------------------------------------------------------------------------
class ResNet18Emotion(nn.Module):
    """ImageNet-pretrained ResNet-18 with a new 5-class head."""

    def __init__(self, num_classes: int = len(CLASS_NAMES), pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = models.resnet18(weights=weights)
        self.net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.net.fc.in_features, num_classes))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.net.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(arch: str = "emotionnet_v2", num_classes: int = len(CLASS_NAMES), pretrained: bool = True) -> nn.Module:
    if arch == "emotionnet":
        return EmotionNet(num_classes)
    if arch == "emotionnet_v2":
        return EmotionNetV2(num_classes)
    if arch == "resnet18":
        return ResNet18Emotion(num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown arch: {arch}")


def eval_transform(arch: str) -> transforms.Compose:
    """Pre-processing used at validation / inference time for a given architecture."""
    cfg = ARCH_CONFIG[arch]
    steps = []
    if arch != "emotionnet":  # v2 / resnet are trained on grayscale faces replicated to 3 channels
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps += [transforms.Resize(cfg["img_size"]), transforms.ToTensor()]
    if cfg["mean"] is not None:
        steps.append(transforms.Normalize(cfg["mean"], cfg["std"]))
    return transforms.Compose(steps)


def load_model(checkpoint_path: str, device: torch.device):
    """Load weights saved by either notebook. Returns (model, arch, class_names).
    Old v1 checkpoints have no 'arch' key and load as EmotionNet."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    arch = ckpt.get("arch", "emotionnet") if isinstance(ckpt, dict) else "emotionnet"
    class_names = ckpt.get("class_names", CLASS_NAMES) if isinstance(ckpt, dict) else CLASS_NAMES
    model = build_model(arch, len(class_names), pretrained=False).to(device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    return model, arch, list(class_names)
