import torch.nn as nn
import torchvision

class MobileNetV3SmallWrapper(nn.Module):
    def __init__(self, num_classes, dropout=0.4):
        super(MobileNetV3SmallWrapper, self).__init__()
        weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
        self.backbone = torchvision.models.mobilenet_v3_small(weights=weights).features

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x):
        x = self.backbone(x)
        logits = self.classifier(x)
        return logits
