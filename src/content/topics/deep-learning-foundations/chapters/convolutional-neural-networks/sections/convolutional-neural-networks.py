import torch
import torch.nn as nn

# Clean Conv -> BatchNorm -> ReLU -> Pool vision block
cnn = nn.Sequential(
    # Stage 1: 3 RGB channels -> 32 learnable filters (Same Padding: k=3, p=1)
    nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),          # halves H and W

    # Stage 2: 32 input maps -> 64 output maps
    nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),         # Global Average Pooling -> (B, 64, 1, 1)
    nn.Flatten(),
    nn.Linear(64, 10),                    # 10 class logits
)
images = torch.randn(2, 3, 32, 32)
for layer in cnn:
    images = layer(images)
    print(type(layer).__name__, tuple(images.shape))
