import torch
torch.manual_seed(42)
import torch.nn as nn

# Hidden layers use GELU (or ReLU / LeakyReLU); final layer outputs raw logits
# because nn.CrossEntropyLoss applies numerically stable Log-Softmax internally!
classifier = nn.Sequential(
    nn.Linear(128, 256),
    nn.GELU(),           # smooth activation
    nn.Linear(256, 128),
    nn.GELU(),
    nn.Linear(128, 10),  # 10 raw class logits -> pass straight to CrossEntropyLoss
)

loss_fn = nn.CrossEntropyLoss()
logits = classifier(torch.randn(2, 128))
print("Raw scores per example:", logits.shape[1])
print("Loss:", loss_fn(logits, torch.tensor([3, 7])).item())
