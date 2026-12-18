import torch
import torch.nn as nn

# A compact 3-layer Multi-Layer Perceptron (Input -> 64 -> 32 -> 1 Output)
model = nn.Sequential(
    nn.Linear(in_features=10, out_features=64),  # W1 * x + b1
    nn.ReLU(),                                   # non-linear hinge switch
    nn.Linear(in_features=64, out_features=32),  # W2 * h1 + b2
    nn.ReLU(),
    nn.Linear(in_features=32, out_features=1),   # final output logit
)

x_batch = torch.randn(16, 10)
logits = model(x_batch)
print("Output shape:", logits.shape)  # torch.Size([16, 1])
