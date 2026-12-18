import torch
import torch.nn as nn

block = nn.Sequential(
    nn.Linear(256, 256),
    nn.BatchNorm1d(256),
    nn.GELU(),
    nn.Dropout(p=0.2),   # breaks co-adaptation during model.train()
)

X_test = torch.randn(4, 256)  # example features, untrained block
block.train()
print("Same input twice in training:", torch.equal(block(X_test), block(X_test)))
block.eval()             # CRITICAL: turns Dropout OFF & freezes BatchNorm stats!
with torch.no_grad():    # skips building autograd graph -> faster & less RAM
    predictions = block(X_test)
    print("Same input twice at evaluation:", torch.equal(predictions, block(X_test)))
