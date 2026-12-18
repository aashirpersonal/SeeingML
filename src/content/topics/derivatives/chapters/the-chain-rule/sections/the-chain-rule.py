import torch

x = torch.tensor(2.0, requires_grad=True)

# Residual block: F(x) = 0.05 * x  PLUS  skip highway + x
f_x = 0.05 * x
y = f_x + x
y.backward()

print("Total dy/dx (0.05 + 1.00):", x.grad.item())  # 1.05
