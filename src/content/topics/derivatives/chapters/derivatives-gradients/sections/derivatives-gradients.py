import torch

w = torch.tensor([2.2, 1.0], requires_grad=True)
loss = 0.4 * w[0]**2 + 1.2 * w[1]**2
loss.backward()

print("Gradient +grad L (uphill):", w.grad.tolist())  # [1.76, 2.40]
with torch.no_grad():
    w -= 0.25 * w.grad  # One Gradient Descent step (-eta * grad L)
print("Updated weights:", w.tolist())
