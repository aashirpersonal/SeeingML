import torch
torch.manual_seed(42)
rank, alpha = 2, 4
W = torch.randn(12, 16)  # frozen base weight
A = torch.randn(rank, 16, requires_grad=True)
B = torch.zeros(12, rank, requires_grad=True)
x = torch.randn(16)
preferred, rejected = 0, 1
optimizer = torch.optim.SGD([A, B], lr=0.001)

def predict():
    return W @ x + (alpha / rank) * (B @ (A @ x))

print("Trainable:", A.numel() + B.numel(), "vs full:", W.numel())
print("Initially matches the base:", torch.allclose(predict(), W @ x))
# The demonstration is answer 1. Its teacher later prefers answer 0.
sft_loss = -predict().log_softmax(0)[rejected]
sft_loss.backward()
optimizer.step()
ref = predict().log_softmax(0).detach().clone()
print("SFT loss before and after:", sft_loss.item(), -ref[rejected].item())

def pair_margin(log_probs):
    return log_probs[preferred] - log_probs[rejected]

optimizer.zero_grad()
beta = 0.5
change = pair_margin(predict().log_softmax(0)) - pair_margin(ref)
dpo_loss = -torch.nn.functional.logsigmoid(beta * change)
dpo_loss.backward()
optimizer.step()
new = predict().log_softmax(0)
print("Preferred/rejected ratio:", pair_margin(ref).exp().item(),
      "->", pair_margin(new).exp().item())
merged = W + (alpha / rank) * (B @ A)
print("Merge preserves output:", torch.allclose(predict(), merged @ x, atol=1e-6))
