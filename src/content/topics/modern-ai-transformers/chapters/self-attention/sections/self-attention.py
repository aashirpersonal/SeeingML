import torch
import torch.nn.functional as F

# One head with three tokens and equal dot products.
q = k = torch.ones(1, 1, 3, 1)
v = torch.tensor([1., 2., 3.]).view(1, 1, 3, 1)
changed = v.clone()
changed[:, :, -1] = 30

for causal in [False, True]:
    before = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    after = F.scaled_dot_product_attention(q, k, changed, is_causal=causal)
    print("Causal:", causal)
    print("First output:", before.flatten()[0].item(), "->", after.flatten()[0].item())
