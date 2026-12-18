import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate(x, positions):
    # Toy RoPE with one frequency per pair of head coordinates.
    pairs = x.shape[-1] // 2
    frequencies = 10000.0 ** (-torch.arange(pairs) / pairs)
    theta = positions[:, None] * frequencies
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * theta.cos() - b * theta.sin(),
                        b * theta.cos() + a * theta.sin()), dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.merge = nn.Linear(width, width, bias=False)
        self.norm2 = nn.RMSNorm(width)
        self.gate = nn.Linear(width, 4 * width, bias=False)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, x, cache=None):
        batch, length, width = x.shape
        offset = 0 if cache is None else cache[0].shape[-2]
        positions = torch.arange(offset, offset + length)
        q, k, v = [t.reshape(batch, length, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(self.norm1(x)).chunk(3, dim=-1)]
        q, k = rotate(q, positions), rotate(k, positions)
        if cache is not None:
            # Only one new query. All previous keys and its own key are legal.
            assert length == 1
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.merge(mixed.transpose(1, 2).reshape(batch, length, width))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h)), (k, v)


torch.manual_seed(42)
block = TransformerBlock().eval()
tokens = torch.randn(2, 6, 32)
with torch.no_grad():
    full, _ = block(tokens)
    changed = tokens.clone()
    changed[:, -1] += 10
    altered, _ = block(changed)
    torch.testing.assert_close(full[:, :-1], altered[:, :-1])
    print("Earlier tokens unchanged")

    _, cache = block(tokens[:, :-1])
    last, cache = block(tokens[:, -1:], cache)
    torch.testing.assert_close(last, full[:, -1:])
    print("Last row matches. Keys now stored:", cache[0].shape)
