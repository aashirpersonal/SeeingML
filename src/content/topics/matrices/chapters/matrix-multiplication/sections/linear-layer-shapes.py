import torch

layer = torch.nn.Linear(3, 2)
x = torch.tensor([[2., 1., 3.]]).repeat(5, 1)
manual = x @ layer.weight.T + layer.bias
torch.testing.assert_close(manual, layer(x))
print(manual.shape)  # torch.Size([5, 2])
