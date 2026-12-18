import torch
from torch import nn

# A tiny vocabulary after splitting into pieces by hand.
pieces = ["un", "lock", "ed", "lock"]
vocab = {"un": 0, "lock": 1, "ed": 2}
ids = torch.tensor([vocab[piece] for piece in pieces])

torch.manual_seed(42)
table = nn.Embedding(num_embeddings=len(vocab), embedding_dim=4)
vectors = table(ids)  # random, untrained rows
print("IDs:", ids.tolist())
print("Embedding shape:", vectors.shape)
print("Same row for both occurrences of lock:", torch.equal(vectors[1], vectors[3]))

# Reproduce one binary context update with a fixed detector.
words = nn.Embedding.from_pretrained(torch.tensor([[0., 1.], [0., -1.]]), freeze=False)
detector = torch.tensor([2., 0.])
coffee = torch.tensor(0)
optimizer = torch.optim.SGD(words.parameters(), lr=0.1)
score = words(coffee) @ detector
loss = nn.functional.binary_cross_entropy_with_logits(score, torch.tensor(1.))
loss.backward()
optimizer.step()
print("Coffee, then tea:", words.weight.detach().tolist())
print("New probability:", torch.sigmoid(words(coffee) @ detector).item())
