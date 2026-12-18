import torch

torch.manual_seed(42)
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = torch.nn.MSELoss()
X_batch = torch.tensor([[1.0], [2.0], [3.0]])
y_batch = 2 * X_batch + 1

optimizer.zero_grad()                             # 1. clear old .grad buffers
preds = model(X_batch)                            # 2. Forward Pass
loss = loss_fn(preds, y_batch)                    # 3. compute scalar Loss
loss.backward()                                   # 4. Backprop (fills every .grad!)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # prevent explosions
optimizer.step()                                  # 5. nudge weights downhill
print("Loss before:", loss.item())
print("Loss after:", loss_fn(model(X_batch), y_batch).item())
