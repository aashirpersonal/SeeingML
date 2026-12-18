import torch

# A tiny regression problem with a known slope
torch.manual_seed(42)
model = torch.nn.Linear(1, 1)
x = torch.linspace(-1, 1, 32).reshape(-1, 1)
target = 2 * x + 1
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.03,
    weight_decay=0.01,
)
warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=5)
decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=95, eta_min=1e-5)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[warmup, decay],
    milestones=[5],
)

for epoch in range(100):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()
    rate = optimizer.param_groups[0]['lr']
    optimizer.step()
    scheduler.step()
    if epoch in (0, 4, 5, 24, 99):
        print(f"Step {epoch+1}: rate = {rate:.7f}, loss before update = {loss.item():.5f}")
