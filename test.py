import torch
import torch.nn as nn

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
).to(device)

x = torch.randn(5, 10).to(device)
y_true = torch.randn(5,1 ).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


optimizer.zero_grad()
y_pred = model(x)
loss = criterion(y_pred, y_true)
loss.backward()
optimizer.step()

print(f'loss: {loss.item()}')
