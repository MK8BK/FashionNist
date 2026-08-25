from math import ceil
import torch
from torch import nn
from torch.utils.data import DataLoader
from model import FashionMLP
from load_data import train_set, test_set

device = "cpu"
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()

batch_size = 64
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_size = len(test_set)
train_size = len(train_set)

model = FashionMLP()
loss_fn = nn.CrossEntropyLoss()
lr = 1e-3
optimizer = torch.optim.SGD(model.parameters(), lr=lr)

test_batch_count = ceil(test_size / batch_size)
train_batch_count = ceil(train_size / batch_size)
batch_mod = 100

epochs = 7

for epoch in range(1, epochs + 1):
    print(f"Epoch [{epoch}/{epochs}]")
    # train
    model.train()
    for batch, (X, y) in enumerate(train_loader):
        yhat = model(X)
        loss = loss_fn(yhat, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if batch % batch_mod == 0:
            print(
                f"Training on: [{batch*batch_size}/{train_size}] Loss: {loss.item():.3f}"
            )
    # test
    model.eval()
    with torch.no_grad():
        correct = 0
        total_loss = 0
        for X, y in test_loader:
            yhat = model(X)
            loss = loss_fn(yhat, y)
            total_loss += loss.item()
            correct += (yhat.argmax(dim=1) == y).sum().item()
        print(
            f"Accuracy: {correct*100/test_size:.2f}% Loss: {total_loss/test_batch_count:.3f}"
        )
    # split (sorry for the joke)

torch.save(model.state_dict(), "trained_fashion_mlp_7_epochs.pth")
