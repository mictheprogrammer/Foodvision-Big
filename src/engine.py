from typing import Dict, List, Tuple
import torch
from torch import nn
from torchmetrics import Accuracy


def train_step(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    class_names,
    device: torch.device,
):
    train_acc = Accuracy(task="multiclass", num_classes=len(class_names)).to(device)
    train_acc.reset
    model.train()
    train_loss = 0
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc.update(y_pred_class, y)

    train_loss /= len(dataloader)
    return train_loss, train_acc.compute().item()


def test_step(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    class_names,
    device: torch.device,
):
    test_acc = Accuracy(task="multiclass", num_classes=len(class_names)).to(device)
    test_acc.reset
    model.eval()
    test_loss = 0
    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            test_loss += loss.item()
            y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
            test_acc.update(y_pred_class, y)
            test_loss /= len(dataloader)
    return test_loss, test_acc.compute().item()


def train(
    epochs,
    model,
    train_dataloader,
    test_dataloader,
    loss_fn,
    optimiser,
    class_names,
    device,
):
    results = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    for epoch in range(epochs):
        print(f"Epoch {epoch} cooking up")
        train_loss, train_acc = train_step(
            model=model,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimiser=optimiser,
            class_names=class_names,
            device=device,
        )
        test_loss, test_acc = test_step(
            model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            class_names=class_names,
            device=device,
        )
        print(
            f"Train loss = {train_loss:.4f}, Train Accuracy = {train_acc:.4f}| Test Loss = {test_loss:.4f}, Test Accuracy = {test_acc:.4f}"
        )
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
    return results
