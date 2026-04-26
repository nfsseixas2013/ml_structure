from __future__ import annotations
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

from src.base_model import BaseModel, DataBundle


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchMLPModel(BaseModel):
    def train(self, data: DataBundle) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        hidden_size = int(self.params.get("hidden_size", 128))
        lr = float(self.params.get("lr", 1e-3))
        epochs = int(self.params.get("epochs", 5))
        batch_size = int(self.params.get("batch_size", 256))

        if data.has_loaders():
            train_loader = data.train_loader
            first_batch = next(iter(train_loader))
            input_dim = first_batch[0].shape[1]
        else:
            if not data.has_arrays():
                raise ValueError("TorchMLPModel precisa de arrays ou DataLoader.")

            X_train = torch.tensor(np.asarray(data.X_train), dtype=torch.float32)
            y_train = torch.tensor(np.asarray(data.y_train).reshape(-1), dtype=torch.float32)

            train_dataset = TensorDataset(X_train, y_train)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            input_dim = X_train.shape[1]

        self.model = _MLP(input_dim=input_dim, hidden_size=hidden_size).to(device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()

        self.model.train()
        for _ in range(epochs):
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()

    def validate(self, data: DataBundle) -> Dict[str, float]:
        device = next(self.model.parameters()).device

        if data.has_loaders():
            test_loader = data.test_loader
            y_true = []
            y_pred = []

            self.model.eval()
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(device, non_blocking=True)
                    logits = self.model(xb).detach().cpu().numpy()
                    preds = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)

                    y_pred.append(preds)
                    y_true.append(yb.detach().cpu().numpy().astype(int))

            y_true = np.concatenate(y_true)
            y_pred = np.concatenate(y_pred)

        else:
            if not data.has_arrays():
                raise ValueError("TorchMLPModel precisa de arrays ou DataLoader.")

            X_test = torch.tensor(np.asarray(data.X_test), dtype=torch.float32).to(device)
            y_true = np.asarray(data.y_test).astype(int)

            self.model.eval()
            with torch.no_grad():
                logits = self.model(X_test).detach().cpu().numpy()

            y_pred = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred)),
        }
