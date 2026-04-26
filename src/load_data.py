from __future__ import annotations
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.base_model import DataBundle


def _read_source(cfg: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    source_cfg = cfg["data"]["source"]
    source_type = source_cfg["type"].lower()
    target_col = source_cfg["target_col"]

    if source_type == "pickle":
        train_df = pd.read_pickle(source_cfg["train_path"])
        test_df = pd.read_pickle(source_cfg["test_path"])

    elif source_type == "csv":
        train_df = pd.read_csv(source_cfg["train_path"])
        test_df = pd.read_csv(source_cfg["test_path"])

    else:
        raise ValueError(f"Tipo de source não suportado: {source_type}")

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    return X_train, y_train, X_test, y_test


def build_dataloaders_if_enabled(
    cfg: Dict[str, Any],
    X_train,
    y_train,
    X_test,
    y_test,
    force_enabled: bool = False,
    batch_size_override: Optional[int] = None,
):
    enabled_global = bool(cfg.get("data", {}).get("dataloader", {}).get("enabled", False))
    enabled = enabled_global or force_enabled

    if not enabled:
        return None, None

    import torch
    from torch.utils.data import Dataset, DataLoader

    class TabularDataset(Dataset):
        def __init__(self, X, y):
            X_np = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
            y_np = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)

            self.X = np.asarray(X_np)
            self.y = np.asarray(y_np).reshape(-1)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, idx):
            x = torch.tensor(self.X[idx], dtype=torch.float32)
            y = torch.tensor(self.y[idx], dtype=torch.float32)
            return x, y

    dl_cfg = cfg.get("data", {}).get("dataloader", {})
    batch_size = int(batch_size_override or dl_cfg.get("batch_size", 256))
    num_workers = int(dl_cfg.get("num_workers", 0))
    pin_memory = bool(dl_cfg.get("pin_memory", True))

    train_ds = TabularDataset(X_train, y_train)
    test_ds = TabularDataset(X_test, y_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader


def load_data(cfg: Dict[str, Any]) -> DataBundle:
    X_train, y_train, X_test, y_test = _read_source(cfg)

    return DataBundle(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_loader=None,
        test_loader=None,
    )
