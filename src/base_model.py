from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import mlflow


@dataclass
class DataBundle:
    # modo tabular em memória
    X_train: Optional[Any] = None
    y_train: Optional[Any] = None
    X_test: Optional[Any] = None
    y_test: Optional[Any] = None

    # modo dataloader (opcional)
    train_loader: Optional[Any] = None
    test_loader: Optional[Any] = None

    def has_arrays(self) -> bool:
        return (
            self.X_train is not None and
            self.y_train is not None and
            self.X_test is not None and
            self.y_test is not None
        )

    def has_loaders(self) -> bool:
        return self.train_loader is not None and self.test_loader is not None


class BaseModel(ABC):
    def __init__(self, name: str, params: Dict[str, Any], cfg: Dict[str, Any]):
        self.name = name
        self.params = params
        self.cfg = cfg
        self.model = None

    @abstractmethod
    def train(self, data: DataBundle) -> None:
        raise NotImplementedError

    @abstractmethod
    def validate(self, data: DataBundle) -> Dict[str, float]:
        raise NotImplementedError

    def log_params(self) -> None:
        mlflow.log_params({f"{self.name}.{k}": v for k, v in self.params.items()})

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        mlflow.log_metrics(metrics)
