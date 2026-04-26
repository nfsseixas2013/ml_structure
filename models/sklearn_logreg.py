from __future__ import annotations
from typing import Dict

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.base_model import BaseModel, DataBundle


class SklearnLogRegModel(BaseModel):
    def train(self, data: DataBundle) -> None:
        if not data.has_arrays():
            raise ValueError("SklearnLogRegModel precisa de X_train, y_train, X_test e y_test.")

        self.model = LogisticRegression(**self.params)
        self.model.fit(data.X_train, data.y_train)

    def validate(self, data: DataBundle) -> Dict[str, float]:
        predictions = self.model.predict(data.X_test)

        return {
            "accuracy": float(accuracy_score(data.y_test, predictions)),
            "f1": float(f1_score(data.y_test, predictions)),
        }
