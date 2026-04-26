from __future__ import annotations
from importlib import import_module
from typing import Type

from src.base_model import BaseModel


def load_model_class(class_path: str) -> Type[BaseModel]:
    """
    Exemplo de class_path:
        models.sklearn_logreg.SklearnLogRegModel
    """
    module_path, class_name = class_path.rsplit(".", 1)

    module = import_module(module_path)
    cls = getattr(module, class_name)

    if not issubclass(cls, BaseModel):
        raise TypeError(f"{class_path} não herda BaseModel.")

    return cls
