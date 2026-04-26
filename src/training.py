from __future__ import annotations
from typing import Any, Dict, List

import mlflow

from src.base_model import DataBundle
from src.load_data import build_dataloaders_if_enabled
from src.plugin_loader import load_model_class


def resolve_models(cfg: Dict[str, Any]) -> List[str]:
    enabled_models = cfg.get("train", {}).get("enabled_models", [])
    models_cfg = cfg.get("models", {})

    final_models = []

    for model_key in enabled_models:
        if model_key not in models_cfg:
            raise KeyError(
                f"O modelo '{model_key}' está em train.enabled_models, "
                f"mas não existe na seção models."
            )

        if models_cfg[model_key].get("enabled", True):
            final_models.append(model_key)

    return final_models


def run(cfg: Dict[str, Any], base_data: DataBundle) -> List[Dict[str, Any]]:
    mlflow.set_experiment(cfg["project"]["experiment_name"])

    results = []

    for model_key in resolve_models(cfg):
        model_cfg = cfg["models"][model_key]
        class_path = model_cfg["class_path"]
        params = model_cfg.get("params", {})
        use_dataloader = bool(model_cfg.get("use_dataloader", False))

        data_for_model = base_data

        if use_dataloader or cfg.get("data", {}).get("dataloader", {}).get("enabled", False):
            batch_size_override = params.get("batch_size")
            train_loader, test_loader = build_dataloaders_if_enabled(
                cfg=cfg,
                X_train=base_data.X_train,
                y_train=base_data.y_train,
                X_test=base_data.X_test,
                y_test=base_data.y_test,
                force_enabled=use_dataloader,
                batch_size_override=batch_size_override,
            )

            data_for_model = DataBundle(
                X_train=base_data.X_train,
                y_train=base_data.y_train,
                X_test=base_data.X_test,
                y_test=base_data.y_test,
                train_loader=train_loader,
                test_loader=test_loader,
            )

        ModelClass = load_model_class(class_path)
        model = ModelClass(name=model_key, params=params, cfg=cfg)

        with mlflow.start_run(run_name=model_key):
            mlflow.set_tag("model_key", model_key)
            mlflow.set_tag("class_path", class_path)
            mlflow.set_tag("use_dataloader", str(use_dataloader))

            model.log_params()
            model.train(data_for_model)
            metrics = model.validate(data_for_model)
            model.log_metrics(metrics)

            results.append(
                {
                    "model_key": model_key,
                    "metrics": metrics,
                    "run_id": mlflow.active_run().info.run_id,
                }
            )

    return results
