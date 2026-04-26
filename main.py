from __future__ import annotations
import yaml

from src.load_data import load_data
from src.training import run


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    cfg = load_config("config.yaml")
    base_data = load_data(cfg)
    results = run(cfg, base_data)

    for item in results:
        print(item)


if __name__ == "__main__":
    main()
