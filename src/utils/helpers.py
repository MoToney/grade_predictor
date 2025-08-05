import os
from pathlib import Path
import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]  # Go up from utils/ to src/ to root


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def ensure_dir(directory: str):
    os.makedirs(directory, exist_ok=True)
