import json
import os
from copy import deepcopy


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_config(config_path):
    config_path = os.path.abspath(config_path)
    cfg = deepcopy(_load_json(config_path))
    cfg["config_path"] = config_path
    return cfg
