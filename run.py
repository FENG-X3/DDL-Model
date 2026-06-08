import argparse
import json
import os

import numpy as np
import torch

from config import load_config
from data import DDLDataModule
from model import DDLNet
from trainer import final_metrics, train
from utils import ensure_dir, seed_everything, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg_dir = os.path.dirname(os.path.abspath(args.config))
    if args.seed is not None:
        cfg["seed"] = args.seed
    for key in ("ha_path", "la_path", "save_dir"):
        if key in cfg and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.abspath(os.path.join(cfg_dir, cfg[key]))

    ensure_dir(cfg["save_dir"])
    seed_everything(int(cfg["seed"]))

    dm = DDLDataModule(cfg)
    data = dm.prepare()
    device = torch.device("cuda" if cfg.get("device", "cuda") == "cuda" and torch.cuda.is_available() else "cpu")
    model = DDLNet(input_dim=data["input_dim"], dropout=float(cfg["dropout"])).to(device)
    history, _, pred_scaled = train(cfg, model, data, device)

    y_pred = dm.inverse_y(pred_scaled)
    metrics = final_metrics(data["raw_test_y"], y_pred)

    write_json(os.path.join(cfg["save_dir"], "metrics.json"), metrics)
    write_json(os.path.join(cfg["save_dir"], "history.json"), history)
    np.save(os.path.join(cfg["save_dir"], "y_pred.npy"), y_pred)
    torch.save(model.state_dict(), os.path.join(cfg["save_dir"], "model.pt"))
    print(metrics)


if __name__ == "__main__":
    main()
