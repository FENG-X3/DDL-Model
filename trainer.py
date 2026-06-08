import math

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from schedules import GammaScheduler, LAUsageScheduler


class AlphaScheduler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.value = float(cfg["alpha_init"])

    def step(self, epoch, la_pool_size, la_initial_size):
        if self.cfg.get("alpha_mode", "la_aware") == "static":
            self.value = float(self.cfg.get("alpha_static", self.cfg["alpha_init"]))
            return self.value
        a0 = float(self.cfg["alpha_init"])
        a1 = float(self.cfg["alpha_max"])
        ramp_epochs = max(int(self.cfg.get("alpha_ramp_epochs", self.cfg["epochs"])), 1)
        alpha_time = a0 + (a1 - a0) * min(1.0, (epoch + 1) / ramp_epochs)
        if self.cfg.get("alpha_mode", "la_aware") == "time":
            candidate = alpha_time
        else:
            la_ratio = float(np.clip(la_pool_size / max(la_initial_size, 1.0), 0.0, 1.0))
            alpha_la = a0 + (a1 - a0) * (1.0 - la_ratio)
            w = float(self.cfg.get("alpha_la_weight", 0.5))
            candidate = (1.0 - w) * alpha_time + w * alpha_la
        candidate = float(np.clip(candidate, a0, a1))
        self.value = max(self.value, candidate)
        return self.value


@torch.no_grad()
def dynamic_discard(model, x_la, y_la, device, gamma, cfg, la_initial_size):
    if len(x_la) == 0 or gamma <= 0:
        return x_la, y_la, 0
    model.eval()
    x = torch.tensor(x_la, dtype=torch.float32, device=device)
    y = torch.tensor(y_la, dtype=torch.float32, device=device)
    pred, _ = model(x)
    errors = (pred - y).abs().detach().cpu().numpy()
    mae = float(max(errors.mean(), 1e-12))
    norm = errors / mae
    scale = float(cfg.get("dd_prob_scale", 0.5))
    max_p = float(cfg.get("dd_max_drop_prob", 0.08))
    drop_p = np.clip(gamma * scale * (1.0 - np.exp(-norm)), 0.0, max_p)
    keep = np.random.rand(len(drop_p)) > drop_p
    x_new, y_new = x_la[keep], y_la[keep]
    min_retain = int(max(la_initial_size * float(cfg.get("min_la_retain_ratio", 0.5)), 1))
    if len(x_new) < min_retain:
        top_idx = np.argsort(errors)[:min_retain]
        x_new, y_new = x_la[top_idx], y_la[top_idx]
    return x_new, y_new, int(len(x_la) - len(x_new))


@torch.no_grad()
def evaluate(model, x, y, device):
    model.eval()
    xx = torch.tensor(x, dtype=torch.float32, device=device)
    yy = torch.tensor(y, dtype=torch.float32, device=device)
    pred, _ = model(xx)
    pred = pred.detach().cpu().numpy()
    yy = yy.detach().cpu().numpy()
    return {
        "mae": mean_absolute_error(yy, pred),
        "mse": mean_squared_error(yy, pred),
        "rmse": math.sqrt(mean_squared_error(yy, pred)),
        "r2": r2_score(yy, pred),
    }


def train(cfg, model, data, device):
    x_ha, y_ha = data["x_ha_train"], data["y_ha_train"]
    x_val, y_val = data["x_ha_val"], data["y_ha_val"]
    x_test, y_test = data["x_ha_test"], data["y_ha_test"]
    x_la_pool = data["x_la"].copy()
    y_la_pool = data["y_la"].copy()
    la_initial_size = len(x_la_pool)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=float(cfg["lr_factor"]), patience=int(cfg["lr_patience"]), min_lr=float(cfg["min_lr"])
    )
    mse = torch.nn.MSELoss()
    ce = torch.nn.CrossEntropyLoss()
    alpha_sched = AlphaScheduler(cfg)
    la_sched = LAUsageScheduler(cfg)
    gamma_sched = GammaScheduler(cfg)

    best_val = 1e18
    best_state = None
    bad_epochs = 0
    shock_freeze = 0
    history = []
    prev_la_usage = 0.0
    loss_ema = None
    ema_beta = float(cfg.get("loss_ema_beta", 0.9))

    for epoch in range(int(cfg["epochs"])):
        la_usage_frac, la_usage_target = la_sched.step(epoch)
        alpha = alpha_sched.step(epoch, len(x_la_pool), la_initial_size)
        beta = 1.0 - alpha

        n_la_sample = int(len(x_la_pool) * la_usage_frac)
        cap = int(cfg.get("la_per_epoch_max", 0))
        if cap > 0:
            n_la_sample = min(n_la_sample, cap)
        if n_la_sample > 0:
            idx = np.random.permutation(len(x_la_pool))[:n_la_sample]
            x_la_use, y_la_use = x_la_pool[idx], y_la_pool[idx]
        else:
            x_la_use = np.empty((0, x_ha.shape[1]), dtype=np.float32)
            y_la_use = np.empty((0,), dtype=np.float32)

        x_train = np.concatenate([x_ha, x_la_use], axis=0)
        y_train = np.concatenate([y_ha, y_la_use], axis=0)
        aux_train = np.concatenate([np.zeros(len(x_ha), dtype=np.int64), np.ones(len(x_la_use), dtype=np.int64)])
        perm = np.random.permutation(len(x_train))
        x_train, y_train, aux_train = x_train[perm], y_train[perm], aux_train[perm]

        loader = DataLoader(
            TensorDataset(
                torch.tensor(x_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32),
                torch.tensor(aux_train, dtype=torch.long),
            ),
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            num_workers=int(cfg.get("num_workers", 0)),
            pin_memory=True,
            drop_last=True,
        )

        model.train()
        tr_losses = []
        for bx, by, bs in loader:
            bx, by, bs = bx.to(device), by.to(device), bs.to(device)
            opt.zero_grad(set_to_none=True)
            pred, aux = model(bx)
            loss = alpha * mse(pred, by) + beta * ce(aux, bs)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())

        train_loss = float(np.mean(tr_losses))
        loss_ema = train_loss if loss_ema is None else ema_beta * loss_ema + (1.0 - ema_beta) * train_loss
        val_res = evaluate(model, x_val, y_val, device)
        scheduler.step(val_res["mae"])

        gamma = gamma_sched.value(epoch, la_usage_frac)
        dd_removed = 0
        dd_happened = False
        if (
            bool(cfg.get("enable_dd", True))
            and epoch >= int(cfg.get("dd_start_epoch", 10))
            and (epoch - int(cfg.get("dd_start_epoch", 10))) % int(cfg.get("dd_interval", 10)) == 0
            and len(x_la_pool) > 0
            and la_usage_frac > 0
        ):
            x_la_pool, y_la_pool, dd_removed = dynamic_discard(
                model, x_la_pool, y_la_pool, device, gamma, cfg, la_initial_size
            )
            dd_happened = dd_removed > 0

        rho_jump = abs(la_usage_frac - prev_la_usage)
        if dd_happened or rho_jump > float(cfg.get("la_shock_threshold", 0.15)):
            shock_freeze = int(cfg.get("shock_freeze_epochs", 5))

        if val_res["mae"] < best_val:
            best_val = val_res["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        elif shock_freeze > 0:
            shock_freeze -= 1
        else:
            bad_epochs += 1

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_mae": float(val_res["mae"]),
                "val_r2": float(val_res["r2"]),
                "alpha": float(alpha),
                "la_pool_size": int(len(x_la_pool)),
                "la_retain_ratio": float(len(x_la_pool) / max(la_initial_size, 1)),
                "la_usage_frac": float(la_usage_frac),
                "dd_gamma": float(gamma),
                "dd_removed": int(dd_removed),
            }
        )
        prev_la_usage = la_usage_frac
        if bad_epochs >= int(cfg["early_stop_patience"]):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_scaled = evaluate(model, x_test, y_test, device)
    pred_scaled = predict(model, x_test, device)
    return history, test_scaled, pred_scaled


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    xx = torch.tensor(x, dtype=torch.float32, device=device)
    pred, _ = model(xx)
    return pred.detach().cpu().numpy()


def final_metrics(y_true_raw, y_pred_raw):
    return {
        "MAE": float(mean_absolute_error(y_true_raw, y_pred_raw)),
        "MSE": float(mean_squared_error(y_true_raw, y_pred_raw)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true_raw, y_pred_raw))),
        "R2": float(r2_score(y_true_raw, y_pred_raw)),
        "MAPE": float(mean_absolute_percentage_error(y_true_raw, y_pred_raw)),
    }
