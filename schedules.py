import math


def sigmoid01(x, steepness=6.0):
    return 1.0 / (1.0 + math.exp(-steepness * (x - 0.5)))


class LAUsageScheduler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rho = 0.0
        self.target = 0.0

    def _raw_target(self, epoch):
        ha_only = int(self.cfg.get("ha_only_epochs", 0))
        if epoch < ha_only:
            return 0.0
        t = epoch - ha_only + 1
        ramp = max(int(self.cfg.get("la_intro_ramp_epochs", 30)), 1)
        x = t / ramp
        if bool(self.cfg.get("la_intro_sigmoid", True)):
            return sigmoid01(x)
        return min(1.0, x)

    def step(self, epoch):
        self.target = self._raw_target(epoch)
        mode = self.cfg.get("la_usage_schedule", "bounded")
        if mode == "direct":
            self.rho = self.target
            return self.rho, self.target
        delta_max = float(self.cfg.get("la_usage_max_delta", 0.05))
        self.rho = min(self.target, self.rho + delta_max)
        return self.rho, self.target


class GammaScheduler:
    def __init__(self, cfg):
        self.cfg = cfg

    def value(self, epoch, la_usage_rho):
        if not bool(self.cfg.get("enable_dd", True)) or la_usage_rho <= 0:
            return 0.0
        ha_only = int(self.cfg.get("ha_only_epochs", 0))
        if epoch < ha_only:
            return 0.0
        warmup = max(int(self.cfg.get("dd_gamma_warmup_epochs", 40)), 1)
        rel = epoch - ha_only + 1
        frac = min(max(rel, 0) / warmup, 1.0)
        return float(self.cfg.get("dd_gamma_base", 0.15)) * frac
