import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, RobustScaler


class DDLDataModule:
    def __init__(self, cfg):
        self.cfg = cfg
        self.x_scaler = RobustScaler()
        self.y_scaler = RobustScaler()
        self.poly = PolynomialFeatures(
            degree=cfg["poly_degree"],
            interaction_only=cfg["poly_interaction_only"],
            include_bias=True,
        )
        self.province_categories = []
        self.n_cont = 0

    def _augment_ha(self, x_ha, y_ha):
        rep = int(self.cfg["ha_augment_replication"])
        if rep <= 0:
            return x_ha, y_ha
        x_rep = np.repeat(x_ha, rep, axis=0)
        feat_std = x_ha[:, : self.n_cont].std(axis=0)
        noise = np.random.normal(
            loc=0.0,
            scale=feat_std * float(self.cfg["ha_augment_noise_scale"]),
            size=(x_rep.shape[0], self.n_cont),
        )
        x_rep[:, : self.n_cont] = x_rep[:, : self.n_cont] + noise
        return np.vstack([x_ha, x_rep]), np.concatenate([y_ha, np.repeat(y_ha, rep)])

    def _cap_la_dataframe(self, la_df):
        n_raw = len(la_df)
        ratio = float(np.clip(float(self.cfg.get("la_sample_ratio", 1.0)), 0.0, 1.0))
        target = int(n_raw * ratio) if ratio < 1.0 else n_raw
        max_n = self.cfg.get("la_max_samples")
        if max_n is not None and int(max_n) > 0:
            target = min(target, int(max_n))
        if target >= n_raw:
            return la_df, n_raw
        la_df = la_df.sample(n=max(target, 1), random_state=int(self.cfg.get("seed", 42))).reset_index(drop=True)
        return la_df, n_raw

    def _split_feature_groups(self, feats):
        one_hot = set(self.cfg.get("one_hot_features", ["Province"]))
        no_scale = set(self.cfg.get("no_scale_features", ["n_control"]))
        cont_cols = [f for f in feats if f not in one_hot and f not in no_scale]
        passthrough_cols = [f for f in feats if f in no_scale]
        one_hot_cols = [f for f in feats if f in one_hot]
        return cont_cols, passthrough_cols, one_hot_cols

    def _build_raw_matrix(self, df, cont_cols, passthrough_cols, one_hot_cols):
        blocks = [df[cont_cols].to_numpy(dtype=np.float32)]
        for col in passthrough_cols:
            blocks.append(df[col].to_numpy(dtype=np.float32).reshape(-1, 1))
        for col in one_hot_cols:
            for cat in self.province_categories:
                blocks.append((df[col].astype(str) == str(cat)).astype(np.float32).reshape(-1, 1))
        return np.hstack(blocks).astype(np.float32)

    def _transform_matrix(self, x_raw, fit=False):
        x_cont = x_raw[:, : self.n_cont]
        x_pass = x_raw[:, self.n_cont :]
        if fit:
            x_cont_scaled = self.x_scaler.fit_transform(x_cont)
            x_cont_poly = self.poly.fit_transform(x_cont_scaled)
        else:
            x_cont_scaled = self.x_scaler.transform(x_cont)
            x_cont_poly = self.poly.transform(x_cont_scaled)
        return np.hstack([x_cont_poly, x_pass]).astype(np.float32)

    def prepare(self):
        target = self.cfg["target"]
        feats = self.cfg["features"]
        cont_cols, passthrough_cols, one_hot_cols = self._split_feature_groups(feats)
        self.n_cont = len(cont_cols)

        ha_df = pd.read_excel(self.cfg["ha_path"], sheet_name=self.cfg.get("ha_sheet", 0))
        la_df = pd.read_excel(self.cfg["la_path"])
        cols = feats + [target]
        ha_df = ha_df.loc[:, cols].dropna().reset_index(drop=True)
        la_df = la_df.loc[:, cols].dropna().reset_index(drop=True)
        la_df, n_la_raw = self._cap_la_dataframe(la_df)

        if one_hot_cols:
            cats = set()
            for col in one_hot_cols:
                cats |= set(ha_df[col].astype(str)) | set(la_df[col].astype(str))
            self.province_categories = sorted(cats)
        else:
            self.province_categories = []

        ha_train, ha_test = train_test_split(ha_df, test_size=self.cfg["test_size"], random_state=self.cfg["seed"])
        ha_train, ha_val = train_test_split(ha_train, test_size=self.cfg["val_size"], random_state=self.cfg["seed"])

        x_ha_train = self._build_raw_matrix(ha_train, cont_cols, passthrough_cols, one_hot_cols)
        y_ha_train = ha_train[target].to_numpy(dtype=np.float32)
        x_ha_val = self._build_raw_matrix(ha_val, cont_cols, passthrough_cols, one_hot_cols)
        y_ha_val = ha_val[target].to_numpy(dtype=np.float32)
        x_ha_test = self._build_raw_matrix(ha_test, cont_cols, passthrough_cols, one_hot_cols)
        y_ha_test = ha_test[target].to_numpy(dtype=np.float32)
        x_la = self._build_raw_matrix(la_df, cont_cols, passthrough_cols, one_hot_cols)
        y_la = la_df[target].to_numpy(dtype=np.float32)

        x_ha_aug, y_ha_aug = self._augment_ha(x_ha_train, y_ha_train)
        x_ha_train_poly = self._transform_matrix(x_ha_aug, fit=True)
        x_ha_val_poly = self._transform_matrix(x_ha_val, fit=False)
        x_ha_test_poly = self._transform_matrix(x_ha_test, fit=False)
        x_la_poly = self._transform_matrix(x_la, fit=False)

        self.y_scaler.fit(y_ha_aug.reshape(-1, 1))

        return {
            "x_ha_train": x_ha_train_poly,
            "y_ha_train": self.y_scaler.transform(y_ha_aug.reshape(-1, 1)).astype(np.float32).reshape(-1),
            "x_ha_val": x_ha_val_poly,
            "y_ha_val": self.y_scaler.transform(y_ha_val.reshape(-1, 1)).astype(np.float32).reshape(-1),
            "x_ha_test": x_ha_test_poly,
            "y_ha_test": self.y_scaler.transform(y_ha_test.reshape(-1, 1)).astype(np.float32).reshape(-1),
            "x_la": x_la_poly,
            "y_la": self.y_scaler.transform(y_la.reshape(-1, 1)).astype(np.float32).reshape(-1),
            "raw_test_y": y_ha_test.astype(np.float32),
            "input_dim": int(x_ha_train_poly.shape[1]),
            "n_la_raw": int(n_la_raw),
            "n_la_loaded": int(len(y_la)),
        }

    def inverse_y(self, y_scaled):
        return self.y_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).reshape(-1)
