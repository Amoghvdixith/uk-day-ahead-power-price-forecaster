"""LightGBM: many small decision trees, each correcting the errors of the ones before it."""
import lightgbm as lgb
import pandas as pd

from features.build import TARGET, feature_names
from settings import CFG


class LightGBMModel:
    def __init__(self, weather=False, name="lightgbm", **params):
        groups = ["price", "forecast", "calendar"] + (["weather"] if weather else [])
        self.name, self.features = name, feature_names(*groups)
        self.model = lgb.LGBMRegressor(
            objective="l1",              # learn by minimising MAE, the score we report
            random_state=CFG["seed"], n_jobs=1, deterministic=True, force_row_wise=True,  # repeatable results
            verbose=-1, **params)

    def fit(self, train: pd.DataFrame) -> "LightGBMModel":
        train = train.dropna(subset=[TARGET])     # rows without a price cannot teach anything
        self.model.fit(train[self.features].astype(float), train[TARGET])
        return self

    def predict(self, rows: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(rows[self.features].astype(float)), index=rows.index, name=self.name)

    def importance(self) -> pd.Series:
        """Share of the total error reduction that came from each feature (adds up to 1)."""
        gain = pd.Series(self.model.booster_.feature_importance("gain"), index=self.features)
        return (gain / gain.sum()).sort_values(ascending=False)
