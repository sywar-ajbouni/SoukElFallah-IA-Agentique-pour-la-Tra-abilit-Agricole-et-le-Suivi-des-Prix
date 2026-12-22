"""ML anomaly detection (IsolationForest + rolling z-score) and evaluation harness.

One reference model is shared by the Django signal and by the agent's hoarding
detector skill, so there is a single definition of "normal" in the project.
Baselines are synthetic (see simulator) and are not field-trained.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

FEATURES = ("stock_level_pct", "storage_temp_c", "dispatch_rate")
Z_THRESHOLD = 3.5


def _normal_series(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Diurnal 'normal' stock / temperature / dispatch behaviour (same shape as the simulator)."""
    hours = np.linspace(0, 72, n_samples)
    # Per-lot base levels cover every simulator node (stock 48-55 %, storage 27-32 C, +/- season).
    stock_base = rng.uniform(46.0, 58.0, n_samples)
    temp_base = rng.uniform(24.0, 34.0, n_samples)
    stock = stock_base + 5.0 * np.sin(2 * np.pi * hours / 24.0) + rng.normal(0, 1.8, n_samples)
    temp = temp_base - 4.5 * np.cos(2 * np.pi * hours / 24.0) + rng.normal(0, 1.1, n_samples)
    flow = 120.0 + 15.0 * np.sin(2 * np.pi * hours / 12.0) + rng.normal(0, 4.0, n_samples)
    return np.column_stack([stock, temp, flow])


@lru_cache(maxsize=1)
def reference_forest() -> IsolationForest:
    rng = np.random.default_rng(42)
    model = IsolationForest(n_estimators=150, contamination=0.01, random_state=42)
    return model.fit(_normal_series(512, rng))


def score_telemetry_sample(
    stock_level_pct: float,
    storage_temp_c: float,
    dispatch_rate: float,
    prior_stock_values: list[float],
) -> dict:
    observation = np.array([[stock_level_pct, storage_temp_c, dispatch_rate]], dtype=float)
    if not np.isfinite(observation).all():
        raise ValueError("Telemetry values must be finite.")

    model = reference_forest()
    isolation_score = float(-model.score_samples(observation)[0])
    isolation_outlier = bool(model.predict(observation)[0] == -1)

    prior = np.asarray(prior_stock_values, dtype=float)
    rolling_zscore = 0.0
    if prior.size >= 3:
        deviation = float(prior.std(ddof=1))
        if deviation > 0.0:
            rolling_zscore = abs(float(stock_level_pct) - float(prior.mean())) / deviation

    return {
        "isolation_forest_score": round(isolation_score, 6),
        "rolling_zscore": round(rolling_zscore, 6),
        "is_anomaly": bool(isolation_outlier or rolling_zscore > Z_THRESHOLD),
    }


class TunisianTelemetryAnomalyEngine:
    """IsolationForest + rolling z-score evaluated on a held-out labelled synthetic test set.

    The forest is fitted on a clean training series only. The test series receives three
    kinds of injected anomalies (stock collapse, storage heat, dispatch surge), one feature at
    a time, so the metrics are not inflated by anomalies that deviate on every feature.
    """

    def __init__(self, contamination: float = 0.01, random_state: int = 42):
        self.random_state = random_state
        self.model = IsolationForest(
            n_estimators=150, contamination=contamination, random_state=random_state
        )

    def fit_and_evaluate_synthetic_benchmark(self, n_samples: int = 600) -> dict:
        rng = np.random.default_rng(self.random_state)
        self.model.fit(_normal_series(n_samples, rng))

        test = _normal_series(n_samples, rng)
        y_true = np.zeros(n_samples, dtype=int)
        kind = np.full(n_samples, "", dtype=object)
        injected = rng.choice(n_samples, size=45, replace=False)
        for i, idx in enumerate(injected):
            y_true[idx] = 1
            if i % 3 == 0:
                test[idx, 0] -= rng.uniform(18.0, 28.0)
                kind[idx] = "stock_collapse"
            elif i % 3 == 1:
                test[idx, 1] += rng.uniform(9.0, 14.0)
                kind[idx] = "storage_heat"
            else:
                test[idx, 2] += rng.uniform(55.0, 95.0)
                kind[idx] = "dispatch_surge"

        forest_flags = self.model.predict(test) == -1
        frame = pd.DataFrame(test)
        rolling = frame.shift(1).rolling(window=25, min_periods=12)
        zscore_flags = (
            ((frame - rolling.mean()).abs() / rolling.std().replace(0, np.nan)) > Z_THRESHOLD
        ).any(axis=1).fillna(False).to_numpy()
        y_pred = np.logical_or(forest_flags, zscore_flags).astype(int)

        per_type_recall = {
            name: round(float(y_pred[kind == name].mean()), 4)
            for name in ("stock_collapse", "storage_heat", "dispatch_surge")
        }
        return {
            "samples": n_samples,
            "injected_anomalies": int(y_true.sum()),
            "detected_anomalies": int(y_pred.sum()),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "recall_by_anomaly_type": per_type_recall,
            "isolation_forest_only_f1": round(
                float(f1_score(y_true, forest_flags.astype(int), zero_division=0)), 4
            ),
        }


if __name__ == "__main__":
    print("ML evaluation (held-out synthetic test set):")
    for key, value in TunisianTelemetryAnomalyEngine().fit_and_evaluate_synthetic_benchmark().items():
        print(f"  {key}: {value}")
