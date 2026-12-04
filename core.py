"""PAD-Sim generation and train-only feature engineering."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES = ["cpu", "ram", "threads", "disk_read", "disk_write"]
PROFILES = {
    "idle service": [1.5, .8, 6, .05, .05],
    "web server": [12, 3.5, 40, .6, .8],
    "database": [18, 9, 60, 6, 5],
    "build compiler": [55, 5, 14, 3, 4],
    "browser": [9, 6, 32, .3, .4],
    "batch analytics": [40, 14, 20, 8, 2],
}
WEIGHTS = [.30, .20, .10, .10, .20, .10]
FAULTS = ["cpu_runaway", "memory_leak", "io_storm", "thread_explosion", "combined_mild"]
BASE_NAMES = [f"log_{name}" for name in FEATURES] + [
    "cpu_per_thread", "log_total_io", "write_ratio", *PROFILES,
]
GROUPS = {"C1": [f"deviation_{name}" for name in FEATURES],
          "C3": ["mahalanobis"], "C2": ["isolation_score"]}
FULL = tuple(GROUPS)


def generate(n=24000, seed=2026, severity=1.0):
    rng = np.random.default_rng(seed)
    classes = rng.choice(list(PROFILES), size=n, p=WEIGHTS)
    values = np.array([PROFILES[name] for name in classes], dtype=float)
    load = rng.lognormal(0, .35, size=n)
    values *= load[:, None] ** [1, .3, .5, .9, .9]
    values *= rng.lognormal(0, [.30, .15, .12, .45, .45], size=(n, 5))
    labels = (rng.random(n) < .06).astype(int)
    faults = np.full(n, "normal", dtype=object)

    for index in np.flatnonzero(labels):
        fault = rng.choice(FAULTS, p=[.20, .20, .20, .15, .25])
        faults[index] = fault
        factors = np.ones(5)
        if fault == "cpu_runaway":
            factors[[0, 2]] = [rng.uniform(2, 5), rng.uniform(1, 1.5)]
        elif fault == "memory_leak":
            factors[[1, 0]] = [rng.uniform(2, 4.5), rng.uniform(1, 1.3)]
        elif fault == "io_storm":
            columns = rng.choice([3, 4], size=rng.integers(1, 3), replace=False)
            factors[columns] = rng.uniform(3, 10, len(columns))
            factors[0] = rng.uniform(1, 1.4)
        elif fault == "thread_explosion":
            factors[[2, 0]] = [rng.uniform(2.5, 8), rng.uniform(1, 1.5)]
        else:
            factors[rng.choice(5, size=3, replace=False)] = rng.uniform(1.5, 2.5, 3)
        values[index] *= 1 + severity * (factors - 1)

    values *= rng.lognormal(0, .10, size=(n, 5))
    values[:, 0] = values[:, 0].clip(0, 400)
    values[:, 1] = values[:, 1].clip(0, 100)
    values[:, 2] = values[:, 2].round().clip(1)
    frame = pd.DataFrame(values, columns=FEATURES)
    frame["process_class"] = classes
    frame["label"] = labels
    frame["anomaly_type"] = faults
    return frame


def dataset():
    raw = generate()
    rng = np.random.default_rng(2026 + 1)
    for column in FEATURES:
        raw.loc[rng.choice(len(raw), 360, replace=False), column] = np.nan
    valid = raw.index[raw.disk_read.notna()]
    raw.loc[rng.choice(valid, 12, replace=False), "disk_read"] = -1
    raw = pd.concat([raw, raw.sample(192, random_state=2026)], ignore_index=True)
    clean = raw.copy()
    clean.loc[clean.disk_read < 0, "disk_read"] = np.nan
    clean = clean.drop_duplicates(ignore_index=True)
    assert len(raw) == 24192 and len(clean) == 24000
    return raw, clean


class FeatureBuilder:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, frame):
        self.global_medians = frame[FEATURES].median()
        self.class_medians = frame.groupby("process_class")[FEATURES].median()
        classes, values = self.prepare(frame)
        self.scaler = StandardScaler().fit(self.numeric(values))
        logs = np.log(values + .01)
        normal = frame.label.to_numpy() == 0
        self.fallback = self.baseline(logs[normal])
        self.stats = {name: self.baseline(logs[normal & (classes == name)])
                      for name in np.unique(classes) if np.any(normal & (classes == name))}
        deviations, _ = self.deviations(classes, logs)
        self.iso = IsolationForest(n_estimators=200, max_samples=min(256, len(values)),
                                   random_state=self.seed, n_jobs=1).fit(deviations)
        return self

    @staticmethod
    def baseline(logs):
        median = np.median(logs, axis=0)
        scale = 1.4826 * np.median(np.abs(logs - median), axis=0) + .001
        covariance = np.cov(logs, rowvar=False) if len(logs) > 1 else np.eye(5)
        return median, scale, logs.mean(axis=0), np.linalg.inv(covariance + .001 * np.eye(5))

    def prepare(self, frame):
        classes = frame.process_class.fillna("unknown")
        values = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
        values = values.where(np.isfinite(values))
        values[["threads", "disk_read", "disk_write"]] = (
            values[["threads", "disk_read", "disk_write"]].where(lambda x: x >= 0)
        )
        values = values.fillna(pd.DataFrame({
            name: classes.map(self.class_medians[name]) for name in FEATURES
        })).fillna(self.global_medians)
        values["cpu"] = values.cpu.clip(0, 400)
        values["ram"] = values.ram.clip(0, 100)
        return classes.to_numpy(), values.to_numpy(float)

    @staticmethod
    def numeric(values):
        log = np.log(values + .01)
        _, _, _, read, write = values.T
        return np.column_stack([log, log[:, 0] - log[:, 2],
                                np.log(read + write + .01), write / (read + write + .01)])

    def deviations(self, classes, logs):
        deviation = np.empty_like(logs)
        distance = np.empty(len(logs))
        for name in np.unique(classes):
            mask = classes == name
            median, scale, mean, inverse = self.stats.get(name, self.fallback)
            deviation[mask] = (logs[mask] - median) / scale
            delta = logs[mask] - mean
            distance[mask] = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta).clip(0))
        return deviation, distance

    def transform(self, frame, groups=FULL):
        classes, values = self.prepare(frame)
        base = np.column_stack([self.scaler.transform(self.numeric(values)),
                                classes[:, None] == np.array(list(PROFILES))])
        if not groups:
            return base
        deviations, distance = self.deviations(classes, np.log(values + .01))
        components = {"C1": deviations, "C3": distance}
        if "C2" in groups:
            components["C2"] = -self.iso.score_samples(deviations)
        return np.column_stack([base, *(components[group] for group in groups)])
