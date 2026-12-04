"""Exercise the generated benchmark, model scoring and Streamlit navigation."""
from argparse import ArgumentParser
from pathlib import Path
from time import sleep

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from api_client import APIError, request
from core import FEATURES

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def check(full=False):
    dataset = pd.read_csv(ARTIFACTS / "pad_sim.csv")
    raw = pd.read_csv(ARTIFACTS / "pad_sim_raw.csv")
    assert len(raw) == 24192 and len(dataset) == 24000
    assert raw.disk_read.lt(0).sum() == 12 and dataset.disk_read.dropna().ge(0).all()
    assert dataset.duplicated().sum() == 0 and dataset[FEATURES].isna().any().all()
    assert dataset.process_class.nunique() == 6 and dataset.anomaly_type.nunique() == 6

    metrics = pd.read_csv(ARTIFACTS / "metrics.csv")
    assert metrics.groupby("seed").size().eq(6).all()
    assert metrics[["pr_auc", "roc_auc", "f1"]].apply(lambda s: s.between(0, 1).all()).all()
    assert len(list(ARTIFACTS.glob("*.joblib"))) == 6
    tuning = pd.read_csv(ARTIFACTS / "tuning.csv")
    assert tuning.groupby("model").size().isin([5, 6]).all()
    assert tuning.groupby("model").selected.sum().eq(1).all()
    if full:
        assert set(metrics.seed) == set(range(10))
        stress = pd.read_csv(ARTIFACTS / "robustness.csv")
        assert set(stress.seed) == set(range(5))
        assert stress.groupby(["seed", "model"]).condition.nunique().eq(11).all()
        assert pd.read_csv(ARTIFACTS / "significance.csv").shape[0] == 10
    confusion = pd.read_csv(ARTIFACTS / "confusion.csv")
    assert confusion.groupby(["model", "seed"])["count"].sum().eq(4800).all()
    ablation = pd.read_csv(ARTIFACTS / "ablation.csv")
    assert ablation.groupby("seed").variant.nunique().eq(8).all()
    shap = pd.read_csv(ARTIFACTS / "shap_values.csv")
    assert shap.shape == (2000, 21)
    assert pd.read_csv(ARTIFACTS / "shap_feature_values.csv").shape == shap.shape
    bundle = joblib.load(ARTIFACTS / "proposed.joblib")
    example = dataset.iloc[:20].copy()
    example.loc[example.index[0], FEATURES] = np.nan
    example.loc[example.index[0], "process_class"] = "unknown"
    transformed = bundle["builder"].transform(example, bundle["groups"])
    assert transformed.shape == (20, 21) and np.isfinite(transformed).all()
    assert bundle["model"].predict_proba(transformed).shape == (20, 2)

    health = request("health")
    assert health["status"] == "ok" and health["model_available"]
    assert request("evaluation/summary")["source"] == "PAD-Sim v1"
    assert request("history")["source"] == "live"
    prediction = request("score", {"readings": [{"cpu": 10, "threads": 8}]})
    assert 0 <= prediction["predictions"][0]["score"] <= 1
    try:
        request("score", {"readings": [{"ram": 101}]})
    except APIError as error:
        assert error.status == 422
    else:
        raise AssertionError("API accepted an invalid RAM percentage")

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception, app.exception
    sleep(1.2)
    app.run()
    assert not app.exception, app.exception
    assert app.metric[0].value != "—"
    assert app.metric[4].value != "—"

    app.sidebar.radio[0].set_value("History").run()
    assert not app.exception, app.exception
    assert app.dataframe
    app.sidebar.radio[0].set_value("Synthetic evaluation").run()
    assert not app.exception, app.exception
    app.radio(key="evaluation_curve").set_value("ROC").run()
    assert not app.exception, app.exception
    app.radio(key="shap_view").set_value("Contribution distribution").run()
    assert not app.exception, app.exception
    app.sidebar.radio[0].set_value("Scoring demo").run()
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert app.metric[0].label == "Model score"
    print(f"PASS: dataset, model, SHAP, ablations and dashboard ({metrics.seed.nunique()} seeds)")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    check(full=parser.parse_args().full)
