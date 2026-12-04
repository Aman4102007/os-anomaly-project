"""Run the PAD-Sim benchmark and publish measured synthetic results."""
import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, t, ttest_rel, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import DMatrix, XGBClassifier

from core import BASE_NAMES, FEATURES, FULL, GROUPS, FeatureBuilder, dataset, generate

ROOT = Path(__file__).resolve().parent / "artifacts"
BOOST_GRID = dict(max_depth=[3, 4, 6], learning_rate=[.03, .05, .1],
                  subsample=[.8, 1.], colsample_bytree=[.7, 1.], min_child_weight=[1, 3])
GRIDS = {
    "Logistic Regression": dict(C=[.01, .1, 1, 10, 100]),
    "SVM": dict(C=[.5, 1, 2, 5, 10, 20], gamma=["scale", .01, .05, .1]),
    "Random Forest": dict(n_estimators=[100, 200, 300], max_depth=[8, 12, 16, None],
                          min_samples_leaf=[1, 2, 5]),
    "XGBoost": BOOST_GRID,
    "MLP": dict(hidden_layer_sizes=[(32,), (64,), (64, 32), (128, 64)],
                alpha=[.0001, .001, .01], learning_rate_init=[.001, .003]),
    "Proposed Class-Aware XGBoost": BOOST_GRID,
}
PROPOSED = "Proposed Class-Aware XGBoost"
MODELS = ("Logistic Regression", "SVM", "Random Forest", "XGBoost", "MLP", PROPOSED)


def estimator(name, y, seed, rounds):
    if name == "Logistic Regression":
        return LogisticRegression(C=10, class_weight="balanced", max_iter=2000, random_state=seed)
    if name == "SVM":
        return SVC(C=20, gamma=.1, class_weight="balanced", random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                      random_state=seed, n_jobs=1)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=.01, learning_rate_init=.003,
                             max_iter=300, early_stopping=True, n_iter_no_change=15, random_state=seed)
    proposed = name == PROPOSED
    return XGBClassifier(n_estimators=rounds, max_depth=3 if proposed else 4,
                         learning_rate=.03, subsample=.8, min_child_weight=3 if proposed else 1,
                         scale_pos_weight=int((y == 0).sum()) / int(y.sum()), tree_method="hist",
                         eval_metric="logloss", early_stopping_rounds=30, n_jobs=1, random_state=seed)


def score(model, matrix):
    if isinstance(model, SVC):
        return model.decision_function(matrix)
    return model.predict_proba(matrix)[:, 1]


def fit(name, train, val, builder, groups, seed, rounds, options=None):
    started = perf_counter()
    model = estimator(name, train.label.to_numpy(), seed, rounds).set_params(**(options or {}))
    x, xv = builder.transform(train, groups), builder.transform(val, groups)
    fit_args = {}
    if isinstance(model, XGBClassifier):
        fit_args["eval_set"] = [(xv, val.label)]
        fit_args["verbose"] = False
    elif name == "MLP":
        fit_args["sample_weight"] = compute_sample_weight("balanced", train.label)
    model.fit(x, train.label, **fit_args)
    precision, recall, thresholds = precision_recall_curve(val.label, score(model, xv))
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return model, float(thresholds[np.argmax(f1)]), perf_counter() - started


def tune(clean, rounds):
    train, val, _ = splits(clean, 0)
    builder = FeatureBuilder(0).fit(train)
    choices, records = {}, []
    for name, grid in GRIDS.items():
        print(f"Tuning {name}", flush=True)
        groups = FULL if name == PROPOSED else ()
        candidates = list(ParameterSampler(grid, n_iter=5, random_state=1234))
        if name != "Logistic Regression":
            defaults = estimator(name, train.label.to_numpy(), 0, rounds).get_params()
            if name == "XGBoost" or name == PROPOSED:
                defaults["colsample_bytree"] = 1.
            reference = {key: defaults[key] for key in grid}
            if reference in candidates:
                candidates = list(ParameterSampler(grid, n_iter=6, random_state=1234))
            else:
                candidates.append(reference)
        results = []
        for options in candidates:
            model, _, elapsed = fit(name, train, val, builder, groups, 0, rounds, options)
            ap = average_precision_score(val.label, score(model, builder.transform(val, groups)))
            results.append((ap, options))
            records.append(dict(model=name, parameters=repr(options), validation_pr_auc=ap,
                                fit_seconds=elapsed))
        choices[name] = max(results, key=lambda result: result[0])[1]
    for record in records:
        record["selected"] = record["parameters"] == repr(choices[record["model"]])
    pd.DataFrame(records).to_csv(ROOT / "tuning.csv", index=False)
    return choices


def evaluate(labels, scores, threshold):
    pred = scores >= threshold
    return dict(pr_auc=average_precision_score(labels, scores), roc_auc=roc_auc_score(labels, scores),
                f1=f1_score(labels, pred), precision=precision_score(labels, pred, zero_division=0),
                recall=recall_score(labels, pred, zero_division=0), mcc=matthews_corrcoef(labels, pred))


def splits(frame, seed):
    trainval, test = train_test_split(frame, test_size=.2, stratify=frame.label, random_state=seed)
    train, val = train_test_split(trainval, test_size=.25, stratify=trainval.label, random_state=seed)
    return train, val, test


def stress_sets(test, seed):
    rng = np.random.default_rng(100 + seed)
    observed = test[FEATURES].to_numpy(float)
    for sigma in (.1, .2, .4):
        yield f"Noise σ={sigma}", test.assign(**dict(zip(FEATURES, (observed * rng.lognormal(
            0, sigma, size=observed.shape)).T)))
    for rate in (.1, .2, .3):
        altered = np.where(rng.random(observed.shape) < rate, np.nan, observed)
        yield f"Missing {rate:.0%}", test.assign(**dict(zip(FEATURES, altered.T)))
    yield "Half-strength faults", generate(len(test), 5000 + seed, severity=.5)


def save_stats(metrics):
    columns = ["pr_auc", "roc_auc", "f1", "precision", "recall", "mcc"]
    summary = []
    comparisons = []
    global_tests = []
    for name, frame in metrics.groupby("model"):
        for metric in columns:
            values = frame[metric]
            mean, sd, size = values.mean(), values.std(), len(values)
            margin = t.ppf(.975, size - 1) * sd / np.sqrt(size) if size > 1 else np.nan
            summary.append(dict(model=name, metric=metric, mean=mean, sd=sd,
                                ci_low=mean - margin, ci_high=mean + margin, seeds=size))
    for metric in ("pr_auc", "f1"):
        wide = metrics.pivot(index="seed", columns="model", values=metric)
        if len(wide) < 2:
            continue
        ranks = rankdata(-wide.to_numpy(), axis=1).mean(axis=0)
        test = friedmanchisquare(*(wide[name] for name in wide))
        global_tests.extend(dict(metric=metric, model=name, mean_rank=rank,
                                 friedman_p=test.pvalue) for name, rank in zip(wide, ranks))
        pairs = []
        for name in MODELS[:-1]:
            delta = wide[PROPOSED] - wide[name]
            pairs.append(dict(metric=metric, baseline=name, mean_gain=delta.mean(),
                              paired_t_p=ttest_rel(wide[PROPOSED], wide[name]).pvalue,
                              wilcoxon_p=wilcoxon(delta).pvalue if np.any(delta) else 1))
        adjusted = np.maximum.accumulate([(5 - i) * row["wilcoxon_p"]
                                          for i, row in enumerate(sorted(pairs, key=lambda r: r["wilcoxon_p"]))])
        for row, value in zip(sorted(pairs, key=lambda r: r["wilcoxon_p"]), adjusted):
            row["holm_p"] = min(1, value)
        comparisons.extend(pairs)
    pd.DataFrame(summary).to_csv(ROOT / "summary.csv", index=False)
    if comparisons:
        pd.DataFrame(comparisons).to_csv(ROOT / "significance.csv", index=False)
        pd.DataFrame(global_tests).to_csv(ROOT / "ranks.csv", index=False)


def explain(model, builder, groups, test):
    sample = test.sample(n=min(2000, len(test)), random_state=0)
    features = BASE_NAMES + [feature for group in groups for feature in GROUPS[group]]
    transformed = builder.transform(sample, groups)
    contributions = model.get_booster().predict(
        DMatrix(transformed), pred_contribs=True,
        iteration_range=(0, model.best_iteration + 1))[:, :-1]
    values = pd.DataFrame(contributions, columns=features)
    values.to_csv(ROOT / "shap_values.csv", index=False)
    pd.DataFrame(transformed, columns=features).to_csv(ROOT / "shap_feature_values.csv", index=False)
    (values.abs().mean().rename_axis("feature").rename("mean_abs_shap").reset_index()
     .sort_values("mean_abs_shap", ascending=False).to_csv(ROOT / "shap.csv", index=False))


def run(seeds, stress_seeds, rounds, use_report_parameters=False):
    ROOT.mkdir(exist_ok=True)
    raw, clean = dataset()
    raw.to_csv(ROOT / "pad_sim_raw.csv", index=False)
    clean.to_csv(ROOT / "pad_sim.csv", index=False)
    print(f"PAD-Sim v1: {len(clean):,} cleaned rows, {clean.label.sum():,} anomalies", flush=True)
    choices = {} if use_report_parameters else tune(clean, rounds)
    metrics, ablations, robustness, matrices, curves, faults = [], [], [], [], [], []
    for seed in range(seeds):
        train, val, test = splits(clean, seed)
        builder = FeatureBuilder(seed).fit(train)
        stress = list(stress_sets(test, seed)) if seed < stress_seeds else []
        for name in MODELS:
            print(f"Seed {seed}: {name}", flush=True)
            groups = FULL if name == PROPOSED else ()
            model, threshold, elapsed = fit(name, train, val, builder, groups, seed, rounds, choices.get(name))
            timings = []
            for _ in range(3):
                start = perf_counter()
                scores = score(model, builder.transform(test, groups))
                timings.append(1000 * (perf_counter() - start) * 1000 / len(test))
            result = evaluate(test.label, scores, threshold)
            metrics.append(dict(seed=seed, model=name, threshold=threshold, fit_seconds=elapsed,
                                inference_ms_per_1000=np.median(timings), **result))
            predicted = scores >= threshold
            matrix = confusion_matrix(test.label, predicted, labels=[0, 1])
            matrices.extend(dict(seed=seed, model=name, actual=a, predicted=p, count=matrix[a, p])
                            for a in (0, 1) for p in (0, 1))
            for fault in test.anomaly_type.unique():
                if fault != "normal":
                    mask = test.anomaly_type.to_numpy() == fault
                    faults.append(dict(seed=seed, model=name, fault=fault, recall=predicted[mask].mean()))
            for condition, altered in stress:
                robustness.append(dict(seed=seed, model=name, condition=condition, **evaluate(
                    altered.label, score(model, builder.transform(altered, groups)), threshold)))
            if stress:
                robustness.append(dict(seed=seed, model=name, condition="Unmodified", **result))
            if seed == 0:
                precision, recall, _ = precision_recall_curve(test.label, scores)
                fpr, tpr, _ = roc_curve(test.label, scores)
                for kind, x, y in [("Precision–recall", recall, precision), ("ROC", fpr, tpr)]:
                    curves.extend(dict(model=name, curve=kind, x=a, y=b) for a, b in zip(x, y))
                filename = "proposed" if groups else name.lower().replace(" ", "_")
                temp_model = ROOT / f"{filename}.tmp"
                joblib.dump(dict(model=model, builder=builder, groups=groups, threshold=threshold),
                            temp_model, compress=3)
                temp_model.replace(ROOT / f"{filename}.joblib")
                if groups:
                    explain(model, builder, groups, test)
            if groups:
                ablations.append(dict(seed=seed, variant="Full", **result))
        print(f"Seed {seed}: ablations", flush=True)
        for size in range(3):
            for subset in combinations(FULL, size):
                model, threshold, _ = fit(PROPOSED, train, val, builder, subset, seed, rounds, choices.get(PROPOSED))
                result = evaluate(test.label, score(model, builder.transform(test, subset)), threshold)
                ablations.append(dict(seed=seed, variant=" + ".join(sorted(subset)) or "Base features", **result))
        if seed < stress_seeds:
            print(f"Seed {seed}: reduced training data", flush=True)
            for fraction in (.5, .25, .1):
                reduced, _ = train_test_split(train, train_size=fraction, stratify=train.label, random_state=seed)
                reduced_builder = FeatureBuilder(seed).fit(reduced)
                for name in MODELS:
                    groups = FULL if name == PROPOSED else ()
                    model, threshold, _ = fit(name, reduced, val, reduced_builder, groups, seed, rounds, choices.get(name))
                    result = evaluate(test.label, score(model, reduced_builder.transform(test, groups)), threshold)
                    robustness.append(dict(seed=seed, model=name, condition=f"Training {fraction:.0%}", **result))
        for filename, records in (("metrics", metrics), ("confusion", matrices), ("curves", curves),
                                  ("ablation", ablations), ("robustness", robustness), ("fault_recall", faults)):
            pd.DataFrame(records).to_csv(ROOT / f"{filename}.csv", index=False)
        save_stats(pd.DataFrame(metrics))
    print(f"Finished {seeds} benchmark seeds and {stress_seeds} robustness seeds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--stress-seeds", type=int, choices=range(6), default=5)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--report-parameters", action="store_true")
    parser.add_argument("--explain-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.explain_only:
            bundle = joblib.load(ROOT / "proposed.joblib")
            _, _, test = splits(pd.read_csv(ROOT / "pad_sim.csv"), 0)
            explain(bundle["model"], bundle["builder"], bundle["groups"], test)
        else:
            run(args.seeds, min(args.seeds, args.stress_seeds), args.rounds, args.report_parameters)
