from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from scripts.config import MODEL_SELECTION_PATH, RANDOM_SEED, REPORTS_DIR
from scripts.data_loading import load_data
from scripts.features import fit_transform_features
from scripts.model import accuracy, build_gradient_boosting_model


def run_model_selection() -> pd.DataFrame:
    train, test = load_data()
    x, y, _, _ = fit_transform_features(train, test)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    experiments = [
        {
            "model": "gb_default",
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 1.0,
        },
        {
            "model": "gb_more_trees",
            "n_estimators": 200,
            "learning_rate": 0.03,
            "max_depth": 3,
            "subsample": 0.9,
        },
        {
            "model": "gb_shallow",
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 2,
            "subsample": 1.0,
        },
        {
            "model": "gb_deeper",
            "n_estimators": 120,
            "learning_rate": 0.04,
            "max_depth": 4,
            "subsample": 0.9,
        },
        {
            "model": "gb_conservative",
            "n_estimators": 80,
            "learning_rate": 0.04,
            "max_depth": 2,
            "subsample": 1.0,
        },
        {
            "model": "gb_balanced",
            "n_estimators": 160,
            "learning_rate": 0.035,
            "max_depth": 3,
            "subsample": 0.85,
        },
    ]
    rows = []
    for params in experiments:
        model_params = {key: value for key, value in params.items() if key != "model"}
        scores = []
        for train_idx, valid_idx in splitter.split(x, y):
            model = build_gradient_boosting_model(
                **model_params,
                random_state=RANDOM_SEED,
            )
            model.fit(x[train_idx], y[train_idx])
            predictions = model.predict(x[valid_idx])
            scores.append(accuracy(y[valid_idx], predictions))

        rows.append(
            {
                **params,
                "cv_mean_accuracy": sum(scores) / len(scores),
                "cv_min_accuracy": min(scores),
                "cv_max_accuracy": max(scores),
            }
        )

    return pd.DataFrame(rows).sort_values("cv_mean_accuracy", ascending=False)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result = run_model_selection()
    result.to_csv(MODEL_SELECTION_PATH, index=False)
    print(result.to_string(index=False))
    print(f"Wrote {MODEL_SELECTION_PATH}")


if __name__ == "__main__":
    main()
