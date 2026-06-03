from __future__ import annotations

import json
import pickle

from scripts.config import METRICS_PATH, MODEL_PATH, MODELS_DIR, RANDOM_SEED
from scripts.data_loading import load_data
from scripts.features import fit_transform_features
from scripts.model import accuracy, build_gradient_boosting_model, train_validation_split


FINAL_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 2,
    "subsample": 1.0,
    "random_state": RANDOM_SEED,
}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_data()
    x, y, _, metadata = fit_transform_features(train, test)

    x_train, x_valid, y_train, y_valid = train_validation_split(
        x,
        y,
        validation_fraction=0.2,
        seed=RANDOM_SEED,
    )
    validation_model = build_gradient_boosting_model(**FINAL_PARAMS)
    validation_model.fit(x_train, y_train)
    validation_predictions = validation_model.predict(x_valid)
    validation_accuracy = accuracy(y_valid, validation_predictions)

    final_model = build_gradient_boosting_model(**FINAL_PARAMS)
    final_model.fit(x, y)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(
            {
                "model": final_model,
                "feature_metadata": metadata,
                "params": FINAL_PARAMS,
            },
            model_file,
        )

    metrics = {
        "model": "GradientBoostingClassifier",
        "validation_accuracy": validation_accuracy,
        "training_rows": int(len(x)),
        "features": int(x.shape[1]),
        "params": FINAL_PARAMS,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Validation accuracy: {validation_accuracy:.4f}")
    print(f"Wrote {MODEL_PATH}")
    print(f"Wrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
