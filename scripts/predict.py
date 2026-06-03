from __future__ import annotations

import pickle

import pandas as pd

from scripts.config import MODEL_PATH, SUBMISSION_PATH, SUBMISSIONS_DIR
from scripts.data_loading import load_data
from scripts.features import clean_ticket, surname, transform_test_features


def apply_group_postprocessing(train: pd.DataFrame, test: pd.DataFrame, predictions) -> pd.Series:
    result = pd.Series(predictions, index=test.index, dtype=int)
    train_groups = train.copy()
    test_groups = test.copy()

    for frame in (train_groups, test_groups):
        frame["Surname"] = frame["Name"].map(surname)
        frame["TicketClean"] = frame["Ticket"].map(clean_ticket)
        frame["FamilySize"] = frame["SibSp"] + frame["Parch"] + 1
        frame["Child"] = frame["Age"].fillna(99) < 16
        frame["FemaleOrChild"] = (frame["Sex"] == "female") | frame["Child"]

    survival_sources = [
        ("Surname", train_groups.groupby("Surname")["Survived"].agg(["mean", "count"])),
        ("TicketClean", train_groups.groupby("TicketClean")["Survived"].agg(["mean", "count"])),
    ]

    for test_index, passenger in test_groups.iterrows():
        if not passenger["FemaleOrChild"]:
            continue

        for key, table in survival_sources:
            value = passenger[key]
            if value not in table.index:
                continue
            group = table.loc[value]
            if group["count"] < 2:
                continue
            if group["mean"] <= 0.05:
                result.loc[test_index] = 0
            elif group["mean"] >= 0.95:
                result.loc[test_index] = 1

    return result


def main() -> None:
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_data()
    with MODEL_PATH.open("rb") as model_file:
        artifact = pickle.load(model_file)

    test_x = transform_test_features(train, test, artifact["feature_metadata"])
    predictions = artifact["model"].predict(test_x)
    predictions = apply_group_postprocessing(train, test, predictions)
    submission = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"].astype(int),
            "Survived": predictions.to_numpy(dtype=int),
        }
    )
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Wrote {SUBMISSION_PATH} with {len(submission)} rows")


if __name__ == "__main__":
    main()
