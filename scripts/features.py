from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from scripts.config import RANDOM_SEED


FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "FareLog",
    "Embarked",
    "Title",
    "FamilySize",
    "IsAlone",
    "SmallFamily",
    "LargeFamily",
    "Deck",
    "TicketPrefix",
    "Child",
    "AgeClass",
    "SurnameGroupSize",
    "TicketGroupSize",
    "SurnameSurvival",
    "TicketSurvival",
]


@dataclass
class FeatureMetadata:
    columns: list[str]
    mean: list[float]
    std: list[float]

    def to_json(self) -> str:
        return json.dumps(
            {"columns": self.columns, "mean": self.mean, "std": self.std},
            ensure_ascii=True,
        )

    @classmethod
    def from_json(cls, value: str) -> "FeatureMetadata":
        payload = json.loads(value)
        return cls(
            columns=list(payload["columns"]),
            mean=list(payload["mean"]),
            std=list(payload["std"]),
        )


def extract_title(name: str) -> str:
    title = name.split(",", 1)[1].split(".", 1)[0].strip()
    title_map = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }
    return title_map.get(title, title)


def ticket_prefix(ticket: str) -> str:
    parts = ticket.replace(".", "").replace("/", "").split()
    if len(parts) == 1 and parts[0].isdigit():
        return "NUMERIC"
    return parts[0].upper()


def surname(name: str) -> str:
    return name.split(",", 1)[0].strip().upper()


def clean_ticket(ticket: str) -> str:
    return ticket.replace(".", "").replace("/", "").replace(" ", "").upper()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["Title"] = result["Name"].map(extract_title)
    result["Surname"] = result["Name"].map(surname)
    result["FamilySize"] = result["SibSp"] + result["Parch"] + 1
    result["IsAlone"] = (result["FamilySize"] == 1).astype(int)
    result["SmallFamily"] = result["FamilySize"].between(2, 4).astype(int)
    result["LargeFamily"] = (result["FamilySize"] >= 5).astype(int)
    result["Deck"] = result["Cabin"].fillna("U").str[0]
    result["TicketClean"] = result["Ticket"].map(clean_ticket)
    result["TicketPrefix"] = result["Ticket"].map(ticket_prefix)
    result["Fare"] = result["Fare"].fillna(result["Fare"].median())
    result["FareLog"] = np.log1p(result["Fare"])
    result["Embarked"] = result["Embarked"].fillna(result["Embarked"].mode()[0])
    return result


def impute_age(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat([train, test], axis=0, ignore_index=True)
    medians = combined.groupby(["Title", "Sex", "Pclass"])["Age"].median()
    global_median = combined["Age"].median()

    def fill(row: pd.Series) -> float:
        if pd.notna(row["Age"]):
            return float(row["Age"])
        key = (row["Title"], row["Sex"], row["Pclass"])
        value = medians.get(key, global_median)
        if pd.isna(value):
            value = global_median
        return float(value)

    train = train.copy()
    test = test.copy()
    train["Age"] = train.apply(fill, axis=1)
    test["Age"] = test.apply(fill, axis=1)

    for frame in (train, test):
        frame["Child"] = (frame["Age"] < 16).astype(int)
        frame["AgeClass"] = frame["Age"] * frame["Pclass"]

    return train, test


def add_group_sizes(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat([train, test], axis=0, ignore_index=True)
    surname_sizes = combined.groupby("Surname")["PassengerId"].transform("count")
    ticket_sizes = combined.groupby("TicketClean")["PassengerId"].transform("count")

    train = train.copy()
    test = test.copy()
    train["SurnameGroupSize"] = surname_sizes.iloc[: len(train)].to_numpy()
    test["SurnameGroupSize"] = surname_sizes.iloc[len(train) :].to_numpy()
    train["TicketGroupSize"] = ticket_sizes.iloc[: len(train)].to_numpy()
    test["TicketGroupSize"] = ticket_sizes.iloc[len(train) :].to_numpy()
    return train, test


def add_survival_target_encoding(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()
    global_mean = float(train["Survived"].mean())
    smoothing = 3.0

    def smoothed_map(source: pd.DataFrame, key: str) -> pd.Series:
        grouped = source.groupby(key)["Survived"].agg(["mean", "count"])
        return (grouped["mean"] * grouped["count"] + global_mean * smoothing) / (grouped["count"] + smoothing)

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for key, output in [
        ("Surname", "SurnameSurvival"),
        ("TicketClean", "TicketSurvival"),
    ]:
        train[output] = global_mean
        for fit_idx, valid_idx in splitter.split(train, train["Survived"]):
            encoding = smoothed_map(train.iloc[fit_idx], key)
            train.loc[train.index[valid_idx], output] = (
                train.iloc[valid_idx][key].map(encoding).fillna(global_mean).to_numpy()
            )
        full_encoding = smoothed_map(train, key)
        test[output] = test[key].map(full_encoding).fillna(global_mean)

    return train, test


def make_feature_frames(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    train_features = add_features(train)
    test_features = add_features(test)
    train_features, test_features = impute_age(train_features, test_features)
    train_features, test_features = add_group_sizes(train_features, test_features)
    train_features, test_features = add_survival_target_encoding(train_features, test_features)
    y = train_features["Survived"].astype(float)
    return train_features[FEATURE_COLUMNS], y, test_features[FEATURE_COLUMNS]


def one_hot_encode(train_x: pd.DataFrame, test_x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat([train_x, test_x], axis=0, ignore_index=True)
    combined = pd.get_dummies(
        combined,
        columns=["Sex", "Embarked", "Title", "Deck", "TicketPrefix"],
        drop_first=False,
        dtype=float,
    )
    return combined.iloc[: len(train_x)].copy(), combined.iloc[len(train_x) :].copy()


def fit_transform_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, FeatureMetadata]:
    train_frame, y, test_frame = make_feature_frames(train, test)
    train_encoded, test_encoded = one_hot_encode(train_frame, test_frame)
    train_array = train_encoded.to_numpy(dtype=float)
    test_array = test_encoded.to_numpy(dtype=float)
    mean = train_array.mean(axis=0)
    std = train_array.std(axis=0)
    std[std == 0] = 1.0
    metadata = FeatureMetadata(
        columns=train_encoded.columns.tolist(),
        mean=mean.tolist(),
        std=std.tolist(),
    )
    return (train_array - mean) / std, y.to_numpy(dtype=float), (test_array - mean) / std, metadata


def transform_test_features(train: pd.DataFrame, test: pd.DataFrame, metadata: FeatureMetadata) -> np.ndarray:
    train_frame, _, test_frame = make_feature_frames(train, test)
    _, test_encoded = one_hot_encode(train_frame, test_frame)
    test_encoded = test_encoded.reindex(columns=metadata.columns, fill_value=0.0)
    mean = np.asarray(metadata.mean, dtype=float)
    std = np.asarray(metadata.std, dtype=float)
    return (test_encoded.to_numpy(dtype=float) - mean) / std


def save_metadata(path: Path, metadata: FeatureMetadata) -> None:
    path.write_text(metadata.to_json(), encoding="utf-8")


def load_metadata(path: Path) -> FeatureMetadata:
    return FeatureMetadata.from_json(path.read_text(encoding="utf-8"))
