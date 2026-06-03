from __future__ import annotations

from scripts.config import EDA_REPORT_PATH, REPORTS_DIR
from scripts.data_loading import load_data


def markdown_table(frame) -> str:
    prepared = frame.reset_index()
    columns = [str(column) for column in prepared.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in prepared.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def survival_table(train, column: str) -> str:
    table = (
        train.groupby(column)["Survived"]
        .agg(["count", "mean"])
        .rename(columns={"count": "passengers", "mean": "survival_rate"})
        .sort_index()
    )
    table["survival_rate"] = table["survival_rate"].round(3)
    return markdown_table(table)


def build_eda_report() -> str:
    train, test = load_data()
    missing_train = train.isna().sum().to_frame("missing_values")
    missing_test = test.isna().sum().to_frame("missing_values")

    lines = [
        "# Titanic EDA Summary",
        "",
        "## Dataset Shape",
        "",
        f"- Train rows: {len(train)}",
        f"- Test rows: {len(test)}",
        f"- Train columns: {len(train.columns)}",
        f"- Test columns: {len(test.columns)}",
        "",
        "## Target Distribution",
        "",
        markdown_table(train["Survived"].value_counts().sort_index().rename("count").to_frame()),
        "",
        "## Missing Values - Train",
        "",
        markdown_table(missing_train),
        "",
        "## Missing Values - Test",
        "",
        markdown_table(missing_test),
        "",
        "## Survival By Sex",
        "",
        survival_table(train, "Sex"),
        "",
        "## Survival By Passenger Class",
        "",
        survival_table(train, "Pclass"),
        "",
        "## Numeric Summary",
        "",
        markdown_table(train[["Age", "Fare", "SibSp", "Parch"]].describe().round(2)),
        "",
        "## Main Notes",
        "",
        "- Sex and passenger class are strong predictors.",
        "- Age, Cabin, and Embarked contain missing values and need preprocessing.",
        "- Family-related columns can be combined into FamilySize and IsAlone.",
        "- Name contains useful title information such as Mr, Mrs, Miss, Master.",
    ]
    return "\n".join(lines)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_REPORT_PATH.write_text(build_eda_report(), encoding="utf-8")
    print(f"Wrote {EDA_REPORT_PATH}")


if __name__ == "__main__":
    main()
