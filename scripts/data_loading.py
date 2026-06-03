from __future__ import annotations

import pandas as pd

from scripts.config import TEST_PATH, TRAIN_PATH


def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH)


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_train(), load_test()
