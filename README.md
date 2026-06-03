# Kaggle Titanic Project

This project solves the Kaggle Titanic competition: predict whether each passenger survived using passenger information such as class, sex, age, fare, family size, cabin, ticket, and embarkation port.

## Project Structure

```text
project/
|   README.md
|   requirements.txt
|   username.txt
|   train_titanic.py
|
|---data
|   |   train.csv
|   |   test.csv
|   |   gender_submission.csv
|
|---notebook
|   |   EDA.ipynb
|
|---scripts
|   |   config.py
|   |   data_loading.py
|   |   eda.py
|   |   features.py
|   |   model.py
|   |   model_selection.py
|   |   train.py
|   |   predict.py
```

## Workflow

1. `notebook/EDA.ipynb` explores the dataset and explains the main patterns.
2. `scripts/eda.py` creates a text EDA report.
3. `scripts/features.py` handles missing values and feature engineering.
4. `scripts/model_selection.py` compares model settings.
5. `scripts/train.py` trains and saves the final Gradient Boosting model.
6. `scripts/predict.py` creates the Kaggle submission.

## Run

With Bash, Git Bash, WSL, Linux, or macOS:

```bash
bash run_pipeline.sh
```

The script creates `.venv`, installs dependencies, and runs the full pipeline.

If Git Bash cannot find Python, pass the Python path manually:

```bash
PYTHON_BIN=/c/Users/User/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe bash run_pipeline.sh
```

Or run directly with Python:

```powershell
C:\Users\User\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe train_titanic.py
```

Generated outputs are written to `reports/`, `models/`, and `submissions/` after running the pipeline.
