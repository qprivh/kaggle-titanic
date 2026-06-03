from __future__ import annotations

from scripts.eda import main as run_eda
from scripts.model_selection import main as run_model_selection
from scripts.predict import main as run_predict
from scripts.train import main as run_train


def main() -> None:
    print("Step 1/4: EDA")
    run_eda()
    print("\nStep 2/4: Model selection")
    run_model_selection()
    print("\nStep 3/4: Final training")
    run_train()
    print("\nStep 4/4: Submission")
    run_predict()


if __name__ == "__main__":
    main()
