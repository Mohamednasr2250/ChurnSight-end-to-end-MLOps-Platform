import mlflow
import mlflow.sklearn
import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier

mlflow.set_experiment("churnsight")


def optimize_xgboost(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Hyperparameter tuning for XGBoost using GridSearchCV.
    Logs best params and score to MLflow.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    param_grid = {
        "n_estimators":  [100, 200],
        "max_depth":     [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample":     [0.8, 1.0]
    }

    print("🔍 Running GridSearchCV...")

    grid_search = GridSearchCV(
        XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            verbosity=0
        ),
        param_grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"✅ Best params: {grid_search.best_params_}")
    print(f"✅ Best CV AUC: {grid_search.best_score_:.3f}")

    with mlflow.start_run(run_name="xgboost_tuned"):
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric("best_cv_auc", round(grid_search.best_score_, 4))
        mlflow.sklearn.log_model(
            grid_search.best_estimator_,
            "model",
            registered_model_name="churnsight-xgboost-tuned"
        )

    joblib.dump(grid_search.best_estimator_, "models/best_model.pkl")
    print("✅ Tuned model saved")

    return {
        "best_params": grid_search.best_params_,
        "best_score":  grid_search.best_score_,
        "model":       grid_search.best_estimator_
    }