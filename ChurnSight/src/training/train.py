import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from xgboost                 import XGBClassifier
from sklearn.metrics         import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

mlflow.set_experiment("churnsight")


def train_all_models(df: pd.DataFrame):
    

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(  X, y, test_size=0.2, random_state=42, stratify=y )

    print(f"train: {len(X_train)} | Test: {len(X_test)}")
    print(f"churn in train: {y_train.mean():.1%}")

    models = {
        "logistic_regression": Pipeline([ ("scaler", StandardScaler()), ("model",  LogisticRegression(max_iter=1000, random_state=42))
]),
        "random_forest": RandomForestClassifier(   n_estimators=100,   random_state=42,   n_jobs=-1),
        "xgboost": XGBClassifier(   n_estimators=100,    random_state=42,    eval_metric="logloss",    verbosity=0
        ),
        "svm": Pipeline([    ("scaler", StandardScaler()),    ("model",  SVC(probability=True, random_state=42))
        ])
    }

    results    = {}
    best_model = None
    best_auc   = 0
    best_name  = ""

    print("\n" + "="*60)
    print(f"{'Model':<25} {'AUC':<10} {'F1':<10} {'CV-AUC':<10}")
    print("="*60)

    for name, model in models.items():
        with mlflow.start_run(run_name=name):

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            acc     = accuracy_score(y_test, y_pred)
            f1      = f1_score(y_test, y_pred)
            auc_roc = roc_auc_score(y_test, y_prob)
            cv_auc  = cross_val_score(
                model, X_train, y_train,
                cv=5, scoring="roc_auc", n_jobs=-1
            ).mean()

            mlflow.log_param("model_name", name)
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size",  len(X_test))
            mlflow.log_metric("accuracy",  round(acc,     4))
            mlflow.log_metric("f1_score",  round(f1,      4))
            mlflow.log_metric("auc_roc",   round(auc_roc, 4))
            mlflow.log_metric("cv_auc",    round(cv_auc,  4))

            # Confusion matrix 
            cm  = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm, annot=True, fmt="d", ax=ax,
                cmap="Blues",
                xticklabels=["Stay", "Churn"],
                yticklabels=["Stay", "Churn"]
            )
            ax.set_title(f"confusion matrix — {name}")
            fig.tight_layout()
            cm_path = f"/tmp/cm_{name}.png"
            fig.savefig(cm_path)
            mlflow.log_artifact(cm_path)
            plt.close()

            mlflow.sklearn.log_model(
                model, "model",
                registered_model_name=f"churnsight-{name}"
            )

            print(f"{name:<25} {auc_roc:<10.3f} {f1:<10.3f} {cv_auc:<10.3f}")

            results[name] = {
                "model":   model,
                "auc_roc": auc_roc,
                "f1":      f1,
                "acc":     acc,
                "cv_auc":  cv_auc
            }

            if auc_roc > best_auc:
                best_auc   = auc_roc
                best_model = model
                best_name  = name

    print("="*60)
    print(f"best: {best_name} (AUC={best_auc:.3f})")

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model,              "models/best_model.pkl")
    joblib.dump(X_train.columns.tolist(), "models/feature_names.pkl")
    print("best model saved to models/best_model.pkl")

    return results, X_test, y_test


def compare_models(results: dict):
    """Print comparison table."""
    print("\n Model Comparison:")
    print(f"{'Model':<25} {'AUC-ROC':<10} {'F1':<10}")
    print("-"*45)
    for name, r in sorted(
        results.items(),
        key=lambda x: x[1]["auc_roc"],
        reverse=True
    ):
        print(f"{name:<25} {r['auc_roc']:<10.3f} {r['f1']:<10.3f}")