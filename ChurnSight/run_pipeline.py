
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("churnsight")


def run_full_pipeline():
    print("\n" + "="*60)
    print("  churnSight—full MLOps Pipeline")
    print("="*60)


    print("\n Ingesting data...")
    from src.data_pipeline.ingest import ingest_data, validate_raw_data
    df = ingest_data("data/raw/telco_churn.csv")
    validate_raw_data(df)

    print("\n  Preprocessing...")
    from src.data_pipeline.preprocess import preprocess_data
    df = preprocess_data(df)

    print("\n  Building features...")
    from src.features.build_features import build_features
    df = build_features(df)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/features.csv", index=False)
    print("saved to data/processed/features.csv")


    print("\n Training 4 models...")
    from src.training.train import train_all_models, compare_models
    results, X_test, y_test = train_all_models(df)
    compare_models(results)

    print("\n Saving drift reference...")
    import joblib
    os.makedirs("models", exist_ok=True)
    X = df.drop("Churn", axis=1)
    joblib.dump(X, "models/reference_data.pkl")
    print("reference data saved")

    print("\n" + "="*60)
    print("  pipeline complete!")
    print("  model: models/best_model.pkl")
    print("   MLflow: http://localhost:5000")
    print("  start API: uvicorn src.serving.main:app --reload --port 8000")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_full_pipeline()