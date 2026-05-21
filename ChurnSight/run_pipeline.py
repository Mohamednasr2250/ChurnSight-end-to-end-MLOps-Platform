"""
ChurnSight — Full Pipeline Runner
Run this to execute the complete ML pipeline locally.

Usage: python run_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("churnsight")


def run_full_pipeline():
    print("\n" + "="*60)
    print("  ChurnSight — Full MLOps Pipeline")
    print("="*60)

    # ── Step 1: Ingest ─────────────────────────────────────
    print("\n📥 Step 1: Ingesting data...")
    from src.data_pipeline.ingest import ingest_data, validate_raw_data
    df = ingest_data("data/raw/telco_churn.csv")
    validate_raw_data(df)

    # ── Step 2: Preprocess ────────────────────────────────
    print("\n🔧 Step 2: Preprocessing...")
    from src.data_pipeline.preprocess import preprocess_data
    df = preprocess_data(df)

    # ── Step 3: Feature Engineering ───────────────────────
    print("\n⚙️  Step 3: Building features...")
    from src.features.build_features import build_features
    df = build_features(df)

    # Save processed features
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/features.csv", index=False)
    print("✅ Saved to data/processed/features.csv")

    # ── Step 4: Train ─────────────────────────────────────
    print("\n🤖 Step 4: Training 4 models...")
    from src.training.train import train_all_models, compare_models
    results, X_test, y_test = train_all_models(df)
    compare_models(results)

    # ── Step 5: Save drift reference ──────────────────────
    print("\n📊 Step 5: Saving drift reference...")
    import joblib
    os.makedirs("models", exist_ok=True)
    X = df.drop("Churn", axis=1)
    joblib.dump(X, "models/reference_data.pkl")
    print("✅ Reference data saved")

    print("\n" + "="*60)
    print("  ✅ Pipeline complete!")
    print("  → Model: models/best_model.pkl")
    print("  → MLflow: http://localhost:5000")
    print("  → Start API: uvicorn src.serving.main:app --reload --port 8000")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_full_pipeline()