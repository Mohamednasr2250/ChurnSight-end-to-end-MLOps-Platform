"""
ChurnSight MLOps Pipeline — Apache Airflow DAG
Runs weekly: ingest → preprocess → features → train → evaluate → drift check
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty  import EmptyOperator
from datetime import datetime, timedelta
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

default_args = {
    "owner":           "churnsight",
    "retries":         2,
    "retry_delay":     timedelta(minutes=5),
    "email_on_failure": False
}


def task_ingest():
    from src.data_pipeline.ingest import ingest_data, validate_raw_data
    df = ingest_data()
    validate_raw_data(df)
    df.to_csv("/tmp/raw.csv", index=False)
    print(f"✅ Ingested {len(df)} rows")


def task_preprocess():
    import pandas as pd
    from src.data_pipeline.preprocess import preprocess_data
    df = preprocess_data(pd.read_csv("/tmp/raw.csv"))
    df.to_csv("/tmp/processed.csv", index=False)
    print(f"✅ Preprocessed: {df.shape}")


def task_features():
    import pandas as pd
    from src.features.build_features import build_features
    df = build_features(pd.read_csv("/tmp/processed.csv"))
    df.to_csv("/tmp/features.csv", index=False)
    print(f"✅ Features: {df.shape}")


def task_train():
    import pandas as pd
    from src.training.train import train_all_models
    results, _, _ = train_all_models(pd.read_csv("/tmp/features.csv"))
    best = max(results.values(), key=lambda x: x["auc_roc"])
    print(f"✅ Best AUC: {best['auc_roc']:.3f}")


def task_drift():
    import pandas as pd
    import joblib
    from src.monitoring.drift_detector import check_and_retrain
    new_data = pd.read_csv("/tmp/features.csv")
    try:
        reference = joblib.load("models/reference_data.pkl")
        check_and_retrain(new_data, reference)
    except:
        joblib.dump(new_data, "models/reference_data.pkl")
        print("✅ First run — reference saved")


with DAG(
    dag_id="churnsight_pipeline",
    default_args=default_args,
    description="Weekly churn prediction MLOps pipeline",
    schedule_interval="0 0 * * 0",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "churn"]
) as dag:

    start      = EmptyOperator(task_id="start")
    end        = EmptyOperator(task_id="end")
    ingest     = PythonOperator(task_id="ingest",     python_callable=task_ingest)
    preprocess = PythonOperator(task_id="preprocess", python_callable=task_preprocess)
    features   = PythonOperator(task_id="features",   python_callable=task_features)
    train      = PythonOperator(task_id="train",      python_callable=task_train)
    drift      = PythonOperator(task_id="drift",      python_callable=task_drift)

    start >> ingest >> preprocess >> features >> train >> drift >> end