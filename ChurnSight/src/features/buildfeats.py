import pandas as pd
import numpy as np
import mlflow


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer telecom-specific features.
    Each feature captures business intuition about churn.
    """

    df = df.copy()
    original_features = df.shape[1]

    # Feature 1: Charges per tenure
    # High ratio = paying a lot relative to time with company
    df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # Feature 2: Total to monthly ratio
    # Low ratio = customer hasn't been around long
    df["total_to_monthly_ratio"] = df["TotalCharges"] / (df["MonthlyCharges"] + 1)

    # Feature 3: High value customer
    df["is_high_value"] = (
        df["MonthlyCharges"] > df["MonthlyCharges"].median()
    ).astype(int)

    # Feature 4: Long term customer
    # Customers > 2 years are much less likely to churn
    df["is_long_term"] = (df["tenure"] > 24).astype(int)

    # Feature 5: New customer
    # First 6 months = highest churn risk period
    df["is_new_customer"] = (df["tenure"] < 6).astype(int)

    # Feature 6: Total services count
    # More services = more engaged = less likely to churn
    service_cols = [
        col for col in df.columns
        if any(s in col for s in [
            "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"
        ])
    ]
    df["total_services"] = df[service_cols].sum(axis=1)

    # Feature 7: Monthly contract flag
    # Month-to-month = easiest to leave = highest churn risk
    if "Contract_Month-to-month" in df.columns:
        df["is_monthly_contract"] = df["Contract_Month-to-month"].astype(int)
    else:
        df["is_monthly_contract"] = 0

    # Feature 8: Charge per service
    # Expensive relative to services = at risk
    df["charge_per_service"] = df["MonthlyCharges"] / (df["total_services"] + 1)

    new_features = df.shape[1] - original_features
    print(f"✅ Feature engineering: added {new_features} features")
    print(f"   Total features: {df.shape[1]}")

    with mlflow.start_run(run_name="feature_engineering", nested=True):
        mlflow.log_metric("total_features",      df.shape[1])
        mlflow.log_metric("engineered_features", new_features)

    return df