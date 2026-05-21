import pandas as pd
import os
import mlflow


def ingest_data(filepath: str = "data/raw/telco_churn.csv") -> pd.DataFrame:
   
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
        )

    df = pd.read_csv(filepath)

    print(f" loaded{len(df)} customers")
    print(f" columns: {list(df.columns)}")
    print(f" churn rate:{(df['Churn'] == 'Yes').mean():.1%}")
    print(f" missing values: {df.isnull().sum().sum()}")

    return df


def validate_raw_data(df: pd.DataFrame) -> bool:
    
    required_columns = [
        "customerID","tenure","MonthlyCharges","TotalCharges", "Churn"
    ]

    for col in required_columns:
        assert col in df.columns, f"missing required column:{col}"

    assert len(df)>0,"dataset is empty"
    assert df["Churn"].nunique()>1, "target has no variation"

    print(" raw validation passed")
    return True