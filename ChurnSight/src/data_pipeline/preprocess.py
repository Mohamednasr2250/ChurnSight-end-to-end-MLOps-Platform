import pandas as pd
import numpy as np
import mlflow


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    #clean ibm data
    
 

    df = df.copy()
#fix tot chrs

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_before     = df["TotalCharges"].isnull().sum()
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    print(f"   Fixed {missing_before} missing TotalCharges values")

#drop cust id
    df.drop("customerID", axis=1, inplace=True)


#encode targ

    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    print(f"   Churn rate: {df['Churn'].mean():.1%}")


#encode bin clos


    binary_cols = [
        "gender", "Partner", "Dependents",
        "PhoneService", "PaperlessBilling"
    ]
    for col in binary_cols:
        if col == "gender":
            df[col] = (df[col] == "Male").astype(int)
        else:
            df[col] = (df[col] == "Yes").astype(int)


#one hot encoding for categ cols

    categorical_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaymentMethod"
    ]

    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)


    print(f"preprocessed: {df.shape[0]} rows, {df.shape[1]} features")


    with mlflow.start_run(run_name="preprocessing", nested=True):
        mlflow.log_metric("rows",          df.shape[0])
        mlflow.log_metric("features",      df.shape[1])
        mlflow.log_metric("churn_rate",    round(df["Churn"].mean(), 4))
        mlflow.log_metric("missing_fixed", missing_before)

    return df


def split_features_target(df: pd.DataFrame):
   
   #split fo feats x and target y

    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    print(f"split: X={X.shape}, y={y.shape}")
    return X, y