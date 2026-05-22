import pandas as pd
import numpy as np
from scipy import stats
import mlflow
import joblib
from datetime import datetime

mlflow.set_experiment("churnsight")

KEY_FEATURES = [
    "tenure","MonthlyCharges","TotalCharges","total_services","charges_per_tenure"
]


class ChurnDriftDetector:
 

    def __init__(self, reference_data: pd.DataFrame, threshold: float = 0.05):
        self.reference    = reference_data
        self.threshold    = threshold
        self.key_features = [f for f in KEY_FEATURES if f in reference_data.columns]
        print(f"driftDetector ready—monitoring {len(self.key_features)} features")

    def detect_drift(self, new_data: pd.DataFrame) -> dict:
      
        drift_results    = {}
        drifted_features = []

        for feature in self.key_features:
            if feature not in new_data.columns:
                continue

            ref_values = self.reference[feature].dropna()
            new_values = new_data[feature].dropna()

            if len(new_values) < 10:
                continue

            ks_stat, p_value = stats.ks_2samp(ref_values, new_values)
            is_drifted       = p_value < self.threshold

            drift_results[feature] = {
                "ks_statistic": round(float(ks_stat),  4),"p_value": round(float(p_value),  4),"drifted":  is_drifted,"ref_mean":  round(float(ref_values.mean()), 4),"new_mean":     round(float(new_values.mean()), 4)
            }

            if is_drifted:
                drifted_features.append(feature)

        overall_drift = len(drifted_features) > 0
        drift_score   = round(len(drifted_features) / max(len(self.key_features), 1), 3)

        with mlflow.start_run(run_name="drift_detection"):
            mlflow.log_metric("drifted_features", len(drifted_features))
            mlflow.log_metric("drift_score",      drift_score)
            mlflow.log_param("drift_detected",    str(overall_drift))
            mlflow.log_param("timestamp",         datetime.now().isoformat())

        result = {
            "timestamp":        datetime.now().isoformat(),"drift_detected":   overall_drift,"drift_score":      drift_score,"drifted_features": drifted_features,
            "feature_results":  drift_results,"action":           "retraining triggered" if overall_drift else "model stable"
        }

        print(f"drift: {overall_drift} | score: {drift_score:.1%} | features: {drifted_features}")
        return result

    def save_reference(self, path: str = "models/reference_data.pkl"):
        joblib.dump(self.reference, path)
        print(f"reference saved to {path}")


def check_and_retrain(new_data: pd.DataFrame, reference_data: pd.DataFrame) -> dict:
   
    detector = ChurnDriftDetector(reference_data)
    result   = detector.detect_drift(new_data)

    if result["drift_detected"]:
        print("drift detected—triggering retraining")
        with mlflow.start_run(run_name="retraining_trigger"):
            mlflow.log_param("trigger_reason",    "drift_detected")
            mlflow.log_param("drifted_features",  str(result["drifted_features"]))
            mlflow.log_metric("drift_score",      result["drift_score"])

    return result