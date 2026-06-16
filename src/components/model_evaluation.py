import os
import json
import joblib
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelEvaluation:

    def __init__(
        self,
        model_path="data/artifacts/random_forest_model.pkl",
        test_path="data/artifacts/test_transformed.npz",
        evaluation_path="data/artifacts/evaluation_report.json"
    ):

        self.model_path = model_path
        self.test_path = test_path
        self.evaluation_path = evaluation_path

        os.makedirs(
            os.path.dirname(self.evaluation_path),
            exist_ok=True
        )

    def evaluate_model(self):

        print("Loading trained model...")

        model = joblib.load(
            self.model_path
        )

        print("Loading transformed test data...")

        test_data = np.load(
            self.test_path,
            allow_pickle=True
        )

        X_test = test_data["X"]
        y_test_log = test_data["y"]

        print("Generating predictions...")

        y_pred_log = model.predict(
            X_test
        )

        ##################################################
        # Convert back to original medical expense scale
        ##################################################

        y_true = np.expm1(
            y_test_log
        )

        y_pred = np.expm1(
            y_pred_log
        )

        ##################################################
        # Actual Business Metrics
        ##################################################

        mae = mean_absolute_error(
            y_true,
            y_pred
        )

        mse = mean_squared_error(
            y_true,
            y_pred
        )

        rmse = np.sqrt(
            mse
        )

        r2 = r2_score(
            y_true,
            y_pred
        )

        mape = np.mean(
            np.abs(
                (
                    y_true - y_pred
                ) / y_true
            )
        ) * 100

        report = {
            "MAE": float(mae),
            "MSE": float(mse),
            "RMSE": float(rmse),
            "R2": float(r2),
            "MAPE": float(mape)
        }

        ##################################################
        # Save Evaluation Report
        ##################################################

        with open(
            self.evaluation_path,
            "w"
        ) as f:

            json.dump(
                report,
                f,
                indent=4
            )

        return report


if __name__ == "__main__":

    evaluator = ModelEvaluation()

    report = evaluator.evaluate_model()

    print("\nEvaluation Performance (Actual Scale)")
    print("-" * 50)

    print(f"MAE   : {report['MAE']:.2f}")
    print(f"MSE   : {report['MSE']:.2f}")
    print(f"RMSE  : {report['RMSE']:.2f}")
    print(f"R²    : {report['R2']:.4f}")
    print(f"MAPE  : {report['MAPE']:.2f}%")

    print("\nEvaluation report saved at:")
    print("data/artifacts/evaluation_report.json")

    print("\nDone Successfully!")