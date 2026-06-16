import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from mlflow.models.signature import infer_signature


class ModelTrainer:

    def __init__(self):

        # Best parameters obtained from Optuna
        self.best_params = {
            "n_estimators": 200,
            "max_depth": 28,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "log2"
        }

        self.model_path = "data/artifacts/random_forest_model.pkl"

    def initiate_model_training(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ):

        print("Training Random Forest...")

        #################################################
        # Initialize Model
        #################################################

        model = RandomForestRegressor(
            **self.best_params,
            random_state=42,
            n_jobs=-1
        )

        #################################################
        # Train Model
        #################################################

        model.fit(X_train, y_train)

        print("Training completed.")

        #################################################
        # Predictions (Log Scale)
        #################################################

        y_pred = model.predict(X_test)

        #################################################
        # Metrics (Log Scale)
        #################################################

        log_r2 = r2_score(
            y_test,
            y_pred
        )

        log_mae = mean_absolute_error(
            y_test,
            y_pred
        )

        log_mse = mean_squared_error(
            y_test,
            y_pred
        )

        log_rmse = np.sqrt(log_mse)

        #################################################
        # Print Metrics
        #################################################

        print("\nTraining Performance (Log Scale)")
        print("-" * 50)

        print(f"Log R²   : {log_r2:.4f}")
        print(f"Log MAE  : {log_mae:.4f}")
        print(f"Log MSE  : {log_mse:.4f}")
        print(f"Log RMSE : {log_rmse:.4f}")

        #################################################
        # MLflow Logging
        #################################################

        mlflow.set_experiment(
            "Medical Expense Prediction"
        )

        with mlflow.start_run(
            run_name="RandomForest_Production"
        ):

            # Log Hyperparameters
            mlflow.log_params(
                self.best_params
            )

            # Log Metrics
            mlflow.log_metric(
                "log_r2",
                log_r2
            )

            mlflow.log_metric(
                "log_mae",
                log_mae
            )

            mlflow.log_metric(
                "log_mse",
                log_mse
            )

            mlflow.log_metric(
                "log_rmse",
                log_rmse
            )

            # Model Signature
            signature = infer_signature(
                X_train,
                model.predict(X_train)
            )

            # Log Model to MLflow
            mlflow.sklearn.log_model(
                sk_model=model,
                name="random_forest_model",
                signature=signature
            )

        print("\nMLflow logging completed.")

        #################################################
        # Save Model
        #################################################

        os.makedirs(
            os.path.dirname(self.model_path),
            exist_ok=True
        )

        joblib.dump(
            model,
            self.model_path
        )

        print("\nModel saved at:")
        print(self.model_path)

        #################################################

        print(
            "\nNote: The above metrics are calculated "
            "on log1p-transformed targets."
        )

        print(
            "Actual medical expense metrics "
            "(MAE, RMSE, MAPE) will be computed "
            "in model_evaluation.py using np.expm1()."
        )

        return model


if __name__ == "__main__":

    from src.components.data_transformation import (
        DataTransformation
    )

    transformer = DataTransformation()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        _
    ) = transformer.initiate_data_transformation()

    trainer = ModelTrainer()

    model = trainer.initiate_model_training(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nModel trained successfully.")

    print(type(model))

    print("\nDone Successfully!")