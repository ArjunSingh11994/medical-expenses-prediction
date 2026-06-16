import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    PowerTransformer
)
from sklearn.impute import SimpleImputer


TARGET_COLUMN = "annual_medical_cost"


class DataTransformation:

    def __init__(self):

        self.train_path = "data/processed/train.csv"
        self.test_path = "data/processed/test.csv"

        self.preprocessor_path = "data/artifacts/preprocessor.pkl"

        self.train_transformed_path = "data/artifacts/train_transformed.npz"
        self.test_transformed_path = "data/artifacts/test_transformed.npz"

        os.makedirs("data/artifacts", exist_ok=True)

    ##################################################
    # FEATURE ENGINEERING
    ##################################################

    def add_engineered_features(self, df):

        df = df.copy()

        # Health Risk Score
        df["health_risk_score"] = (
            df["diabetes"]
            + df["hypertension"]
            + df["heart_disease"]
            + df["asthma"]
        )

        # BMI Category
        def bmi_category(bmi):
            if bmi < 18.5:
                return "Underweight"
            elif bmi < 25:
                return "Normal Weight"
            elif bmi < 30:
                return "Overweight"
            else:
                return "Obese"

        df["bmi_category"] = df["bmi"].apply(bmi_category)

        # Age Group
        df["age_group"] = pd.cut(
            df["age"],
            bins=[0, 18, 35, 50, 65, np.inf],
            labels=[
                "Child",
                "Young Adult",
                "Adult",
                "Middle Age",
                "Senior"
            ]
        )

        return df

    ##################################################
    # PREPROCESSOR
    ##################################################

    def get_preprocessor(self):

        numeric_features = [
            "age",
            "bmi",
            "daily_steps",
            "sleep_hours",
            "stress_level",
            "doctor_visits_per_year",
            "insurance_coverage_pct",
            "medication_count",
            "previous_year_cost",
            "hospital_admissions"
        ]

        categorical_features = [
            "smoker",
            "gender",
            "diabetes",
            "hypertension",
            "heart_disease",
            "asthma",
            "physical_activity_level",
            "city_type",
            "insurance_type",
            "health_risk_score",
            "bmi_category",
            "age_group"
        ]

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "power_transformer",
                    PowerTransformer(method="yeo-johnson")
                ),
                ("scaler", StandardScaler())
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="first"
                    )
                )
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    numeric_pipeline,
                    numeric_features
                ),
                (
                    "cat",
                    categorical_pipeline,
                    categorical_features
                )
            ]
        )

        return preprocessor

    ##################################################
    # TRANSFORMATION
    ##################################################

    def initiate_data_transformation(self):

        print("Loading datasets...")

        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        print("Applying feature engineering...")

        train_df = self.add_engineered_features(train_df)
        test_df = self.add_engineered_features(test_df)

        X_train = train_df.drop(columns=[TARGET_COLUMN])
        y_train = train_df[TARGET_COLUMN]

        X_test = test_df.drop(columns=[TARGET_COLUMN])
        y_test = test_df[TARGET_COLUMN]

        ##################################################
        # LOG TRANSFORM TARGET
        ##################################################

        y_train = np.log1p(y_train)
        y_test = np.log1p(y_test)

        ##################################################

        preprocessor = self.get_preprocessor()

        print("Fitting preprocessor...")

        X_train = preprocessor.fit_transform(X_train)

        print("Transforming test set...")

        X_test = preprocessor.transform(X_test)

        ##################################################
        # SAVE PREPROCESSOR
        ##################################################

        joblib.dump(
            preprocessor,
            self.preprocessor_path
        )

        ##################################################
        # SAVE TRANSFORMED DATA
        ##################################################

        np.savez(
            self.train_transformed_path,
            X=X_train,
            y=y_train
        )

        np.savez(
            self.test_transformed_path,
            X=X_test,
            y=y_test
        )

        ##################################################

        print("\nTransformation Completed")

        print("X_train :", X_train.shape)
        print("X_test  :", X_test.shape)

        print("y_train :", y_train.shape)
        print("y_test  :", y_test.shape)

        print(
            f"\nPreprocessor saved at: "
            f"{self.preprocessor_path}"
        )

        print(
            f"Train transformed saved at: "
            f"{self.train_transformed_path}"
        )

        print(
            f"Test transformed saved at: "
            f"{self.test_transformed_path}"
        )

        ##################################################
        # RETURN ARTIFACTS
        ##################################################

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            preprocessor
        )


if __name__ == "__main__":

    transformer = DataTransformation()

    transformer.initiate_data_transformation()

    print("\nDone Successfully!")