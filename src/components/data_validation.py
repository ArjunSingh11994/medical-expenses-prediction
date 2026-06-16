import os
import json
import numpy as np
import pandas as pd

from src.config.schema import (
    REQUIRED_COLUMNS,
    TARGET_COLUMN
)


def convert_numpy_types(obj):
    """
    Convert numpy data types to native Python types
    for JSON serialization.
    """

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    raise TypeError(
        f"Object of type {type(obj)} is not JSON serializable"
    )


class DataValidation:

    def __init__(
        self,
        train_path="data/processed/train.csv",
        test_path="data/processed/test.csv",
        report_path="data/artifacts/validation_report.json"
    ):

        self.train_path = train_path
        self.test_path = test_path
        self.report_path = report_path

    def validate_dataset(self):

        report = {}

        # ======================================
        # File existence
        # ======================================

        report["train_file_exists"] = os.path.exists(
            self.train_path
        )

        report["test_file_exists"] = os.path.exists(
            self.test_path
        )

        if not report["train_file_exists"]:
            raise FileNotFoundError(
                f"Train file not found: {self.train_path}"
            )

        if not report["test_file_exists"]:
            raise FileNotFoundError(
                f"Test file not found: {self.test_path}"
            )

        # ======================================
        # Load datasets
        # ======================================

        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        report["train_shape"] = list(
            train_df.shape
        )

        report["test_shape"] = list(
            test_df.shape
        )

        # ======================================
        # Empty dataset check
        # ======================================

        if train_df.empty:
            raise ValueError(
                "Train dataset is empty."
            )

        if test_df.empty:
            raise ValueError(
                "Test dataset is empty."
            )

        # ======================================
        # Schema Validation
        # ======================================

        missing_train_columns = [
            col
            for col in REQUIRED_COLUMNS
            if col not in train_df.columns
        ]

        missing_test_columns = [
            col
            for col in REQUIRED_COLUMNS
            if col not in test_df.columns
        ]

        report["missing_train_columns"] = (
            missing_train_columns
        )

        report["missing_test_columns"] = (
            missing_test_columns
        )

        report["schema_valid"] = bool(
            len(missing_train_columns) == 0
            and len(missing_test_columns) == 0
        )

        # ======================================
        # Target Validation
        # ======================================

        report["target_present"] = bool(
            TARGET_COLUMN in train_df.columns
            and TARGET_COLUMN in test_df.columns
        )

        # ======================================
        # Duplicate Rows
        # ======================================

        report["train_duplicates"] = int(
            train_df.duplicated().sum()
        )

        report["test_duplicates"] = int(
            test_df.duplicated().sum()
        )

        # ======================================
        # Missing Values
        # ======================================

        report["train_missing_values"] = {
            col: int(count)
            for col, count in train_df
            .isnull()
            .sum()
            .items()
            if count > 0
        }

        report["test_missing_values"] = {
            col: int(count)
            for col, count in test_df
            .isnull()
            .sum()
            .items()
            if count > 0
        }

        # ======================================
        # Domain Validation
        # ======================================

        report["age_valid"] = bool(
            train_df["age"].between(18, 100).all()
            and test_df["age"].between(18, 100).all()
        )

        report["bmi_valid"] = bool(
            train_df["bmi"].between(10, 60).all()
            and test_df["bmi"].between(10, 60).all()
        )

        report["sleep_hours_valid"] = bool(
            train_df["sleep_hours"].between(0, 24).all()
            and test_df["sleep_hours"].between(0, 24).all()
        )

        report["stress_level_valid"] = bool(
            train_df["stress_level"].between(1, 10).all()
            and test_df["stress_level"].between(1, 10).all()
        )

        report["daily_steps_valid"] = bool(
            (train_df["daily_steps"] >= 0).all()
            and (test_df["daily_steps"] >= 0).all()
        )

        report["cost_positive"] = bool(
            (train_df[TARGET_COLUMN] > 0).all()
            and (test_df[TARGET_COLUMN] > 0).all()
        )

        # ======================================
        # Category Validation
        # ======================================

        report["gender_valid"] = bool(
            set(
                train_df["gender"]
                .dropna()
                .unique()
            )
            <= {"Male", "Female"}
        )

        report["smoker_valid"] = bool(
            set(
                train_df["smoker"]
                .dropna()
                .unique()
            )
            <= {"Yes", "No"}
        )

        report["insurance_type_valid"] = bool(
            set(
                train_df["insurance_type"]
                .dropna()
                .unique()
            )
            <= {"Private", "Government"}
        )

        # ======================================
        # Final Validation Status
        # ======================================

        report["validation_status"] = bool(
            all([
                report["schema_valid"],
                report["target_present"],
                report["age_valid"],
                report["bmi_valid"],
                report["sleep_hours_valid"],
                report["stress_level_valid"],
                report["daily_steps_valid"],
                report["cost_positive"],
                report["gender_valid"],
                report["smoker_valid"],
                report["insurance_type_valid"]
            ])
        )

        # ======================================
        # Save Report
        # ======================================

        os.makedirs(
            os.path.dirname(self.report_path),
            exist_ok=True
        )

        with open(
            self.report_path,
            "w"
        ) as f:

            json.dump(
                report,
                f,
                indent=4,
                default=convert_numpy_types
            )

        return report


if __name__ == "__main__":

    validator = DataValidation()

    report = validator.validate_dataset()

    print("\nValidation Report\n")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(
        f"\nValidation report saved at: "
        f"{validator.report_path}"
    )