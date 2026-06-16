import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


class DataIngestion:
    """
    Responsible for:
    1. Reading raw dataset
    2. Performing train-test split
    3. Saving processed train and test files
    """

    def __init__(
        self,
        raw_data_path="D:\Medican Expenses Prediction\data\medical_cost_prediction_dataset.csv",
        output_dir="data/processed",
        test_size=0.2,
        random_state=42,
    ):

        self.raw_data_path = raw_data_path
        self.output_dir = output_dir
        self.test_size = test_size
        self.random_state = random_state

    def initiate_data_ingestion(self):

        print("=" * 50)
        print("Starting Data Ingestion...")
        print("=" * 50)

        # Check if file exists
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(
                f"Dataset not found: {self.raw_data_path}"
            )

        # Read dataset
        df = pd.read_csv(self.raw_data_path)

        print(f"Dataset loaded successfully.")
        print(f"Dataset Shape: {df.shape}")

        # Create output directory
        Path(self.output_dir).mkdir(
            parents=True,
            exist_ok=True
        )

        # Train-Test Split
        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        # Save paths
        train_path = os.path.join(
            self.output_dir,
            "train.csv"
        )

        test_path = os.path.join(
            self.output_dir,
            "test.csv"
        )

        # Save files
        train_df.to_csv(
            train_path,
            index=False
        )

        test_df.to_csv(
            test_path,
            index=False
        )

        print("\nTrain-Test Split Completed")
        print(f"Train Shape : {train_df.shape}")
        print(f"Test Shape  : {test_df.shape}")

        print("\nFiles Saved Successfully")
        print(f"Train File : {train_path}")
        print(f"Test File  : {test_path}")

        print("=" * 50)

        return train_path, test_path


if __name__ == "__main__":

    try:
        ingestion = DataIngestion()

        train_path, test_path = (
            ingestion.initiate_data_ingestion()
        )

        print("\nReturned Paths:")
        print(train_path)
        print(test_path)

        print("\nDone Successfully!")

    except Exception as e:
        print(f"Error occurred: {e}")
        
              
        
        