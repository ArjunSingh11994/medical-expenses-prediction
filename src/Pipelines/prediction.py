import joblib
import numpy as np
import pandas as pd


class PredictionPipeline:

    def __init__(
        self,
        preprocessor_path="data/artifacts/preprocessor.pkl",
        model_path="data/artifacts/random_forest_model.pkl"
        # model_path="data/model/final_model.pkl"
    ):

        print("Loading preprocessor...")
        self.preprocessor = joblib.load(preprocessor_path)

        print("Loading model...")
        self.model = joblib.load(model_path)

    ##################################################
    # Feature Engineering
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
    # Prediction
    ##################################################

    def predict(self, input_data):

        """
        Parameters
        ----------
        input_data : dict
            Single patient data

        Returns
        -------
        float
            Predicted annual medical cost
        """

        # Convert to DataFrame
        df = pd.DataFrame([input_data])

        # Feature Engineering
        df = self.add_engineered_features(df)

        # Transform using saved preprocessor
        X = self.preprocessor.transform(df)

        # Predict on log scale
        pred_log = self.model.predict(X)

        # Convert back to actual medical expense scale
        prediction = np.expm1(pred_log)

        return round(float(prediction[0]), 2)