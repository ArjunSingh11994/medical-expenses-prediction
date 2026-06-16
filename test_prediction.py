from src.Pipelines.prediction import PredictionPipeline


sample_patient = {
    "age": 45,
    "gender": "Male",
    "bmi": 29.4,
    "smoker": "No",
    "diabetes": 1,
    "hypertension": 0,
    "heart_disease": 0,
    "asthma": 0,
    "physical_activity_level": "Moderate",
    "daily_steps": 7000,
    "sleep_hours": 7,
    "stress_level": 5.0,
    "doctor_visits_per_year": 4,
    "hospital_admissions": 0,
    "medication_count": 2,
    "insurance_type": "Private",
    "insurance_coverage_pct": 80,
    "city_type": "Urban",
    "previous_year_cost": 12000
}


pipeline = PredictionPipeline()

prediction = pipeline.predict(sample_patient)

print("\nPredicted Annual Medical Cost:")
print(f"${prediction:,.2f}")

print("\nDone Successfully!")