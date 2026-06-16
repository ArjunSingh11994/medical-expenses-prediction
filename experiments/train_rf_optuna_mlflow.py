import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    df_processed = df.copy()
    le = LabelEncoder()
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df_processed[col] = le.fit_transform(df_processed[col])
    return df_processed

def objective(trial, X_train, y_train, X_val, y_val):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False])
    }
    
    try:
        model = RandomForestRegressor(**params, random_state=42)
        
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='neg_mean_squared_error', error_score='raise')
            cv_rmse = np.sqrt(-cv_scores.mean())
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            mae = mean_absolute_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
            
            mlflow.log_metric('cv_rmse', cv_rmse)
            mlflow.log_metric('val_rmse', rmse)
            mlflow.log_metric('val_mae', mae)
            mlflow.log_metric('val_r2', r2)
            
            trial.report(rmse, step=trial.number)
            
            return rmse
    except Exception as e:
        trial.set_user_attr('error', str(e))
        return float('inf')

def main():
    mlflow.set_experiment('random_forest_medical_costs')
    
    df = load_data('../data/processed_data/clean_medical_cost_prediction_dataset.csv')
    df_processed = preprocess_data(df)
    
    target_col = 'annual_medical_cost'
    X = df_processed.drop(columns=[target_col])
    y = df_processed[target_col]
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    study = optuna.create_study(direction='minimize')
    
    with mlflow.start_run(run_name='optuna_rf_tuning'):
        mlflow.log_params({
            'train_size': len(X_train),
            'val_size': len(X_val),
            'features': X.shape[1]
        })
        
        study.optimize(
            lambda trial: objective(trial, X_train, y_train, X_val, y_val),
            n_trials=50
        )
        
        mlflow.log_params(study.best_params)
        mlflow.log_metric('best_rmse', study.best_value)
        
        best_model = RandomForestRegressor(**study.best_params, random_state=42)
        best_model.fit(X_train, y_train)
        
        mlflow.sklearn.log_model(best_model, 'random_forest_model')
        
        input_example = X_train.iloc[:1].to_dict()
        mlflow.log_dict(input_example, 'input_example.json')
    
    print(f'Best parameters: {study.best_params}')
    print(f'Best RMSE: {study.best_value:.4f}')

if __name__ == '__main__':
    main()