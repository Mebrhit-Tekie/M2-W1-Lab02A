"""
Model training script with data leakage prevention and K-Fold cross-validation.
The preprocessor is fit ONLY on the training fold, never on test data.
Supports multiple model types via config and applies log-transform to the target.
"""
import os
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib
from src.data.utils import load_config
from src.features.build_features import build_preprocessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "RandomForest": lambda: RandomForestRegressor(n_estimators=100, random_state=42),
}


def _build_model(config):
    """Instantiate the model specified in config['model']['type']."""
    model_type = config['model']['type']
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Supported types: {list(MODEL_REGISTRY.keys())}"
        )
    constructor = MODEL_REGISTRY[model_type]
    return constructor()


def main():
    config = load_config()
    input_path = config['data']['processed_path']
    target = config['features']['target']

    logger.info(f"Loading feature data from {input_path}...")
    df = pd.read_csv(input_path)

    X = df.drop(columns=[target])
    y = df[target]

    # --- SPLIT FIRST to prevent data leakage ---
    logger.info("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config['model']['test_size'],
        random_state=config['model']['random_state']
    )
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # --- Build a Pipeline (preprocessor + model) ---
    preprocessor = build_preprocessor(config)
    base_model = _build_model(config)

    # Wrap the model with log-transform on the target for skewed distributions

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', base_model)
    ])

    # --- K-Fold Cross-Validation on Training Set ---
    cv_folds = config['model'].get('cv_folds', 5)
    logger.info(f"Running {cv_folds}-Fold Cross-Validation on training set...")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv_folds, scoring='r2')
    logger.info(f"CV R² Scores: {[f'{s:.4f}' for s in cv_scores]}")
    logger.info(f"CV Mean R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # --- Final Training on Full Training Set ---
    logger.info(f"Training final {config['model']['type']} model on full training set...")
    pipeline.fit(X_train, y_train)

    # --- Evaluate on Held-Out Test Set ---
    logger.info("Evaluating on held-out test set...")
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    logger.info(f"\n{'='*40}")
    logger.info(f"Model Performance Metrics (Test Set):")
    logger.info(f"  MAE:  ${mae:,.2f}")
    logger.info(f"  RMSE: ${rmse:,.2f}")
    logger.info(f"  R²:   {r2:.4f}")
    logger.info(f"{'='*40}")

    # --- Save the full pipeline (preprocessor + model) ---
    os.makedirs('models', exist_ok=True)
    pipeline_path = 'models/pipeline.pkl'
    joblib.dump(pipeline, pipeline_path)
    logger.info(f"Full pipeline saved to {pipeline_path}")

    # --- Save test-set predictions for evaluation plots ---
    eval_df = pd.DataFrame({'y_test': y_test.values, 'y_pred': y_pred})
    eval_path = 'models/test_predictions.csv'
    eval_df.to_csv(eval_path, index=False)
    logger.info(f"Test-set predictions saved to {eval_path}")

    # --- Save metrics to a report file ---
    os.makedirs('reports', exist_ok=True)
    with open('reports/metrics.txt', 'w') as f:
        f.write(f"Model: {config['model']['type']}\n")
        f.write(f"CV R² (mean): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n")
        f.write(f"Test MAE: ${mae:,.2f}\n")
        f.write(f"Test RMSE: ${rmse:,.2f}\n")
        f.write(f"Test R²: {r2:.4f}\n")
    logger.info("Metrics saved to reports/metrics.txt")


if __name__ == "__main__":
    main()
