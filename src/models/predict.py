"""
Model prediction script.
Loads the trained pipeline and predicts 'Total Charges' for new input data.
"""
import os
import logging
import argparse
import json
import pandas as pd
import numpy as np
import joblib
from src.data.utils import load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def predict(input_data, pipeline_path='models/pipeline.pkl'):
    """
    Load the model pipeline and make a prediction.

    Args:
        input_data (pd.DataFrame): Input features for prediction.
        pipeline_path (str): Path to the saved joblib pipeline.

    Returns:
        np.array: Predicted values.
    """
    if not os.path.exists(pipeline_path):
        raise FileNotFoundError(f"Model pipeline not found at {pipeline_path}. Please run train.py first.")

    logger.info(f"Loading model pipeline from {pipeline_path}...")
    pipeline = joblib.load(pipeline_path)

    logger.info("Making prediction...")
    prediction = pipeline.predict(input_data)
    return prediction


def main():
    parser = argparse.ArgumentParser(description="Predict Total Charges using the trained linear regression model.")
    parser.add_argument('--input', type=str, help="Path to input CSV file or a JSON string representation of a record.")
    parser.add_argument('--pipeline', type=str, default='models/pipeline.pkl', help="Path to the saved model pipeline.")
    args = parser.parse_args()

    config = load_config()
    target = config['features']['target']

    if not args.input:
        logger.error("No input data provided. Use --input with a CSV path or JSON string.")
        return

    try:
        # Try to parse as JSON first
        data = json.loads(args.input)
        input_df = pd.DataFrame([data])
        logger.info("Parsed input as JSON.")
    except (json.JSONDecodeError, TypeError):
        # Otherwise treat as a CSV path
        if os.path.exists(args.input):
            input_df = pd.read_csv(args.input)
            logger.info(f"Loaded input from CSV: {args.input}")
        else:
            logger.error(f"Input file not found: {args.input}")
            return

    # Ensure all required features are present
    num_features = config['features']['numerical']
    cat_features = config['features']['categorical']
    required_features = num_features + cat_features

    for col in required_features:
        if col not in input_df.columns:
            logger.warning(f"Missing feature: {col}. Filling with NaN for imputer.")
            input_df[col] = np.nan

    # Enforce correct column order and drop any extra columns
    input_df = input_df[required_features]

    try:
        predictions = predict(input_df, args.pipeline)
        input_df[f'Predicted_{target}'] = predictions
        print("\nPrediction Results:")
        print(input_df[[f'Predicted_{target}']])
    except Exception as e:
        logger.error(f"Error during prediction: {e}")


if __name__ == "__main__":
    main()
