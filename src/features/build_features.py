"""
Feature engineering script.
CRITICAL FIX: The preprocessor is NO LONGER fit on the full dataset.
Instead, it saves the cleaned X and y arrays, and the train.py script
handles the split + fit_transform to prevent data leakage.
"""
import os
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
from src.data.utils import load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_preprocessor(config):
    """Build the ColumnTransformer (without fitting it)."""
    num_features = config['features']['numerical']
    cat_features = config['features']['categorical']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ])

    return preprocessor


def main():
    config = load_config()
    input_path = config['data']['cleaned_path']
    output_path = config['data']['processed_path']

    logger.info(f"Loading cleaned data from {input_path}...")
    df = pd.read_csv(input_path)

    num_features = config['features']['numerical']
    cat_features = config['features']['categorical']
    target = config['features']['target']

    # Extract X and y
    X = df[num_features + cat_features]
    y = df[target]

    # Reset index to ensure alignment
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    # Save the raw feature matrix and target (NOT transformed)
    logger.info(f"Saving feature matrix to {output_path}...")
    feature_df = X.copy()
    feature_df[target] = y.values
    feature_df.to_csv(output_path, index=False)

    logger.info(f"Feature engineering complete. Shape: {feature_df.shape}")
    logger.info("Note: Preprocessing (scaling/encoding) will be applied AFTER train/test split to prevent data leakage.")


if __name__ == "__main__":
    main()
