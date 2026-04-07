"""
Data cleaning script for the SPARCS dataset.
Reads raw data path from config, cleans numeric columns,
handles missing values, and applies outlier treatment.
"""
import os
import logging
import pandas as pd
import numpy as np
from src.data.utils import to_float, clean_los, load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    config = load_config()
    raw_path = config['data']['raw_path']
    output_path = config['data']['cleaned_path']
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info(f"Reading raw data from {raw_path}...")
    try:
        df = pd.read_csv(raw_path, low_memory=False)
        logger.info(f"Initial row count: {len(df)}")
    except Exception as e:
        logger.warning(f"Could not load full dataset: {e}. Falling back to 500k-row sample.")
        df = pd.read_csv(raw_path, nrows=500000, low_memory=False)

    # 1. Clean numeric string columns (commas -> floats)
    logger.info("Cleaning numeric columns...")
    df['Total Charges'] = df['Total Charges'].apply(to_float)
    df['Total Costs'] = df['Total Costs'].apply(to_float)

    # 2. Clean Length of Stay ('120+' -> 120)
    logger.info("Cleaning Length of Stay...")
    df['Length of Stay'] = df['Length of Stay'].apply(clean_los)

    # 3. Clean Birth Weight (may also have string issues)
    df['Birth Weight'] = pd.to_numeric(df['Birth Weight'], errors='coerce')

    # 4. Clean severity/risk codes to numeric
    df['APR Severity of Illness Code'] = pd.to_numeric(df['APR Severity of Illness Code'], errors='coerce')
    df['APR Risk of Mortality'] = df['APR Risk of Mortality'].fillna('Unknown').astype(str)

    # 5. Drop rows where critical columns are missing
    critical_cols = ['Total Charges', 'Total Costs', 'Length of Stay', 'Age Group', 'Gender']
    df = df.dropna(subset=critical_cols)
    logger.info(f"Row count after dropping missing critical values: {len(df)}")

    # 6. Filter out zero/negative charges
    df = df[df['Total Charges'] > 0]

    # 7. Outlier treatment: percentile-based filtering on Total Charges
    outlier_lower = config['data'].get('outlier_lower', 0.01)
    outlier_upper = config['data'].get('outlier_upper', 0.99)
    Q1 = df['Total Charges'].quantile(outlier_lower)
    Q99 = df['Total Charges'].quantile(outlier_upper)
    before_clip = len(df)
    df = df[(df['Total Charges'] >= Q1) & (df['Total Charges'] <= Q99)]
    logger.info(f"Outlier clipping (1st-99th percentile): removed {before_clip - len(df)} rows")

    # 8. Reset index after all filtering
    df = df.reset_index(drop=True)

    # 9. Save cleaned data
    logger.info(f"Saving cleaned data to {output_path}...")
    df.to_csv(output_path, index=False)
    logger.info(f"Cleaning complete. Final row count: {len(df)}")


if __name__ == "__main__":
    main()
