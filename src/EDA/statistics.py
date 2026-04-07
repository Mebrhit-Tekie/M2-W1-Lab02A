"""
Statistical Exploratory Data Analysis (EDA) Module.
Calculates summary statistics, skewness, kurtosis, correlation metrics,
and missingness analysis, saving the report to reports/statistics/.
"""
import os
import logging
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from src.data.utils import load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = "reports/statistics"


def generate_statistical_report(config):
    """Generate and save statistical EDA to a text file."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_path = os.path.join(OUTPUT_DIR, 'statistical_summary.txt')

    input_path = config['data']['cleaned_path']
    target = config['features']['target']
    num_features = config['features']['numerical']
    cat_features = config['features']['categorical']

    logger.info(f"Loading cleaned data from {input_path} for statistical analysis...")
    try:
        df = pd.read_csv(input_path, nrows=500000)
    except FileNotFoundError:
        logger.error(f"Cleaned data not found at {input_path}. Please run cleaning script first.")
        return

    logger.info("Generating statistical report...")

    with open(report_path, 'w') as f:
        f.write("====================================================\n")
        f.write("          STATISTICAL EXPLORATORY DATA ANALYSIS\n")
        f.write("====================================================\n\n")

        # 1. Advanced Summary Statistics & Shape
        f.write("1. ADVANCED SUMMARY STATISTICS (Target Variable)\n")
        f.write("----------------------------------------------------\n")
        y = df[target].dropna()
        f.write(f"Target Variable: {target}\n")
        f.write(f"Count: {len(y):,}\n")
        f.write(f"Mean: ${y.mean():,.2f}\n")
        f.write(f"Median: ${y.median():,.2f}\n")
        f.write(f"Std Dev: ${y.std():,.2f}\n")
        f.write(f"Skewness: {y.skew():.4f} (> 1 or < -1 indicates high skew)\n")
        f.write(f"Kurtosis: {y.kurtosis():.4f} (> 3 indicates heavy tails/outliers)\n\n")

        f.write("Percentiles:\n")
        quantiles = y.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        for q, val in quantiles.items():
            f.write(f"  {q*100:2.0f}th: ${val:,.2f}\n")
        f.write("\n")

        # 2. Statistical Correlation Methods
        f.write("2. CORRELATION & ASSOCIATION (Numerical Features vs Target)\n")
        f.write("----------------------------------------------------\n")
        for col in num_features:
            if col in df.columns:
                valid_data = df[[col, target]].dropna()
                if len(valid_data) > 0:
                    x_col = valid_data[col]
                    y_col = valid_data[target]
                    pearson_corr, pearson_p = stats.pearsonr(x_col, y_col)
                    spearman_corr, spearman_p = stats.spearmanr(x_col, y_col)
                    f.write(f"Feature: {col}\n")
                    f.write(f"  Pearson Correlation:  {pearson_corr:.4f} (p-value: {pearson_p:.2e})\n")
                    f.write(f"  Spearman Correlation: {spearman_corr:.4f} (p-value: {spearman_p:.2e})\n")
                    if abs(spearman_corr) > abs(pearson_corr) + 0.1:
                        f.write("  -> Insight: Spearman > Pearson suggests a non-linear but monotonic relationship.\n")
                    f.write("\n")

        # 3. Categorical Cardinality Analysis
        f.write("3. CATEGORICAL CARDINALITY & RARE CLASSES\n")
        f.write("----------------------------------------------------\n")
        for col in cat_features:
            if col in df.columns:
                counts = df[col].value_counts(dropna=False)
                percentages = df[col].value_counts(dropna=False, normalize=True) * 100
                f.write(f"Feature: {col} ({len(counts)} unique categories)\n")
                f.write("  Top 3 classes:\n")
                for idx in counts.head(3).index:
                    f.write(f"    {idx}: {counts[idx]:,} ({percentages[idx]:.1f}%)\n")
                rare_classes = percentages[percentages < 1.0]
                if len(rare_classes) > 0:
                    f.write(f"  Rare classes (<1% frequency): {len(rare_classes)} categories\n")
                    f.write("  -> Insight: Consider grouping these rare classes into an 'Other' bucket.\n")
                f.write("\n")

        # 4. Missing Value Analysis
        f.write("4. MISSINGNESS ANALYSIS\n")
        f.write("----------------------------------------------------\n")
        missing_counts = df.isnull().sum()
        missing_pct = (missing_counts / len(df)) * 100
        missing_df = pd.DataFrame({'Missing Count': missing_counts, 'Percentage (%)': missing_pct})
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(by='Percentage (%)', ascending=False)
        if len(missing_df) > 0:
            for idx, row in missing_df.iterrows():
                f.write(f"Feature: {idx}\n")
                f.write(f"  Missing: {row['Missing Count']:,.0f} ({row['Percentage (%)']:.2f}%)\n")
            f.write("\n")
        else:
            f.write("No missing values detected in the cleaned dataset.\n\n")

        # 5. Mutual Information (Non-linear importance)
        f.write("5. MUTUAL INFORMATION (Feature Importance)\n")
        f.write("----------------------------------------------------\n")
        f.write("Measures both linear and non-linear dependencies between features and target.\n")
        valid_cols = [col for col in num_features if col in df.columns]
        clean_mi_data = df[valid_cols + [target]].dropna()
        mi_data = clean_mi_data.sample(n=min(50000, len(clean_mi_data)), random_state=42)
        if len(mi_data) > 0:
            X_mi = mi_data[valid_cols]
            y_mi = mi_data[target]
            mi_scores = mutual_info_regression(X_mi, y_mi, random_state=42)
            mi_series = pd.Series(mi_scores, index=X_mi.columns).sort_values(ascending=False)
            for idx, val in mi_series.items():
                f.write(f"  {idx}: {val:.4f}\n")
        else:
            f.write("  Not enough data to calculate mutual information.\n")

        f.write("\n====================================================\n")
        f.write("End of Statistical Report\n")

    logger.info(f"Report successfully saved to {report_path}")


def main():
    config = load_config()
    generate_statistical_report(config)


if __name__ == "__main__":
    main()
