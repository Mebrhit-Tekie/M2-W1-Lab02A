"""
Visualization module for EDA and model evaluation.
Generates all plots and saves them to reports/figures/.
"""
import os
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import r2_score
from src.data.utils import to_float, clean_los, load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = "reports/figures"


def plot_eda(config):
    """Generate EDA visualizations from the raw dataset."""
    logger.info("=== EDA Visualizations ===")
    raw_path = config['data']['raw_path']
    logger.info(f"Loading sample (100k rows) from {raw_path}...")
    df = pd.read_csv(raw_path, nrows=100000, low_memory=False)

    # Clean numeric columns BEFORE plotting
    df['Total Charges'] = df['Total Charges'].apply(to_float)
    df['Total Costs'] = df['Total Costs'].apply(to_float)
    df['Length of Stay'] = df['Length of Stay'].apply(clean_los)

    # 1. Target Distribution
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.histplot(df['Total Charges'], bins=50, kde=True, color='#4C72B0', ax=axes[0])
    axes[0].set_title('Distribution of Total Charges', fontsize=14)
    axes[0].set_xlabel('Total Charges ($)')
    axes[0].axvline(df['Total Charges'].median(), color='red', linestyle='--',
                    label=f"Median: ${df['Total Charges'].median():,.0f}")
    axes[0].legend()

    sns.histplot(df['Length of Stay'], bins=30, kde=True, color='#55A868', ax=axes[1])
    axes[1].set_title('Distribution of Length of Stay', fontsize=14)
    axes[1].set_xlabel('Days')
    axes[1].axvline(df['Length of Stay'].median(), color='red', linestyle='--',
                    label=f"Median: {df['Length of Stay'].median():.0f} days")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '01_target_distributions.png'), dpi=150)
    plt.close()
    logger.info("Saved: 01_target_distributions.png")

    # 2. Charges by Age Group
    plt.figure(figsize=(12, 6))
    order = ['0 to 17', '18 to 29', '30 to 49', '50 to 69', '70 or Older']
    existing_order = [o for o in order if o in df['Age Group'].unique()]
    sns.boxplot(x='Age Group', y='Total Charges', data=df, order=existing_order, palette='viridis')
    plt.title('Total Charges by Age Group', fontsize=14)
    plt.xlabel('Age Group')
    plt.ylabel('Total Charges ($)')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '02_charges_by_age.png'), dpi=150)
    plt.close()
    logger.info("Saved: 02_charges_by_age.png")

    # 3. Correlation Heatmap
    numeric_cols = ['Total Charges', 'Total Costs', 'Length of Stay']
    df['Birth Weight'] = pd.to_numeric(df['Birth Weight'], errors='coerce')
    if df['Birth Weight'].notna().sum() > 0:
        numeric_cols.append('Birth Weight')
    plt.figure(figsize=(8, 6))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True, linewidths=1)
    plt.title('Correlation Heatmap', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '03_correlation_heatmap.png'), dpi=150)
    plt.close()
    logger.info("Saved: 03_correlation_heatmap.png")

    # 4. Missing Values
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    if not missing.empty:
        plt.figure(figsize=(10, 6))
        missing.plot(kind='barh', color='#DD8452')
        plt.title('Missing Values per Column', fontsize=14)
        plt.xlabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '04_missing_values.png'), dpi=150)
        plt.close()
        logger.info("Saved: 04_missing_values.png")

    # 5. Charges vs Length of Stay
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Length of Stay', y='Total Charges', data=df, alpha=0.3, s=10, color='#4C72B0')
    plt.title('Total Charges vs Length of Stay', fontsize=14)
    plt.xlabel('Length of Stay (Days)')
    plt.ylabel('Total Charges ($)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '05_charges_vs_los.png'), dpi=150)
    plt.close()
    logger.info("Saved: 05_charges_vs_los.png")


def plot_model_evaluation():
    """Generate model evaluation plots from saved test-set predictions."""
    logger.info("=== Model Evaluation Visualizations ===")

    eval_path = 'models/test_predictions.csv'
    if not os.path.exists(eval_path):
        logger.error(
            f"Test predictions not found at {eval_path}. "
            "Please run train.py first."
        )
        return

    eval_df = pd.read_csv(eval_path)
    y_test = eval_df['y_test']
    y_pred = eval_df['y_pred']
    residuals = y_test - y_pred
    r2 = r2_score(y_test, y_pred)

    # 1. Actual vs Predicted
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    axes[0].scatter(y_test, y_pred, alpha=0.2, s=5, color='#4C72B0')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2)
    axes[0].set_xlabel('Actual Charges ($)', fontsize=12)
    axes[0].set_ylabel('Predicted Charges ($)', fontsize=12)
    axes[0].set_title(f'Actual vs Predicted (R²={r2:.4f})', fontsize=14)

    # 2. Residual Distribution
    sns.histplot(residuals, bins=50, kde=True, color='#55A868', ax=axes[1])
    axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1].set_title('Distribution of Residuals', fontsize=14)
    axes[1].set_xlabel('Prediction Error ($)')

    # 3. Residuals vs Predicted (homoscedasticity check)
    axes[2].scatter(y_pred, residuals, alpha=0.2, s=5, color='#DD8452')
    axes[2].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[2].set_xlabel('Predicted Charges ($)', fontsize=12)
    axes[2].set_ylabel('Residual ($)', fontsize=12)
    axes[2].set_title('Residuals vs Predicted (Homoscedasticity)', fontsize=14)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '06_model_evaluation.png'), dpi=150)
    plt.close()
    logger.info("Saved: 06_model_evaluation.png")

    # 4. Feature Importance
    config = load_config()
    pipeline = joblib.load('models/pipeline.pkl')
    preprocessor = pipeline.named_steps['preprocessor']
    wrapped_model = pipeline.named_steps['model']

    inner_model = getattr(wrapped_model, 'regressor_', wrapped_model)

    num_features = config['features']['numerical']
    cat_feature_names = list(
        preprocessor.named_transformers_['cat']
        .get_feature_names_out(config['features']['categorical'])
    )
    all_features = num_features + cat_feature_names

    if hasattr(inner_model, 'coef_'):
        importances = inner_model.coef_
        label = 'Coefficient Value'
        title = 'Top 15 Feature Coefficients'
    elif hasattr(inner_model, 'feature_importances_'):
        importances = inner_model.feature_importances_
        label = 'Importance'
        title = 'Top 15 Feature Importances'
    else:
        logger.warning("Model does not expose coefficients or feature importances. Skipping plot.")
        return

    coef_df = pd.DataFrame({
        'Feature': all_features,
        'Importance': importances
    })
    coef_df['Abs_Imp'] = coef_df['Importance'].abs()
    top_features = coef_df.nlargest(15, 'Abs_Imp').sort_values('Importance')

    plt.figure(figsize=(10, 8))
    colors = ['#DD8452' if c < 0 else '#55A868' for c in top_features['Importance']]
    plt.barh(top_features['Feature'], top_features['Importance'], color=colors)
    plt.title(title, fontsize=14)
    plt.xlabel(label)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '07_feature_importance.png'), dpi=150)
    plt.close()
    logger.info("Saved: 07_feature_importance.png")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    config = load_config()
    plot_eda(config)
    plot_model_evaluation()
    logger.info(f"\nAll visualizations saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
