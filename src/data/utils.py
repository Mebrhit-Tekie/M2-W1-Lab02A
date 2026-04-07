import yaml
import pandas as pd
import numpy as np


def to_float(x):
    """Convert currency strings or messy numbers to float."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    clean_val = str(x).replace('$', '').replace(',', '').strip()
    try:
        return float(clean_val)
    except ValueError:
        return np.nan


def clean_los(x):
    """Convert Length of Stay values (e.g., '120+') to integer."""
    if pd.isna(x):
        return np.nan
    clean_val = str(x).replace('+', '').strip()
    try:
        return int(clean_val)
    except ValueError:
        return np.nan


def load_config(config_path='configs/config.yaml'):
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
