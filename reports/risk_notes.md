# Revenue Integrity Audit — Statistical Risk Notes

## Distribution & Skewness Risks

- **Observation:** Total Charges exhibits extreme right skew (Mean >> Median by $10k–$20k). **ML Impact:** OLS minimizes squared residuals, so the "best fit" line is dragged upward by extreme high-dollar cases, biasing coefficients and inflating predicted charges for typical patients. **Pipeline Fix:** Apply `np.log1p` transformation to the target variable via `TransformedTargetRegressor`, converting the multiplicative relationship into an additive one that OLS can model correctly.

- **Observation:** Length of Stay also shows a heavy right tail (values like "120+" days). **ML Impact:** A handful of ultra-long stays act as high-leverage points that disproportionately tilt the regression slope. **Pipeline Fix:** Cap Length of Stay via percentile clipping (1st–99th) during the cleaning step to reduce leverage without discarding clinically valid records.

## Heteroscedasticity Risk

- **Observation:** The scatter plot of Total Charges vs. Length of Stay forms a "funnel" shape — variance in charges increases dramatically with longer stays. **ML Impact:** OLS assumes constant variance (homoscedasticity). When violated, coefficient standard errors are unreliable, making confidence intervals and hypothesis tests invalid for the audit benchmark. **Pipeline Fix:** The log-transform on the target compresses the scale of high charges, producing a much more uniform residual spread (confirmed in the post-training residual plot).

## Data Leakage Risk (CRITICAL)

- **Observation:** Total Costs has a Pearson correlation of ~0.95+ with Total Charges. **ML Impact:** Including Total Costs gives OLS an "answer key" — the model achieves R² > 0.95 but learns nothing about clinical drivers. It simply maps internal accounting to the billing number, which is useless as an independent benchmark. **Pipeline Fix:** Total Costs is excluded from the feature set in `config.yaml`. The model must learn from clinical signals (Length of Stay, Severity, Age) to produce a defensible "Fair Market Price."

- **Observation:** When Total Costs is included, the coefficient for Length of Stay drops to near zero. **ML Impact:** This proves OLS found a shortcut and stopped learning the actual clinical relationship. The model cannot explain billing logic to auditors or insurers if its primary driver is an internal cost figure. **Pipeline Fix:** The leakage experiment in the notebook (Model A vs. Model B) documents this numerically for the audit record.

## Outlier Risk

- **Observation:** Approximately 1% of patients have charges above the 99th percentile (often >$200k). **ML Impact:** These extreme values inflate MSE and pull the regression line away from the 99% of typical cases the benchmark is designed for. **Pipeline Fix:** Percentile-based clipping (1st–99th) is applied during cleaning, removing ~2% of rows to protect the model's generalization for the core patient population.

## Missing Data Risk

- **Observation:** Birth Weight is missing for ~85%+ of records (only populated for neonatal cases). **ML Impact:** The median imputer fills these with a value that has no clinical meaning for adult patients, introducing noise. However, for the neonatal subpopulation, Birth Weight is a strong predictor of NICU charges. **Pipeline Fix:** Median imputation is acceptable as a baseline since the feature contributes minimal signal for the majority population, but a future iteration should consider segment-specific models (neonatal vs. adult).

## Data Leakage Analysis (Step 7 Experiment)

- **Experiment Result:** The "Leaky" model (Total Costs + Length of Stay) achieved R² ≈ 0.95+, while the "Clean" model (Length of Stay only) achieved R² ≈ 0.10–0.25. The leaky model's coefficient for Total Costs dominated, while Length of Stay received near-zero weight.
- **Conclusion:** Total Costs must be permanently excluded from all production training pipelines. Its inclusion creates an artificially inflated accuracy metric that would mislead auditors into believing the model has learned clinical pricing logic, when in reality it has only memorized the accounting relationship. The production pipeline in `models/pipeline.pkl` correctly excludes this feature.
