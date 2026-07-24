# Regression Model Training Pipeline

A reproducible machine learning training pipeline built with scikit-learn.

This project trains and evaluates a Ridge regression model using scikit-learn’s built-in diabetes dataset. It includes a naïve baseline, hyperparameter tuning with cross-validation, model acceptance criteria, artifact persistence, and serialized-model verification.

## Learning Objectives

* Create reproducible training and test datasets
* Establish a baseline before evaluating a trained model
* Combine preprocessing and modeling in a scikit-learn pipeline
* Tune model hyperparameters with cross-validation
* Evaluate regression performance with MAE, RMSE, and R²
* Prevent rejected models from overwriting accepted artifacts
* Save the trained model and experiment metadata
* Verify that a serialized model reproduces its original predictions

## Project Structure

```text
lab_02_regression_model_training/
├── artifacts/
│   ├── metrics.json
│   └── model.joblib
├── .gitignore
├── README.md
├── requirements.txt
└── train.py
```

## Setup

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Training Pipeline

Run the training script:

```bash
python train.py
```

A successful run performs the following steps:

1. Loads the diabetes regression dataset
2. Creates reproducible training and test sets
3. Evaluates a mean-prediction baseline
4. Trains an untuned Ridge regression model
5. Tunes the Ridge regularization parameter with five-fold cross-validation repeated 10 times
6. Evaluates the selected model on the untouched test set
7. Compares the tuned model with the baseline
8. Applies a model acceptance gate
9. Saves the experiment metrics
10. Saves the accepted model pipeline
11. Reloads the saved pipeline
12. Verifies that the reloaded model reproduces the original predictions

## Dataset

The project uses the diabetes dataset provided by scikit-learn:

```python
from sklearn.datasets import load_diabetes
```

The dataset contains:

* 442 observations
* 10 numerical input features
* One continuous regression target
* 353 training observations
* 89 test observations

The train/test split uses:

```python
test_size=0.20
random_state=42
```

The fixed random state ensures that repeated runs use the same training and test observations.

## Models

### Baseline Model

The baseline uses:

```python
DummyRegressor(strategy="mean")
```

It predicts the mean training target for every test observation.

The baseline provides a minimum performance benchmark that the trained model should beat.

### Ridge Regression

The primary model uses a scikit-learn pipeline:

```text
Input features
→ Degree-2 polynomial feature expansion
→ StandardScaler
→ Ridge regression
→ Prediction
```

The pipeline ensures that polynomial feature generation and scaling are fitted only on the training data within each cross-validation fold. Saving the complete pipeline also ensures that the same preprocessing steps are applied during inference.

## Hyperparameter Tuning

The Ridge regularization parameter, `alpha`, is evaluated using five-fold cross-validation repeated 10 times.

The search evaluates:

```text
0.01
0.10
1.00
10.00
100.00
```

The search uses mean absolute error as its selection metric:

```python
scoring="neg_mean_absolute_error"
```

Scikit-learn negates MAE because its model-selection tools maximize scores. The script converts the result back to a positive MAE value when reporting it.

The selected value was:

```text
alpha = 10.0
```

## Evaluation Metrics

The project reports three regression metrics.

### Mean Absolute Error

Mean Absolute Error measures the average absolute difference between predictions and actual values.

Lower values are better.

### Root Mean Squared Error

Root Mean Squared Error penalizes large prediction errors more heavily than MAE.

Lower values are better.

### R²

R² measures performance relative to predicting the test-set mean.

Typical interpretation:

```text
R² = 1    Perfect predictions
R² = 0    Equivalent to predicting the test-set mean
R² < 0    Worse than predicting the test-set mean
```

## Results

### Baseline Model

```text
MAE:  64.0065
RMSE: 73.2225
R²:   -0.0120
```

### Untuned Ridge Model

The untuned model uses polynomial feature expansion and:

```text
alpha = 1.0
```

Its test results were:

```text
MAE:  41.7144
RMSE: 53.6970
R²:   0.4558
```

### Selected Ridge Model

Repeated cross-validation and the one-standard-error selection rule selected:

```text
alpha = 100.0
```

Its test results were:

```text
MAE:  41.5734
RMSE: 51.5666
R²:   0.4981
```

### Improvement Over Baseline

```text
MAE improvement:  35.05%
RMSE improvement: 29.58%
```

The selected model reduced MAE by approximately 35% and RMSE by approximately 30% compared with the mean-prediction baseline.

### Preprocessing Comparison

Adding degree-2 polynomial features expanded the dataset from 10 input features to 65 transformed features.

Compared with the original scaling-only pipeline:

| Metric                    | Scaling Only | Polynomial Features |
| ------------------------- | -----------: | ------------------: |
| Best cross-validation MAE |      44.8705 |             46.9601 |
| Selected test MAE         |      42.8568 |             41.5734 |
| Selected test RMSE        |      53.6263 |             51.5666 |
| Selected test R²          |       0.4572 |              0.4981 |
| Selected alpha            |         10.0 |               100.0 |

Polynomial preprocessing improved performance on the fixed test set. However, its repeated cross-validation MAE was worse than the original pipeline.

This mixed result suggests that the polynomial features may fit the selected test split well without providing a consistent improvement across different training and validation splits. The increase in the selected Ridge `alpha` from 10.0 to 100.0 also indicates that the expanded feature space required stronger regularization.

Therefore, the experiment demonstrates successful implementation of polynomial feature preprocessing, but it does not provide strong evidence that this preprocessing technique improves generalization on this dataset.


## Model Acceptance Gate

The project requires the candidate model to improve MAE over the baseline by at least:

```text
10%
```

The actual improvement was:

```text
35.05%
```

Therefore, the model passed the acceptance gate:

```text
Accepted: True
```

If the candidate does not meet the required improvement threshold, the script exits with a nonzero status and does not overwrite the previously accepted model artifact.

## Artifacts

The training process creates two artifacts.

### Trained Model

```text
artifacts/model.joblib
```

This file contains the complete fitted pipeline:

* The fitted degree-2 `PolynomialFeatures` transformer
* The fitted `StandardScaler`
* The fitted Ridge regression model
* The selected `alpha` value

Saving the entire pipeline ensures that inference generates the same polynomial features and applies the same scaling used during training.

### Experiment Metrics

```text
artifacts/metrics.json
```

This file records:

* Dataset name
* Feature names
* Preprocessing configuration and transformed feature count
* Train/test split configuration
* Random seed
* Baseline metrics
* Untuned model metrics
* Cross-validation results
* Selected hyperparameter
* Tuned model metrics
* Improvement percentages
* Acceptance criteria
* Acceptance result

## Artifact Verification

After saving the accepted model, the script reloads it from disk and generates predictions using the test data.

The original and reloaded predictions are compared with:

```python
numpy.allclose()
```

A successful verification produces:

```text
Reloaded predictions match: True
```

This confirms that the serialized pipeline reproduces the predictions generated before saving.

## Rejection-Path Test

The rejection path was tested by temporarily increasing the required MAE improvement from 10% to 40%.

Because the model improved MAE by only 35.05%, the candidate was rejected:

```text
Model rejected: MAE improvement did not meet the 40.00% threshold.
```

The script exited with:

```text
Exit code: 1
```

The existing accepted model was not overwritten. Its SHA-256 checksum and modification timestamp remained unchanged.

## Dependencies

```text
scikit-learn==1.9.0
pandas==3.0.3
joblib==1.5.3
```

## Known Limitation

The diabetes dataset is small and already preprocessed. Results from this exercise should not be interpreted as evidence that Ridge regression would perform equally well on a real clinical prediction system.

The project also evaluates only one model family and a small manually selected hyperparameter grid.

## Possible Next Improvements

* Add automated tests for metric calculations and acceptance behavior
* Add command-line arguments for the acceptance threshold and random seed
* Compare Ridge with Lasso, Elastic Net, and tree-based regressors
* Add residual analysis
* Add prediction-versus-actual visualizations
* Track package versions and execution timestamps in `metrics.json`
* Add continuous integration to run training and validation checks
* Separate training, evaluation, and artifact-management logic into modules
