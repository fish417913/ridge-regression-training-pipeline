import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, RepeatedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5
CV_REPEATS = 10
TOTAL_CV_SPLITS = CV_FOLDS * CV_REPEATS
MINIMUM_MAE_IMPROVEMENT_PCT = 10.0

ALPHA_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]


def build_ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Create a preprocessing and Ridge regression pipeline."""
    return Pipeline(
        steps=[
            (
                "polynomial_features",
                PolynomialFeatures(
                    degree=2,
                    include_bias=False,
                ),
            ),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=alpha)),
        ]
    )


def calculate_metrics(y_true, predictions) -> dict[str, float]:
    """Calculate regression evaluation metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(root_mean_squared_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


def print_metrics(label: str, metrics: dict[str, float]) -> None:
    """Print a consistently formatted metric summary."""
    print(f"\n{label}")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"R²:   {metrics['r2']:.4f}")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Artifact directory: {ARTIFACTS_DIR}")

    # ------------------------------------------------------------------
    # Load and split the dataset
    # ------------------------------------------------------------------

    dataset = load_diabetes(as_frame=True)

    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    print("\nDataset")
    print(f"Total observations:    {len(X)}")
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations:     {len(X_test)}")
    print(f"Features:              {X.shape[1]}")

    # ------------------------------------------------------------------
    # Establish a naïve baseline
    # ------------------------------------------------------------------

    baseline_model = DummyRegressor(strategy="mean")
    baseline_model.fit(X_train, y_train)

    baseline_predictions = baseline_model.predict(X_test)
    baseline_metrics = calculate_metrics(y_test, baseline_predictions)

    print_metrics("Baseline model", baseline_metrics)

    # ------------------------------------------------------------------
    # Train an untuned Ridge model
    # ------------------------------------------------------------------

    untuned_ridge_model = build_ridge_pipeline(alpha=1.0)
    untuned_ridge_model.fit(X_train, y_train)

    untuned_predictions = untuned_ridge_model.predict(X_test)
    untuned_metrics = calculate_metrics(y_test, untuned_predictions)

    print_metrics("Untuned Ridge model: alpha=1.0", untuned_metrics)

    # ------------------------------------------------------------------
    # Tune Ridge regularization using training data only
    # ------------------------------------------------------------------

    parameter_grid = {
        "regressor__alpha": ALPHA_VALUES,
    }

    cv_strategy = RepeatedKFold(
        n_splits=CV_FOLDS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE
    )

    ridge_search = GridSearchCV(
        estimator=build_ridge_pipeline(),
        param_grid=parameter_grid,
        scoring="neg_mean_absolute_error",
        cv=cv_strategy,
        refit=True,
    )

    ridge_search.fit(X_train, y_train)

    cv_results = ridge_search.cv_results_
    cv_candidates = []

    print("\nCross-validation results")

    for alpha, mean_score, score_std in zip(
        cv_results["param_regressor__alpha"],
        cv_results["mean_test_score"],
        cv_results["std_test_score"],
    ):
        candidate = {
            "alpha": float(alpha),
            "mean_mae": float(-mean_score),
            "std_mae": float(score_std),
        }

        cv_candidates.append(candidate)

        print(
            f"alpha={candidate['alpha']:>6.2f} | "
            f"CV MAE={candidate['mean_mae']:.4f} | "
            f"fold std={candidate['std_mae']:.4f}"
        )


    # GridSearchCV refits this selected pipeline on all training data.
    tuned_ridge_model = ridge_search.best_estimator_

    tuned_predictions = tuned_ridge_model.predict(X_test)
    tuned_metrics = calculate_metrics(y_test, tuned_predictions)

    best_alpha = float(
        ridge_search.best_params_["regressor__alpha"]
    )
    best_cv_mae = float(-ridge_search.best_score_)
    best_candidate_index = ridge_search.best_index_

    best_cv_std = float(
        cv_results["std_test_score"][best_candidate_index]
    )

    best_cv_standard_error = (
        best_cv_std / np.sqrt(TOTAL_CV_SPLITS)
    )

    one_se_mae_threshold = (
        best_cv_mae + best_cv_standard_error
    )

    one_se_candidates = [
        candidate
        for candidate in cv_candidates
        if candidate["mean_mae"] <= one_se_mae_threshold
    ]

    print("\nCandidates within one standard error")

    for candidate in one_se_candidates:
        print(
            f"alpha={candidate['alpha']:.2f} | "
            f"CV MAE={candidate['mean_mae']:.4f}"
        )

    one_se_selected_candidate = max(
        one_se_candidates,
        key=lambda candidate: candidate['alpha']
    )

    one_se_selected_alpha = one_se_selected_candidate['alpha']

    print(
        f"One-standard-error selected alpha: "
        f"{one_se_selected_alpha:.2f}"
    )

    one_se_ridge_model = build_ridge_pipeline(
        alpha=one_se_selected_alpha
    )

    one_se_ridge_model.fit(X_train, y_train)
    one_se_predictions = one_se_ridge_model.predict(X_test)

    one_se_metrics = calculate_metrics(
        y_test,
        one_se_predictions
    )

    print_metrics(
        "One-standard-error Ridge test metrics",
        one_se_metrics
    )

    selected_model = one_se_ridge_model
    selected_predictions = one_se_predictions
    selected_metrics = one_se_metrics
    selected_alpha = one_se_selected_alpha

    print(
        f"\nGrid-search best alpha: "
        f"{best_alpha:.2f}"
        )
    print(f"Best cross-validation MAE: {best_cv_mae:.4f}")

    print(
        f"Best CV standard error: "
        f"{best_cv_standard_error:.4f}"
        )

    print(
        f"One-standard-error threshold: ",
        f"{one_se_mae_threshold:.4f}"
    )

    print_metrics("Tuned Ridge test metrics", tuned_metrics)

    # ------------------------------------------------------------------
    # Compare the tuned model with the baseline
    # ------------------------------------------------------------------

    mae_improvement_pct = (
        (
            baseline_metrics["mae"]
            - selected_metrics["mae"]
        )
        / baseline_metrics["mae"]
    ) * 100

    rmse_improvement_pct = (
        (
            baseline_metrics["rmse"]
            - selected_metrics["rmse"]
        )
        / baseline_metrics["rmse"]
    ) * 100

    model_accepted = (
        mae_improvement_pct
        >= MINIMUM_MAE_IMPROVEMENT_PCT
    )

    print("\nImprovement over baseline")
    print(f"MAE improvement:  {mae_improvement_pct:.2f}%")
    print(f"RMSE improvement: {rmse_improvement_pct:.2f}%")

    print("\nModel acceptance")
    print(
        "Required MAE improvement: "
        f"{MINIMUM_MAE_IMPROVEMENT_PCT:.2f}%"
    )
    print(f"Actual MAE improvement:   {mae_improvement_pct:.2f}%")
    print(f"Accepted:                 {model_accepted}")

    # ------------------------------------------------------------------
    # Save experiment metadata whether the model passes or fails
    # ------------------------------------------------------------------

    polynomial_transformer = selected_model.named_steps[
        "polynomial_features"
    ]

    output_feature_count = int(
        polynomial_transformer.n_output_features_
    )

    metrics = {
        "model": {
            "type": "Ridge",
            "grid_search_best_alpha": best_alpha,
            "selected_alpha": selected_alpha,
            "selection_rule": "one_standard_error",
        },
        "preprocessing": {
            "polynomial_features": {
                "degree": 2,
                "include_bias": False,
                "input_feature_count": X.shape[1],
                "output_feature_count": output_feature_count,
            },
            "scaler": "StandardScaler",
        },
        "data": {
            "dataset": "sklearn.datasets.load_diabetes",
            "total_samples": len(X),
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "feature_names": list(X.columns),
        },
        "cross_validation": {
            "folds": CV_FOLDS,
            "scoring": "mean_absolute_error",
            "best_mae": best_cv_mae,
            "candidates": cv_candidates,
        },
        "baseline": baseline_metrics,
        "untuned_ridge": {
            "alpha": 1.0,
            **untuned_metrics,
        },
        "tuned_ridge": tuned_metrics,
        "selected_ridge": {
            "alpha": selected_alpha,
            **selected_metrics,
        },
        "improvement": {
            "mae_pct": float(mae_improvement_pct),
            "rmse_pct": float(rmse_improvement_pct),
        },
        "acceptance": {
            "metric": "mae",
            "minimum_improvement_pct": (
                MINIMUM_MAE_IMPROVEMENT_PCT
            ),
            "actual_improvement_pct": float(
                mae_improvement_pct
            ),
            "accepted": model_accepted,
        },
    }

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"\nSaved metrics: {METRICS_PATH}")

    # ------------------------------------------------------------------
    # Promote only an accepted model
    # ------------------------------------------------------------------

    if not model_accepted:
        raise SystemExit(
            "Model rejected: MAE improvement did not meet "
            f"the {MINIMUM_MAE_IMPROVEMENT_PCT:.2f}% threshold. "
            "The existing model artifact was not overwritten."
        )

    joblib.dump(selected_model, MODEL_PATH)

    print(f"Saved accepted model: {MODEL_PATH}")

    # ------------------------------------------------------------------
    # Verify the serialized artifact
    # ------------------------------------------------------------------

    loaded_model = joblib.load(MODEL_PATH)
    loaded_predictions = loaded_model.predict(X_test)

    predictions_match = bool(
        np.allclose(
            selected_predictions,
            loaded_predictions,
        )
    )

    if not predictions_match:
        raise RuntimeError(
            "Reloaded model predictions do not match "
            "the original tuned-model predictions."
        )

    print(f"Reloaded predictions match: {predictions_match}")


if __name__ == "__main__":
    main()