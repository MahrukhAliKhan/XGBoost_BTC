from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from .config import settings
from .data import add_forward_return_label, train_test_split_time
from .features import compute_features, get_feature_columns


def prepare_dataset(
    df: pd.DataFrame, horizon: int, min_history: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str], RobustScaler]:
    """Compute features and target, ensuring enough history."""
    df_feat = compute_features(df)
    if len(df_feat) < min_history:
        raise ValueError(f"Not enough history after feature calc: {len(df_feat)} rows")
    df_labeled = add_forward_return_label(df_feat, horizon=horizon)
    feature_cols = get_feature_columns(df_labeled)
    X = df_labeled[feature_cols]
    y = df_labeled["target"]
    
    # Scale features (RobustScaler handles outliers better than StandardScaler)
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=feature_cols,
        index=X.index
    )
    
    return df_labeled, X_scaled, y, feature_cols, scaler


def train_model(
    df: pd.DataFrame,
    horizon: int = settings.target_horizon,
    min_history: int = settings.min_history,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train an XGBoost classifier with time-series validation and improved tuning."""
    df_prepared, X_scaled, y, feature_cols, scaler = prepare_dataset(df, horizon, min_history)
    df_train, df_test = train_test_split_time(df_prepared, test_size=test_size)

    # Use scaled features
    train_idx = df_train.index
    test_idx = df_test.index
    X_train = X_scaled.loc[train_idx]
    y_train = y.loc[train_idx]
    X_test = X_scaled.loc[test_idx]
    y_test = y.loc[test_idx]

    # Calculate class imbalance for scale_pos_weight
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

    # Expanded hyperparameter grid (optimized for quality vs speed)
    param_grid = {
        "n_estimators": [300, 400, 500],
        "max_depth": [5, 6, 7],
        "learning_rate": [0.01, 0.03, 0.05],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0],
        "min_child_weight": [1, 3],
        "gamma": [0, 0.1],
        "reg_alpha": [0, 0.1],
        "reg_lambda": [1, 1.5],
    }

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,  # Use all cores
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,  # Handle class imbalance
    )

    # Use more CV splits for better validation
    tscv = TimeSeriesSplit(n_splits=5)
    # Use RandomizedSearchCV for faster training with large parameter space
    grid = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        cv=tscv,
        scoring="f1",  # Focus on F1 score
        n_jobs=-1,
        n_iter=50,  # Number of parameter settings sampled
        random_state=42,
        verbose=1,  # Show progress
    )
    
    print(f"Training with {len(X_train)} samples, {len(feature_cols)} features...")
    print(f"Class distribution - Up: {y_train.sum()}, Down: {len(y_train) - y_train.sum()}")
    print(f"Scale pos weight: {scale_pos_weight:.2f}")
    print("Starting randomized search (this may take a while)...")
    
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0, digits=4
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, settings.model_path)
    joblib.dump(scaler, settings.artifacts_dir / "scaler.joblib")  # Save scaler
    settings.feature_path.write_text("\n".join(feature_cols))
    
    metrics_payload = {
        "grid_best_params": grid.best_params_,
        "classification_report": report,
        "confusion_matrix": cm,
        "best_cv_score": float(grid.best_score_),
        "n_features": len(feature_cols),
        "scale_pos_weight": float(scale_pos_weight),
    }
    settings.metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    return {
        "model": best_model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "metrics": metrics_payload,
        "test_index_start": df_test.index.min(),
    }


def load_model(model_path: Path = settings.model_path) -> XGBClassifier:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    return joblib.load(model_path)


def load_scaler(scaler_path: Path = settings.artifacts_dir / "scaler.joblib") -> RobustScaler:
    """Load the feature scaler."""
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found at {scaler_path}")
    return joblib.load(scaler_path)


def load_feature_columns(feature_path: Path = settings.feature_path) -> list[str]:
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found at {feature_path}")
    return feature_path.read_text().splitlines()

