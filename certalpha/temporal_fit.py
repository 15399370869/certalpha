"""Fit an entire sklearn pipeline only on observations available at fit time.

The caller must supply authentic availability times. Passing report periods
instead of publication/label-maturity times invalidates the evidence. This
helper does not infer or certify vendor history.
"""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd
from sklearn.base import clone

from .full_pipeline_lookahead import _frame_hash


def fit_available_pipeline(template, features, labels, feature_available_at,
                           label_available_at, *, fit_time, validation_start=None):
    """Clone and fit imputation/scaling/selection/PCA/model together, never reuse
    a previously fitted transformer. Returns estimator and actual fit lineage.
    Outer/inner folds must call this independently with their own training rows.
    """
    stamp = pd.Timestamp(fit_time)
    if pd.isna(stamp):
        raise ValueError("fit_time missing")
    if validation_start is not None:
        boundary = pd.Timestamp(validation_start)
        if pd.isna(boundary) or stamp >= boundary:
            raise ValueError("fit must precede validation_start")
    if not isinstance(features, pd.DataFrame) or features.empty or features.index.has_duplicates:
        raise ValueError("features must have unique nonempty observation IDs")
    if features.columns.has_duplicates:
        raise ValueError("duplicate feature columns")
    if not isinstance(feature_available_at, pd.DataFrame) or not feature_available_at.index.equals(features.index) or not feature_available_at.columns.equals(features.columns):
        raise ValueError("feature availability must match every feature cell")
    for name, series in (("labels", labels), ("label_available_at", label_available_at)):
        if not isinstance(series, pd.Series) or not series.index.equals(features.index):
            raise ValueError(f"{name} axes mismatch")
    available = feature_available_at.apply(lambda column: pd.to_datetime(column, errors="raise"))
    mature = pd.to_datetime(label_available_at, errors="raise")
    # Missing features also need a known observation time: otherwise a future
    # missingness pattern can influence imputation/feature selection.
    eligible = (available.notna() & available.le(stamp)).all(axis=1)
    eligible &= mature.notna() & mature.le(stamp) & np.isfinite(labels.to_numpy(float))
    if int(eligible.sum()) < 2:
        raise ValueError("insufficient mature training observations")
    x, y = features.loc[eligible].copy(), labels.loc[eligible].copy()
    model = clone(template)
    model.fit(x, y)
    state_hash = hashlib.sha256(pickle.dumps(model, protocol=5)).hexdigest()
    event = {
        "fit_time": stamp.isoformat(), "uses_labels": True,
        "max_feature_available_at": available.loc[eligible].max().max().isoformat(),
        "max_label_available_at": mature.loc[eligible].max().isoformat(),
        "training_rows": len(x), "excluded_rows": int((~eligible).sum()),
        "feature_sha256": _frame_hash(x), "label_sha256": _frame_hash(y.to_frame()),
        "state_sha256": state_hash,
        "training_observation_ids": [str(i) for i in x.index],
    }
    if validation_start is not None:
        event["validation_start"] = pd.Timestamp(validation_start).isoformat()
    return model, event


def select_available_pipeline(templates, features, labels, feature_available_at,
                              label_available_at, prediction_times, folds, *, decision_time):
    """Train-only model/hyperparameter selection with explicit chronological folds.

    Each template is an entire estimator pipeline. Validation uses fixed MSE;
    all validation labels must have matured before the selection decision.
    Failed/empty folds abort selection; no dropping adverse models or folds.
    Callers freeze template grids/folds before any validation result is viewed.
    """
    decision = pd.Timestamp(decision_time)
    if pd.isna(decision) or not isinstance(templates, dict) or not templates or not folds:
        raise ValueError("nonempty frozen templates/folds and decision_time required")
    if any(not isinstance(k, str) or not k for k in templates):
        raise ValueError("model IDs must be nonempty strings")
    for value in (labels, label_available_at, prediction_times):
        if not isinstance(value, pd.Series) or not value.index.equals(features.index):
            raise ValueError("selection observation axes mismatch")
    if not feature_available_at.index.equals(features.index) or not feature_available_at.columns.equals(features.columns):
        raise ValueError("selection availability axes mismatch")
    predicted_at = pd.to_datetime(prediction_times, errors="raise")
    maturity = pd.to_datetime(label_available_at, errors="raise")
    available = feature_available_at.apply(lambda c: pd.to_datetime(c, errors="raise"))
    if predicted_at.isna().any() or features.index.has_duplicates:
        raise ValueError("invalid prediction times or duplicate observation IDs")
    rows = []
    scores = {key: [] for key in templates}
    seen_validation = set()
    for fold_id, fold in enumerate(folds):
        train_ids, validation_ids = list(fold["train_ids"]), list(fold["validation_ids"])
        if (not train_ids or not validation_ids or len(set(train_ids)) != len(train_ids)
                or len(set(validation_ids)) != len(validation_ids)
                or set(train_ids) & set(validation_ids)
                or set(validation_ids) & seen_validation):
            raise ValueError("empty, repeated, or overlapping train/validation observations")
        seen_validation.update(validation_ids)
        first_validation = predicted_at.loc[validation_ids].min()
        if predicted_at.loc[train_ids].max() >= first_validation:
            raise ValueError("training observations must precede validation")
        val_available = available.loc[validation_ids]
        if (val_available.isna().any().any()
                or val_available.gt(predicted_at.loc[validation_ids], axis=0).any().any()):
            raise ValueError("validation feature unavailable at prediction")
        val_maturity = maturity.loc[validation_ids]
        if (val_maturity.isna().any() or (val_maturity > decision).any()
                or (predicted_at.loc[validation_ids] > decision).any()
                or not np.isfinite(labels.loc[validation_ids].to_numpy(float)).all()):
            raise ValueError("validation labels not mature at selection decision")
        for key in sorted(templates):
            model, event = fit_available_pipeline(
                templates[key], features.loc[train_ids], labels.loc[train_ids],
                available.loc[train_ids], maturity.loc[train_ids],
                fit_time=fold["fit_time"], validation_start=first_validation)
            prediction = np.asarray(model.predict(features.loc[validation_ids]), float)
            if prediction.shape != (len(validation_ids),) or not np.isfinite(prediction).all():
                raise ValueError("invalid validation predictions")
            mse = float(np.mean((prediction - labels.loc[validation_ids].to_numpy(float)) ** 2))
            if not np.isfinite(mse):
                raise ValueError("nonfinite validation loss")
            scores[key].append(mse)
            rows.append({"model_id": key, "fold_id": fold_id, "fit": event, "mse": mse,
                         "validation_ids": [str(x) for x in validation_ids],
                         "max_validation_label_available_at": val_maturity.max().isoformat()})
    mean_loss = {key: float(np.mean(values)) for key, values in scores.items()}
    winner = min(sorted(templates), key=lambda key: mean_loss[key])
    final_model, final_event = fit_available_pipeline(
        templates[winner], features, labels, available, maturity, fit_time=decision)
    return final_model, {"selected_model_id": winner, "mean_mse": mean_loss,
                         "fold_results": rows, "final_fit": final_event,
                         "decision_time": decision.isoformat(),
                         "independent_efficacy_claim": False}
