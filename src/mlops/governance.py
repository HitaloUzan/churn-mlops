"""Promotion governance: a retrained candidate only becomes champion if it
beats the current champion on the shared eval_holdout — retraining happening
is not, by itself, a reason to promote (see docs/decisions.md ADR-006).

A point estimate alone is not enough: on a 1,409-row holdout a recall gap of
~0.01 is a handful of customers. When paired predictions are available the
gate runs a paired bootstrap on the metric difference and promotes only if
the lower bound of its 95% CI clears PROMOTION_MIN_DELTA (ADR-011).
"""

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.metrics import recall_score

from mlops.config import (
    BOOTSTRAP_N,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    MODEL_NAME,
    PROMOTION_METRIC,
    PROMOTION_MIN_DELTA,
    RANDOM_STATE,
)


def get_champion(client: MlflowClient) -> tuple[str, dict] | tuple[None, None]:
    """Returns (version, metrics_dict) for the current champion, or (None, None)
    if no champion alias exists yet."""
    try:
        model_version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except mlflow.exceptions.MlflowException:
        return None, None
    run = client.get_run(model_version.run_id)
    return model_version.version, dict(run.data.metrics)


def paired_bootstrap_delta(
    y_true,
    champion_pred,
    candidate_pred,
    n_boot: int = BOOTSTRAP_N,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Paired bootstrap of recall(candidate) - recall(champion) on the same rows.
    Resampling rows jointly keeps the two models' errors paired, which is what
    makes the interval tight enough to be useful on a small holdout."""
    y_true = np.asarray(y_true)
    champion_pred = np.asarray(champion_pred)
    candidate_pred = np.asarray(candidate_pred)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        deltas[i] = recall_score(yt, candidate_pred[idx], zero_division=0) - recall_score(
            yt, champion_pred[idx], zero_division=0
        )
    point = recall_score(y_true, candidate_pred) - recall_score(y_true, champion_pred)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(point), "ci_low": float(low), "ci_high": float(high), "n_boot": n_boot}


def promote_if_better(
    client: MlflowClient,
    candidate_version: str,
    candidate_metrics: dict,
    metric_key: str = PROMOTION_METRIC,
    bootstrap: dict | None = None,
    min_delta: float = PROMOTION_MIN_DELTA,
) -> dict:
    champion_version, champion_metrics = get_champion(client)
    candidate_metric = candidate_metrics[metric_key]

    if champion_version is None:
        client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, candidate_version)
        return {
            "promoted": True,
            "reason": "no_existing_champion",
            "candidate_version": candidate_version,
            "candidate_metric": candidate_metric,
            "champion_version": None,
            "champion_metric": None,
        }

    champion_metric = champion_metrics[metric_key]

    if bootstrap is not None:
        promoted = bootstrap["ci_low"] > min_delta
        b = bootstrap
        ci = f"delta {b['delta']:+.4f}, 95% CI [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"
        verdict = "clears" if promoted else "does not clear"
        reason = f"{metric_key} {ci} {verdict} min_delta {min_delta:+.4f}"
    else:
        promoted = candidate_metric > champion_metric
        op = ">" if promoted else "<="
        reason = f"candidate {metric_key} {candidate_metric:.4f} {op} champion {champion_metric:.4f}"

    alias = CHAMPION_ALIAS if promoted else CHALLENGER_ALIAS
    client.set_registered_model_alias(MODEL_NAME, alias, candidate_version)

    return {
        "promoted": promoted,
        "reason": reason,
        "candidate_version": candidate_version,
        "candidate_metric": candidate_metric,
        "champion_version": champion_version,
        "champion_metric": champion_metric,
        "bootstrap": bootstrap,
    }
