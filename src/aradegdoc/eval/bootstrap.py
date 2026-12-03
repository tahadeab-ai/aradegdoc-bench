"""Cluster-level bootstrap confidence intervals grouped by base_doc_id."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from aradegdoc.eval.metrics import aggregate_scores


def cluster_bootstrap_ci(
    sample_results: list[dict[str, Any]],
    metric_key: str,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute cluster bootstrap CI by resampling base_doc_id clusters with replacement."""
    if not sample_results:
        raise ValueError("sample_results must not be empty.")

    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sample_results:
        clusters[str(row["base_doc_id"])].append(row)

    cluster_ids = sorted(clusters.keys())
    n_clusters = len(cluster_ids)
    point_estimate = float(aggregate_scores(sample_results)[metric_key])

    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        sampled_indices = rng.integers(0, n_clusters, size=n_clusters)
        resampled_rows: list[dict[str, Any]] = []
        for idx in sampled_indices:
            resampled_rows.extend(clusters[cluster_ids[int(idx)]])
        boot_values[i] = float(aggregate_scores(resampled_rows)[metric_key])

    alpha = 1.0 - ci
    ci_low = float(np.quantile(boot_values, alpha / 2.0))
    ci_high = float(np.quantile(boot_values, 1.0 - alpha / 2.0))

    return {
        "point_estimate": point_estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_clusters": n_clusters,
        "n_samples": len(sample_results),
    }
