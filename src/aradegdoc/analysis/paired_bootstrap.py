"""10,000-replicate paired cluster bootstrap for delta KV-F1."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence


def paired_cluster_bootstrap(
    cluster_ids: Sequence[str],
    f1_new: Sequence[float],
    f1_baseline: Sequence[float],
    *,
    n_replicates: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute delta_f1 = F1_new - F1_baseline and 95% CI via paired cluster bootstrap."""
    if not (len(cluster_ids) == len(f1_new) == len(f1_baseline)):
        raise ValueError("cluster_ids, f1_new, and f1_baseline must have equal length")
    if not cluster_ids:
        raise ValueError("inputs must be non-empty")
    if n_replicates < 1:
        raise ValueError("n_replicates must be >= 1")

    clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for cid, a, b in zip(cluster_ids, f1_new, f1_baseline, strict=True):
        clusters[cid].append((a, b))

    keys = sorted(clusters.keys())
    n_clusters = len(keys)
    rng = random.Random(seed)

    observed_delta = (sum(f1_new) / len(f1_new)) - (sum(f1_baseline) / len(f1_baseline))
    deltas: list[float] = []
    for _ in range(n_replicates):
        sampled = rng.choices(keys, k=n_clusters)
        sum_a = 0.0
        sum_b = 0.0
        count = 0
        for k in sampled:
            for a, b in clusters[k]:
                sum_a += a
                sum_b += b
                count += 1
        deltas.append((sum_a / count) - (sum_b / count))

    deltas.sort()
    ci_low = deltas[int(0.025 * n_replicates)]
    ci_high = deltas[int(0.975 * n_replicates)]
    return {
        "delta_f1": round(observed_delta, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "n_replicates": float(n_replicates),
        "n_clusters": float(n_clusters),
    }
