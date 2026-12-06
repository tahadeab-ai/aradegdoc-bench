"""Zero-leakage group splitting for AraDegDoc-Bench."""

from __future__ import annotations

import random
from collections import defaultdict

from aradegdoc.schema import BenchmarkSample


class _DisjointSet:
    """Union-Find structure over integer sample indices."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_disjoint_splits(
    records: list[BenchmarkSample],
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[BenchmarkSample]]:
    """Assign records to train/val/test with zero leakage across base_doc_id, template_id, vendor.

    Uses connected components over shared ``base_doc_id``, ``template_id``, and non-null
    ``vendor_or_org`` so that no identifier ever spans multiple splits.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1).")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0 to leave room for test.")

    splits: dict[str, list[BenchmarkSample]] = {"train": [], "val": [], "test": []}
    if not records:
        return splits

    dsu = _DisjointSet(len(records))
    first_by_base: dict[str, int] = {}
    first_by_tpl: dict[str, int] = {}
    first_by_vendor: dict[str, int] = {}

    for idx, rec in enumerate(records):
        base_id = rec.metadata.base_doc_id
        tpl_id = rec.metadata.template_id
        vendor = rec.ground_truth.vendor_or_org

        if base_id in first_by_base:
            dsu.union(idx, first_by_base[base_id])
        else:
            first_by_base[base_id] = idx

        if tpl_id in first_by_tpl:
            dsu.union(idx, first_by_tpl[tpl_id])
        else:
            first_by_tpl[tpl_id] = idx

        if vendor is not None:
            if vendor in first_by_vendor:
                dsu.union(idx, first_by_vendor[vendor])
            else:
                first_by_vendor[vendor] = idx

    groups_map: dict[int, list[BenchmarkSample]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups_map[dsu.find(idx)].append(rec)

    groups = list(groups_map.values())
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_groups = len(groups)
    if n_groups == 1:
        splits["train"].extend(groups[0])
        return splits
    if n_groups == 2:
        splits["train"].extend(groups[0])
        splits["test"].extend(groups[1])
        return splits

    n_val = max(1, round(n_groups * val_ratio)) if val_ratio > 0 else 0
    n_test = max(1, round(n_groups * (1.0 - train_ratio - val_ratio)))
    n_train = max(1, n_groups - n_val - n_test)
    while n_train + n_val + n_test > n_groups:
        if n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            n_train -= 1

    for grp in groups[:n_train]:
        splits["train"].extend(grp)
    for grp in groups[n_train : n_train + n_val]:
        splits["val"].extend(grp)
    for grp in groups[n_train + n_val :]:
        splits["test"].extend(grp)

    return splits


def verify_zero_leakage(splits: dict[str, list[BenchmarkSample]]) -> None:
    """Raise AssertionError if base_doc_id, template_id, or vendor_or_org overlaps across splits."""
    split_names = [k for k in ("train", "val", "test") if k in splits]
    seen_base: dict[str, set[str]] = {}
    seen_tpl: dict[str, set[str]] = {}
    seen_vendor: dict[str, set[str]] = {}

    for name in split_names:
        recs = splits[name]
        seen_base[name] = {r.metadata.base_doc_id for r in recs}
        seen_tpl[name] = {r.metadata.template_id for r in recs}
        seen_vendor[name] = {
            r.ground_truth.vendor_or_org
            for r in recs
            if r.ground_truth.vendor_or_org is not None
        }

    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            base_overlap = seen_base[s1] & seen_base[s2]
            assert not base_overlap, f"base_doc_id leakage between {s1} and {s2}: {base_overlap}"

            tpl_overlap = seen_tpl[s1] & seen_tpl[s2]
            assert not tpl_overlap, f"template_id leakage between {s1} and {s2}: {tpl_overlap}"

            vendor_overlap = seen_vendor[s1] & seen_vendor[s2]
            assert not vendor_overlap, (
                f"vendor_or_org leakage between {s1} and {s2}: {vendor_overlap}"
            )
