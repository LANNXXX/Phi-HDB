# -*- coding: utf-8 -*-
"""CV split helpers for regression."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit


def _regression_bins(labels: np.ndarray, n_bins: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.float64)
    n = labels.shape[0]
    bins = max(2, min(int(n_bins), n // 4))
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(labels, quantiles)
    edges = np.unique(edges)
    if edges.shape[0] <= 2:
        return np.zeros(n, dtype=np.int64)
    return np.digitize(labels, edges[1:-1], right=True)


def make_fold_splits(
    labels,
    n_splits: int,
    seed: int,
    strategy: str = 'reg_stratified',
    n_bins: int = 30,
):
    labels = np.asarray(labels, dtype=np.float64)
    n = labels.shape[0]
    indices = np.arange(n)

    if strategy == 'kfold':
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(indices))

    if strategy == 'reg_stratified':
        bins = _regression_bins(labels, n_bins=n_bins)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(indices, bins))

    raise ValueError(f'Unknown cv strategy: {strategy}')


def make_train_val_split(
    train_indices,
    labels,
    val_ratio: float,
    seed: int,
    strategy: str = 'reg_stratified',
    n_bins: int = 30,
):
    train_indices = np.asarray(train_indices, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float64)

    if strategy == 'kfold':
        rng = np.random.RandomState(seed)
        perm = train_indices.copy()
        rng.shuffle(perm)
        n_val = int(len(perm) * val_ratio)
        return perm[n_val:], perm[:n_val]

    if strategy == 'reg_stratified':
        sub_labels = labels[train_indices]
        bins = _regression_bins(sub_labels, n_bins=n_bins)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        sub_train, sub_val = next(splitter.split(train_indices, bins))
        return train_indices[sub_train], train_indices[sub_val]

    raise ValueError(f'Unknown split strategy: {strategy}')
