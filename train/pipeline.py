# -*- coding: utf-8 -*-
"""Fold-level data pipeline with strict train-only fitting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from time import perf_counter
from typing import Sequence

import torch

from datasets.dual_dataset import (
    DualBranchDataset,
    create_dual_dataloader,
    prebuild_graph_bank,
)
from graphs.cache_manager import CacheManager
from graphs.graph_builder import GraphBuilder
from train.label_scaler import LabelScaler


@dataclass
class FoldAssets:
    graph_builder: GraphBuilder
    train_dataset: DualBranchDataset
    val_dataset: DualBranchDataset
    test_dataset: DualBranchDataset
    train_loader: object
    val_loader: object
    test_loader: object
    scaler: LabelScaler
    prep_time: float
    graph_train_time: float
    graph_val_time: float
    graph_test_time: float


def _slice(values: Sequence, indices: Sequence[int]) -> list:
    return [values[int(i)] for i in indices]


def _train_signature(fold_idx: int, train_indices: Sequence[int]) -> str:
    payload = {
        'fold_idx': int(fold_idx),
        'train_indices': [int(i) for i in train_indices],
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.md5(serialized.encode('utf-8')).hexdigest()


def _build_cache_config(cfg, seq_len: int, fold_idx: int, train_indices: Sequence[int]) -> dict:
    return {
        'kmer_size': cfg.graph.kmer_size,
        'embed_dim': cfg.graph.embed_dim,
        'cooccur_window': cfg.graph.cooccur_window,
        'embed_method': 'fasttext',
        'use_dnashape': cfg.graph.use_dnashape,
        'use_multiscale': cfg.graph.use_multiscale,
        'full_kmer_vocab': cfg.graph.full_kmer_vocab,
        'seq_len': int(seq_len),
        'fit_scope': 'train_only',
        'melting_energy_definition': 'local_duplex_dissociation_6bp_37c_v1',
        'fold_idx': int(fold_idx),
        'train_signature': _train_signature(fold_idx, train_indices),
    }


def build_fold_assets(
    fold_idx: int,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    sequences: Sequence[str],
    labels: Sequence[float],
    onehot_bank: torch.Tensor,
    cfg,
    logger,
) -> FoldAssets:
    t0 = perf_counter()

    train_sequences = _slice(sequences, train_idx)
    val_sequences = _slice(sequences, val_idx)
    test_sequences = _slice(sequences, test_idx)
    fold_sequences = train_sequences + val_sequences + test_sequences

    train_labels = _slice(labels, train_idx)
    val_labels = _slice(labels, val_idx)
    test_labels = _slice(labels, test_idx)

    scaler = LabelScaler(mode=cfg.target_scaler)
    train_labels_scaled = scaler.fit_transform(train_labels)
    val_labels_scaled = scaler.transform(val_labels)
    test_labels_scaled = scaler.transform(test_labels)

    graph_builder = GraphBuilder(
        kmer_size=cfg.graph.kmer_size,
        embed_dim=cfg.graph.embed_dim,
        cooccur_window=cfg.graph.cooccur_window,
        use_dnashape=cfg.graph.use_dnashape,
        use_multiscale=cfg.graph.use_multiscale,
        full_kmer_vocab=cfg.graph.full_kmer_vocab,
    )

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_manager = CacheManager(
        cache_root=os.path.join(project_root, 'cache'),
        dataset_name=cfg.dataset_name,
    )
    cache_config = _build_cache_config(
        cfg=cfg,
        seq_len=int(onehot_bank.shape[1]),
        fold_idx=fold_idx,
        train_indices=train_idx,
    )

    if cfg.graph.use_dnashape:
        graph_builder.precompute_dnashape(
            fold_sequences,
            cache_manager=cache_manager,
            cache_config=cache_config,
        )
    graph_builder.precompute_raw_physics(
        fold_sequences,
        cache_manager=cache_manager,
        cache_config=cache_config,
        num_workers=cfg.data.graph_build_workers,
    )

    embedding_cache_config = dict(cache_config)
    embedding_cache_config['cache_kind'] = 'embedding_train_only'
    graph_builder.fit(
        train_sequences,
        cache_manager=cache_manager,
        cache_config=embedding_cache_config,
    )
    graph_builder.fit_physics_normalizer(train_sequences)
    graph_builder.reset_oov_stats()

    graph_workers = int(cfg.data.graph_build_workers) if bool(cfg.data.prebuild_graphs) else 1
    train_graph_bank, graph_train_time = prebuild_graph_bank(
        train_sequences,
        graph_builder=graph_builder,
        split_name='train',
        num_workers=graph_workers,
    )
    val_graph_bank, graph_val_time = prebuild_graph_bank(
        val_sequences,
        graph_builder=graph_builder,
        split_name='val',
        num_workers=graph_workers,
    )
    test_graph_bank, graph_test_time = prebuild_graph_bank(
        test_sequences,
        graph_builder=graph_builder,
        split_name='test',
        num_workers=graph_workers,
    )
    logger.info(
        f'Fold {fold_idx + 1} GraphBuildTime(train/val/test)='
        f'{graph_train_time:.2f}/{graph_val_time:.2f}/{graph_test_time:.2f}s'
    )

    train_dataset = DualBranchDataset(
        indices=train_idx,
        labels=train_labels_scaled.tolist(),
        onehot_bank=onehot_bank,
        graph_bank=train_graph_bank,
    )
    val_dataset = DualBranchDataset(
        indices=val_idx,
        labels=val_labels_scaled.tolist(),
        onehot_bank=onehot_bank,
        graph_bank=val_graph_bank,
    )
    test_dataset = DualBranchDataset(
        indices=test_idx,
        labels=test_labels_scaled.tolist(),
        onehot_bank=onehot_bank,
        graph_bank=test_graph_bank,
    )

    train_loader = create_dual_dataloader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=not bool(cfg.data.use_weighted_sampler),
        num_workers=cfg.data.num_workers,
        persistent_workers=cfg.data.persistent_workers,
        prefetch_factor=cfg.data.prefetch_factor,
        weighted_sampler=bool(cfg.data.use_weighted_sampler),
        sampler_bins=cfg.data.sampler_bins,
        sampler_power=cfg.data.sampler_power,
        is_training=True,
    )
    val_loader = create_dual_dataloader(
        val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        persistent_workers=cfg.data.persistent_workers,
        prefetch_factor=cfg.data.prefetch_factor,
        is_training=False,
    )
    test_loader = create_dual_dataloader(
        test_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        persistent_workers=cfg.data.persistent_workers,
        prefetch_factor=cfg.data.prefetch_factor,
        is_training=False,
    )

    prep_time = perf_counter() - t0
    return FoldAssets(
        graph_builder=graph_builder,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scaler=scaler,
        prep_time=prep_time,
        graph_train_time=graph_train_time,
        graph_val_time=graph_val_time,
        graph_test_time=graph_test_time,
    )
