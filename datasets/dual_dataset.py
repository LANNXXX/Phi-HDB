# -*- coding: utf-8 -*-
"""Dual-branch dataset and dataloader."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import dgl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def onehot_encode(sequences, seq_len=None):
    if len(sequences) == 0:
        return np.zeros((0, 0, 4), dtype=np.float32)

    if seq_len is None:
        seq_len = max(len(seq) for seq in sequences)

    n_samples = len(sequences)
    tokens = np.zeros((n_samples, seq_len), dtype=np.uint8)
    valid_mask = np.zeros((n_samples, seq_len), dtype=bool)
    for i, seq in enumerate(sequences):
        seq_bytes = np.frombuffer(str(seq).upper().encode('ascii'), dtype=np.uint8)[:seq_len]
        length = int(seq_bytes.shape[0])
        if length > 0:
            tokens[i, :length] = seq_bytes
            valid_mask[i, :length] = True

    encoded = np.zeros((n_samples, seq_len, 4), dtype=np.float32)
    a_mask = tokens == ord('A')
    c_mask = tokens == ord('C')
    g_mask = tokens == ord('G')
    t_mask = tokens == ord('T')
    encoded[..., 0] = a_mask.astype(np.float32)
    encoded[..., 1] = c_mask.astype(np.float32)
    encoded[..., 2] = g_mask.astype(np.float32)
    encoded[..., 3] = t_mask.astype(np.float32)

    known_mask = a_mask | c_mask | g_mask | t_mask
    unknown_mask = valid_mask & (~known_mask)
    encoded[unknown_mask] = 0.25
    return encoded


def build_onehot_bank(sequences):
    return torch.from_numpy(onehot_encode(sequences))


def prebuild_graph_bank(sequences, graph_builder, split_name: str, num_workers: int = 1):
    start = perf_counter()
    unique_sequences = list(dict.fromkeys([str(seq).upper() for seq in sequences]))
    workers = max(1, int(num_workers))
    if workers <= 1:
        unique_graphs = [graph_builder.build_graph(seq, split_name=split_name) for seq in unique_sequences]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            unique_graphs = list(pool.map(
                lambda seq: graph_builder.build_graph(seq, split_name=split_name),
                unique_sequences,
            ))
    graph_by_seq = {seq: graph for seq, graph in zip(unique_sequences, unique_graphs)}
    graph_bank = [graph_by_seq[str(seq).upper()] for seq in sequences]
    elapsed = perf_counter() - start
    return graph_bank, elapsed


class DualBranchDataset(Dataset):
    def __init__(
        self,
        indices,
        labels,
        onehot_bank,
        graph_bank,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.float32))
        self.onehot_bank = onehot_bank
        self.graph_bank = list(graph_bank)

        if self.indices.shape[0] != self.labels.shape[0]:
            raise ValueError('indices and labels must have the same length')
        if len(self.graph_bank) != int(self.indices.shape[0]):
            raise ValueError('graph_bank and indices must have the same length')

    def __len__(self):
        return int(self.indices.shape[0])

    def __getitem__(self, idx):
        sample_idx = int(self.indices[idx])
        graph = self.graph_bank[idx]
        return self.onehot_bank[sample_idx], graph, graph.pinn_target, self.labels[idx]

    @property
    def node_feature_dim(self):
        if len(self.graph_bank) == 0:
            raise ValueError('graph_bank is empty')
        return int(self.graph_bank[0].ndata['attr'].shape[1])


def collate_dual(batch):
    onehots, graphs, pinn_targets, labels = zip(*batch)
    onehots = torch.stack(onehots, dim=0)
    pinn_targets = torch.stack(pinn_targets, dim=0)
    labels = torch.stack(labels, dim=0)
    batched_graph = dgl.batch(graphs)
    return onehots, batched_graph, pinn_targets, labels


def _build_weighted_sampler(labels: torch.Tensor, n_bins: int, power: float):
    labels_np = labels.detach().cpu().numpy().astype(np.float64)
    n = labels_np.shape[0]
    n_bins = max(2, min(int(n_bins), max(2, n // 5)))
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(labels_np, quantiles))
    if edges.shape[0] <= 2:
        sample_weights = np.ones(n, dtype=np.float64)
    else:
        bins = np.digitize(labels_np, edges[1:-1], right=True)
        counts = np.bincount(bins, minlength=max(bins) + 1).astype(np.float64)
        sample_weights = np.power(1.0 / np.maximum(counts[bins], 1.0), float(power))

    sample_weights = sample_weights / np.mean(sample_weights)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=n,
        replacement=True,
    )


def create_dual_dataloader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0,
    persistent_workers=False,
    prefetch_factor=2,
    weighted_sampler=False,
    sampler_bins=24,
    sampler_power=0.7,
    *,
    is_training: bool,
):
    """Create dataloader for dual-branch inputs."""
    sampler = None
    if weighted_sampler:
        sampler = _build_weighted_sampler(dataset.labels, n_bins=sampler_bins, power=sampler_power)
        shuffle = False

    data_loader_kwargs = {
        'dataset': dataset,
        'batch_size': batch_size,
        'shuffle': shuffle,
        'sampler': sampler,
        'num_workers': int(num_workers),
        'collate_fn': collate_dual,
        'pin_memory': True,
        'drop_last': bool(is_training),
    }
    if int(num_workers) > 0:
        data_loader_kwargs['persistent_workers'] = bool(persistent_workers)
        data_loader_kwargs['prefetch_factor'] = int(prefetch_factor)

    return DataLoader(**data_loader_kwargs)
