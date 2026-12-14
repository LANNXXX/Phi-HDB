# -*- coding: utf-8 -*-
"""B branch backbone with multiscale node-type modeling and stable readout."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv


class BBackbone(nn.Module):
    def __init__(
        self,
        in_feats=264,
        hidden_dim=256,
        out_dim=256,
        num_layers=5,
        dropout=0.15,
        conv_norm='both',
    ):
        super().__init__()

        self.in_feats = int(in_feats)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.num_layers = int(num_layers)

        self.node_type_embedding = nn.Embedding(2, 16)
        self.input_proj = nn.Sequential(
            nn.Linear(self.in_feats + 16, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(self.num_layers):
            self.convs.append(
                GraphConv(
                    self.hidden_dim,
                    self.hidden_dim,
                    norm=conv_norm,
                    weight=True,
                    bias=True,
                    allow_zero_in_degree=True,
                )
            )
            self.norms.append(nn.LayerNorm(self.hidden_dim))

        self.attn_fc = nn.Linear(self.hidden_dim, 1)
        self.readout_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 4, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def _get_batch_ids(self, g, device):
        batch_num_nodes = g.batch_num_nodes().to(device=device, dtype=torch.long)
        return torch.repeat_interleave(
            torch.arange(batch_num_nodes.numel(), device=device, dtype=torch.long),
            batch_num_nodes,
        )

    def _masked_mean(self, x, mask, batch_ids, n_graphs):
        masked = x * mask.unsqueeze(-1).to(x.dtype)
        sum_tensor = torch.zeros(n_graphs, x.shape[1], device=x.device, dtype=x.dtype)
        sum_tensor.index_add_(0, batch_ids, masked)

        counts = torch.zeros(n_graphs, device=x.device, dtype=x.dtype)
        counts.index_add_(0, batch_ids, mask.to(x.dtype))
        counts = counts.clamp_min(1.0).unsqueeze(-1)
        return sum_tensor / counts

    def _masked_max(self, x, mask, batch_ids, n_graphs):
        neg_inf = torch.finfo(x.dtype).min
        masked_x = x.masked_fill(~mask.unsqueeze(-1), neg_inf)
        max_tensor = torch.full((n_graphs, x.shape[1]), neg_inf, device=x.device, dtype=x.dtype)
        scatter_index = batch_ids.unsqueeze(-1).expand(-1, x.shape[1])
        max_tensor.scatter_reduce_(0, scatter_index, masked_x, reduce='amax', include_self=True)

        valid_counts = torch.zeros(n_graphs, device=x.device, dtype=x.dtype)
        valid_counts.index_add_(0, batch_ids, mask.to(x.dtype))
        max_tensor = max_tensor.masked_fill(valid_counts.eq(0).unsqueeze(-1), 0.0)
        return max_tensor

    def _masked_attn(self, x, mask, batch_ids, n_graphs):
        scores = self.attn_fc(x).squeeze(-1).masked_fill(~mask, float('-inf'))

        max_scores = torch.full((n_graphs,), float('-inf'), device=x.device, dtype=scores.dtype)
        max_scores.scatter_reduce_(0, batch_ids, scores, reduce='amax', include_self=True)
        # 对全无效 graph 防止 -inf - (-inf) = nan
        max_scores = max_scores.masked_fill(max_scores.isinf(), 0.0)

        exp_scores = torch.exp(scores - max_scores[batch_ids]).masked_fill(~mask, 0.0)

        denom = torch.zeros(n_graphs, device=x.device, dtype=scores.dtype)
        denom.index_add_(0, batch_ids, exp_scores)
        weights = exp_scores / denom[batch_ids].clamp_min(1e-12)

        out = torch.zeros(n_graphs, x.shape[1], device=x.device, dtype=x.dtype)
        out.index_add_(0, batch_ids, weights.unsqueeze(-1) * x)
        return out

    def forward(self, g):
        x = g.ndata['attr']
        if 'node_type' not in g.ndata:
            raise ValueError("graph.ndata['node_type'] is required")
        seq_mask = g.ndata['node_type'].to(device=x.device, dtype=torch.long, non_blocking=True).eq(0)

        type_ids = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        type_ids[~seq_mask] = 1
        type_embed = self.node_type_embedding(type_ids)

        h = self.input_proj(torch.cat([x, type_embed], dim=-1))

        edge_weight = g.edata['weight'] if 'weight' in g.edata else None

        for conv, norm in zip(self.convs, self.norms):
            h_in = h
            h = conv(g, h, edge_weight=edge_weight)
            h = norm(h)
            h = F.gelu(h)
            h = self.dropout(h + h_in)

        batch_num_nodes = g.batch_num_nodes().to(device=h.device, dtype=torch.long)
        n_graphs = int(batch_num_nodes.numel())
        batch_ids = self._get_batch_ids(g, h.device)

        phys_mask = ~seq_mask

        seq_mean = self._masked_mean(h, seq_mask, batch_ids, n_graphs)
        seq_max = self._masked_max(h, seq_mask, batch_ids, n_graphs)
        seq_attn = self._masked_attn(h, seq_mask, batch_ids, n_graphs)

        if phys_mask.any():
            phys_mean = self._masked_mean(h, phys_mask, batch_ids, n_graphs)
        else:
            phys_mean = seq_mean

        hg = torch.cat([seq_mean, seq_max, phys_mean, seq_attn], dim=-1)
        return self.readout_proj(hg)
