# -*- coding: utf-8 -*-
"""Dual-branch model with physics-conditioned uncertainty gating."""

from __future__ import annotations

import torch
import torch.nn as nn

from .a_backbone import ABackbone
from .b_backbone import BBackbone

# PINN head predicts ProT and Roll statistics: [prot_mean, prot_std, roll_mean, roll_std].
PINN_TARGET_DIM = 4


class _ExpertHead(nn.Module):
    def __init__(self, feat_dim: int, dropout: float):
        super().__init__()
        hidden = feat_dim // 2
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        out = self.net(x)
        pred = out[:, 0]
        log_var = torch.clamp(out[:, 1], min=-4.0, max=4.0)
        return pred, log_var


class DualBranchModel(nn.Module):
    def __init__(
        self,
        seq_len,
        gnn_in_feats,
        feat_dim=256,
        a_embed_dim=192,
        a_num_heads=6,
        a_n_blocks=4,
        a_kernel_size=15,
        b_hidden_dim=256,
        b_num_layers=5,
        b_dropout=0.15,
        fusion_dropout=0.15,
        gate_temperature=1.0,
        b_conv_norm='both',
    ):
        super().__init__()

        self.gate_temperature = float(gate_temperature)

        self.a_backbone = ABackbone(
            seq_len=seq_len,
            embed_dim=a_embed_dim,
            num_heads=a_num_heads,
            n_blocks=a_n_blocks,
            kernel_size=a_kernel_size,
            out_dim=feat_dim,
        )
        self.b_backbone = BBackbone(
            in_feats=gnn_in_feats,
            hidden_dim=b_hidden_dim,
            out_dim=feat_dim,
            num_layers=b_num_layers,
            dropout=b_dropout,
            conv_norm=b_conv_norm,
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(feat_dim * 4, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
        )

        self.pinn_heads = nn.ModuleList([
            self._make_pinn_head(feat_dim, fusion_dropout) for _ in range(3)
        ])
        self.physics_proj = nn.Sequential(
            nn.Linear(PINN_TARGET_DIM * 3, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
        )
        self.conditioned_fusion = nn.Sequential(
            nn.Linear(feat_dim * 4, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
        )

        self.a_head = _ExpertHead(feat_dim, fusion_dropout)
        self.b_head = _ExpertHead(feat_dim, fusion_dropout)
        self.f_head = _ExpertHead(feat_dim, fusion_dropout)

        self.gate_projection = nn.Linear(feat_dim * 3, 3)
        nn.init.normal_(self.gate_projection.weight, std=0.01)
        nn.init.zeros_(self.gate_projection.bias)

    @staticmethod
    def _make_pinn_head(feat_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, PINN_TARGET_DIM),
        )

    def forward(self, onehot, graph):
        a_feat = self.a_backbone(onehot)
        b_feat = self.b_backbone(graph)

        mult_ab = a_feat * b_feat
        diff_abs = (a_feat - b_feat).abs()
        fusion_in = torch.cat([a_feat, b_feat, mult_ab, diff_abs], dim=-1)
        f_feat = self.fusion_mlp(fusion_in)
        pinn_pred_a = self.pinn_heads[0](a_feat)
        pinn_pred_b = self.pinn_heads[1](b_feat)
        pinn_pred_f = self.pinn_heads[2](f_feat)

        # Use PINN descriptors as physics tokens to condition final fusion.
        physics_token = self.physics_proj(torch.cat([pinn_pred_a, pinn_pred_b, pinn_pred_f], dim=-1))
        conditioned_feat = self.conditioned_fusion(torch.cat([a_feat, b_feat, f_feat, physics_token], dim=-1))

        expert_pred_a, expert_logvar_a = self.a_head(a_feat)
        expert_pred_b, expert_logvar_b = self.b_head(b_feat)
        expert_pred_f, expert_logvar_f = self.f_head(conditioned_feat)

        gate_in = torch.cat([a_feat, b_feat, conditioned_feat], dim=-1)
        gate_logits = self.gate_projection(gate_in)
        fusion_logits = gate_logits / self.gate_temperature
        gate_weights = torch.softmax(fusion_logits, dim=-1)

        pred = (
            gate_weights[:, 0] * expert_pred_a
            + gate_weights[:, 1] * expert_pred_b
            + gate_weights[:, 2] * expert_pred_f
        )

        return {
            'pred': pred,
            'expert_pred_a': expert_pred_a,
            'expert_pred_b': expert_pred_b,
            'expert_pred_f': expert_pred_f,
            'expert_logvar_a': expert_logvar_a,
            'expert_logvar_b': expert_logvar_b,
            'expert_logvar_f': expert_logvar_f,
            'gate_weights': gate_weights,
            'pinn_pred_a': pinn_pred_a,
            'pinn_pred_b': pinn_pred_b,
            'pinn_pred_f': pinn_pred_f,
            'a_feat': a_feat,
            'b_feat': b_feat,
            'f_feat': conditioned_feat,
            'physics_token': physics_token,
        }
