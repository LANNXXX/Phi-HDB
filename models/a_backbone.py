# -*- coding: utf-8 -*-
"""
A 分支主干: CNN + Conformer -> 256d 特征

基于 0_A_branch/project_0/model/test_4.py (多尺度 Stem + Conformer)
改造: 移除原始回归头，输出 feat_dim 维特征
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def forward(self, x):
        a, b = torch.chunk(x, 2, dim=-1)
        return a * F.silu(b)


class FeedForwardSwiGLU(nn.Module):
    def __init__(self, embed_dim, mult=4, dropout=0.1):
        super().__init__()
        hidden = int(embed_dim * mult)
        self.norm = RMSNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden * 2)
        self.act = SwiGLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, embed_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x.transpose(1, 2)


class RelPosMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, max_rel=150, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.drop = nn.Dropout(dropout)
        self.max_rel = max_rel
        self.rel_bias = nn.Parameter(torch.zeros(2 * max_rel + 1, num_heads))
        self._cached_rel_idx: torch.Tensor | None = None
        self._cached_seq_len: int = -1

    def _relative_bias(self, seq_len, device):
        if (
            seq_len != self._cached_seq_len
            or self._cached_rel_idx is None
            or self._cached_rel_idx.device != device
        ):
            pos = torch.arange(seq_len, device=device)
            rel = pos[:, None] - pos[None, :]
            self._cached_rel_idx = rel.clamp(-self.max_rel, self.max_rel) + self.max_rel
            self._cached_seq_len = seq_len
        bias = self.rel_bias[self._cached_rel_idx]
        return bias.permute(2, 0, 1).unsqueeze(0)

    def forward(self, x):
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn + self._relative_bias(seq_len, x.device)
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.embed_dim)
        out = self.out_proj(out)
        out = self.drop(out)
        return out


class ConformerRelPosLayer(nn.Module):
    def __init__(self, embed_dim, ff_mult=4, kernel_size=15, rate=0.1,
                 num_heads=6, max_rel=150):
        super().__init__()
        self.ff1 = FeedForwardSwiGLU(embed_dim, mult=ff_mult, dropout=rate)
        self.norm_conv = RMSNorm(embed_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=kernel_size,
                      groups=embed_dim, padding="same", bias=False),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=1, bias=True),
            nn.SiLU(),
            nn.Dropout(rate),
        )
        self.norm_attn = RMSNorm(embed_dim)
        self.attn = RelPosMultiHeadAttention(
            embed_dim, num_heads=num_heads, max_rel=max_rel, dropout=rate
        )
        self.ff2 = FeedForwardSwiGLU(embed_dim, mult=ff_mult, dropout=rate)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x_conv = self.norm_conv(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.conv(x_conv)
        x_attn = self.norm_attn(x.transpose(1, 2))
        x = x + self.attn(x_attn).transpose(1, 2)
        x = x + 0.5 * self.ff2(x)
        return x


class UnlockDNACoreBlock(nn.Module):
    def __init__(self, in_channels, out_channels, seqsize=150,
                 n_blocks=4, kernel_size=15, rate=0.1, num_heads=6):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConformerRelPosLayer(
                embed_dim=in_channels,
                kernel_size=kernel_size,
                rate=rate,
                num_heads=num_heads,
                max_rel=max(1, seqsize - 1),
            )
            for _ in range(n_blocks)
        ])
        self.pos_embedding = nn.Embedding(seqsize, out_channels)
        self.pos_drop = nn.Dropout(rate)

    def forward(self, x):
        x = x.transpose(1, 2)
        batch_size, seq_len, _ = x.shape
        pos = torch.arange(start=0, end=seq_len, step=1, device=x.device)
        pos = pos.unsqueeze(0).expand(batch_size, seq_len)
        pos_emb = self.pos_embedding(pos)
        x = self.pos_drop(x + pos_emb)
        x = x.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return x


class MultiScaleStem(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=(7, 13),
                 dropout=0.1):
        super().__init__()
        assert out_channels % len(kernel_sizes) == 0
        each_out = out_channels // len(kernel_sizes)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, each_out, k, padding="same", bias=False)
            for k in kernel_sizes
        ])
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(each_out, momentum=0.1) for _ in kernel_sizes
        ])
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(out_channels, out_channels, kernel_size=1,
                              padding="same", bias=False)
        self.proj_bn = nn.BatchNorm1d(out_channels, momentum=0.1)

    def forward(self, x):
        outs = []
        for conv, bn in zip(self.convs, self.bns):
            o = self.act(bn(conv(x)))
            outs.append(self.drop(o))
        x = torch.cat(outs, dim=1)
        x = self.act(self.proj_bn(self.proj(x)))
        return x


class ABackbone(nn.Module):
    """
    A 分支主干: MultiScaleStem + Conformer -> out_dim 维特征

    输入: (B, L, 4) one-hot 编码
    输出: (B, out_dim) 特征向量
    """

    def __init__(self, seq_len=150, embed_dim=192, num_heads=6,
                 n_blocks=4, kernel_size=15, out_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.out_dim = out_dim

        # MultiScale Stem: (B, 4, L) -> (B, embed_dim, L)
        self.stem = MultiScaleStem(4, embed_dim, kernel_sizes=(7, 13),
                                   dropout=0.1)

        # Conformer Core: (B, embed_dim, L) -> (B, embed_dim, L)
        self.core = UnlockDNACoreBlock(
            in_channels=embed_dim,
            out_channels=embed_dim,
            seqsize=seq_len,
            n_blocks=n_blocks,
            kernel_size=kernel_size,
            rate=0.1,
            num_heads=num_heads,
        )

        # 特征投影: embed_dim -> out_dim
        self.pool = nn.AdaptiveAvgPool1d(1)   # (B, embed_dim, 1)
        self.proj_linear = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, onehot):
        """
        Args:
            onehot: (B, L, 4) one-hot 编码

        Returns:
            feat: (B, out_dim) 特征向量
        """
        # (B, L, 4) -> (B, 4, L)
        x = onehot.transpose(1, 2)

        # Stem
        x = self.stem(x)  # (B, embed_dim, L)

        # Residual + Core
        res_x = x
        x = self.core(x)  # (B, embed_dim, L)
        x = x + res_x

        # Global pooling -> feature projection
        x = self.pool(x).squeeze(-1)  # (B, embed_dim)
        feat = self.proj_linear(x)  # (B, out_dim)

        return feat
