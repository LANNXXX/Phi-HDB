# -*- coding: utf-8 -*-
"""Loss factory with composable terms."""

from __future__ import annotations

import torch
import torch.nn as nn


class PearsonLoss(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        pred_centered = pred - pred.mean()
        target_centered = target - target.mean()
        numerator = (pred_centered * target_centered).sum()
        denominator = torch.sqrt((pred_centered.pow(2)).sum() + self.eps) * torch.sqrt((target_centered.pow(2)).sum() + self.eps)
        corr = numerator / denominator
        return 1.0 - corr


class WeightedCompositeLoss(nn.Module):
    def __init__(self, terms):
        super().__init__()
        self.terms = nn.ModuleList([term['fn'] for term in terms])
        self.weights = [float(term['weight']) for term in terms]

    def forward(self, pred, target):
        loss = 0.0
        for weight, fn in zip(self.weights, self.terms):
            loss = loss + weight * fn(pred, target)
        return loss


def _single_loss(name: str, delta: float = 1.0):
    loss_name = name.lower()
    if loss_name in ('mse', 'l2'):
        return nn.MSELoss()
    if loss_name in ('huber', 'smooth_l1'):
        return nn.HuberLoss(delta=float(delta))
    if loss_name == 'pearson':
        return PearsonLoss()
    raise ValueError(f'Unknown loss: {name}')


def build_loss(loss_terms):
    terms = []
    for term in loss_terms:
        fn = _single_loss(term['name'], delta=term.get('delta', 1.0))
        terms.append({'weight': float(term['weight']), 'fn': fn})
    return WeightedCompositeLoss(terms)
