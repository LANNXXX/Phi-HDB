# -*- coding: utf-8 -*-
"""Optimizer builder with lr split and decay/no-decay grouping."""

from __future__ import annotations

import logging

import torch

LOGGER = logging.getLogger(__name__)


def build_optimizer(model, cfg):
    base_lr = float(cfg.optim.lr)
    b_lr = base_lr * float(getattr(cfg.optim, 'b_lr_scale', 1.0))
    head_lr = base_lr * float(cfg.optim.head_lr_ratio)
    weight_decay = float(cfg.optim.weight_decay)

    decay_a_backbone = []
    no_decay_a_backbone = []
    decay_b_backbone = []
    no_decay_b_backbone = []
    decay_head = []
    no_decay_head = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_a_backbone = name.startswith('a_backbone.')
        is_b_backbone = name.startswith('b_backbone.')
        lname = name.lower()
        is_no_decay = param.ndim <= 1 or name.endswith('.bias') or 'norm' in lname

        if is_a_backbone and is_no_decay:
            no_decay_a_backbone.append(param)
        elif is_a_backbone:
            decay_a_backbone.append(param)
        elif is_b_backbone and is_no_decay:
            no_decay_b_backbone.append(param)
        elif is_b_backbone:
            decay_b_backbone.append(param)
        elif is_no_decay:
            no_decay_head.append(param)
        else:
            decay_head.append(param)

    params_with_name = [
        (
            'a_decay',
            {
                'params': decay_a_backbone,
                'lr': base_lr,
                'base_lr': base_lr,
                'weight_decay': weight_decay,
            },
        ),
        (
            'a_no_decay',
            {
                'params': no_decay_a_backbone,
                'lr': base_lr,
                'base_lr': base_lr,
                'weight_decay': 0.0,
            },
        ),
        (
            'b_decay',
            {
                'params': decay_b_backbone,
                'lr': b_lr,
                'base_lr': b_lr,
                'weight_decay': weight_decay,
            },
        ),
        (
            'b_no_decay',
            {
                'params': no_decay_b_backbone,
                'lr': b_lr,
                'base_lr': b_lr,
                'weight_decay': 0.0,
            },
        ),
        (
            'head_decay',
            {
                'params': decay_head,
                'lr': head_lr,
                'base_lr': head_lr,
                'weight_decay': weight_decay,
            },
        ),
        (
            'head_no_decay',
            {
                'params': no_decay_head,
                'lr': head_lr,
                'base_lr': head_lr,
                'weight_decay': 0.0,
            },
        ),
    ]
    params = [
        group
        for _, group in params_with_name
        if len(group['params']) > 0
    ]

    for group_name, group in params_with_name:
        if len(group['params']) == 0:
            continue
        n_params = sum(p.numel() for p in group['params'])
        LOGGER.info(
            'OptimizerGroup %s: tensors=%d, params=%d, lr=%.3e, wd=%.3e',
            group_name,
            len(group['params']),
            n_params,
            group['lr'],
            group['weight_decay'],
        )

    if cfg.optim.optimizer_name == 'adamw':
        return torch.optim.AdamW(
            params,
            lr=base_lr,
            betas=(float(cfg.optim.beta1), float(cfg.optim.beta2)),
            weight_decay=weight_decay,
        )

    if cfg.optim.optimizer_name == 'adam':
        return torch.optim.Adam(
            params,
            lr=base_lr,
            betas=(float(cfg.optim.beta1), float(cfg.optim.beta2)),
            weight_decay=weight_decay,
        )

    raise ValueError(f'Unsupported optimizer: {cfg.optim.optimizer_name}')
