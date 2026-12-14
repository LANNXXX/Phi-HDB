# -*- coding: utf-8 -*-
"""Learning rate schedulers."""

from __future__ import annotations

import math


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer,
        base_lr: float,
        min_lr: float,
        warmup_steps: int,
        total_steps: int,
        cosine_power: float = 1.0,
        decay_end_ratio: float = 1.0,
    ):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(max(0, warmup_steps))
        self.total_steps = int(max(1, total_steps))
        self.cosine_power = float(cosine_power)
        self.decay_end_ratio = float(decay_end_ratio)
        if not (0.0 < self.decay_end_ratio <= 1.0):
            raise ValueError('decay_end_ratio must be in (0, 1]')
        self.step_idx = 0

    def _scale(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return (step + 1) / float(self.warmup_steps)

        if self.total_steps <= self.warmup_steps:
            return 1.0

        decay_steps = max(1, int((self.total_steps - self.warmup_steps) * self.decay_end_ratio))
        decay_end_step = self.warmup_steps + decay_steps
        if step >= decay_end_step:
            return self.min_lr / self.base_lr

        progress = (step - self.warmup_steps) / float(decay_steps)
        progress = min(max(progress, 0.0), 1.0)
        progress = progress ** self.cosine_power
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = self.min_lr + (self.base_lr - self.min_lr) * cosine
        return lr / self.base_lr

    def step(self):
        scale = self._scale(self.step_idx)
        for group in self.optimizer.param_groups:
            base = group.get('base_lr', self.base_lr)
            min_lr_group = self.min_lr
            if self.base_lr > 0.0:
                min_lr_group = self.min_lr * (base / self.base_lr)
            group['lr'] = max(min_lr_group, base * scale)
        self.step_idx += 1

    def get_lrs(self):
        return [float(g['lr']) for g in self.optimizer.param_groups]
