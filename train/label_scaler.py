# -*- coding: utf-8 -*-
"""Label scaler supporting zscore and robust modes."""

from __future__ import annotations

import numpy as np


class LabelScaler:
    def __init__(self, mode: str = 'zscore'):
        self.mode = str(mode)
        self.center_ = None
        self.scale_ = None

    def fit(self, labels):
        labels = np.asarray(labels, dtype=np.float32)
        if self.mode == 'zscore':
            self.center_ = float(np.mean(labels))
            self.scale_ = float(np.std(labels))
        elif self.mode == 'robust':
            self.center_ = float(np.median(labels))
            q75, q25 = np.percentile(labels, [75, 25])
            self.scale_ = float(q75 - q25)
        else:
            raise ValueError(f'Unknown label scaler mode: {self.mode}')

        if self.scale_ < 1e-8:
            self.scale_ = 1.0
        return self

    def transform(self, labels):
        labels = np.asarray(labels, dtype=np.float32)
        return (labels - self.center_) / self.scale_

    def fit_transform(self, labels):
        return self.fit(labels).transform(labels)

    def inverse_transform(self, scaled):
        scaled = np.asarray(scaled, dtype=np.float32)
        return scaled * self.scale_ + self.center_

    def to_dict(self):
        return {'mode': self.mode, 'center': self.center_, 'scale': self.scale_}
