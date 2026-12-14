# -*- coding: utf-8 -*-
"""
物理特征标准化器

设计原则:
1. 仅在训练集 fit，避免泄漏
2. 统一支持 6 个物理通道（melting_energy, local_stiffness, HelT, MGW, ProT, Roll）

注意:
    ProT 和 Roll 不再作为模型输入特征（已从节点特征中移除），但仍需参与
    归一化，因为 PINN 头的监督目标（prot/roll 统计量）在归一化空间中构建。
"""

from typing import Dict

import numpy as np


class PhysicsFeatureNormalizer:
    """物理特征标准化器。

    归一化覆盖 6 种物理特征。其中 ProT 和 Roll 仅供 PINN 目标使用，
    不作为模型输入特征。
    """

    FEATURE_ORDER = (
        'melting_energy',
        'local_stiffness',
        'HelT',
        'MGW',
        'ProT',
        'Roll',
    )

    def __init__(self):
        self.stats = {}
        self.is_fitted = False

    def fit(self, features_dict: Dict[str, np.ndarray]):
        self.stats = {}

        for name in self.FEATURE_ORDER:
            if name not in features_dict:
                raise ValueError(f"Missing feature '{name}' during normalizer fit")
            values = np.asarray(features_dict[name], dtype=np.float32)
            if values.size == 0:
                raise ValueError(f"Feature '{name}' is empty during normalizer fit")

            flat_values = values.reshape(-1)
            self.stats[name] = {
                'mean': float(np.mean(flat_values)),
                'std': float(np.std(flat_values) + 1e-8),
            }

        self.is_fitted = True

    def transform(self, features_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if not self.is_fitted:
            raise ValueError("Normalizer must be fitted before transform")

        normalized = {}
        for name in self.FEATURE_ORDER:
            if name not in features_dict:
                raise ValueError(f"Missing feature '{name}' during normalizer transform")
            values = np.asarray(features_dict[name], dtype=np.float32)
            normalized[name] = (values - self.stats[name]['mean']) / self.stats[name]['std']

        return normalized

    def get_stats_summary(self) -> str:
        if not self.is_fitted:
            return 'Normalizer not fitted'

        lines = ['Physics Feature Normalization Stats:']
        for name in self.FEATURE_ORDER:
            stat = self.stats[name]
            lines.append(
                f"  {name:20s}: mean={stat['mean']:8.4f}, std={stat['std']:8.4f}"
            )
        return '\n'.join(lines)

    def __repr__(self) -> str:
        if self.is_fitted:
            return f"PhysicsFeatureNormalizer(fitted=True, features={list(self.stats.keys())})"
        return 'PhysicsFeatureNormalizer(fitted=False)'
