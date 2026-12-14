# -*- coding: utf-8 -*-
"""
物理特征计算模块 - 融合热力学和 DNAshapeR 特征

功能:
1. 热力学特征: melting_energy (NUPACK), local_stiffness
2. DNAshapeR 特征: HelT, ProT, MGW, Roll (可选依赖)
3. k-mer 聚合: 将 per-position 特征聚合到 k-mer 节点

迁移自: 0_past_project/project_0/utils/physics_features.py
"""

from functools import lru_cache
from typing import Dict, List

import numpy as np
import threading


# ============================================================================
# NUPACK thermodynamics
# ============================================================================

_NUPACK_MODEL = None
_NUPACK_LOCK = threading.Lock()


def _get_nupack_model():
    global _NUPACK_MODEL
    if _NUPACK_MODEL is None:
        with _NUPACK_LOCK:
            if _NUPACK_MODEL is None:
                import nupack
                _NUPACK_MODEL = nupack.Model(material='dna', celsius=37)
    return _NUPACK_MODEL

STACKING_STIFFNESS = {
    # 堆积刚度参数 (无量纲)
    'AA': 0.5, 'TT': 0.5,   # A-tracts: 柔软
    'AT': 0.4, 'TA': 0.3,   # A-T: 最柔软
    'AC': 0.7, 'TG': 0.7,   # 中等
    'AG': 0.6, 'TC': 0.6,   # 中等
    'CA': 0.8, 'GT': 0.8,   # 中等偏硬
    'CC': 1.0, 'GG': 1.0,   # GC-rich: 硬
    'CG': 1.2, 'GC': 1.2,   # 最硬
    'CT': 0.6, 'GA': 0.6,   # 中等
}

# 预构建 ASCII 索引二维查找表 (128×128)，未知二聚体默认 0.6
_STIFFNESS_LUT: np.ndarray = np.full((128, 128), 0.6, dtype=np.float32)
for _d, _v in STACKING_STIFFNESS.items():
    _STIFFNESS_LUT[ord(_d[0]), ord(_d[1])] = _v
del _d, _v


# ============================================================================
# 热力学特征计算
# ============================================================================

MELTING_WINDOW_SIZE = 6
_DNA_COMPLEMENT = str.maketrans('ACGT', 'TGCA')


@lru_cache(maxsize=8192)
def _window_melting_energy(window: str) -> float:
    """Return the duplex dissociation free energy per base pair at 37 °C."""
    import nupack

    complement = window.translate(_DNA_COMPLEMENT)[::-1]
    model = _get_nupack_model()
    _, forward_energy = nupack.pfunc(strands=[window], model=model)
    _, reverse_energy = nupack.pfunc(strands=[complement], model=model)
    _, duplex_energy = nupack.pfunc(strands=[window, complement], model=model)
    return (forward_energy + reverse_energy - duplex_energy) / len(window)


def compute_melting_energy(sequence: str) -> np.ndarray:
    """Map local duplex dissociation free energies to sequence positions."""
    seq = sequence.upper()
    if not seq:
        return np.empty(0, dtype=np.float32)
    if set(seq) - set('ACGT'):
        raise ValueError('Local melting energy requires an A/C/G/T DNA sequence.')

    width = min(MELTING_WINDOW_SIZE, len(seq))
    last_start = len(seq) - width
    starts = np.clip(np.arange(len(seq)) - (width - 1) // 2, 0, last_start)
    energies = np.array([
        _window_melting_energy(seq[start:start + width])
        for start in range(last_start + 1)
    ], dtype=np.float32)
    return energies[starts]


def compute_local_stiffness(sequence: str) -> np.ndarray:
    """
    计算序列每个位置的局部刚度（基于 DNA 堆积能参数）。
    全向量化实现：ASCII 二维查找表，O(L) 无 Python 循环。
    未知二聚体取默认值 0.6（中等刚度）。
    """
    seq = sequence.upper()
    seq_len = len(seq)

    if seq_len == 0:
        return np.array([], dtype=np.float32)

    stiffness = np.zeros(seq_len, dtype=np.float32)
    if seq_len > 1:
        chars = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
        stiffness[:-1] = _STIFFNESS_LUT[chars[:-1], chars[1:]]
        stiffness[-1] = stiffness[-2]

    return stiffness


# ============================================================================
# DNAshapeR 特征计算器
# ============================================================================

class DNAShapeCalculator:
    """
    DNAshapeR 特征计算器 (可选依赖)
    
    提取 DNA 序列的三维结构特征:
    - HelT (Helix Twist): 螺旋扭转角
    - ProT (Propeller Twist): 螺旋桨扭转
    - MGW (Minor Groove Width): 小沟宽度
    - Roll: 滚动角
    
    如果 DNAshapeR 不可用，则直接报错。
    """
    
    def __init__(self):
        """初始化 DNAshapeR 计算器"""
    
    def compute_shapes(self, sequences: List[str]) -> Dict[str, np.ndarray]:
        """
        计算 DNA 序列的 shape 特征
        
        Args:
            sequences: DNA 序列列表
        
        Returns:
            字典，包含 4 种特征，每种形状为 (n_samples, seq_len)
            - HelT: (n_samples, seq_len-1) -> 填充为 (n_samples, seq_len)
            - ProT: (n_samples, seq_len-1) -> 填充为 (n_samples, seq_len)
            - MGW: (n_samples, seq_len-4) -> 填充为 (n_samples, seq_len)
            - Roll: (n_samples, seq_len-1) -> 填充为 (n_samples, seq_len)
        """
        # 导入 DNAshapeR 提取逻辑（与当前模块同级）
        from .dna_shape import dna_shape_encode
        
        # dna_shape_encode 返回 (n_samples, seq_len, 4)
        # 4 个通道对应: [MGW, ProT, HelT, Roll]
        shapes_array = dna_shape_encode(sequences)  # (n_samples, seq_len, 4)
        
        # 分离各个特征
        return {
            'MGW': shapes_array[:, :, 0],   # (n_samples, seq_len)
            'ProT': shapes_array[:, :, 1],  # (n_samples, seq_len)
            'HelT': shapes_array[:, :, 2],  # (n_samples, seq_len)
            'Roll': shapes_array[:, :, 3],  # (n_samples, seq_len)
        }
