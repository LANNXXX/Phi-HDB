# -*- coding: utf-8 -*-
"""
评估指标计算

包含: PCC, SCC, R², MAE, MSE, RMSE
"""

import logging
import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def compute_pcc(pred: np.ndarray, target: np.ndarray) -> float:
    """皮尔逊相关系数"""
    if len(pred) < 2:
        return 0.0
    pcc, _ = stats.pearsonr(pred.flatten(), target.flatten())
    if np.isnan(pcc):
        logger.warning("PCC is NaN (pred or target may be constant), returning 0.0")
        return 0.0
    return float(pcc)


def compute_scc(pred: np.ndarray, target: np.ndarray) -> float:
    """斯皮尔曼相关系数"""
    if len(pred) < 2:
        return 0.0
    scc, _ = stats.spearmanr(pred.flatten(), target.flatten())
    if np.isnan(scc):
        logger.warning("SCC is NaN (pred or target may be constant), returning 0.0")
        return 0.0
    return float(scc)


def compute_r2(pred: np.ndarray, target: np.ndarray) -> float:
    """R² 决定系数"""
    if len(pred) < 2:
        return 0.0
    ss_res = np.sum((target - pred) ** 2)
    ss_tot = np.sum((target - target.mean()) ** 2)
    if ss_tot == 0:
        logger.warning("R2 ss_tot is zero (constant target), returning 0.0")
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """平均绝对误差"""
    return float(np.mean(np.abs(pred - target)))


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """计算所有评估指标"""
    pred = np.array(pred).flatten()
    target = np.array(target).flatten()
    return {
        'pcc': compute_pcc(pred, target),
        'scc': compute_scc(pred, target),
        'r2': compute_r2(pred, target),
        'mae': compute_mae(pred, target),
    }
