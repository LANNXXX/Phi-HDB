# -*- coding: utf-8 -*-
"""
辅助函数

包含: 随机种子, 目录创建
"""

import os
import random
import numpy as np
import torch


def seed_all(seed=2023):
    """设置全局随机种子"""
    random.seed(seed)
    # NOTE: PYTHONHASHSEED only takes effect if set before the Python interpreter starts.
    # Setting it here does not change the hash seed for the current process.
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_dir(path):
    """创建目录（如果不存在）"""
    os.makedirs(path, exist_ok=True)
