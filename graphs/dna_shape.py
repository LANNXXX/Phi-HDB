# -*- coding: utf-8 -*-
"""DNAshape 特征提取模块 — 通过 rpy2 调用 R/DNAshapeR"""

import os
import logging
import numpy as np
import tempfile
from typing import List, Dict

logger = logging.getLogger("promoter.dna_shape")
_R_STATUS_LOGGED = False
_EXTRACTOR = None


class DNAShapeExtractor:
    """
    DNAshape特征提取器
    使用DNAshapeR包提取MGW、ProT、HelT、Roll四种特征
    """
    
    def __init__(self):
        """初始化DNAshapeR环境"""
        import rpy2.robjects as robjects
        from rpy2.robjects.packages import importr
        from rpy2.rinterface_lib import callbacks as r_callbacks

        r_callbacks.consolewrite_print = lambda x: logger.debug("R: %s", x.strip()) if x.strip() else None
        r_callbacks.consolewrite_warnerror = lambda x: logger.warning("R warning/error: %s", x.strip())
        self.robjects = robjects
        self.base = importr('base')
        self.dnashaper = importr('DNAshapeR')
        self.biostrings = importr('Biostrings')
        global _R_STATUS_LOGGED
        if not _R_STATUS_LOGGED:
            logger.info("R is available and ready")
            _R_STATUS_LOGGED = True
    
    def extract_features(self, sequences: List[str], shape_types: List[str] = None) -> Dict[str, np.ndarray]:
        """
        提取DNA序列的shape特征
        
        Args:
            sequences: DNA序列列表
            shape_types: 要提取的特征类型列表，默认为['MGW', 'ProT', 'HelT', 'Roll']
        
        Returns:
            字典，key为特征类型，value为numpy数组
            数组格式: (n_sequences, feature_len)
            - n_sequences: 序列数量
            - feature_len: 特征长度（MGW为N-4，ProT/HelT/Roll为N-1）
        """
        if shape_types is None:
            shape_types = ['MGW', 'ProT', 'HelT', 'Roll']
        
        # 创建临时FASTA文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.fa', delete=False) as f:
            temp_fasta = f.name
            for i, seq in enumerate(sequences):
                f.write(f">seq_{i}\n{seq}\n")
        
        try:
            # 使用DNAshapeR预测特征
            # 将Python字符串向量转换为R字符向量
            r_shape_types = self.robjects.StrVector(shape_types)
            
            # 调用getShape函数
            shape_results = self.dnashaper.getShape(temp_fasta, shapeType=r_shape_types)
            
            # 提取结果并转换为numpy数组
            features = {}
            for shape_type in shape_types:
                # 从R列表中提取特定的shape类型
                r_matrix = shape_results.rx2(shape_type)
                
                # 转换为numpy数组
                # DNAshapeR返回的矩阵格式: (n_sequences, feature_len)
                # 每行是一个序列，每列是该序列的一个位置的特征值
                np_array = np.array(r_matrix)
                
                # 处理NA值（用0填充）
                np_array = np.nan_to_num(np_array, nan=0.0)
                
                features[shape_type] = np_array
                # 返回格式: (n_sequences, feature_len)
        finally:
            # 清理临时文件
            if os.path.exists(temp_fasta):
                os.remove(temp_fasta)
        
        return features
    
    
def dna_shape_encode(sequences: List[str]) -> np.ndarray:
    """
    将DNA序列编码为DNAshape特征矩阵
    
    Args:
        sequences: DNA序列列表
    
    Returns:
        numpy数组，形状为 (n_sequences, seq_len, 4)
        4个通道对应：MGW、ProT、HelT、Roll
        
    注意：
        DNAshapeR的不同特征有不同的有效长度：
        - MGW: seq_len - 4 (基于pentamer)
        - ProT/HelT/Roll: seq_len - 1 (基于dimer)
        此函数会自动填充到统一长度
    """
    n_sequences = len(sequences)
    seq_len = len(sequences[0]) if n_sequences > 0 else 0

    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = DNAShapeExtractor()
    extractor = _EXTRACTOR
    
    shape_types = ['MGW', 'ProT', 'HelT', 'Roll']
    
    features = extractor.extract_features(sequences, shape_types)
    
    # 填充特征到统一长度
    # 策略：在两端均匀填充（使用边界值复制）
    # DNAshapeR返回格式：(n_sequences, feature_len)
    # shape[0] 是样本数，shape[1] 是特征长度
    padded_features = {}
    for shape_type in shape_types:
        feature_array = features[shape_type]  # shape: (n_sequences, feature_len)
        feature_len = feature_array.shape[1]  # 特征长度在第1维
        
        if feature_len == seq_len:
            # 已经是完整长度，不需要填充
            padded_features[shape_type] = feature_array
        else:
            # 需要填充
            pad_total = seq_len - feature_len
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            
            # 在第1轴（特征长度轴）上填充
            padded = np.pad(
                feature_array, 
                pad_width=((0, 0), (pad_left, pad_right)),  # 在第1轴填充
                mode='edge'  # 使用边界值填充
            )
            padded_features[shape_type] = padded

    # 准备堆叠
    # 填充后格式已经是 (n_sequences, seq_len)，不需要转置
    feature_list = [padded_features[shape_type] for shape_type in shape_types]
    
    # 转换为 (n_sequences, seq_len, 4)
    stacked = np.stack(feature_list, axis=-1)
    
    # ========== 强制验证DNAshape计算结果 ==========
    for shape_type, idx in [('MGW', 0), ('ProT', 1), ('HelT', 2), ('Roll', 3)]:
        feature_array = stacked[:, :, idx]
        
        # 检查1：不能全为0
        if np.all(feature_array == 0):
            raise ValueError(
                f"CRITICAL: DNAshape {shape_type} is all ZERO. "
                f"Sequences: {len(sequences)}, Length: {len(sequences[0])}bp. "
                f"Possible causes:\n"
                f"  1) DNAshapeR not working\n"
                f"  2) Sequences too short (<50bp?)\n"
                f"  3) R environment issue"
            )
        
        # 检查2：统计量合理性（仅对批量计算打印日志）
        if shape_type in ['HelT', 'MGW'] and len(sequences) > 10:  # 只对批量计算打印
            mean_val = np.mean(feature_array)
            std_val = np.std(feature_array)
            
            if shape_type == 'HelT' and (abs(mean_val) > 200 or std_val < 0.1):
                raise ValueError(f"DNAshape HelT unrealistic: mean={mean_val:.2f}, std={std_val:.2f}")
            
            if shape_type == 'MGW' and (mean_val < 0 or mean_val > 30 or std_val < 0.1):
                raise ValueError(f"DNAshape MGW unrealistic: mean={mean_val:.2f}, std={std_val:.2f}")
            
            logger.info(f"DNAshape {shape_type} validated: mean={mean_val:.2f}, std={std_val:.2f}")
    
    # 只对批量计算打印总结
    if len(sequences) > 10:
        logger.info(f"All DNAshape features validated for {len(sequences)} sequences")
    # ============================================
    
    return stacked.astype(np.float32)
