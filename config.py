# -*- coding: utf-8 -*-
"""Unified configuration for A+B dual-branch training."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class DataConfig:
    seed: int = 2023
    info: str = '2023'
    data_path: str = 'MBRS-core.csv'
    fold: int = 5
    val_ratio: float = 0.10
    log_expression: bool = True
    log_epsilon: float = 1e-12
    clip_label_percentile: Optional[float] = None
    use_weighted_sampler: bool = False
    sampler_bins: int = 24
    sampler_power: float = 0.7
    num_workers: int = 0
    persistent_workers: bool = False
    prefetch_factor: int = 2
    graph_build_workers: int = 1
    prebuild_graphs: bool = True


@dataclass
class CVConfig:
    strategy: str = 'reg_stratified'
    n_bins: int = 30


@dataclass
class TrainConfig:
    batch_size: int = 64
    num_epoch: int = 240
    patience: int = 28
    min_epochs_before_stop: int = 1
    eval_start_epoch: int = 1
    grad_clip: float = 1.0
    val_r2_ema_alpha: float = 0.60
    early_stop_min_delta: float = 1e-4
    innov_log_interval: int = 1
    device: str = 'cuda:0'


@dataclass
class OptimConfig:
    optimizer_name: str = 'adamw'
    lr: float = 3e-4
    min_lr: float = 0.0
    min_lr_ratio: float = 0.02
    weight_decay: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    warmup_ratio: float = 0.06
    head_lr_ratio: float = 1.2
    b_lr_scale: float = 1.0
    cosine_power: float = 1.0
    decay_end_ratio: float = 0.75


@dataclass
class LossConfig:
    main_huber_weight: float = 0.60
    main_pearson_weight: float = 0.25
    main_mse_weight: float = 0.15
    main_huber_delta: float = 1.0
    expert_nll_weight: float = 0.10
    pinn_weight: float = 0.08
    hsic_weight: float = 0.02
    gate_balance_weight: float = 0.005
    aux_head_a_weight: float = 0.0
    aux_head_b_weight: float = 0.0
    aux_head_f_weight: float = 0.0
    logvar_reg_weight: float = 0.0
    nll_decay_start: float = 0.45
    nll_final_ratio: float = 0.35
    pinn_ramp_end: float = 0.20
    hsic_ramp_start: float = 0.10
    hsic_ramp_end: float = 0.45
    gate_decay_start: float = 0.55
    gate_final_ratio: float = 0.30


@dataclass
class EMAConfig:
    enabled: bool = True
    decay: float = 0.999


@dataclass
class ModelConfig:
    feat_dim: int = 256
    a_embed_dim: int = 192
    a_num_heads: int = 6
    a_n_blocks: int = 4
    a_kernel_size: int = 15
    b_hidden_dim: int = 256
    b_num_layers: int = 5
    b_conv_norm: str = 'none'  # 边权已做对称归一化。
    b_dropout: float = 0.15
    fusion_dropout: float = 0.15
    gate_temperature: float = 1.0


@dataclass
class GraphConfig:
    kmer_size: int = 6
    embed_dim: int = 128
    cooccur_window: int = 3
    use_dnashape: bool = True
    use_multiscale: bool = True
    full_kmer_vocab: bool = True
    log_oov_stats: bool = True


@dataclass
class RuntimeConfig:
    model_name: str = 'DualBranch_AB'
    preset: str = 'auto'
    save_tag: str = ''


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    target_scaler: str = 'zscore'

    @property
    def dataset_name(self) -> str:
        return os.path.splitext(os.path.basename(self.data.data_path))[0]

    def infer_preset(self) -> str:
        if self.runtime.preset != 'auto':
            return self.runtime.preset
        name = self.dataset_name.lower()
        if 'mbrs-core' in name:
            return 'MBRS-core'
        if 'trc' in name:
            return 'trc-variant'
        if 'cape_ecoli' in name:
            return 'cape_ecoli'
        if 'promodgde_ecoli_exp' in name:
            return 'promodgde_ecoli_exp'
        import logging
        logging.getLogger('config').warning(
            "No matching preset for dataset '%s', falling back to 'MBRS-core'", self.dataset_name
        )
        return 'MBRS-core'

    def model_sub_dir(self) -> str:
        base = (
            f"{self.runtime.model_name}_lr{self.optim.lr}_bs{self.train.batch_size}_"
            f"huber_pearson_mse_nll_pinn_hsic_{self.optim.optimizer_name}"
        )
        tag = self.runtime.save_tag.strip()
        return f"{base}_{tag}" if tag else base

    def model_dir(self) -> str:
        return os.path.join(BASE_DIR, 'result', self.dataset_name, self.model_sub_dir())

    def save_root(self) -> str:
        return os.path.join(self.model_dir(), 'save')

    def output_root(self) -> str:
        return os.path.join(self.model_dir(), 'output')

    def log_path(self) -> str:
        return os.path.join(self.save_root(), f'log_{self.data.info}.txt')

    def config_snapshot_path(self) -> str:
        return os.path.join(self.save_root(), 'config_snapshot.json')

    def to_snapshot_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload['derived'] = {
            'dataset_name': self.dataset_name,
            'preset': self.infer_preset(),
            'model_sub_dir': self.model_sub_dir(),
            'model_dir': self.model_dir(),
            'save_root': self.save_root(),
            'output_root': self.output_root(),
            'log_path': self.log_path(),
        }
        return payload


PRESET_OVERRIDES: Dict[str, Dict[str, Any]] = {
    'MBRS-core': {
        'train': {
            # bs 32→64: 减半 batches/epoch，约 2× 提速；lr 用 sqrt 规则同步上调
            'batch_size': 64,
            'num_epoch': 50,
            'patience': 10,
            'min_epochs_before_stop': 5,
            'eval_start_epoch': 2,
        },
        'optim': {
            # lr: 2.6e-4 × sqrt(2) ≈ 3.68e-4，取 3.6e-4 保守一档
            'lr': 3.6e-4,
            'warmup_ratio': 0.08,
            'weight_decay': 8e-4,
            'min_lr_ratio': 0.02,
            'head_lr_ratio': 1.12,
            'b_lr_scale': 0.95,
            'cosine_power': 0.9,
            'decay_end_ratio': 0.55,
        },
        'model': {
            'gate_temperature': 0.62,
        },
        'ema': {
            'enabled': True,
            'decay': 0.999,
        },
        'loss': {
            'main_huber_weight': 0.52,
            'main_pearson_weight': 0.22,
            'main_mse_weight': 0.26,
            'expert_nll_weight': 0.07,
            'pinn_weight': 0.07,
            'hsic_weight': 0.030,
            'gate_balance_weight': 0.0008,
            'aux_head_a_weight': 0.12,
            'aux_head_b_weight': 0.20,
            'aux_head_f_weight': 0.12,
            'logvar_reg_weight': 0.0025,
            'nll_decay_start': 0.15,
            'nll_final_ratio': 0.25,
            'pinn_ramp_end': 0.12,
            'hsic_ramp_start': 0.10,
            'hsic_ramp_end': 0.35,
            'gate_decay_start': 0.35,
            'gate_final_ratio': 0.20,
        },
        'cv': {
            'strategy': 'reg_stratified',
            'n_bins': 40,
        },
        'data': {
            'graph_build_workers': 4,
            'num_workers': 4,
            'persistent_workers': True,
        },
        'target_scaler': 'zscore',
    },
    'trc-variant': {
        'train': {
            'batch_size': 32,
            'num_epoch': 100,
            'patience': 24,
            'min_epochs_before_stop': 16,
            'eval_start_epoch': 2,
            'val_r2_ema_alpha': 0.90,
        },
        'optim': {
            'lr': 0.00018,
            'warmup_ratio': 0.05,
            'weight_decay': 1e-3,
            'min_lr_ratio': 0.02,
            'head_lr_ratio': 1.10,
            'b_lr_scale': 1.05,
            'cosine_power': 0.9,
            'decay_end_ratio': 0.85,
        },
        'model': {
            'gate_temperature': 0.65,
        },
        'ema': {
            'enabled': True,
            'decay': 0.999,
        },
        'loss': {
            'main_huber_weight': 0.1,
            'main_pearson_weight': 0.05,
            'main_mse_weight': 0.85,
            'expert_nll_weight': 0.04,
            'pinn_weight': 0.01,
            'hsic_weight': 0.01,
            'gate_balance_weight': 0.0002,
            'aux_head_a_weight': 0.04,
            'aux_head_b_weight': 0.04,
            'aux_head_f_weight': 0.08,
            'logvar_reg_weight': 0.0012,
            'nll_decay_start': 0.55,
            'nll_final_ratio': 0.60,
            'pinn_ramp_end': 0.22,
            'hsic_ramp_start': 0.16,
            'hsic_ramp_end': 0.42,
            'gate_decay_start': 0.60,
            'gate_final_ratio': 0.45,
        },
        'cv': {
            'strategy': 'reg_stratified',
            'n_bins': 25,
        },
        'data': {
            'graph_build_workers': 2,
            'num_workers': 2,
            'persistent_workers': True,
        },
        'target_scaler': 'zscore',
    },
    'cape_ecoli': {
        'train': {
            'batch_size': 96,
            'num_epoch': 160,
            # v7: patience 30→20; best epoch 在 17 左右, 原 patience=30 导致白训 32 epoch
            'patience': 20,
            'min_epochs_before_stop': 20,
            'eval_start_epoch': 2,
            # v7: grad_clip 1.0→0.5; 更严格梯度裁剪, 抑制 B 分支不稳定梯度
            'grad_clip': 0.5,
        },
        'optim': {
            'lr': 2.5e-4,
            'warmup_ratio': 0.05,
            # v7: weight_decay 1e-3→2e-3; 全局正则化增强, 缓解过拟合
            'weight_decay': 2e-3,
            'min_lr_ratio': 0.02,
            'head_lr_ratio': 1.10,
            'b_lr_scale': 1.0,
            'cosine_power': 0.9,
            'decay_end_ratio': 0.82,
        },
        'model': {
            'a_n_blocks': 4,
            # v7: b_num_layers 4→3; 50bp 小图(95nodes) 4 层 GCN 过深, 减层防过拟合
            'b_num_layers': 3,
            # v7: b_dropout 0.22→0.30; B 分支更强正则化
            'b_dropout': 0.30,
            # v7: fusion_dropout 0.20→0.25; 融合层正则化增强
            'fusion_dropout': 0.25,
            # v7: gate_temperature 0.80→1.5; 大幅软化 gate 分布, 防止 collapse
            # 日志证据: temp=0.8 时 gate entropy 从 0.992 降至 0.941, F expert 权重涨至 0.493
            'gate_temperature': 1.5,
        },
        'ema': {
            'enabled': True,
            'decay': 0.999,
        },
        'loss': {
            'main_huber_weight': 0.52,
            'main_pearson_weight': 0.24,
            'main_mse_weight': 0.24,
            'expert_nll_weight': 0.06,
            # v7: pinn_weight 0.08→0.04; 50bp 短序列 prot_std/roll_std R2 极负, 降低 PINN 噪声
            'pinn_weight': 0.04,
            'hsic_weight': 0.022,
            # v7: gate_balance_weight 0.0008→0.005; 6× 增强 gate 均衡约束, 防止 collapse
            'gate_balance_weight': 0.005,
            'aux_head_a_weight': 0.10,
            # v7: aux_head_b_weight 0.18→0.08; B head 在 50bp 上无效, 弱化其辅助梯度
            'aux_head_b_weight': 0.08,
            'aux_head_f_weight': 0.14,
            # v7: logvar_reg_weight 0.003→0.008; 约束 expert logvar 发散(日志从 0.02 涨至 0.27)
            'logvar_reg_weight': 0.008,
            'nll_decay_start': 0.30,
            'nll_final_ratio': 0.20,
            'pinn_ramp_end': 0.18,
            'hsic_ramp_start': 0.20,
            'hsic_ramp_end': 0.55,
            # v7: gate_decay_start 0.35→0.70; gate balance 约束维持更久
            'gate_decay_start': 0.70,
            # v7: gate_final_ratio 0.20→0.50; 后期仍保留较强 gate 约束
            'gate_final_ratio': 0.50,
        },
        'data': {
            'use_weighted_sampler': False,
            # v7: clip_label_percentile None→99.5; 减少极端离群值对梯度的干扰
            'clip_label_percentile': 99.5,
            'graph_build_workers': 6,
            'num_workers': 4,
            'persistent_workers': True,
        },
        'cv': {
            'strategy': 'reg_stratified',
            'n_bins': 30,
        },
        'target_scaler': 'zscore',
    },
    'promodgde_ecoli_exp': {
        'train': {
            'batch_size': 96,
            'num_epoch': 160,
            'patience': 30,
            'min_epochs_before_stop': 20,
            'eval_start_epoch': 2,
        },
        'optim': {
            'lr': 2.5e-4,
            'warmup_ratio': 0.05,
            'weight_decay': 1e-3,
            'min_lr_ratio': 0.02,
            'head_lr_ratio': 1.10,
            'b_lr_scale': 1.0,
            'cosine_power': 0.9,
            'decay_end_ratio': 0.82,
        },
        'model': {
            'a_n_blocks': 4,
            'b_num_layers': 4,
            'b_dropout': 0.22,
            'fusion_dropout': 0.20,
            'gate_temperature': 0.80,
        },
        'ema': {
            'enabled': True,
            'decay': 0.999,
        },
        'loss': {
            'main_huber_weight': 0.52,
            'main_pearson_weight': 0.24,
            'main_mse_weight': 0.24,
            'expert_nll_weight': 0.06,
            'pinn_weight': 0.08,
            'hsic_weight': 0.022,
            'gate_balance_weight': 0.0008,
            'aux_head_a_weight': 0.10,
            'aux_head_b_weight': 0.18,
            'aux_head_f_weight': 0.14,
            'logvar_reg_weight': 0.0030,
            'nll_decay_start': 0.30,
            'nll_final_ratio': 0.20,
            'pinn_ramp_end': 0.18,
            'hsic_ramp_start': 0.20,
            'hsic_ramp_end': 0.55,
            'gate_decay_start': 0.35,
            'gate_final_ratio': 0.20,
        },
        'data': {
            'log_expression': False,
            'use_weighted_sampler': False,
            'clip_label_percentile': None,
            'graph_build_workers': 6,
            'num_workers': 4,
            'persistent_workers': True,
        },
        'cv': {
            'strategy': 'reg_stratified',
            'n_bins': 30,
        },
        'target_scaler': 'zscore',
    },
}


def _apply_overrides(cfg_obj: Any, updates: Dict[str, Any]) -> None:
    for key, value in updates.items():
        current = getattr(cfg_obj, key)
        if hasattr(current, '__dataclass_fields__') and isinstance(value, dict):
            _apply_overrides(current, value)
        else:
            setattr(cfg_obj, key, value)


def _resolve_optimizer_min_lr(cfg: AppConfig) -> None:
    if cfg.optim.min_lr <= 0.0:
        cfg.optim.min_lr = float(cfg.optim.lr) * float(cfg.optim.min_lr_ratio)


def _validate_config(cfg: AppConfig) -> None:
    if cfg.loss.pinn_weight <= 0.0:
        raise ValueError('pinn_weight must be > 0')
    if cfg.loss.hsic_weight <= 0.0:
        raise ValueError('hsic_weight must be > 0')
    if cfg.loss.logvar_reg_weight < 0.0:
        raise ValueError('logvar_reg_weight must be >= 0')
    if not (0.0 < cfg.optim.decay_end_ratio <= 1.0):
        raise ValueError('decay_end_ratio must be in (0, 1]')
    if cfg.data.graph_build_workers < 1:
        raise ValueError('graph_build_workers must be >= 1')
    if cfg.train.min_epochs_before_stop < 1:
        raise ValueError('min_epochs_before_stop must be >= 1')
    if cfg.train.eval_start_epoch < 1:
        raise ValueError('eval_start_epoch must be >= 1')
    if not (0.0 < cfg.train.val_r2_ema_alpha <= 1.0):
        raise ValueError('val_r2_ema_alpha must be in (0, 1]')
    if cfg.train.early_stop_min_delta < 0.0:
        raise ValueError('early_stop_min_delta must be >= 0')


def build_config(
    data_path: Optional[str] = None,
    preset: Optional[str] = None,
    save_tag: Optional[str] = None,
    seed: Optional[int] = None,
    lr: Optional[float] = None,
    batch_size: Optional[int] = None,
    num_epoch: Optional[int] = None,
    device: Optional[str] = None,
    min_lr: Optional[float] = None,
    warmup_ratio: Optional[float] = None,
    b_lr_scale: Optional[float] = None,
    ema_decay: Optional[float] = None,
    cv_strategy: Optional[str] = None,
    target_scaler: Optional[str] = None,
    use_weighted_sampler: Optional[bool] = None,
    sampler_bins: Optional[int] = None,
    sampler_power: Optional[float] = None,
    num_workers: Optional[int] = None,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    graph_build_workers: Optional[int] = None,
    min_epochs_before_stop: Optional[int] = None,
    eval_start_epoch: Optional[int] = None,
    main_huber_weight: Optional[float] = None,
    main_pearson_weight: Optional[float] = None,
    main_mse_weight: Optional[float] = None,
    expert_nll_weight: Optional[float] = None,
    pinn_weight: Optional[float] = None,
    hsic_weight: Optional[float] = None,
    gate_balance_weight: Optional[float] = None,
    aux_head_a_weight: Optional[float] = None,
    aux_head_b_weight: Optional[float] = None,
    aux_head_f_weight: Optional[float] = None,
    logvar_reg_weight: Optional[float] = None,
    val_r2_ema_alpha: Optional[float] = None,
    early_stop_min_delta: Optional[float] = None,
    innov_log_interval: Optional[int] = None,
) -> AppConfig:
    cfg = AppConfig()

    if data_path is not None:
        cfg.data.data_path = data_path
    if preset is not None:
        cfg.runtime.preset = preset
    if save_tag is not None:
        cfg.runtime.save_tag = save_tag

    resolved_preset = cfg.infer_preset()
    _apply_overrides(cfg, PRESET_OVERRIDES[resolved_preset])

    if seed is not None:
        cfg.data.seed = int(seed)
    if lr is not None:
        cfg.optim.lr = float(lr)
    if batch_size is not None:
        cfg.train.batch_size = int(batch_size)
    if num_epoch is not None:
        cfg.train.num_epoch = int(num_epoch)
    if device is not None:
        cfg.train.device = str(device)
    if min_lr is not None:
        cfg.optim.min_lr = float(min_lr)
    if warmup_ratio is not None:
        cfg.optim.warmup_ratio = float(warmup_ratio)
    if b_lr_scale is not None:
        cfg.optim.b_lr_scale = float(b_lr_scale)
    if ema_decay is not None:
        cfg.ema.decay = float(ema_decay)
    if cv_strategy is not None:
        cfg.cv.strategy = str(cv_strategy)
    if target_scaler is not None:
        cfg.target_scaler = str(target_scaler)
    if use_weighted_sampler is not None:
        cfg.data.use_weighted_sampler = bool(use_weighted_sampler)
    if sampler_bins is not None:
        cfg.data.sampler_bins = int(sampler_bins)
    if sampler_power is not None:
        cfg.data.sampler_power = float(sampler_power)
    if num_workers is not None:
        cfg.data.num_workers = int(num_workers)
    if persistent_workers is not None:
        cfg.data.persistent_workers = bool(persistent_workers)
    if prefetch_factor is not None:
        cfg.data.prefetch_factor = int(prefetch_factor)
    if graph_build_workers is not None:
        cfg.data.graph_build_workers = int(graph_build_workers)
    if min_epochs_before_stop is not None:
        cfg.train.min_epochs_before_stop = int(min_epochs_before_stop)
    if eval_start_epoch is not None:
        cfg.train.eval_start_epoch = int(eval_start_epoch)
    if main_huber_weight is not None:
        cfg.loss.main_huber_weight = float(main_huber_weight)
    if main_pearson_weight is not None:
        cfg.loss.main_pearson_weight = float(main_pearson_weight)
    if main_mse_weight is not None:
        cfg.loss.main_mse_weight = float(main_mse_weight)
    if expert_nll_weight is not None:
        cfg.loss.expert_nll_weight = float(expert_nll_weight)
    if pinn_weight is not None:
        cfg.loss.pinn_weight = float(pinn_weight)
    if hsic_weight is not None:
        cfg.loss.hsic_weight = float(hsic_weight)
    if gate_balance_weight is not None:
        cfg.loss.gate_balance_weight = float(gate_balance_weight)
    if aux_head_a_weight is not None:
        cfg.loss.aux_head_a_weight = float(aux_head_a_weight)
    if aux_head_b_weight is not None:
        cfg.loss.aux_head_b_weight = float(aux_head_b_weight)
    if aux_head_f_weight is not None:
        cfg.loss.aux_head_f_weight = float(aux_head_f_weight)
    if logvar_reg_weight is not None:
        cfg.loss.logvar_reg_weight = float(logvar_reg_weight)
    if val_r2_ema_alpha is not None:
        cfg.train.val_r2_ema_alpha = float(val_r2_ema_alpha)
    if early_stop_min_delta is not None:
        cfg.train.early_stop_min_delta = float(early_stop_min_delta)
    if innov_log_interval is not None:
        cfg.train.innov_log_interval = int(innov_log_interval)

    _resolve_optimizer_min_lr(cfg)
    _validate_config(cfg)
    return cfg


def dump_snapshot(cfg: AppConfig, path: str) -> None:
    payload = cfg.to_snapshot_dict()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
