# -*- coding: utf-8 -*-
"""A+B dual-branch training entrypoint."""

from __future__ import annotations

import argparse
import logging
import os
from time import perf_counter
import sys

if 'CONDA_PREFIX' in os.environ:
    import ctypes

    conda_lib = os.path.join(os.environ['CONDA_PREFIX'], 'lib')
    libstdcpp = os.path.join(conda_lib, 'libstdc++.so.6')
    if os.path.exists(libstdcpp):
        ctypes.CDLL(libstdcpp, mode=ctypes.RTLD_GLOBAL)
        logging.getLogger(__name__).debug('Loaded libstdc++ from conda: %s', libstdcpp)

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PRESET_OVERRIDES, build_config, dump_snapshot
from datasets.dual_dataset import build_onehot_bank
from models.dual_branch import DualBranchModel
from train.ema import ModelEMA
from train.optim_factory import build_optimizer
from train.pipeline import FoldAssets, build_fold_assets
from train.schedulers import WarmupCosineScheduler
from train.splitter import make_fold_splits, make_train_val_split
from train.trainer import Trainer
from utils.helper import create_dir, seed_all
from utils.metrics import compute_metrics
from utils.time_utils import UTC8Formatter


def load_data(data_path, log_expression=True, log_epsilon=1e-12, clip_label_percentile=None):
    import pandas as pd

    df = pd.read_csv(data_path)

    seq_col = None
    for col in ['promoter', 'Sequence', 'sequence', 'seq']:
        if col in df.columns:
            seq_col = col
            break

    label_col = None
    for col in ['expression', 'Expression', 'expr', 'label', 'Label']:
        if col in df.columns:
            label_col = col
            break

    if seq_col is None:
        raise ValueError('No sequence column found. Expected one of: promoter/Sequence/sequence/seq')
    if label_col is None:
        raise ValueError('No label column found. Expected one of: expression/Expression/expr/label/Label')

    df[seq_col] = df[seq_col].astype(str).str.upper()
    sequences = df[seq_col].tolist()
    labels = df[label_col].astype(float).tolist()

    if log_expression:
        labels = [np.log10(max(v, log_epsilon)) for v in labels]

    if clip_label_percentile is not None:
        clip_val = float(np.percentile(labels, clip_label_percentile))
        labels = [min(v, clip_val) for v in labels]

    return sequences, labels


def prepare_onehot_bank(sequences, logger) -> torch.Tensor:
    t0 = perf_counter()
    onehot_bank = build_onehot_bank(sequences)
    elapsed = perf_counter() - t0
    logger.info(f'OneHotBankBuildTime={elapsed:.2f}s ({len(sequences)} sequences)')
    return onehot_bank


def train_eval(
    fold_idx,
    fold_assets: FoldAssets,
    cfg,
    logger,
    seq_len: int,
):
    t0 = perf_counter()
    model = DualBranchModel(
        seq_len=seq_len,
        gnn_in_feats=fold_assets.train_dataset.node_feature_dim,
        feat_dim=cfg.model.feat_dim,
        a_embed_dim=cfg.model.a_embed_dim,
        a_num_heads=cfg.model.a_num_heads,
        a_n_blocks=cfg.model.a_n_blocks,
        a_kernel_size=cfg.model.a_kernel_size,
        b_hidden_dim=cfg.model.b_hidden_dim,
        b_num_layers=cfg.model.b_num_layers,
        b_dropout=cfg.model.b_dropout,
        fusion_dropout=cfg.model.fusion_dropout,
        gate_temperature=cfg.model.gate_temperature,
        b_conv_norm=cfg.model.b_conv_norm,
    ).to(cfg.train.device)

    optimizer = build_optimizer(model, cfg)
    total_steps = cfg.train.num_epoch * max(1, len(fold_assets.train_loader))
    warmup_steps = int(cfg.optim.warmup_ratio * total_steps)
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=cfg.optim.lr,
        min_lr=cfg.optim.min_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        cosine_power=cfg.optim.cosine_power,
        decay_end_ratio=cfg.optim.decay_end_ratio,
    )

    ema = ModelEMA(model, decay=cfg.ema.decay) if cfg.ema.enabled else None

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=cfg.train.device,
        config=cfg,
        logger=logger,
        ema=ema,
    )

    fit_result = trainer.fit(
        train_loader=fold_assets.train_loader,
        val_loader=fold_assets.val_loader,
        scaler=fold_assets.scaler,
    )

    if cfg.graph.log_oov_stats:
        oov = fold_assets.graph_builder.get_oov_summary()
        logger.info(
            'OOV Ratio: '
            + ' | '.join(
                [
                    f"{k}: unk={v['unk_ratio']:.2%}, non_acgt={v['non_acgt_ratio']:.2%}"
                    for k, v in oov.items()
                    if v['sequences'] > 0
                ]
            )
        )

    ckpt_path = os.path.join(cfg.save_root(), f'model_fold{fold_idx}.ckpt')
    trainer.save_checkpoint(ckpt_path, extra={'scaler': fold_assets.scaler.to_dict()})

    test_outputs = trainer.predict(fold_assets.test_loader, scaler=fold_assets.scaler)
    test_metrics = compute_metrics(test_outputs['fusion'], test_outputs['target'])
    test_head_a = compute_metrics(test_outputs['head_a'], test_outputs['target'])
    test_head_b = compute_metrics(test_outputs['head_b'], test_outputs['target'])
    test_head_f = compute_metrics(test_outputs['head_f'], test_outputs['target'])

    fold_total_time = perf_counter() - t0
    logger.info(
        f"Fold {fold_idx + 1} TEST: "
        f"R2={test_metrics['r2']:.4f}, MAE={test_metrics['mae']:.4f}, "
        f"PCC={test_metrics['pcc']:.4f}, SCC={test_metrics['scc']:.4f} | "
        f"HeadR2(A/B/F)={test_head_a['r2']:.4f}/{test_head_b['r2']:.4f}/{test_head_f['r2']:.4f}"
    )
    logger.info(
        f"Timing Fold {fold_idx + 1}: PrepTime={fold_assets.prep_time:.2f}s "
        f"GraphBuildTime(train/val/test)={fold_assets.graph_train_time:.2f}/"
        f"{fold_assets.graph_val_time:.2f}/{fold_assets.graph_test_time:.2f}s "
        f"EpochTrainTime={fit_result['epoch_train_time_mean']:.2f}s "
        f"EpochValTime={fit_result['epoch_val_time_mean']:.2f}s "
        f"FoldTotalTime={fold_total_time:.2f}s"
    )

    return {
        'fold': fold_idx,
        'best_epoch': fit_result['best_epoch'],
        'best_val_r2': fit_result['best_val_r2'],
        'best_val_r2_smooth': fit_result['best_val_r2_smooth'],
        'best_val_mae': fit_result['best_val_mae'],
        'test_metrics': test_metrics,
        'test_head_a': test_head_a,
        'test_head_b': test_head_b,
        'test_head_f': test_head_f,
        'checkpoint_path': ckpt_path,
        'test_idx': np.asarray(fold_assets.test_dataset.indices, dtype=np.int64),
        'test_preds': np.asarray(test_outputs['fusion'], dtype=np.float32),
        'test_targets': np.asarray(test_outputs['target'], dtype=np.float32),
        'timing': {
            'prep_time': fold_assets.prep_time,
            'graph_train_time': fold_assets.graph_train_time,
            'graph_val_time': fold_assets.graph_val_time,
            'graph_test_time': fold_assets.graph_test_time,
            'epoch_train_time': fit_result['epoch_train_time_mean'],
            'epoch_val_time': fit_result['epoch_val_time_mean'],
            'fold_total_time': fold_total_time,
        },
    }


def aggregate_report(fold_metrics, logger):
    all_r2 = [x['test_metrics']['r2'] for x in fold_metrics]
    all_mae = [x['test_metrics']['mae'] for x in fold_metrics]
    all_pcc = [x['test_metrics']['pcc'] for x in fold_metrics]
    all_scc = [x['test_metrics']['scc'] for x in fold_metrics]
    all_head_a_r2 = [x['test_head_a']['r2'] for x in fold_metrics]
    all_head_b_r2 = [x['test_head_b']['r2'] for x in fold_metrics]
    all_head_f_r2 = [x['test_head_f']['r2'] for x in fold_metrics]

    oof_pred = np.concatenate([x['test_preds'] for x in fold_metrics], axis=0)
    oof_target = np.concatenate([x['test_targets'] for x in fold_metrics], axis=0)
    oof_metrics = compute_metrics(oof_pred, oof_target)

    logger.info('=' * 60)
    logger.info('Cross-Validation TEST Mean')
    logger.info(f'R2={np.mean(all_r2):.4f} +/- {np.std(all_r2, ddof=1):.4f}')
    logger.info(f'MAE={np.mean(all_mae):.4f} +/- {np.std(all_mae, ddof=1):.4f}')
    logger.info(f'PCC={np.mean(all_pcc):.4f} +/- {np.std(all_pcc, ddof=1):.4f}')
    logger.info(f'SCC={np.mean(all_scc):.4f} +/- {np.std(all_scc, ddof=1):.4f}')
    logger.info(
        'Head R2 Mean: '
        f"A={np.mean(all_head_a_r2):.4f}, B={np.mean(all_head_b_r2):.4f}, F={np.mean(all_head_f_r2):.4f}"
    )
    logger.info(
        f"OOF Metrics: R2={oof_metrics['r2']:.4f}, MAE={oof_metrics['mae']:.4f}, "
        f"PCC={oof_metrics['pcc']:.4f}, SCC={oof_metrics['scc']:.4f}"
    )
    return oof_metrics


def run_cross_validation(sequences, labels, onehot_bank: torch.Tensor, logger, cfg):
    run_t0 = perf_counter()
    splits = make_fold_splits(
        labels=labels,
        n_splits=cfg.data.fold,
        seed=cfg.data.seed,
        strategy=cfg.cv.strategy,
        n_bins=cfg.cv.n_bins,
    )
    seq_len = int(onehot_bank.shape[1])
    fold_metrics = []

    for fold_idx, (train_pool_idx, test_idx) in enumerate(splits):
        seed_all(cfg.data.seed + fold_idx)
        fold_t0 = perf_counter()
        train_idx, val_idx = make_train_val_split(
            train_indices=train_pool_idx,
            labels=labels,
            val_ratio=cfg.data.val_ratio,
            seed=cfg.data.seed + fold_idx,
            strategy=cfg.cv.strategy,
            n_bins=cfg.cv.n_bins,
        )

        logger.info('=' * 60)
        logger.info(f'Fold {fold_idx + 1}')
        logger.info(f'  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}')
        train_seq_set = {sequences[i] for i in train_idx}
        val_seq_set = {sequences[i] for i in val_idx}
        test_seq_set = {sequences[i] for i in test_idx}
        logger.info(
            'LeakageCheck Fold Overlap: '
            f"train&val={len(train_seq_set & val_seq_set)}, "
            f"train&test={len(train_seq_set & test_seq_set)}, "
            f"val&test={len(val_seq_set & test_seq_set)}"
        )

        fold_assets = build_fold_assets(
            fold_idx=fold_idx,
            train_idx=train_idx.tolist(),
            val_idx=val_idx.tolist(),
            test_idx=test_idx.tolist(),
            sequences=sequences,
            labels=labels,
            onehot_bank=onehot_bank,
            cfg=cfg,
            logger=logger,
        )
        logger.info(
            f"Fold {fold_idx + 1} AssetPrep: PrepTime={fold_assets.prep_time:.2f}s "
            f"GraphBuildTime(train/val/test)={fold_assets.graph_train_time:.2f}/"
            f"{fold_assets.graph_val_time:.2f}/{fold_assets.graph_test_time:.2f}s"
        )

        # [INNOV-GRAPH] Graph construction input diagnostics
        _sample_graph = fold_assets.train_dataset[0][1]  # (onehot, graph, pinn_target, label)
        logger.info(
            f"Fold {fold_idx + 1} [INNOV-GRAPH] "
            f"NodeFeatureDim={fold_assets.train_dataset.node_feature_dim} "
            f"SampleNodes={_sample_graph.num_nodes()} "
            f"SampleEdges={_sample_graph.num_edges()}"
        )

        fold_result = train_eval(
            fold_idx=fold_idx,
            fold_assets=fold_assets,
            cfg=cfg,
            logger=logger,
            seq_len=seq_len,
        )
        fold_result['timing']['fold_wall_time'] = perf_counter() - fold_t0
        fold_metrics.append(fold_result)

    oof_metrics = aggregate_report(fold_metrics, logger=logger)
    run_total_time = perf_counter() - run_t0
    logger.info(f'RunTotalTime={run_total_time:.2f}s')

    best_fold = max(fold_metrics, key=lambda x: x['best_val_r2'])
    return {
        'best_epoch': best_fold['best_epoch'],
        'best_val_r2': best_fold['best_val_r2'],
        'best_val_mae': best_fold['best_val_mae'],
        'fold_metrics': fold_metrics,
        'oof_metrics': oof_metrics,
        'checkpoint_path': best_fold['checkpoint_path'],
        'run_total_time': run_total_time,
    }


def setup_logging(log_path: str):
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = []

    formatter = UTC8Formatter('[%(asctime)s] %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    logging.getLogger('gensim').setLevel(logging.WARNING)
    logging.getLogger('rpy2').setLevel(logging.WARNING)
    logging.getLogger('rpy2.situation').setLevel(logging.WARNING)
    logging.getLogger('rpy2.rinterface').setLevel(logging.WARNING)
    logging.getLogger('promoter.dna_shape').setLevel(logging.WARNING)
    logging.getLogger('nupack').setLevel(logging.WARNING)


def main(args):
    cfg = build_config(
        data_path=args.data_path,
        preset=args.preset,
        save_tag=args.save_tag,
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
        num_epoch=args.num_epoch,
        device=args.device,
        min_lr=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        b_lr_scale=args.b_lr_scale,
        ema_decay=args.ema_decay,
        cv_strategy=args.cv_strategy,
        target_scaler=args.target_scaler,
        use_weighted_sampler=(bool(args.use_weighted_sampler) if args.use_weighted_sampler is not None else None),
        sampler_bins=args.sampler_bins,
        sampler_power=args.sampler_power,
        num_workers=args.num_workers,
        persistent_workers=(bool(args.persistent_workers) if args.persistent_workers is not None else None),
        prefetch_factor=args.prefetch_factor,
        graph_build_workers=args.graph_build_workers,
        min_epochs_before_stop=args.min_epochs_before_stop,
        eval_start_epoch=args.eval_start_epoch,
        main_huber_weight=args.main_huber_weight,
        main_pearson_weight=args.main_pearson_weight,
        main_mse_weight=args.main_mse_weight,
        expert_nll_weight=args.expert_nll_weight,
        pinn_weight=args.pinn_weight,
        hsic_weight=args.hsic_weight,
        gate_balance_weight=args.gate_balance_weight,
        aux_head_a_weight=args.aux_head_a_weight,
        aux_head_b_weight=args.aux_head_b_weight,
        aux_head_f_weight=args.aux_head_f_weight,
        logvar_reg_weight=args.logvar_reg_weight,
        val_r2_ema_alpha=args.val_r2_ema_alpha,
        early_stop_min_delta=args.early_stop_min_delta,
        innov_log_interval=args.innov_log_interval,
    )
    if args.prebuild_graphs is not None:
        cfg.data.prebuild_graphs = bool(args.prebuild_graphs)

    if args.b_conv_norm is not None:
        cfg.model.b_conv_norm = args.b_conv_norm

    if args.gate_temperature is not None:
        if float(args.gate_temperature) <= 0:
            raise ValueError('--gate_temperature must be > 0')
        cfg.model.gate_temperature = float(args.gate_temperature)
    if cfg.optim.b_lr_scale <= 0:
        raise ValueError('--b_lr_scale must be > 0')

    seed_all(cfg.data.seed)
    create_dir(cfg.save_root())
    create_dir(cfg.output_root())
    if str(cfg.train.device).startswith('cuda'):
        torch.empty(1, device=cfg.train.device)

    setup_logging(cfg.log_path())
    logger = logging.getLogger('train')

    logger.info('=' * 60)
    logger.info('A+B Dual-Branch Fusion Model (PINN/HSIC Deep Fusion)')
    logger.info(f'Dataset: {cfg.dataset_name}')
    logger.info(f'Preset: {cfg.infer_preset()}')
    logger.info(f'Device: {cfg.train.device}')
    logger.info(f'CV strategy: {cfg.cv.strategy}')
    logger.info(f'Target scaler: {cfg.target_scaler}')
    logger.info(
        f'Label transform: log_expression={cfg.data.log_expression}, '
        f'log_epsilon={cfg.data.log_epsilon}'
    )
    logger.info(
        f'LR setup: base_lr={cfg.optim.lr}, b_lr_scale={cfg.optim.b_lr_scale}, '
        f'head_lr_ratio={cfg.optim.head_lr_ratio}, gate_temperature={cfg.model.gate_temperature}'
    )
    logger.info(f'EMA: {cfg.ema.enabled} (decay={cfg.ema.decay})')
    logger.info(
        f'Weighted sampler: {cfg.data.use_weighted_sampler} '
        f'(bins={cfg.data.sampler_bins}, power={cfg.data.sampler_power})'
        + (f' | Label clip: p{cfg.data.clip_label_percentile}' if cfg.data.clip_label_percentile is not None else '')
    )
    logger.info(
        f'Dataloader: workers={cfg.data.num_workers}, '
        f'persistent_workers={cfg.data.persistent_workers}, prefetch_factor={cfg.data.prefetch_factor}, '
        f'graph_build_workers={cfg.data.graph_build_workers}, prebuild_graphs={cfg.data.prebuild_graphs}'
    )
    logger.info(
        'Loss Weights: '
        f"main(huber/pearson/mse)={cfg.loss.main_huber_weight}/{cfg.loss.main_pearson_weight}/{cfg.loss.main_mse_weight}, "
        f"aux(a/b/f)={cfg.loss.aux_head_a_weight}/{cfg.loss.aux_head_b_weight}/{cfg.loss.aux_head_f_weight}, "
        f"nll={cfg.loss.expert_nll_weight}, pinn={cfg.loss.pinn_weight}, hsic={cfg.loss.hsic_weight}, "
        f"gate={cfg.loss.gate_balance_weight}, logvar_reg={cfg.loss.logvar_reg_weight}, "
        f"sched(nll_start={cfg.loss.nll_decay_start}, nll_final={cfg.loss.nll_final_ratio}, "
        f"pinn_end={cfg.loss.pinn_ramp_end}, hsic={cfg.loss.hsic_ramp_start}->{cfg.loss.hsic_ramp_end}, "
        f"gate_start={cfg.loss.gate_decay_start}, gate_final={cfg.loss.gate_final_ratio})"
    )
    logger.info(
        'EarlyStop/Eval: '
        f'min_epochs_before_stop={cfg.train.min_epochs_before_stop}, '
        f'eval_start_epoch={cfg.train.eval_start_epoch}, patience={cfg.train.patience}, '
        f'val_r2_ema_alpha={cfg.train.val_r2_ema_alpha}, early_stop_min_delta={cfg.train.early_stop_min_delta}'
    )

    dump_snapshot(cfg, cfg.config_snapshot_path())
    logger.info(f'Config snapshot saved to: {cfg.config_snapshot_path()}')

    sequences, labels = load_data(
        cfg.data.data_path,
        log_expression=cfg.data.log_expression,
        log_epsilon=cfg.data.log_epsilon,
        clip_label_percentile=cfg.data.clip_label_percentile,
    )
    unique_sequences = len(set(sequences))
    duplicate_rows = len(sequences) - unique_sequences
    logger.info(
        f'LeakageCheck Dataset Level: total={len(sequences)}, '
        f'unique_sequences={unique_sequences}, duplicate_rows={duplicate_rows}'
    )
    logger.info(f'Samples: {len(sequences)}, Sequence length: {len(sequences[0])}')

    onehot_bank = prepare_onehot_bank(sequences=sequences, logger=logger)
    result = run_cross_validation(
        sequences=sequences,
        labels=labels,
        onehot_bank=onehot_bank,
        logger=logger,
        cfg=cfg,
    )
    return result


def create_argument_parser():
    parser = argparse.ArgumentParser(description='A+B Dual-Branch Fusion Model Training (Single Stage)')
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument(
        '--preset',
        type=str,
        default=None,
        choices=PRESET_OVERRIDES,
    )
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--save_tag', type=str, default='')

    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epoch', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--b_lr_scale', type=float, default=None)
    parser.add_argument('--b_conv_norm', type=str, default=None, choices=['both', 'none'])
    parser.add_argument('--gate_temperature', type=float, default=None)

    parser.add_argument('--cv_strategy', type=str, default=None, choices=['reg_stratified', 'kfold'])
    parser.add_argument('--target_scaler', type=str, default=None, choices=['zscore', 'robust'])
    parser.add_argument('--ema_decay', type=float, default=None)
    parser.add_argument('--warmup_ratio', type=float, default=None)
    parser.add_argument('--min_lr', type=float, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--persistent_workers', type=int, default=None, choices=[0, 1])
    parser.add_argument('--prefetch_factor', type=int, default=None)
    parser.add_argument('--graph_build_workers', type=int, default=None)
    parser.add_argument('--prebuild_graphs', type=int, default=None, choices=[0, 1])
    parser.add_argument('--use_weighted_sampler', type=int, default=None, choices=[0, 1])
    parser.add_argument('--sampler_bins', type=int, default=None)
    parser.add_argument('--sampler_power', type=float, default=None)

    parser.add_argument('--min_epochs_before_stop', type=int, default=None)
    parser.add_argument('--eval_start_epoch', type=int, default=None)
    parser.add_argument('--val_r2_ema_alpha', type=float, default=None)
    parser.add_argument('--early_stop_min_delta', type=float, default=None)
    parser.add_argument('--innov_log_interval', type=int, default=None)

    parser.add_argument('--main_huber_weight', type=float, default=None)
    parser.add_argument('--main_pearson_weight', type=float, default=None)
    parser.add_argument('--main_mse_weight', type=float, default=None)
    parser.add_argument('--expert_nll_weight', type=float, default=None)
    parser.add_argument('--pinn_weight', type=float, default=None)
    parser.add_argument('--hsic_weight', type=float, default=None)
    parser.add_argument('--gate_balance_weight', type=float, default=None)
    parser.add_argument('--aux_head_a_weight', type=float, default=None)
    parser.add_argument('--aux_head_b_weight', type=float, default=None)
    parser.add_argument('--aux_head_f_weight', type=float, default=None)
    parser.add_argument('--logvar_reg_weight', type=float, default=None)
    return parser


if __name__ == '__main__':
    parser = create_argument_parser()
    args = parser.parse_args()
    main(args)
