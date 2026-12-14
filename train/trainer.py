# -*- coding: utf-8 -*-
"""Single-stage trainer for physics-conditioned dual-branch regression."""

from __future__ import annotations

import math
import os
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from losses.base_losses import build_loss
from utils.metrics import compute_metrics

_TQDM_LOG_INTERVAL = 50  # update tqdm postfix every N batches


class LossController:
    def __init__(self, cfg):
        self.cfg = cfg

    def _training_progress(self, epoch: int) -> float:
        num_epochs = max(1, int(self.cfg.train.num_epoch))
        return min(1.0, float(epoch + 1) / float(num_epochs))

    def _ramp(self, progress: float, start: float, end: float) -> float:
        if progress <= start:
            return 0.0
        if progress >= end:
            return 1.0
        if end <= start:
            return 1.0
        return (progress - start) / (end - start)

    def scales(self, epoch: int):
        p = self._training_progress(epoch)

        nll_decay_start = float(self.cfg.loss.nll_decay_start)
        nll_final_ratio = float(self.cfg.loss.nll_final_ratio)
        if p <= nll_decay_start:
            nll_scale = 1.0
        else:
            decay_progress = (p - nll_decay_start) / max(1e-8, (1.0 - nll_decay_start))
            decay_progress = min(max(decay_progress, 0.0), 1.0)
            nll_scale = 1.0 - (1.0 - nll_final_ratio) * decay_progress

        pinn_scale = self._ramp(p, start=0.0, end=float(self.cfg.loss.pinn_ramp_end))
        hsic_scale = self._ramp(
            p,
            start=float(self.cfg.loss.hsic_ramp_start),
            end=float(self.cfg.loss.hsic_ramp_end),
        )

        gate_decay_start = float(self.cfg.loss.gate_decay_start)
        gate_final_ratio = float(self.cfg.loss.gate_final_ratio)
        if p <= gate_decay_start:
            gate_scale = 1.0
        else:
            decay_progress = (p - gate_decay_start) / max(1e-8, (1.0 - gate_decay_start))
            decay_progress = min(max(decay_progress, 0.0), 1.0)
            gate_scale = 1.0 - (1.0 - gate_final_ratio) * decay_progress

        return {
            'nll': float(nll_scale),
            'pinn': float(pinn_scale),
            'hsic': float(hsic_scale),
            'gate': float(gate_scale),
            'progress': float(p),
        }


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        device,
        config,
        logger,
        ema=None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.logger = logger
        self.ema = ema

        self.main_loss = build_loss(
            [
                {
                    'name': 'huber',
                    'weight': self.config.loss.main_huber_weight,
                    'delta': self.config.loss.main_huber_delta,
                },
                {'name': 'pearson', 'weight': self.config.loss.main_pearson_weight},
                {'name': 'mse', 'weight': self.config.loss.main_mse_weight},
            ]
        )
        self.pinn_loss = torch.nn.SmoothL1Loss(beta=0.5)
        self.mse_loss = torch.nn.MSELoss()
        self.loss_controller = LossController(self.config)

        self.best_val_r2 = -float('inf')
        self.best_val_r2_smooth = -float('inf')
        self.best_val_mae = float('inf')
        self.best_epoch = 0
        self.best_state = None
        self.val_r2_ema = None

    def _is_better(self, val_r2_smooth: float, val_mae: float) -> bool:
        min_delta = float(self.config.train.early_stop_min_delta)
        if val_r2_smooth > self.best_val_r2_smooth + min_delta:
            return True
        if abs(val_r2_smooth - self.best_val_r2_smooth) <= min_delta and val_mae < self.best_val_mae - min_delta:
            return True
        return False

    def _move_batch(self, batch):
        onehot, graph, pinn_target, labels = batch
        return (
            onehot.to(self.device, non_blocking=True),
            graph.to(self.device),
            pinn_target.to(self.device, non_blocking=True),
            labels.to(self.device, non_blocking=True),
        )

    def _hsic_penalty(self, a_feat, b_feat):
        a = a_feat - a_feat.mean(dim=0, keepdim=True)
        b = b_feat - b_feat.mean(dim=0, keepdim=True)
        denom = max(a.shape[0] - 1, 1)
        cross_cov = torch.matmul(a.transpose(0, 1), b) / float(denom)
        penalty = (cross_cov.pow(2)).mean()
        frob_norm = torch.sqrt((cross_cov.pow(2)).sum())
        return penalty, frob_norm

    def _gate_balance_penalty(self, gate_weights):
        mean_gate = gate_weights.mean(dim=0).clamp_min(1e-8)
        uniform = torch.full_like(mean_gate, 1.0 / float(mean_gate.numel()))
        return torch.sum(mean_gate * (torch.log(mean_gate) - torch.log(uniform)))

    def _gaussian_nll_per_sample(self, pred, target, logvar):
        inv_var = torch.exp(-logvar)
        return 0.5 * (inv_var * (pred - target).pow(2) + logvar)

    def _gate_entropy(self, gate_weights):
        probs = gate_weights.clamp_min(1e-8)
        entropy = -(probs * torch.log(probs)).sum(dim=-1).mean()
        return entropy / math.log(float(probs.shape[-1]))

    def _pinn_multihead_loss(self, output, pinn_target):
        l_f = self.pinn_loss(output['pinn_pred_f'], pinn_target)
        l_a = self.pinn_loss(output['pinn_pred_a'], pinn_target)
        l_b = self.pinn_loss(output['pinn_pred_b'], pinn_target)

        cst = (
            self.mse_loss(output['pinn_pred_a'], output['pinn_pred_f'])
            + self.mse_loss(output['pinn_pred_b'], output['pinn_pred_f'])
            + self.mse_loss(output['pinn_pred_a'], output['pinn_pred_b'])
        ) / 3.0
        total = l_f + 0.5 * l_a + 0.5 * l_b + cst
        return total, cst

    def _compute_aux_head_loss(self, output, labels):
        w_a = float(self.config.loss.aux_head_a_weight)
        w_b = float(self.config.loss.aux_head_b_weight)
        w_f = float(self.config.loss.aux_head_f_weight)

        loss_a = self.main_loss(output['expert_pred_a'], labels) if w_a > 0.0 else labels.new_zeros(())
        loss_b = self.main_loss(output['expert_pred_b'], labels) if w_b > 0.0 else labels.new_zeros(())
        loss_f = self.main_loss(output['expert_pred_f'], labels) if w_f > 0.0 else labels.new_zeros(())

        total = w_a * loss_a + w_b * loss_b + w_f * loss_f
        return total, loss_a, loss_b, loss_f

    def _compute_losses(self, output, labels, pinn_target, scales):
        main_loss = self.main_loss(output['pred'], labels)
        aux_loss, aux_a, aux_b, aux_f = self._compute_aux_head_loss(output, labels)
        pinn_loss, pinn_cst = self._pinn_multihead_loss(output, pinn_target)
        hsic_loss, hsic_frob = self._hsic_penalty(output['a_feat'], output['b_feat'])
        gate_balance = self._gate_balance_penalty(output['gate_weights'])

        nll_a = self._gaussian_nll_per_sample(output['expert_pred_a'], labels, output['expert_logvar_a'])
        nll_b = self._gaussian_nll_per_sample(output['expert_pred_b'], labels, output['expert_logvar_b'])
        nll_f = self._gaussian_nll_per_sample(output['expert_pred_f'], labels, output['expert_logvar_f'])
        gate_for_nll = output['gate_weights'].detach()
        expert_nll_raw = (
            gate_for_nll[:, 0] * nll_a
            + gate_for_nll[:, 1] * nll_b
            + gate_for_nll[:, 2] * nll_f
        ).mean()
        expert_nll = expert_nll_raw.clamp(min=0.0)

        logvar_reg = (
            output['expert_logvar_a'].pow(2).mean()
            + output['expert_logvar_b'].pow(2).mean()
            + output['expert_logvar_f'].pow(2).mean()
        ) / 3.0

        total_loss = (
            main_loss
            + aux_loss
            + float(self.config.loss.expert_nll_weight) * scales['nll'] * expert_nll
            + float(self.config.loss.pinn_weight) * scales['pinn'] * pinn_loss
            + float(self.config.loss.hsic_weight) * scales['hsic'] * hsic_loss
            + float(self.config.loss.gate_balance_weight) * scales['gate'] * gate_balance
            + float(self.config.loss.logvar_reg_weight) * logvar_reg
        )

        return {
            'total': total_loss,
            'main': main_loss,
            'aux': aux_loss,
            'aux_a': aux_a,
            'aux_b': aux_b,
            'aux_f': aux_f,
            'nll': expert_nll_raw,
            'pinn': pinn_loss,
            'pinn_cst': pinn_cst,
            'hsic': hsic_loss,
            'hsic_frob': hsic_frob,
            'gate': gate_balance,
            'logvar_reg': logvar_reg,
        }

    def train_epoch(self, loader, epoch: int):
        t0 = perf_counter()
        self.model.train()
        scales = self.loss_controller.scales(epoch)

        # GPU-resident accumulators — no per-batch .item() sync
        dev = self.device
        total = torch.tensor(0.0, device=dev)
        main = torch.tensor(0.0, device=dev)
        aux = torch.tensor(0.0, device=dev)
        aux_a = torch.tensor(0.0, device=dev)
        aux_b = torch.tensor(0.0, device=dev)
        aux_f = torch.tensor(0.0, device=dev)
        nll = torch.tensor(0.0, device=dev)
        pinn = torch.tensor(0.0, device=dev)
        pinn_cst = torch.tensor(0.0, device=dev)
        hsic = torch.tensor(0.0, device=dev)
        hsic_frob = torch.tensor(0.0, device=dev)
        gate = torch.tensor(0.0, device=dev)
        logvar_reg = torch.tensor(0.0, device=dev)
        grad_norm_total = 0.0
        n_batches = 0

        pbar = tqdm(loader, desc=f'Epoch {epoch + 1} [Train]', dynamic_ncols=True, leave=False)
        for batch in pbar:
            onehot, graph, pinn_target, labels = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)

            output = self.model(onehot, graph)
            losses = self._compute_losses(output, labels, pinn_target, scales=scales)

            losses['total'].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=float(self.config.train.grad_clip),
            )
            self.optimizer.step()
            self.scheduler.step()

            if self.ema is not None:
                self.ema.update(self.model)

            # Detached GPU accumulation (no sync)
            total += losses['total'].detach()
            main += losses['main'].detach()
            aux += losses['aux'].detach()
            aux_a += losses['aux_a'].detach()
            aux_b += losses['aux_b'].detach()
            aux_f += losses['aux_f'].detach()
            nll += losses['nll'].detach()
            pinn += losses['pinn'].detach()
            pinn_cst += losses['pinn_cst'].detach()
            hsic += losses['hsic'].detach()
            hsic_frob += losses['hsic_frob'].detach()
            gate += losses['gate'].detach()
            logvar_reg += losses['logvar_reg'].detach()
            grad_norm_total += float(grad_norm)
            n_batches += 1

            if n_batches % _TQDM_LOG_INTERVAL == 0:
                pbar.set_postfix({'loss': f'{(total / n_batches).item():.4f}'})

        n = max(n_batches, 1)
        elapsed = perf_counter() - t0
        result = {
            'total': (total / n).item(),
            'main': (main / n).item(),
            'aux': (aux / n).item(),
            'aux_a': (aux_a / n).item(),
            'aux_b': (aux_b / n).item(),
            'aux_f': (aux_f / n).item(),
            'nll': (nll / n).item(),
            'pinn': (pinn / n).item(),
            'pinn_cst': (pinn_cst / n).item(),
            'hsic': (hsic / n).item(),
            'hsic_frob': (hsic_frob / n).item(),
            'gate': (gate / n).item(),
            'logvar_reg': (logvar_reg / n).item(),
            'scales': scales,
            'grad_norm': grad_norm_total / n,
            'lr': self.scheduler.get_lrs(),
            'elapsed': elapsed,
        }
        # Fail-fast: NaN/Inf in total loss
        if math.isnan(result['total']) or math.isinf(result['total']):
            self.logger.error(
                f"[ANOMALY] Train total loss is {result['total']} at epoch {epoch + 1}. "
                "Aborting to prevent silent corruption."
            )
            raise ValueError(f"Train total loss is {result['total']} at epoch {epoch + 1}")
        grad_clip_val = float(self.config.train.grad_clip)
        if result['grad_norm'] > 10.0 * grad_clip_val:
            self.logger.warning(
                f"[ANOMALY] GradExplosion: grad_norm={result['grad_norm']:.4f} "
                f">> grad_clip={grad_clip_val} at epoch {epoch + 1}"
            )
        return result

    @torch.no_grad()
    def validate(self, loader, scaler, epoch: int):
        t0 = perf_counter()
        self.model.eval()
        scales = self.loss_controller.scales(epoch)

        dev = self.device
        total = torch.tensor(0.0, device=dev)
        main = torch.tensor(0.0, device=dev)
        aux = torch.tensor(0.0, device=dev)
        aux_a_acc = torch.tensor(0.0, device=dev)
        aux_b_acc = torch.tensor(0.0, device=dev)
        aux_f_acc = torch.tensor(0.0, device=dev)
        nll = torch.tensor(0.0, device=dev)
        pinn = torch.tensor(0.0, device=dev)
        pinn_cst = torch.tensor(0.0, device=dev)
        hsic = torch.tensor(0.0, device=dev)
        hsic_frob = torch.tensor(0.0, device=dev)
        gate = torch.tensor(0.0, device=dev)
        logvar_reg = torch.tensor(0.0, device=dev)
        n_batches = 0

        all_preds = []
        all_labels = []
        all_a_preds = []
        all_b_preds = []
        all_f_preds = []
        all_gate = []
        all_pinn_pred_f = []
        all_pinn_target = []
        all_logvar_a = []
        all_logvar_b = []
        all_logvar_f = []

        for batch in loader:
            onehot, graph, pinn_target, labels = self._move_batch(batch)

            output = self.model(onehot, graph)
            losses = self._compute_losses(output, labels, pinn_target, scales=scales)

            total += losses['total'].detach()
            main += losses['main'].detach()
            aux += losses['aux'].detach()
            aux_a_acc += losses['aux_a'].detach()
            aux_b_acc += losses['aux_b'].detach()
            aux_f_acc += losses['aux_f'].detach()
            nll += losses['nll'].detach()
            pinn += losses['pinn'].detach()
            pinn_cst += losses['pinn_cst'].detach()
            hsic += losses['hsic'].detach()
            hsic_frob += losses['hsic_frob'].detach()
            gate += losses['gate'].detach()
            logvar_reg += losses['logvar_reg'].detach()
            n_batches += 1

            all_preds.append(output['pred'].detach().cpu())
            all_labels.append(labels.detach().cpu())
            all_a_preds.append(output['expert_pred_a'].detach().cpu())
            all_b_preds.append(output['expert_pred_b'].detach().cpu())
            all_f_preds.append(output['expert_pred_f'].detach().cpu())
            all_gate.append(output['gate_weights'].detach().cpu())
            all_pinn_pred_f.append(output['pinn_pred_f'].detach().cpu())
            all_pinn_target.append(pinn_target.detach().cpu())
            all_logvar_a.append(output['expert_logvar_a'].detach().cpu())
            all_logvar_b.append(output['expert_logvar_b'].detach().cpu())
            all_logvar_f.append(output['expert_logvar_f'].detach().cpu())

        n = max(n_batches, 1)
        preds_scaled = torch.cat(all_preds, dim=0).numpy().astype(np.float32, copy=False)
        labels_scaled = torch.cat(all_labels, dim=0).numpy().astype(np.float32, copy=False)

        preds = scaler.inverse_transform(preds_scaled)
        targets = scaler.inverse_transform(labels_scaled)

        a_preds = scaler.inverse_transform(torch.cat(all_a_preds, dim=0).numpy().astype(np.float32, copy=False))
        b_preds = scaler.inverse_transform(torch.cat(all_b_preds, dim=0).numpy().astype(np.float32, copy=False))
        f_preds = scaler.inverse_transform(torch.cat(all_f_preds, dim=0).numpy().astype(np.float32, copy=False))

        metrics = compute_metrics(preds, targets)
        head_metrics = {
            'a': compute_metrics(a_preds, targets),
            'b': compute_metrics(b_preds, targets),
            'f': compute_metrics(f_preds, targets),
        }

        gate_tensor = torch.cat(all_gate, dim=0)
        gate_mean = gate_tensor.mean(dim=0)
        gate_entropy_val = float(self._gate_entropy(gate_tensor).item())

        # PINN per-target R2 (4 columns: prot_mean, prot_std, roll_mean, roll_std)
        pinn_pred_all = torch.cat(all_pinn_pred_f, dim=0).numpy()  # (N, 4)
        pinn_tgt_all = torch.cat(all_pinn_target, dim=0).numpy()   # (N, 4)
        _pinn_target_names = ['prot_mean', 'prot_std', 'roll_mean', 'roll_std']
        pinn_target_r2 = {}
        for col_idx, col_name in enumerate(_pinn_target_names):
            col_p = pinn_pred_all[:, col_idx]
            col_t = pinn_tgt_all[:, col_idx]
            ss_res = float(np.sum((col_t - col_p) ** 2))
            ss_tot = float(np.sum((col_t - np.mean(col_t)) ** 2))
            pinn_target_r2[col_name] = 1.0 - ss_res / max(ss_tot, 1e-12)

        # Logvar statistics per expert head
        lv_a = torch.cat(all_logvar_a, dim=0)
        lv_b = torch.cat(all_logvar_b, dim=0)
        lv_f = torch.cat(all_logvar_f, dim=0)
        logvar_stats = {
            'a_mean': float(lv_a.mean()), 'a_std': float(lv_a.std()),
            'b_mean': float(lv_b.mean()), 'b_std': float(lv_b.std()),
            'f_mean': float(lv_f.mean()), 'f_std': float(lv_f.std()),
        }

        elapsed = perf_counter() - t0
        return (
            {
                'total': (total / n).item(),
                'main': (main / n).item(),
                'aux': (aux / n).item(),
                'aux_a': (aux_a_acc / n).item(),
                'aux_b': (aux_b_acc / n).item(),
                'aux_f': (aux_f_acc / n).item(),
                'nll': (nll / n).item(),
                'pinn': (pinn / n).item(),
                'pinn_cst': (pinn_cst / n).item(),
                'hsic': (hsic / n).item(),
                'hsic_frob': (hsic_frob / n).item(),
                'gate': (gate / n).item(),
                'logvar_reg': (logvar_reg / n).item(),
                'gate_entropy': gate_entropy_val,
                'scales': scales,
                'gate_mean': gate_mean,
                'pinn_target_r2': pinn_target_r2,
                'logvar_stats': logvar_stats,
                'elapsed': elapsed,
            },
            metrics,
            head_metrics,
        )

    def _update_val_r2_ema(self, val_r2: float) -> float:
        alpha = float(self.config.train.val_r2_ema_alpha)
        if self.val_r2_ema is None:
            self.val_r2_ema = float(val_r2)
        else:
            self.val_r2_ema = alpha * float(val_r2) + (1.0 - alpha) * float(self.val_r2_ema)
        return float(self.val_r2_ema)

    def fit(self, train_loader, val_loader, scaler):
        if self.scheduler.step_idx == 0:
            self.scheduler.step()
        num_epochs = int(self.config.train.num_epoch)
        patience = int(self.config.train.patience)
        min_epochs_before_stop = int(self.config.train.min_epochs_before_stop)
        eval_start_epoch = int(self.config.train.eval_start_epoch)
        early_counter = 0

        epoch_train_times = []
        epoch_val_times = []

        for epoch in range(num_epochs):
            train_stat = self.train_epoch(train_loader, epoch=epoch)
            epoch_train_times.append(float(train_stat['elapsed']))

            if self.ema is not None:
                self.ema.apply_shadow(self.model)

            has_eval = (epoch + 1) >= eval_start_epoch
            if has_eval:
                val_stat, val_metrics, head_metrics = self.validate(val_loader, scaler=scaler, epoch=epoch)
                epoch_val_times.append(float(val_stat['elapsed']))
                val_r2_smooth = self._update_val_r2_ema(val_metrics['r2'])

                is_best = self._is_better(val_r2_smooth=val_r2_smooth, val_mae=val_metrics['mae'])
                if is_best:
                    self.best_val_r2 = float(val_metrics['r2'])
                    self.best_val_r2_smooth = float(val_r2_smooth)
                    self.best_val_mae = float(val_metrics['mae'])
                    self.best_epoch = epoch + 1
                    self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    early_counter = 0
                elif (epoch + 1) >= min_epochs_before_stop:
                    early_counter += 1
            else:
                is_best = False
                val_r2_smooth = float('nan')
                val_stat = {
                    'total': float('nan'),
                    'main': float('nan'),
                    'aux': float('nan'),
                    'nll': float('nan'),
                    'pinn': float('nan'),
                    'hsic': float('nan'),
                    'gate': float('nan'),
                    'logvar_reg': float('nan'),
                    'gate_entropy': float('nan'),
                    'gate_mean': torch.zeros(3, dtype=torch.float32),
                    'elapsed': float('nan'),
                }
                val_metrics = {'r2': float('nan'), 'mae': float('nan')}
                head_metrics = {
                    'a': {'r2': float('nan')},
                    'b': {'r2': float('nan')},
                    'f': {'r2': float('nan')},
                }

            gate_mean = val_stat['gate_mean']
            self.logger.info(
                f"Epoch {epoch + 1} [Train] "
                f"Loss={train_stat['total']:.6f} Main={train_stat['main']:.6f} Aux={train_stat['aux']:.6f} "
                f"NLL={train_stat['nll']:.6f} PINN={train_stat['pinn']:.6f} "
                f"HSIC={train_stat['hsic']:.6f} Gate={train_stat['gate']:.6f} LogVarReg={train_stat['logvar_reg']:.6f} "
                f"Scale(N/P/H/G)={train_stat['scales']['nll']:.2f}/{train_stat['scales']['pinn']:.2f}/"
                f"{train_stat['scales']['hsic']:.2f}/{train_stat['scales']['gate']:.2f} "
                f"Grad={train_stat['grad_norm']:.4f} Time={train_stat['elapsed']:.2f}s "
                f"LRs={','.join([f'{x:.2e}' for x in train_stat['lr']])}"
            )
            self.logger.info(
                f"Epoch {epoch + 1} [Val]  "
                f"Loss={val_stat['total']:.6f} R2={val_metrics['r2']:.4f} R2Smooth={val_r2_smooth:.4f} "
                f"MAE={val_metrics['mae']:.4f} Aux={val_stat['aux']:.6f} PINN={val_stat['pinn']:.6f} "
                f"HSIC={val_stat['hsic']:.6f} LogVarReg={val_stat['logvar_reg']:.6f} "
                f"GateH={val_stat['gate_entropy']:.3f} Time={val_stat['elapsed']:.2f}s | "
                f"HeadR2(A/B/F)={head_metrics['a']['r2']:.4f}/{head_metrics['b']['r2']:.4f}/{head_metrics['f']['r2']:.4f} | "
                f"Gate(A/B/F)={gate_mean[0].item():.3f}/{gate_mean[1].item():.3f}/{gate_mean[2].item():.3f} | "
                f"BestR2={self.best_val_r2:.4f}@{self.best_epoch} BestR2Smooth={self.best_val_r2_smooth:.4f}"
                + (' [BEST]' if is_best else '')
                + (' [VAL-SKIP]' if not has_eval else '')
            )

            # --- Structured innovation-point logs ---
            innov_interval = int(getattr(self.config.train, 'innov_log_interval', 1))
            if has_eval and (innov_interval <= 0 or (epoch + 1) % max(innov_interval, 1) == 0):
                # [INNOV-AUX] Auxiliary task diagnostics
                r2_gap_a = head_metrics['a']['r2'] - val_metrics['r2']
                r2_gap_b = head_metrics['b']['r2'] - val_metrics['r2']
                r2_gap_f = head_metrics['f']['r2'] - val_metrics['r2']
                lv = val_stat['logvar_stats']
                self.logger.info(
                    f"Epoch {epoch + 1} [INNOV-AUX] "
                    f"AuxLoss(A/B/F)={val_stat['aux_a']:.4f}/{val_stat['aux_b']:.4f}/{val_stat['aux_f']:.4f} "
                    f"HeadR2Gap(A/B/F)={r2_gap_a:+.4f}/{r2_gap_b:+.4f}/{r2_gap_f:+.4f} "
                    f"LogVar(A/B/F)={lv['a_mean']:.3f}±{lv['a_std']:.3f}/{lv['b_mean']:.3f}±{lv['b_std']:.3f}/{lv['f_mean']:.3f}±{lv['f_std']:.3f}"
                )

                # [INNOV-PINN] Physics-informed head diagnostics
                ptr2 = val_stat['pinn_target_r2']
                self.logger.info(
                    f"Epoch {epoch + 1} [INNOV-PINN] "
                    f"TargetR2(prot_m/prot_s/roll_m/roll_s)="
                    f"{ptr2['prot_mean']:.4f}/{ptr2['prot_std']:.4f}/{ptr2['roll_mean']:.4f}/{ptr2['roll_std']:.4f} "
                    f"Consistency={val_stat['pinn_cst']:.6f}"
                )

                # [INNOV-HSIC] Independence constraint diagnostics
                self.logger.info(
                    f"Epoch {epoch + 1} [INNOV-HSIC] "
                    f"FrobNorm={val_stat['hsic_frob']:.6f} "
                    f"Penalty={val_stat['hsic']:.6f}"
                )

                # [INNOV-LR] Learning rate diagnostics
                lrs = train_stat['lr']
                lr_a = lrs[0] if len(lrs) > 0 else 0.0
                lr_b = lrs[2] if len(lrs) > 2 else 0.0
                lr_head = lrs[4] if len(lrs) > 4 else 0.0
                lr_ratio_ba = lr_b / max(lr_a, 1e-12)
                self.logger.info(
                    f"Epoch {epoch + 1} [INNOV-LR] "
                    f"Groups(A/B/Head)={lr_a:.3e}/{lr_b:.3e}/{lr_head:.3e} "
                    f"EffRatio(B/A)={lr_ratio_ba:.4f}"
                )

            if self.ema is not None:
                self.ema.restore(self.model)

            if has_eval and (epoch + 1) >= min_epochs_before_stop and early_counter >= patience:
                self.logger.info(f'Early stopping at epoch {epoch + 1}')
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        return {
            'best_epoch': self.best_epoch,
            'best_val_r2': self.best_val_r2,
            'best_val_r2_smooth': self.best_val_r2_smooth,
            'best_val_mae': self.best_val_mae,
            'epoch_train_time_mean': float(np.mean(epoch_train_times)) if epoch_train_times else float('nan'),
            'epoch_val_time_mean': float(np.mean(epoch_val_times)) if epoch_val_times else float('nan'),
        }

    @torch.no_grad()
    def predict(self, loader, scaler):
        self.model.eval()
        all_pred = []
        all_a_pred = []
        all_b_pred = []
        all_f_pred = []
        all_labels = []

        for onehot, graph, _, labels in loader:
            onehot = onehot.to(self.device, non_blocking=True)
            graph = graph.to(self.device)

            output = self.model(onehot, graph)
            all_pred.append(output['pred'].detach().cpu())
            all_a_pred.append(output['expert_pred_a'].detach().cpu())
            all_b_pred.append(output['expert_pred_b'].detach().cpu())
            all_f_pred.append(output['expert_pred_f'].detach().cpu())
            all_labels.append(labels.detach().cpu())

        pred_scaled = torch.cat(all_pred, dim=0).numpy().astype(np.float32, copy=False)
        a_scaled = torch.cat(all_a_pred, dim=0).numpy().astype(np.float32, copy=False)
        b_scaled = torch.cat(all_b_pred, dim=0).numpy().astype(np.float32, copy=False)
        f_scaled = torch.cat(all_f_pred, dim=0).numpy().astype(np.float32, copy=False)
        labels_scaled = torch.cat(all_labels, dim=0).numpy().astype(np.float32, copy=False)

        return {
            'fusion': scaler.inverse_transform(pred_scaled),
            'head_a': scaler.inverse_transform(a_scaled),
            'head_b': scaler.inverse_transform(b_scaled),
            'head_f': scaler.inverse_transform(f_scaled),
            'target': scaler.inverse_transform(labels_scaled),
        }

    def save_checkpoint(self, path, extra=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_epoch': self.best_epoch,
            'best_val_r2': self.best_val_r2,
            'best_val_r2_smooth': self.best_val_r2_smooth,
            'best_val_mae': self.best_val_mae,
        }
        if extra is not None:
            payload.update(extra)
        torch.save(payload, path)
        self.logger.info(f'Checkpoint saved: {path}')
