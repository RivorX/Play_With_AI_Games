"""
Custom loss functions
🆕 v4.3: WDL (Win/Draw/Loss) classification + Move-weighted auxiliary losses
🐛 FIXED: Robust shape handling for (B,) and (B, 1) targets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_mean(losses, sample_weight=None):
    losses = losses.reshape(-1)
    if sample_weight is None:
        return losses.mean()
    weights = sample_weight.reshape(-1).to(device=losses.device, dtype=losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1.0e-8)


def policy_cross_entropy(
    policy_logits,
    target_indices,
    sample_weight=None,
    label_smoothing=0.0,
    return_per_sample=False,
):
    """Cross entropy for legal PGN target moves in the full policy index space."""
    target_indices = target_indices.reshape(-1).long()
    losses = F.cross_entropy(
        policy_logits,
        target_indices,
        reduction='none',
        label_smoothing=max(0.0, float(label_smoothing or 0.0)),
    )
    weighted_loss = _weighted_mean(losses, sample_weight)
    return (weighted_loss, losses) if return_per_sample else weighted_loss


def sparse_policy_cross_entropy(
    policy_logits,
    target_policy_indices,
    target_policy_values,
    sample_weight=None,
    label_smoothing=0.0,
    return_per_sample=False,
):
    """Sparse empirical policy CE in the full policy index space."""
    num_classes = int(policy_logits.size(1))
    target_policy_indices = target_policy_indices.to(device=policy_logits.device, dtype=torch.long)
    logits_fp32 = policy_logits.float()
    # Center by a detached row maximum before the partition reduction.  The
    # detached offset preserves the exact softmax gradient while keeping the
    # sparse CE backward well-conditioned for very large v10 policy logits.
    # Keeping the log-partition and target term explicit also avoids the
    # compiled log_softmax+gather backward path that can lose the CE
    # zero-sum gradient invariant under Inductor.
    row_max = logits_fp32.detach().amax(dim=1, keepdim=True)
    centered_logits = logits_fp32 - row_max
    log_partition = torch.logsumexp(centered_logits, dim=1)
    target_policy_values = target_policy_values.to(device=policy_logits.device, dtype=logits_fp32.dtype)
    valid = (target_policy_indices >= 0) & (target_policy_indices < num_classes) & (target_policy_values > 0)
    safe_indices = target_policy_indices.clamp(0, num_classes - 1)
    target_mass = (target_policy_values * valid.to(logits_fp32.dtype)).sum(dim=1)
    has_mass = target_mass > 0.0
    contributing_values = torch.where(
        valid & has_mass.unsqueeze(1),
        target_policy_values,
        torch.zeros_like(target_policy_values),
    )
    safe_target_mass = torch.where(
        has_mass,
        target_mass,
        torch.ones_like(target_mass),
    ).clamp_min(1.0e-8)
    target_logits = centered_logits.gather(1, safe_indices)
    partition_mass = torch.where(has_mass, target_mass, torch.zeros_like(target_mass))
    log_partition_weight = partition_mass / safe_target_mass
    sparse_loss = log_partition * log_partition_weight - (
        target_logits * contributing_values
    ).sum(dim=1) / safe_target_mass
    # ``safe_indices`` already contains the clamped first target, and
    # ``target_logits`` has gathered all sparse targets above. Reuse its first
    # column for rows with no valid target mass instead of issuing a second
    # gather from the same logits.
    fallback_loss = log_partition - target_logits[:, 0]
    sparse_loss = torch.where(has_mass, sparse_loss, fallback_loss)
    smoothing = max(0.0, min(0.5, float(label_smoothing or 0.0)))
    if smoothing > 0.0:
        uniform_losses = log_partition - centered_logits.mean(dim=1)
        losses = sparse_loss.mul(1.0 - smoothing).add(uniform_losses, alpha=smoothing)
    else:
        losses = sparse_loss
    weighted_loss = _weighted_mean(losses, sample_weight)
    # Sampler feedback needs cross-entropy against the empirical target before
    # label smoothing.  Smoothing is useful for optimizer regularization, but
    # subtracting empirical target entropy from a smoothed CE would not be a
    # KL/excess-loss estimate.
    return (weighted_loss, sparse_loss) if return_per_sample else weighted_loss


class WDLLoss(nn.Module):
    """
    🆕 Win/Draw/Loss classification loss
    
    MUCH stronger signal than MSE regression on [-1, 0, +1]!
    
    Architecture:
    - Model outputs 3 logits (Win/Draw/Loss)
    - Loss is cross-entropy over these 3 classes
    - At inference, convert back to scalar: W*1.0 + D*0.0 + L*(-1.0)
    
    Benefits:
    - Categorical nature better matches chess outcomes
    - Clearer gradient signal (class boundaries vs continuous regression)
    - Better handles the discrete nature of game results
    - +5-10% stronger value predictions empirically
    """
    
    def __init__(self, label_smoothing=0.0, debug=False):
        """
        Args:
            label_smoothing: Optional smoothing for WDL targets (0.0-0.1)
            debug: If True, print one-time diagnostics about target distribution
        """
        super().__init__()
        self.label_smoothing = max(0.0, min(1.0, float(label_smoothing or 0.0)))
        self.debug = bool(debug)
    
    def targets_to_classes(self, target_values):
        """
        Convert scalar targets to class indices, with shape handling and diagnostics.
        """
        # Ensure 1D
        if target_values.dim() > 1:
            target_values = target_values.squeeze(-1)

        target_classes = torch.zeros_like(target_values, dtype=torch.long)
        target_classes[target_values > 0.9] = 0   # Win
        target_classes[target_values < -0.9] = 2  # Loss
        target_classes[(target_values >= -0.9) & (target_values <= 0.9)] = 1  # Draw

        # Diagnostic print (once)
        if self.debug and not hasattr(self, '_diagnostic_printed'):
            print(f"\nWDL Loss DIAGNOSTIC:")
            print(f"  Input target_values shape: {target_values.shape}")
            print(f"  Target values range: [{target_values.min().item():.3f}, {target_values.max().item():.3f}]")
            print(f"  Class distribution:")
            print(f"    Win (0):  {(target_classes == 0).sum().item()} ({(target_classes == 0).float().mean().item()*100:.1f}%)")
            print(f"    Draw (1): {(target_classes == 1).sum().item()} ({(target_classes == 1).float().mean().item()*100:.1f}%)")
            print(f"    Loss (2): {(target_classes == 2).sum().item()} ({(target_classes == 2).float().mean().item()*100:.1f}%)")
            print(f"  Sample targets: {target_values[:10].cpu().numpy()}")
            print(f"  Sample classes: {target_classes[:10].cpu().numpy()}\n")
            self._diagnostic_printed = True

        return target_classes

    def forward(self, wdl_logits, target_values):
        """
        Args:
            wdl_logits: Model output (B, 3) - [Win, Draw, Loss] logits
            target_values: Target scalar values - can be either:
                - (B,) 1D tensor in {-1.0, 0.0, +1.0}
                - (B, 1) 2D tensor in {-1.0, 0.0, +1.0}
        
        Returns:
            Cross-entropy loss
        """
        target_classes = self.targets_to_classes(target_values)

        # Compute cross-entropy loss
        if self.label_smoothing > 0:
            return F.cross_entropy(
                wdl_logits, 
                target_classes, 
                label_smoothing=self.label_smoothing
            )
        else:
            return F.cross_entropy(wdl_logits, target_classes)
    
    @staticmethod
    def wdl_to_scalar(wdl_probs):
        """
        Convert WDL probabilities to scalar value
        
        Args:
            wdl_probs: (B, 3) probabilities [Win, Draw, Loss]
        
        Returns:
            (B,) scalar values: W*1.0 + D*0.0 + L*(-1.0)
        """
        # wdl_probs: (B, 3) -> [p_win, p_draw, p_loss]
        return wdl_probs[:, 0] * 1.0 + wdl_probs[:, 1] * 0.0 + wdl_probs[:, 2] * (-1.0)


class CombinedLoss(nn.Module):
    """
    🆕 Combined loss for IL training with all improvements
    
    Components:
    1. Policy: Label-smoothed NLL
    2. Value: WDL classification (Win/Draw/Loss)
    """
    
    def __init__(
        self,
        config,
        capture_task_objectives=False,
        capture_sampler_feedback=False,
    ):
        """
        Args:
            config: Training configuration dict
        """
        super().__init__()
        self.capture_task_objectives = bool(capture_task_objectives)
        self.capture_sampler_feedback = bool(capture_sampler_feedback)
        
        # Extract weights
        self.policy_weight = config['imitation_learning']['policy_loss_weight']
        self.value_weight = config['imitation_learning']['value_loss_weight']
        il_cfg = config.get('imitation_learning', {}) or {}
        self.policy_label_smoothing = max(
            0.0,
            min(
                0.5,
                float(il_cfg.get('policy_label_smoothing', il_cfg.get('label_smoothing', 0.0)) or 0.0),
            ),
        )
        
        # Loss functions
        # 🆕 WDL loss for value head
        wdl_smoothing = config['imitation_learning'].get('wdl_label_smoothing', 0.0)
        debug_cfg = config.get('debug', {}) or {}
        il_debug_cfg = debug_cfg.get('il', {}) or {}
        if not isinstance(il_debug_cfg, dict):
            il_debug_cfg = {}
        wdl_loss_diagnostics = bool(il_debug_cfg.get('print_wdl_loss_diagnostics', False))
        self.value_loss_fn = WDLLoss(label_smoothing=wdl_smoothing, debug=wdl_loss_diagnostics)
        self.value_scalar_aux_loss_weight = max(
            0.0,
            float(config['imitation_learning'].get('value_scalar_aux_loss_weight', 0.0)),
        )
        self.moves_left_weight = max(
            0.0,
            float(config['imitation_learning'].get('moves_left_loss_weight', 0.05)),
        )
    
    def forward(
        self,
        predictions,
        targets,
        *,
        include_scalar_metrics=True,
        include_detached_scalar_metrics=False,
    ):
        """
        Compute combined loss
        
        Args:
            predictions: dict with model outputs:
                - 'policy': (B, ACTION_SIZE) raw policy logits
                - 'value': (B, 3) WDL logits
            
            targets: dict with ground truth:
                - 'moves': (B,) move indices
                - 'values': (B,) or (B, 1) scalar values in {-1, 0, +1}
                - 'moves_left': (B,) or (B, 1) remaining plies target for MLH (optional)
        
        Returns:
            total_loss, loss_dict
        """

        sample_weight = targets.get('sample_weight')
        policy_sample_weight = targets.get('policy_sample_weight', sample_weight)
        value_sample_weight = targets.get('value_sample_weight', sample_weight)
        sampler_policy_gap = None
        sampler_value_gap = None
        if targets.get('policy_indices') is not None and targets.get('policy_values') is not None:
            policy_result = sparse_policy_cross_entropy(
                predictions['policy'],
                targets['policy_indices'],
                targets['policy_values'],
                sample_weight=policy_sample_weight,
                label_smoothing=self.policy_label_smoothing,
                return_per_sample=self.capture_sampler_feedback,
            )
            if self.capture_sampler_feedback:
                policy_loss, policy_losses = policy_result
                policy_targets = targets['policy_values'].to(
                    device=policy_losses.device, dtype=torch.float32
                ).clamp_min(0.0)
                policy_indices = targets['policy_indices'].to(
                    device=policy_losses.device, dtype=torch.long
                )
                policy_valid = (
                    (policy_indices >= 0)
                    & (policy_indices < predictions['policy'].size(1))
                    & (policy_targets > 0.0)
                )
                policy_mass = torch.where(
                    policy_valid, policy_targets, torch.zeros_like(policy_targets)
                ).sum(dim=1, keepdim=True).clamp_min(1.0e-8)
                policy_probabilities = torch.where(
                    policy_valid, policy_targets, torch.zeros_like(policy_targets)
                ) / policy_mass
                policy_entropy = -(
                    policy_probabilities
                    * policy_probabilities.clamp_min(1.0e-12).log()
                ).sum(dim=1)
                sampler_policy_gap = (policy_losses - policy_entropy).clamp_min(0.0)
            else:
                policy_loss = policy_result
        else:
            policy_result = policy_cross_entropy(
                predictions['policy'],
                targets['moves'],
                sample_weight=policy_sample_weight,
                label_smoothing=self.policy_label_smoothing,
                return_per_sample=self.capture_sampler_feedback,
            )
            if self.capture_sampler_feedback:
                policy_loss, policy_losses = policy_result
                if self.policy_label_smoothing > 0.0:
                    # Preserve the label-smoothed training objective while
                    # measuring feedback against the actual hard move target.
                    sampler_policy_losses = F.cross_entropy(
                        predictions['policy'].float(),
                        targets['moves'].reshape(-1).long(),
                        reduction='none',
                    )
                else:
                    sampler_policy_losses = policy_losses
                sampler_policy_gap = sampler_policy_losses.clamp_min(0.0)
            else:
                policy_loss = policy_result
        
        target_wdl = targets.get('value_wdl')
        scalar_target_wdl = None
        if target_wdl is not None:
            target_wdl = target_wdl.to(device=predictions['value'].device, dtype=torch.float32)
            target_wdl = target_wdl / target_wdl.sum(dim=1, keepdim=True).clamp_min(1.0e-8)
            # Label smoothing regularizes the WDL classification target. The
            # scalar auxiliary target must remain the empirical E[W-L], not a
            # shrunk expectation induced by that regularizer.
            scalar_target_wdl = target_wdl
            if self.value_loss_fn.label_smoothing > 0:
                smoothing = self.value_loss_fn.label_smoothing
                target_wdl = target_wdl * (1.0 - smoothing) + smoothing / 3.0
            value_log_probs = F.log_softmax(predictions['value'].float(), dim=1)
            value_losses = -(target_wdl.to(value_log_probs.dtype) * value_log_probs).sum(dim=1)
            value_loss = _weighted_mean(value_losses, value_sample_weight)
            if self.capture_sampler_feedback:
                value_entropy = -(
                    scalar_target_wdl
                    * scalar_target_wdl.clamp_min(1.0e-12).log()
                ).sum(dim=1)
                empirical_value_losses = -(
                    scalar_target_wdl.to(value_log_probs.dtype) * value_log_probs
                ).sum(dim=1)
                sampler_value_gap = (
                    empirical_value_losses - value_entropy
                ).clamp_min(0.0)
        else:
            target_classes = self.value_loss_fn.targets_to_classes(targets['values'])
            if self.capture_sampler_feedback or value_sample_weight is not None:
                if self.value_loss_fn.label_smoothing > 0:
                    smoothing = max(0.0, min(1.0, float(self.value_loss_fn.label_smoothing)))
                    hard_wdl = F.one_hot(target_classes, num_classes=3).to(
                        device=predictions['value'].device,
                        dtype=torch.float32,
                    )
                    hard_wdl = hard_wdl * (1.0 - smoothing) + smoothing / 3.0
                    value_log_probs = F.log_softmax(predictions['value'].float(), dim=1)
                    value_losses = -(hard_wdl.to(value_log_probs.dtype) * value_log_probs).sum(dim=1)
                else:
                    value_losses = F.cross_entropy(
                        predictions['value'], target_classes, reduction='none'
                    )
                value_loss = _weighted_mean(value_losses, value_sample_weight)
                if self.capture_sampler_feedback:
                    if self.value_loss_fn.label_smoothing > 0:
                        sampler_value_losses = -value_log_probs.gather(
                            1, target_classes.unsqueeze(1)
                        ).squeeze(1)
                    else:
                        sampler_value_losses = value_losses
                    sampler_value_gap = sampler_value_losses.clamp_min(0.0)
            else:
                value_loss = self.value_loss_fn(
                    predictions['value'],
                    targets['values']
                )
        if self.value_scalar_aux_loss_weight > 0.0:
            wdl_probs = F.softmax(predictions['value'].float(), dim=1)
            value_scalar = self.value_loss_fn.wdl_to_scalar(wdl_probs)
            if scalar_target_wdl is not None:
                target_values = scalar_target_wdl[:, 0] - scalar_target_wdl[:, 2]
            else:
                target_values = targets['values']
                if target_values.dim() > 1:
                    target_values = target_values.squeeze(-1)
            scalar_losses = F.smooth_l1_loss(
                value_scalar,
                target_values.to(dtype=value_scalar.dtype),
                beta=0.25,
                reduction='none',
            )
            scalar_loss = _weighted_mean(scalar_losses, value_sample_weight)
            value_loss = value_loss + self.value_scalar_aux_loss_weight * scalar_loss

        moves_left_loss = torch.zeros((), device=predictions['policy'].device, dtype=predictions['policy'].dtype)
        if (
            self.moves_left_weight > 0.0
            and predictions.get('moves_left') is not None
            and (targets.get('moves_left_log') is not None or targets.get('moves_left') is not None)
        ):
            pred_mlh = predictions['moves_left'].reshape(-1)
            if targets.get('moves_left_log') is not None:
                target_mlh = targets['moves_left_log'].reshape(-1).to(dtype=pred_mlh.dtype)
            else:
                target_mlh = targets['moves_left'].reshape(-1).to(dtype=pred_mlh.dtype)
                target_mlh = torch.log1p(torch.clamp(target_mlh, min=0.0))
            mlh_losses = F.smooth_l1_loss(pred_mlh, target_mlh, beta=0.25, reduction='none')
            moves_left_loss = _weighted_mean(mlh_losses, sample_weight)

        # Combine
        total_loss = (
            self.policy_weight * policy_loss + 
            self.value_weight * value_loss +
            self.moves_left_weight * moves_left_loss
        )

        loss_dict = {}
        if include_scalar_metrics:
            loss_dict.update({
                'policy': policy_loss.item(),
                'value': value_loss.item(),
                'moves_left': moves_left_loss.item(),
            })
        if include_detached_scalar_metrics:
            # Callers that log from a hot loop can defer synchronization and
            # transfer these scalars together. Keep them detached so this
            # telemetry never extends the autograd graph's lifetime.
            loss_dict['_scalar_metrics'] = {
                'policy': policy_loss.detach(),
                'value': value_loss.detach(),
                'moves_left': moves_left_loss.detach(),
                'total': total_loss.detach(),
            }
        if self.capture_task_objectives:
            # Training diagnostics consume these tensors before backward.  They
            # are deliberately absent from validation to avoid retaining graphs.
            loss_dict['_policy_objective'] = self.policy_weight * policy_loss
            loss_dict['_value_objective'] = (
                self.value_weight * value_loss
                + self.moves_left_weight * moves_left_loss
            )
            if self.capture_sampler_feedback:
                loss_dict['_sampler_policy_gap'] = sampler_policy_gap.detach()
                loss_dict['_sampler_value_gap'] = sampler_value_gap.detach()
        
        if include_scalar_metrics:
            loss_dict['total'] = total_loss.item()
        return total_loss, loss_dict
