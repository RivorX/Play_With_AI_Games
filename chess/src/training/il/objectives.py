"""Tensor-only IL model and loss callables for joint ``torch.compile``."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.data.se_cnn_v9.helpers import ACTION_SIZE
from src.training.soft_policy import (
    legal_masked_soft_policy_loss_from_prepared,
    prepare_legal_masked_soft_policy_target,
)
from .loss import CombinedLoss


def _branch_predictions(outputs):
    policy, value, moves_left = outputs[:3]
    return {"policy": policy, "value": value, "moves_left": moves_left}


def prepare_il_soft_policy_objective_target(targets, row_indices, row_mask, temperature):
    """Prepare nondifferentiable soft labels before entering a compiled step."""
    indices = targets.get("policy_indices")
    values = targets.get("policy_values")
    if indices is None or values is None:
        return None
    if row_indices is None:
        active_indices, active_values = indices, values
        row_weights = targets.get("policy_sample_weight", targets.get("sample_weight"))
    else:
        row_indices = row_indices.to(device=indices.device, dtype=torch.long)
        active_indices = indices.index_select(0, row_indices)
        active_values = values.index_select(0, row_indices)
        row_weights = targets.get("policy_sample_weight", targets.get("sample_weight"))
        if row_weights is not None:
            row_weights = row_weights.index_select(0, row_indices)
    row_count = int(active_indices.size(0))
    if row_count == 0:
        return None
    return prepare_legal_masked_soft_policy_target(
        None,
        (active_indices, active_values),
        row_weights=row_weights,
        row_mask=row_mask,
        temperature=temperature,
        logits_shape=(row_count, int(ACTION_SIZE)),
        device=active_indices.device,
    )


class ILTrainingObjective(nn.Module):
    """Run a model forward and all IL losses inside one compiled graph."""

    _il_joint_objective = True

    def __init__(self, model, config):
        super().__init__()
        self.model = model
        il_cfg = config.get("imitation_learning", {}) or {}
        model_cfg = config.get("model", {}) or {}
        self.has_training_aux = bool(getattr(model, "supports_training_aux", False))
        data_cfg = config.get("data", {}) or {}
        self.capture_sampler_feedback = bool(
            data_cfg.get("_adaptive_sampler_enabled", False)
        )
        self.criterion = CombinedLoss(
            config,
            capture_task_objectives=True,
            capture_sampler_feedback=self.capture_sampler_feedback,
        )
        self.bn_weight = float(model_cfg.get("bn_head_loss_weight", 0.8)) if self.has_training_aux else 0.0
        # A zero-weight BN branch is deploy-only for IL, including sparse soft
        # policy supervision; RL callers retain the model's two-branch default.
        self.include_bn_branch = self.has_training_aux and self.bn_weight > 0.0
        self.soft_weight = float(model_cfg.get("soft_policy_loss_weight", 0.25)) if self.has_training_aux else 0.0
        self.soft_temperature = float(model_cfg.get("soft_policy_temperature", 4.0))
        self.reply_enabled = (
            self.has_training_aux
            and str(model_cfg.get("reply_policy_head_id", "")) == "action_conditioned_spatial_v1"
        )
        self.reply_weight = float(il_cfg.get("reply_head_loss_weight", 0.1)) if self.reply_enabled else 0.0

    def forward(
        self,
        boards,
        targets,
        soft_row_indices=None,
        prepared_soft_target=None,
        reply_row_indices=None,
        reply_row_mask=None,
    ):
        if not self.has_training_aux:
            policy, value, moves_left = self.model(
                boards,
                apply_log_softmax=False,
                return_moves_left=True,
            )
            main = {"policy": policy, "value": value, "moves_left": moves_left}
            loss, parts = self.criterion(
                main,
                targets,
                include_scalar_metrics=False,
                include_detached_scalar_metrics=True,
            )
            result = (
                loss,
                policy,
                value,
                moves_left,
                parts["_scalar_metrics"],
                parts["_policy_objective"],
                parts["_value_objective"],
                loss.detach().new_zeros(()),
                loss.detach().new_zeros(()),
                loss.detach().new_zeros(()),
            )
            if self.capture_sampler_feedback:
                result += (
                    parts["_sampler_policy_gap"],
                    parts["_sampler_value_gap"],
                )
            return result

        has_soft_targets = (
            self.soft_weight > 0.0
            and targets.get("policy_indices") is not None
            and targets.get("policy_values") is not None
        )
        has_reply_targets = (
            self.reply_enabled
            and self.reply_weight > 0.0
            and targets.get("reply_action_indices") is not None
            and targets.get("reply_target_indices") is not None
        )
        reply_actions = (
            targets["reply_action_indices"].clamp(0, ACTION_SIZE - 1)
            if has_reply_targets
            else None
        )
        outputs = self.model(
            boards,
            apply_log_softmax=False,
            return_moves_left=True,
            return_training_aux=True,
            dropout_profile="il",
            include_bn_branch=self.include_bn_branch,
            include_soft_policy=bool(has_soft_targets),
            soft_policy_row_indices=soft_row_indices if has_soft_targets else None,
            reply_action_indices=reply_actions,
            reply_policy_row_indices=reply_row_indices if reply_actions is not None else None,
        )
        main_predictions = _branch_predictions(outputs["main"])
        loss, main_parts = self.criterion(
            main_predictions,
            targets,
            include_scalar_metrics=False,
            include_detached_scalar_metrics=True,
        )
        if self.include_bn_branch:
            bn_predictions = _branch_predictions(outputs["bn"])
            bn_loss, bn_parts = self.criterion(
                bn_predictions,
                targets,
                include_scalar_metrics=False,
            )
            main_weight = 1.0 - self.bn_weight
            supervised_loss = loss * main_weight + bn_loss * self.bn_weight
            policy_objective = (
                main_parts["_policy_objective"] * main_weight
                + bn_parts["_policy_objective"] * self.bn_weight
            )
            value_objective = (
                main_parts["_value_objective"] * main_weight
                + bn_parts["_value_objective"] * self.bn_weight
            )
            if self.capture_sampler_feedback:
                sampler_policy_gap = (
                    main_parts["_sampler_policy_gap"] * main_weight
                    + bn_parts["_sampler_policy_gap"] * self.bn_weight
                )
                sampler_value_gap = (
                    main_parts["_sampler_value_gap"] * main_weight
                    + bn_parts["_sampler_value_gap"] * self.bn_weight
                )
        else:
            bn_loss = loss.new_zeros(())
            supervised_loss = loss
            policy_objective = main_parts["_policy_objective"]
            value_objective = main_parts["_value_objective"]
            if self.capture_sampler_feedback:
                sampler_policy_gap = main_parts["_sampler_policy_gap"]
                sampler_value_gap = main_parts["_sampler_value_gap"]
        soft_loss = loss.new_zeros(())
        if has_soft_targets:
            soft_logits = outputs["soft_policy"]
            if soft_logits.size(0) == 0:
                # Preserve a zero-gradient connection while skipping the head
                # when a batch has no eligible soft targets.
                main_soft = soft_logits.sum()
                if self.include_bn_branch:
                    bn_soft = outputs["bn_soft_policy"].sum()
            else:
                main_soft, _, _ = legal_masked_soft_policy_loss_from_prepared(
                    soft_logits, prepared_soft_target
                )
                if self.include_bn_branch:
                    bn_soft, _, _ = legal_masked_soft_policy_loss_from_prepared(
                        outputs["bn_soft_policy"], prepared_soft_target
                    )
            if self.include_bn_branch:
                soft_loss = main_soft * main_weight + bn_soft * self.bn_weight
            else:
                soft_loss = main_soft
            policy_objective = policy_objective + soft_loss * self.soft_weight

        reply_loss = loss.new_zeros(())
        if has_reply_targets:
            reply_logits = outputs["reply_policy"]
            if reply_logits.size(0) == 0:
                reply_loss = reply_logits.sum()
            else:
                active_targets = targets["reply_target_indices"].clamp(0, ACTION_SIZE - 1)
                if reply_row_indices is not None:
                    active_targets = active_targets.index_select(0, reply_row_indices)
                per_row = F.cross_entropy(reply_logits.float(), active_targets, reduction="none")
                if reply_row_mask is None:
                    reply_loss = per_row.mean()
                else:
                    weights = reply_row_mask.to(dtype=per_row.dtype)
                    weighted = torch.where(reply_row_mask, per_row, torch.zeros_like(per_row))
                    reply_loss = weighted.sum() / weights.sum().clamp_min(1.0)

        total_loss = supervised_loss + soft_loss * self.soft_weight + reply_loss * self.reply_weight
        metrics = main_parts["_scalar_metrics"]
        result = (
            total_loss,
            main_predictions["policy"],
            main_predictions["value"],
            main_predictions["moves_left"],
            metrics,
            policy_objective,
            value_objective,
            bn_loss.detach(),
            soft_loss.detach(),
            reply_loss.detach(),
        )
        if self.capture_sampler_feedback:
            result += (sampler_policy_gap, sampler_value_gap)
        return result


class ILEvaluationObjective(nn.Module):
    """Run the validation model and its CombinedLoss in one compiled graph."""

    _il_joint_objective = True

    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.criterion = CombinedLoss(config)

    def forward(self, boards, targets):
        policy, value, moves_left = self.model(
            boards,
            apply_log_softmax=False,
            return_moves_left=True,
        )
        loss, parts = self.criterion(
            {"policy": policy, "value": value, "moves_left": moves_left},
            targets,
            include_scalar_metrics=False,
            include_detached_scalar_metrics=True,
        )
        return loss, policy, value, moves_left, parts["_scalar_metrics"]
