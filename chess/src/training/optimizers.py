"""Optimizer construction for the chess training loops."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim.adamw import adamw as adamw_functional
from torch.optim._muon import _adjust_lr as muon_adjust_lr
from torch.optim._muon import _zeropower_via_newtonschulz

from src.models.architecture.nested_cnn_v10 import NestedResidualUnit


_ADAMW_DEFAULTS = {
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "amsgrad": False,
    "maximize": False,
    "foreach": None,
    "capturable": False,
    "differentiable": False,
    "decoupled_weight_decay": True,
}
_MUON_DEFAULTS = {
    "momentum": 0.95,
    "nesterov": True,
    "ns_coefficients": (3.4445, -4.7750, 2.0315),
    "muon_eps": 1e-7,
    "muon_ns_steps": 5,
    "muon_adjust_lr_fn": "match_rms_adamw",
}
_NORMUON_DEFAULTS = {
    "normuon_beta2": 0.95,
    "normuon_eps": 1e-10,
}


def normalize_optimizer_name(value: str | None) -> str:
    """Normalize a configured optimizer name, defaulting old configs to AdamW."""
    if value is None:
        return "adamw"
    normalized = str(value).strip().lower()
    if normalized not in {"adamw", "muon", "normuon"}:
        raise ValueError(
            f"Unsupported optimizer {value!r}. Choose 'adamw', 'muon', or 'normuon'."
        )
    return normalized


def is_muon_optimizer(value: str | None) -> bool:
    """Whether a policy uses the v10 Muon update for its selected layers."""
    return normalize_optimizer_name(value) in {"muon", "normuon"}


def normalize_normuon_axis(value: str | None = None) -> str:
    """Return the NorMuon normalization axis, defaulting legacy runs to rows."""
    if value is None:
        return "row"
    normalized = str(value).strip().lower()
    if normalized not in {"row", "column"}:
        raise ValueError(
            f"Unsupported NorMuon normalization axis {value!r}. "
            "Choose 'row' or 'column'."
        )
    return normalized


def _unwrap_training_model(model: nn.Module) -> nn.Module:
    current = model
    visited: set[int] = set()
    while id(current) not in visited:
        visited.add(id(current))
        nested = getattr(current, "_orig_mod", None)
        if nested is None:
            nested = getattr(current, "module", None)
        if nested is None and getattr(current, "_il_joint_objective", False):
            nested = getattr(current, "model", None)
        if not isinstance(nested, nn.Module):
            break
        current = nested
    return current


def _muon_parameter_ids(model: nn.Module) -> set[int]:
    underlying_model = _unwrap_training_model(model)
    architecture_id = str(getattr(underlying_model, "architecture_id", ""))
    if architecture_id != "nested_cnn_v10":
        raise ValueError(
            "Muon is currently supported only for nested_cnn_v10 inner residual "
            f"3x3 convolutions; received architecture_id={architecture_id!r}."
        )

    parameter_ids: set[int] = set()
    for module in underlying_model.modules():
        if isinstance(module, NestedResidualUnit):
            parameter_ids.add(id(module.conv1.weight))
            parameter_ids.add(id(module.conv2.weight))

    if not parameter_ids:
        raise ValueError(
            "Muon was selected for nested_cnn_v10, but the model has no inner "
            "residual units with 3x3 convolution weights."
        )
    return parameter_ids


def _normalized_param_groups(
    param_groups: Iterable[Tensor] | Iterable[Mapping[str, Any]] | Mapping[str, Any],
    *,
    lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    if isinstance(param_groups, Mapping):
        groups = [dict(param_groups, params=list(param_groups["params"]))]
    else:
        groups = list(param_groups)
    if not groups:
        raise ValueError("An optimizer requires at least one parameter group.")
    if isinstance(groups[0], Mapping):
        return [dict(group, params=list(group["params"])) for group in groups]
    return [{"params": groups, "lr": lr, "weight_decay": weight_decay}]


class ChessOptimizer(torch.optim.Optimizer):
    """One scheduler and GradScaler-compatible Muon/AdamW hybrid optimizer."""

    def __init__(
        self,
        param_groups: Iterable[Tensor] | Iterable[Mapping[str, Any]] | Mapping[str, Any],
        *,
        optimizer_name: str,
        lr: float,
        weight_decay: float,
        fused: bool,
        muon_parameter_ids: set[int] | None = None,
        normuon_axis: str | None = None,
    ) -> None:
        self.optimizer_policy = normalize_optimizer_name(optimizer_name)
        self.normuon_axis = normalize_normuon_axis(normuon_axis)
        if self.optimizer_policy != "normuon" and self.normuon_axis != "row":
            raise ValueError(
                "normuon_axis='column' is only supported when optimizer_name='normuon'."
            )
        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "fused": bool(fused),
            "normuon_axis": self.normuon_axis,
            **_ADAMW_DEFAULTS,
            **_MUON_DEFAULTS,
            **_NORMUON_DEFAULTS,
        }

        source_groups = _normalized_param_groups(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
        )
        selected_ids = muon_parameter_ids or set()
        prepared_groups: list[dict[str, Any]] = []
        for source_group in source_groups:
            parameters = list(source_group["params"])
            adamw_parameters = [
                parameter for parameter in parameters
                if self.optimizer_policy == "adamw"
                or id(parameter) not in selected_ids
            ]
            muon_parameters = [
                parameter for parameter in parameters
                if is_muon_optimizer(self.optimizer_policy)
                and id(parameter) in selected_ids
            ]

            if adamw_parameters:
                prepared_groups.append(
                    {
                        **source_group,
                        "params": adamw_parameters,
                        "_chess_optimizer_kind": "adamw",
                        "normuon_axis": self.normuon_axis,
                    }
                )
            if muon_parameters:
                prepared_groups.append(
                    {
                        **source_group,
                        "params": muon_parameters,
                        "_chess_optimizer_kind": "muon",
                        "normuon_axis": self.normuon_axis,
                    }
                )

        if not prepared_groups:
            raise ValueError("The optimizer has no parameters in its parameter groups.")

        super().__init__(prepared_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Run AdamW and Muon-family groups as one atomic optimizer step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["_chess_optimizer_kind"] == "muon":
                self._step_muon_group(group)
            else:
                self._step_adamw_group(group)
        return loss

    def _step_adamw_group(self, group: dict[str, Any]) -> None:
        parameters: list[Tensor] = []
        gradients: list[Tensor] = []
        exp_avgs: list[Tensor] = []
        exp_avg_sqs: list[Tensor] = []
        max_exp_avg_sqs: list[Tensor] = []
        state_steps: list[Tensor] = []

        capturable_or_fused = bool(group["capturable"] or group["fused"])
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients.")

            state = self.state[parameter]
            if not state:
                state["step"] = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=parameter.device if capturable_or_fused else "cpu",
                )
                state["exp_avg"] = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format
                )
                state["exp_avg_sq"] = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format
                )
                if group["amsgrad"]:
                    state["max_exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )

            parameters.append(parameter)
            gradients.append(gradient)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            if group["amsgrad"]:
                max_exp_avg_sqs.append(state["max_exp_avg_sq"])
            state_steps.append(state["step"])

        if not parameters:
            return

        adamw_functional(
            parameters,
            gradients,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            foreach=group["foreach"],
            capturable=group["capturable"],
            differentiable=group["differentiable"],
            fused=group["fused"],
            amsgrad=group["amsgrad"],
            beta1=group["betas"][0],
            beta2=group["betas"][1],
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
        )

    @staticmethod
    def _flatten_muon_parameter(
        parameter: Tensor,
        *,
        channels_last: bool,
    ) -> Tensor:
        if parameter.ndim != 4:
            raise ValueError(
                "Muon is restricted to v10 3x3 convolution weights, which must "
                f"be four-dimensional. Received shape {tuple(parameter.shape)}."
            )
        ordered = parameter.permute(0, 2, 3, 1) if channels_last else parameter
        return ordered.reshape(parameter.shape[0], -1)

    @staticmethod
    def _batched_zeropower_via_newtonschulz(
        gradients: Tensor,
        coefficients: tuple[float, float, float],
        steps: int,
        eps: float,
    ) -> Tensor:
        """Orthogonalize same-shape CUDA matrices in one batched ATen pass."""
        if gradients.ndim != 3:
            raise ValueError("Batched Muon gradients must have shape (N, M, K).")
        if steps >= 100:
            raise ValueError("Number of steps must be less than 100 for efficiency.")
        if len(coefficients) != 3:
            raise ValueError("Muon Newton-Schulz coefficients must have length 3.")

        a, b, c = coefficients
        orthogonalized = gradients.bfloat16()
        transpose = gradients.shape[1] > gradients.shape[2]
        if transpose:
            orthogonalized = orthogonalized.transpose(1, 2)
        norms = orthogonalized.norm(dim=(1, 2), keepdim=True).clamp(min=eps)
        orthogonalized.div_(norms)

        for _ in range(steps):
            gram = torch.bmm(orthogonalized, orthogonalized.transpose(1, 2))
            gram_update = torch.baddbmm(
                gram,
                gram,
                gram,
                beta=b,
                alpha=c,
            )
            orthogonalized = torch.baddbmm(
                orthogonalized,
                gram_update,
                orthogonalized,
                beta=a,
            )

        if transpose:
            orthogonalized = orthogonalized.transpose(1, 2)
        return orthogonalized

    @staticmethod
    @torch.no_grad()
    def _normalize_normuon_updates(
        parameters: list[Tensor],
        orthogonalized_matrices: list[Tensor],
        states: list[Tensor],
        channels_last: list[bool],
        group: dict[str, Any],
    ) -> list[Tensor]:
        """Apply NorMuon row scaling while preserving each matrix's Frobenius norm.

        Statistics are accumulated in FP32, even when Newton–Schulz produced
        BF16 updates. The common v10 shape is handled as one batched ATen
        computation; a per-matrix ATen path supports other valid v10 widths.
        """
        beta2 = float(group["normuon_beta2"])
        eps = float(group["normuon_eps"])
        if group["normuon_axis"] == "column":
            return ChessOptimizer._normalize_normuon_columns(
                parameters,
                orthogonalized_matrices,
                states,
                channels_last,
                beta2,
                eps,
            )
        compatible_batch = (
            len(parameters) > 1
            and all(
                parameter.grad.dtype == parameters[0].grad.dtype
                for parameter in parameters
            )
            and all(
                matrix.shape == orthogonalized_matrices[0].shape
                and matrix.device == orthogonalized_matrices[0].device
                for matrix in orthogonalized_matrices
            )
        )

        if compatible_batch:
            # Match the gradient's dtype before computing row statistics, as
            # the official implementation casts the orthogonalized update back
            # to the gradient dtype before its NorMuon normalization.
            updates = torch.stack(orthogonalized_matrices).to(
                dtype=parameters[0].grad.dtype
            ).float()
            row_mean_square = updates.square().mean(dim=-1, keepdim=True)
            torch._foreach_lerp_(states, list(row_mean_square.unbind(0)), 1.0 - beta2)
            row_scales = torch.stack(states).sqrt().add_(eps).reciprocal_()
            original_row_sum = row_mean_square.sum(dim=1, keepdim=True)
            scaled_row_sum = (row_mean_square * row_scales.square()).sum(
                dim=1, keepdim=True
            )
            norm_restore = original_row_sum.sqrt().div_(
                scaled_row_sum.sqrt().add_(eps)
            )
            updates.mul_(row_scales.mul_(norm_restore))
            return [
                update.to(dtype=parameter.grad.dtype)
                for parameter, update in zip(parameters, updates.unbind(0))
            ]

        normalized: list[Tensor] = []
        for parameter, update, second_moment in zip(
            parameters, orthogonalized_matrices, states
        ):
            update_fp32 = update.to(dtype=parameter.grad.dtype).float()
            row_mean_square = update_fp32.square().mean(dim=-1, keepdim=True)
            second_moment.lerp_(row_mean_square, 1.0 - beta2)
            row_scale = second_moment.sqrt().add_(eps).reciprocal_()
            original_row_sum = row_mean_square.sum()
            scaled_row_sum = (row_mean_square * row_scale.square()).sum()
            norm_restore = original_row_sum.sqrt().div_(
                scaled_row_sum.sqrt().add_(eps)
            )
            update_fp32.mul_(row_scale).mul_(norm_restore)
            normalized.append(update_fp32.to(dtype=parameter.grad.dtype))
        return normalized

    @staticmethod
    @torch.no_grad()
    def _normalize_normuon_columns(
        parameters: list[Tensor],
        orthogonalized_matrices: list[Tensor],
        states: list[Tensor],
        channels_last: list[bool],
        beta2: float,
        eps: float,
    ) -> list[Tensor]:
        """Normalize columns using canonical OIHW column ordering.

        Channels-last Muon matrices flatten columns as HWI for Newton–Schulz,
        while optimizer state must keep referring to the same physical weights
        after a checkpoint is loaded into an OIHW or channels-last model.
        Convert only the column-normalization view to canonical OIHW order.
        """
        compatible_batch = (
            len(parameters) > 1
            and all(parameter.shape == parameters[0].shape for parameter in parameters)
            and all(parameter.grad.dtype == parameters[0].grad.dtype for parameter in parameters)
            and all(matrix.shape == orthogonalized_matrices[0].shape for matrix in orthogonalized_matrices)
            and all(matrix.device == orthogonalized_matrices[0].device for matrix in orthogonalized_matrices)
            and all(layout == channels_last[0] for layout in channels_last)
        )

        if compatible_batch:
            updates = torch.stack(orthogonalized_matrices).to(
                dtype=parameters[0].grad.dtype
            ).float()
            if channels_last[0]:
                parameter = parameters[0]
                canonical_view = updates.reshape(
                    len(parameters),
                    parameter.shape[0],
                    parameter.shape[2],
                    parameter.shape[3],
                    parameter.shape[1],
                ).permute(0, 1, 4, 2, 3)
                column_mean_square = canonical_view.square().mean(
                    dim=1, keepdim=True
                ).reshape(len(parameters), 1, -1)
            else:
                column_mean_square = updates.square().mean(dim=1, keepdim=True)
            torch._foreach_lerp_(
                states,
                list(column_mean_square.unbind(0)),
                1.0 - beta2,
            )
            column_scales = torch.stack(states).sqrt().add_(eps).reciprocal_()
            original_column_sum = column_mean_square.sum(dim=2, keepdim=True)
            scaled_column_sum = (column_mean_square * column_scales.square()).sum(
                dim=2, keepdim=True
            )
            norm_restore = original_column_sum.sqrt().div_(
                scaled_column_sum.sqrt().add_(eps)
            )
            if channels_last[0]:
                parameter = parameters[0]
                layout_scales = column_scales.reshape(
                    len(parameters),
                    1,
                    parameter.shape[1],
                    parameter.shape[2],
                    parameter.shape[3],
                ).permute(0, 1, 3, 4, 2).reshape(len(parameters), 1, -1)
            else:
                layout_scales = column_scales
            updates.mul_(layout_scales.mul_(norm_restore))
            return [
                update.to(dtype=parameter.grad.dtype)
                for parameter, update in zip(parameters, updates.unbind(0))
            ]

        normalized: list[Tensor] = []
        for parameter, update, second_moment, layout in zip(
            parameters, orthogonalized_matrices, states, channels_last
        ):
            if layout:
                canonical_view = update.reshape(
                    parameter.shape[0],
                    parameter.shape[2],
                    parameter.shape[3],
                    parameter.shape[1],
                ).permute(0, 3, 1, 2)
                column_mean_square = canonical_view.float().square().mean(
                    dim=0, keepdim=True
                ).reshape(1, -1)
            else:
                update_fp32 = update.to(dtype=parameter.grad.dtype).float()
                column_mean_square = update_fp32.square().mean(
                    dim=0, keepdim=True
                )
            second_moment.lerp_(column_mean_square, 1.0 - beta2)
            column_scale = second_moment.sqrt().add_(eps).reciprocal_()
            original_column_sum = column_mean_square.sum()
            scaled_column_sum = (column_mean_square * column_scale.square()).sum()
            norm_restore = original_column_sum.sqrt().div_(
                scaled_column_sum.sqrt().add_(eps)
            )
            if layout:
                layout_scale = column_scale.reshape(
                    1,
                    parameter.shape[1],
                    parameter.shape[2],
                    parameter.shape[3],
                ).permute(0, 2, 3, 1).reshape(1, -1)
                update_fp32 = update.to(dtype=parameter.grad.dtype).float()
            else:
                layout_scale = column_scale
            update_fp32.mul_(layout_scale).mul_(norm_restore)
            normalized.append(update_fp32.to(dtype=parameter.grad.dtype))
        return normalized

    @torch.no_grad()
    def _step_muon_group(self, group: dict[str, Any]) -> None:
        parameters: list[Tensor] = []
        updates: list[Tensor] = []
        normuon_states: list[Tensor] = []
        uses_normuon = self.optimizer_policy == "normuon"

        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients.")
            if gradient.shape != parameter.shape:
                raise RuntimeError("Muon gradient shape does not match its parameter.")

            state = self.state[parameter]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    parameter,
                    memory_format=torch.preserve_format,
                )
            if uses_normuon and "normuon_second_moment" not in state:
                state_shape = (
                    (parameter.shape[0], 1)
                    if self.normuon_axis == "row"
                    else (1, parameter[0].numel())
                )
                state["normuon_second_moment"] = torch.zeros(
                    state_shape,
                    dtype=torch.float32,
                    device=parameter.device,
                )

            channels_last = parameter.is_contiguous(
                memory_format=torch.channels_last
            )
            if not channels_last and not parameter.is_contiguous():
                raise ValueError(
                    "Muon convolution weights must use contiguous or channels_last "
                    f"memory format. Received strides {parameter.stride()}."
                )

            parameters.append(parameter)
            if uses_normuon:
                normuon_states.append(state["normuon_second_moment"])
            state["momentum_buffer"].lerp_(gradient, 1.0 - group["momentum"])
            updates.append(
                gradient.lerp(state["momentum_buffer"], group["momentum"])
                if group["nesterov"]
                else state["momentum_buffer"]
            )

        if not parameters:
            return

        channels_last = [
            parameter.is_contiguous(memory_format=torch.channels_last)
            for parameter in parameters
        ]
        update_matrices = [
            self._flatten_muon_parameter(update, channels_last=layout)
            for update, layout in zip(updates, channels_last)
        ]
        homogeneous_cuda_group = (
            parameters[0].device.type == "cuda"
            and len(parameters) > 1
            and all(
                parameter.shape == parameters[0].shape
                and parameter.device == parameters[0].device
                and parameter.dtype == parameters[0].dtype
                for parameter in parameters
            )
        )
        if homogeneous_cuda_group:
            orthogonalized_matrices = self._batched_zeropower_via_newtonschulz(
                torch.stack(update_matrices),
                group["ns_coefficients"],
                group["muon_ns_steps"],
                group["muon_eps"],
            ).unbind(0)
        else:
            orthogonalized_matrices = [
                _zeropower_via_newtonschulz(
                    update_matrix,
                    group["ns_coefficients"],
                    group["muon_ns_steps"],
                    group["muon_eps"],
                )
                for update_matrix in update_matrices
            ]

        if uses_normuon:
            orthogonalized_matrices = self._normalize_normuon_updates(
                parameters,
                list(orthogonalized_matrices),
                normuon_states,
                channels_last,
                group,
            )

        for parameter, update_matrix, layout in zip(
            parameters,
            orthogonalized_matrices,
            channels_last,
        ):
            adjusted_lr = muon_adjust_lr(
                group["lr"],
                group["muon_adjust_lr_fn"],
                torch.Size((parameter.shape[0], parameter[0].numel())),
            )
            parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
            if layout:
                update_tensor = update_matrix.reshape(
                    parameter.shape[0],
                    parameter.shape[2],
                    parameter.shape[3],
                    parameter.shape[1],
                ).permute(0, 3, 1, 2)
            else:
                update_tensor = update_matrix.reshape_as(parameter)
            parameter.add_(update_tensor, alpha=-adjusted_lr)

    def state_dict(self):
        state = super().state_dict()
        state["optimizer_policy"] = self.optimizer_policy
        if self.optimizer_policy == "normuon":
            state["normuon_axis"] = self.normuon_axis
        return state

    def load_state_dict(self, state_dict):
        validate_optimizer_checkpoint(self, state_dict)
        compatible_state = dict(state_dict)
        compatible_state.pop("optimizer_policy", None)
        compatible_state.pop("normuon_axis", None)
        group_kinds = [
            group["_chess_optimizer_kind"] for group in self.param_groups
        ]
        normuon_states = []
        if self.optimizer_policy == "normuon":
            saved_state = state_dict.get("state", {})
            for saved_group, current_group in zip(
                state_dict["param_groups"], self.param_groups
            ):
                for saved_parameter, parameter in zip(
                    saved_group["params"], current_group["params"]
                ):
                    parameter_state = saved_state.get(saved_parameter, {})
                    second_moment = parameter_state.get("normuon_second_moment")
                    if second_moment is not None:
                        normuon_states.append((parameter, second_moment))
        super().load_state_dict(compatible_state)
        for group, kind in zip(self.param_groups, group_kinds):
            group["_chess_optimizer_kind"] = kind
            group["normuon_axis"] = self.normuon_axis
        # Optimizer.load_state_dict normally casts floating state to parameter
        # dtype. NorMuon statistics are intentionally FP32 even for BF16 model
        # parameters, so restore those buffers from the uncast checkpoint.
        for parameter, second_moment in normuon_states:
            self.state[parameter]["normuon_second_moment"] = second_moment.to(
                device=parameter.device,
                dtype=torch.float32,
            )


def validate_optimizer_checkpoint(
    optimizer: torch.optim.Optimizer,
    state_dict: Mapping[str, Any],
) -> None:
    """Reject optimizer moments saved under a different optimization policy."""
    saved_policy = normalize_optimizer_name(state_dict.get("optimizer_policy"))
    requested_policy = normalize_optimizer_name(
        getattr(optimizer, "optimizer_policy", "adamw")
    )
    if saved_policy != requested_policy:
        raise ValueError(
            "Optimizer checkpoint policy mismatch: checkpoint uses "
            f"{saved_policy!r}, but the current run is configured for "
            f"{requested_policy!r}. Start with fresh optimizer state or select "
            "the checkpoint's optimizer."
        )
    if requested_policy == "normuon":
        saved_axis = normalize_normuon_axis(state_dict.get("normuon_axis"))
        requested_axis = normalize_normuon_axis(
            getattr(optimizer, "normuon_axis", None)
        )
        if saved_axis != requested_axis:
            raise ValueError(
                "Optimizer checkpoint NorMuon axis mismatch: checkpoint uses "
                f"{saved_axis!r}, but the current run is configured for "
                f"{requested_axis!r}. Start with fresh optimizer state or select "
                "the checkpoint's NorMuon axis."
            )


def build_chess_optimizer(
    model: nn.Module,
    param_groups: Iterable[Tensor] | Iterable[Mapping[str, Any]] | Mapping[str, Any],
    *,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    fused: bool,
    normuon_axis: str | None = None,
) -> torch.optim.Optimizer:
    """Build AdamW or a v10 Muon-family/AdamW hybrid with supplied groups."""
    policy = normalize_optimizer_name(optimizer_name)
    axis = normalize_normuon_axis(normuon_axis)
    if policy != "normuon" and axis != "row":
        raise ValueError(
            "normuon_axis='column' is only supported when optimizer_name='normuon'."
        )
    if policy == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            fused=fused,
        )
        optimizer.optimizer_policy = policy
        optimizer.normuon_axis = axis
        optimizer.register_state_dict_post_hook(_add_optimizer_policy)
        optimizer.register_load_state_dict_pre_hook(_validate_optimizer_policy)
        return optimizer

    selected_ids = _muon_parameter_ids(model)
    return ChessOptimizer(
        param_groups,
        optimizer_name=policy,
        lr=lr,
        weight_decay=weight_decay,
        fused=fused,
        muon_parameter_ids=selected_ids,
        normuon_axis=axis,
    )


def _add_optimizer_policy(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
) -> None:
    state_dict["optimizer_policy"] = normalize_optimizer_name(
        getattr(optimizer, "optimizer_policy", "adamw")
    )


def _validate_optimizer_policy(
    optimizer: torch.optim.Optimizer,
    state_dict: Mapping[str, Any],
) -> None:
    validate_optimizer_checkpoint(optimizer, state_dict)
