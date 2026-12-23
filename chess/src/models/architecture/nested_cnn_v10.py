"""Nested residual CNN for the planes_history_v2 chess input contract."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.inference.prediction import predict_single_position
from src.models.data.se_cnn_v9.policy import policy_index_maps
from src.models.data.nested_cnn_v10.encoder import (
    input_planes as encoder_input_planes,
    normalize_repetition_plane_mode,
)
from src.models.contracts import (
    normalize_v10_dropout_config,
    resolve_v10_drop_path_rates,
)


ACTIVATION_ID = "silu_v1"
REPLY_POLICY_HEAD_ID = "action_conditioned_spatial_v1"


class CoordConv2d(nn.Module):
    """3x3 stem convolution with fixed normalized board coordinates."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, 3, padding=1, bias=False)
        axis = torch.linspace(-1.0, 1.0, 8)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coord_x", xx[None, None].contiguous(), persistent=False)
        self.register_buffer("coord_y", yy[None, None].contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        coords = torch.cat((self.coord_x, self.coord_y), dim=1).to(dtype=x.dtype)
        coords = coords.expand(batch, -1, -1, -1)
        return self.conv(torch.cat((x, coords), dim=1))


class GlobalPoolBias(nn.Module):
    """Project global channel means and maxima into an additive feature bias."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.projection = nn.Linear(2 * in_channels, out_channels)
        # Start as a neutral residual/context path; the projection learns its bias.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        x: torch.Tensor,
        pooled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pooled is None:
            pooled = torch.cat((x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))), dim=1)
        return self.projection(pooled)[:, :, None, None]


class GatedGlobalPoolAffine(nn.Module):
    """Identity-initialized global mean/max affine modulation of a trunk map.

    The projection emits per-channel gate logits followed by an additive
    shift. ``2 * sigmoid(0)`` is exactly one, so zero initialization preserves
    the original residual path while allowing context to learn both
    multiplicative and additive corrections.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.projection = nn.Linear(2 * self.channels, 2 * self.channels)
        self.reset_identity()

    def reset_identity(self) -> None:
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        x: torch.Tensor,
        pooled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pooled is None:
            if self.training and x.dtype == torch.bfloat16:
                # Inductor can generate non-finite input gradients when this
                # BF16 max reduction is fused with its convolution producer.
                # Accumulate the pool in FP32, then restore the pooled dtype
                # before projection; forward values remain BF16.
                pool_source = x.float()
                pooled = torch.cat(
                    (
                        pool_source.mean(dim=(-2, -1)),
                        pool_source.amax(dim=(-2, -1)),
                    ),
                    dim=1,
                ).to(dtype=x.dtype)
            else:
                pooled = torch.cat(
                    (x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))), dim=1
                )
        gate_logits, shift = self.projection(pooled).split(self.channels, dim=1)
        scale = 2.0 * torch.sigmoid(gate_logits)
        return x * scale[:, :, None, None] + shift[:, :, None, None]


class DirectionalRankFileContext(nn.Module):
    """Add board-centered means along ranks, files and optionally diagonals."""

    def __init__(self, channels: int, include_diagonals: bool = False) -> None:
        super().__init__()
        self.channels = int(channels)
        if self.channels < 1:
            raise ValueError("directional context requires positive channels")
        # Channel gains are a direct low-cost projection of the two pooled
        # axes. Zero initialization keeps the residual path exactly neutral.
        self.rank_gain = nn.Parameter(torch.zeros(self.channels))
        self.file_gain = nn.Parameter(torch.zeros(self.channels))
        self.register_parameter(
            "diagonal_gain",
            nn.Parameter(torch.zeros(self.channels)) if include_diagonals else None,
        )
        self.register_buffer(
            "diagonal_context_matrix",
            self._make_diagonal_context_matrix() if include_diagonals else None,
            persistent=False,
        )

    @staticmethod
    def _make_diagonal_context_matrix() -> torch.Tensor:
        """Pool both true-length diagonals and fold board centering into M."""
        matrix = torch.zeros((64, 64), dtype=torch.float32)
        squares = [(rank, file) for rank in range(8) for file in range(8)]
        for target, (rank, file) in enumerate(squares):
            descending = [
                source
                for source, (other_rank, other_file) in enumerate(squares)
                if other_rank - other_file == rank - file
            ]
            ascending = [
                source
                for source, (other_rank, other_file) in enumerate(squares)
                if other_rank + other_file == rank + file
            ]
            matrix[target, descending] += 0.5 / len(descending)
            matrix[target, ascending] += 0.5 / len(ascending)
        # Every row of the pooling matrix sums to one, so this constant term
        # is exactly equivalent to subtracting the board mean after pooling.
        matrix.sub_(1.0 / 64.0)
        return matrix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[-2:] != (8, 8):
            raise ValueError(
                f"Directional context expects (B,C,8,8), got {tuple(x.shape)}"
            )
        rank_means = x.mean(dim=-1)
        file_means = x.mean(dim=-2)
        board_mean = rank_means.mean(dim=-1, keepdim=True)
        rank_gain = self.rank_gain.to(dtype=rank_means.dtype)
        file_gain = self.file_gain.to(dtype=file_means.dtype)
        rank_context = (rank_means - board_mean) * rank_gain.view(1, -1, 1)
        file_context = (file_means - board_mean) * file_gain.view(1, -1, 1)
        result = x + rank_context.unsqueeze(-1) + file_context.unsqueeze(-2)
        if self.diagonal_gain is None:
            return result

        batch = x.shape[0]
        flat = x.permute(0, 2, 3, 1).reshape(batch, 64, self.channels)
        diagonal_context = torch.matmul(self.diagonal_context_matrix, flat)
        diagonal_gain = self.diagonal_gain.to(dtype=diagonal_context.dtype)
        diagonal_context = diagonal_context * diagonal_gain.view(1, 1, -1)
        diagonal_context = diagonal_context.reshape(batch, 8, 8, self.channels)
        diagonal_context = diagonal_context.permute(0, 3, 1, 2)
        return result + diagonal_context


class FixedVarianceScale(nn.Module):
    """Fixed FVI scale followed by a learned per-channel offset."""

    def __init__(self, scale: float, channels: int) -> None:
        super().__init__()
        self.scale_factor = float(scale)
        if int(channels) < 1:
            raise ValueError("FVI scale requires a positive channel count")
        self.beta = nn.Parameter(torch.zeros(int(channels)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale_factor == 1.0:
            scaled = x
        else:
            scaled = x * self.scale_factor
        beta = self.beta.to(dtype=x.dtype).view(1, -1, 1, 1)
        return scaled + beta


class _FVIInferenceScale(nn.Module):
    """Parameter-free scalar FVI operation retained only in an eval copy."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale_factor = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.scale_factor == 1.0 else x * self.scale_factor


class _FVIInferenceAffine(nn.Module):
    """Frozen scale and offset retained directly before a nonlinearity."""

    def __init__(self, scale: float, offset: torch.Tensor) -> None:
        super().__init__()
        self.scale_factor = float(scale)
        with torch.inference_mode(False), torch.no_grad():
            frozen_offset = offset.detach().clone()
            self.register_buffer("offset", frozen_offset)
            self.register_buffer(
                "_offset_bfloat16",
                frozen_offset.to(dtype=torch.bfloat16),
                persistent=False,
            )
            self.register_buffer(
                "_offset_float16",
                frozen_offset.to(dtype=torch.float16),
                persistent=False,
            )

    def _refresh_dtype_caches(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            self._buffers["_offset_bfloat16"] = self.offset.detach().to(
                dtype=torch.bfloat16
            )
            self._buffers["_offset_float16"] = self.offset.detach().to(
                dtype=torch.float16
            )

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        self._refresh_dtype_caches()
        return result

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._refresh_dtype_caches()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scaled = x if self.scale_factor == 1.0 else x * self.scale_factor
        if x.dtype == torch.bfloat16 and self._offset_bfloat16.dtype == x.dtype:
            offset = self._offset_bfloat16
        elif x.dtype == torch.float16 and self._offset_float16.dtype == x.dtype:
            offset = self._offset_float16
        else:
            offset = self.offset.to(dtype=x.dtype)
        return scaled + offset.view(1, -1, 1, 1)


class NestedResidualUnit(nn.Module):
    """Two pre-activation 3x3 convolutions with an inner identity skip."""

    def __init__(
        self,
        channels: int,
        inner_index: int,
    ) -> None:
        super().__init__()
        # The inner residual stream starts at variance 1. Each previous inner
        # unit adds one approximately independent unit-variance residual.
        self.norm1 = FixedVarianceScale(
            1.0 / math.sqrt(inner_index + 1.0),
            channels
        )
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.reparam_conv1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm2 = FixedVarianceScale(1.0, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.reparam_conv2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.register_buffer("_eval_conv1_weight", None, persistent=False)
        self.register_buffer("_eval_conv2_weight", None, persistent=False)
        self._reparameterized_eval = False
        self._eval_source_weight_versions = None
        self._managed_compiled_reparameterization = False
        self._eval_weight_dtype: torch.dtype | None = None

    def _source_weight_versions(self):
        if self.reparam_conv1 is None or self.reparam_conv2 is None:
            return None
        try:
            return (
                self.conv1.weight._version,
                self.reparam_conv1.weight._version,
                self.conv2.weight._version,
                self.reparam_conv2.weight._version,
            )
        except RuntimeError as exc:
            if "Inference tensors do not track version counter" not in str(exc):
                raise
            return None

    @staticmethod
    def _cache_fused_weight(
        destination: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        if (
            destination is not None
            and not destination.is_inference()
            and destination.shape == weight.shape
            and destination.device == weight.device
            and destination.dtype == weight.dtype
        ):
            with torch.no_grad():
                destination.copy_(weight)
            return destination
        return weight.detach()

    def _refresh_eval_reparameterization(self) -> None:
        if self.reparam_conv1 is None or self.reparam_conv2 is None:
            self._clear_eval_reparameterization()
            return
        with torch.inference_mode(False), torch.no_grad():
            fused_conv1 = self.conv1.weight.detach().clone()
            fused_conv1[:, :, 1, 1].add_(
                self.reparam_conv1.weight.detach()[:, :, 0, 0].to(
                    dtype=fused_conv1.dtype
                )
            )
            fused_conv2 = self.conv2.weight.detach().clone()
            fused_conv2[:, :, 1, 1].add_(
                self.reparam_conv2.weight.detach()[:, :, 0, 0].to(
                    dtype=fused_conv2.dtype
                )
            )
            # Match autocast: round only the sum, never the two source kernels.
            if self._eval_weight_dtype is not None:
                fused_conv1 = fused_conv1.to(dtype=self._eval_weight_dtype)
                fused_conv2 = fused_conv2.to(dtype=self._eval_weight_dtype)
            self._buffers["_eval_conv1_weight"] = self._cache_fused_weight(
                self._eval_conv1_weight, fused_conv1
            )
            self._buffers["_eval_conv2_weight"] = self._cache_fused_weight(
                self._eval_conv2_weight, fused_conv2
            )
        self._reparameterized_eval = True
        self._eval_source_weight_versions = self._source_weight_versions()

    def _clear_eval_reparameterization(self) -> None:
        self._eval_weight_dtype = None
        if (
            not self._reparameterized_eval
            and self._eval_conv1_weight is None
            and self._eval_conv2_weight is None
        ):
            return
        self._reparameterized_eval = False
        self._eval_source_weight_versions = None
        self._buffers["_eval_conv1_weight"] = None
        self._buffers["_eval_conv2_weight"] = None

    def invalidate_reparameterization_cache(self) -> None:
        """Refresh fused kernels after external in-place parameter updates."""
        if self.training:
            self._clear_eval_reparameterization()
        else:
            self._refresh_eval_reparameterization()

    def _ensure_reparameterization_mode(self) -> None:
        if self.training:
            self._managed_compiled_reparameterization = False
            self._clear_eval_reparameterization()
        elif self.reparam_conv1 is None or self.reparam_conv2 is None:
            self._clear_eval_reparameterization()
        elif not self._reparameterized_eval:
            self._refresh_eval_reparameterization()
        elif not torch.compiler.is_compiling():
            if self._eval_source_weight_versions != self._source_weight_versions():
                self._refresh_eval_reparameterization()

    def train(self, mode: bool = True):
        result = super().train(mode)
        self._managed_compiled_reparameterization = False
        if self._eval_weight_dtype is not None:
            # A fresh eval() outside the server may run without autocast.
            self._clear_eval_reparameterization()
        self._ensure_reparameterization_mode()
        return result

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        if self._reparameterized_eval:
            self._refresh_eval_reparameterization()
        return result

    def _conv_with_optional_pointwise(
        self,
        x: torch.Tensor,
        spatial_conv: nn.Conv2d,
        pointwise_conv: nn.Conv2d | None,
        cached_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        use_cache = self._reparameterized_eval and not torch.is_grad_enabled() and (
            not torch.compiler.is_compiling()
            or self._managed_compiled_reparameterization
        )
        if use_cache:
            fused_weight = cached_weight
        elif pointwise_conv is not None:
            # Sum live parameters so training keeps gradients to both branches.
            fused_weight = spatial_conv.weight + F.pad(
                pointwise_conv.weight,
                (1, 1, 1, 1),
            )
        else:
            return spatial_conv(x)

        return F.conv2d(
            x,
            fused_weight,
            bias=None,
            stride=spatial_conv.stride,
            padding=spatial_conv.padding,
            dilation=spatial_conv.dilation,
            groups=spatial_conv.groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_reparameterization_mode()
        first_input = F.silu(self.norm1(x), inplace=False)
        residual = self._conv_with_optional_pointwise(
            first_input,
            self.conv1,
            self.reparam_conv1,
            self._eval_conv1_weight,
        )
        second_input = F.silu(self.norm2(residual), inplace=False)
        residual = self._conv_with_optional_pointwise(
            second_input,
            self.conv2,
            self.reparam_conv2,
            self._eval_conv2_weight,
        )
        return x + residual


class NestedResidualBlock(nn.Module):
    """Wide outer residual around a narrower nested residual tower."""

    def __init__(
        self,
        trunk_channels: int,
        bottleneck_channels: int,
        inner_units: int,
        use_global_pool: bool,
        outer_index: int,
    ) -> None:
        super().__init__()
        # At outer block i, the trunk contains the unit-variance stem plus i
        # residual updates. Reset that accumulated scale before reducing.
        self.reduce_norm = FixedVarianceScale(
            1.0 / math.sqrt(outer_index + 1.0),
            trunk_channels
        )
        self.reduce = nn.Conv2d(trunk_channels, bottleneck_channels, 1, bias=False)
        self.inner_units = nn.Sequential(
            *(
                NestedResidualUnit(
                    bottleneck_channels,
                    i,
                )
                for i in range(inner_units)
            )
        )
        self.global_pool = (
            GatedGlobalPoolAffine(bottleneck_channels)
            if use_global_pool
            else None
        )
        # Each nested residual unit adds one unit-variance residual.
        self.expand_norm = FixedVarianceScale(
            1.0 / math.sqrt(inner_units + 1.0),
            bottleneck_channels
        )
        self.expand = nn.Conv2d(bottleneck_channels, trunk_channels, 1, bias=False)
        self.output_norm = FixedVarianceScale(1.0, trunk_channels)

    def _drop_path(self, x: torch.Tensor, rate: float) -> torch.Tensor:
        if rate <= 0.0 or not self.training:
            return x
        keep = 1.0 - rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep

    def forward(
        self,
        x: torch.Tensor,
        *,
        drop_path_rate: float = 0.0,
    ) -> torch.Tensor:
        residual = self.reduce(F.silu(self.reduce_norm(x), inplace=False))
        residual = self.inner_units(residual)
        if self.global_pool is not None:
            residual = self.global_pool(residual)
        residual = self.expand(
            F.silu(self.expand_norm(residual), inplace=False)
        )
        residual = self.output_norm(residual)
        return x + self._drop_path(residual, drop_path_rate)


class NestedCNNV10(nn.Module):
    """Residual v10 chess CNN with FVI, reparameterization and WDL heads."""

    ACTION_PLANES = 73
    ACTION_SIZE = 1858
    REQUIRED_VERSION = "v10"
    supports_training_aux = True

    def __init__(self, config: dict, input_planes: int | None = None) -> None:
        super().__init__()
        self._reparameterization_mode_training = True
        model_cfg = dict(config.get("model", {}) or {})
        self.model_version = str(model_cfg.get("version", "v10"))
        self.architecture_id = "nested_cnn_v10"
        self.model_config = model_cfg
        self.activation_id = str(model_cfg.get("activation_id", ACTIVATION_ID))
        if self.activation_id != ACTIVATION_ID:
            raise ValueError(
                "nested_cnn_v10 requires model.activation_id='silu_v1'; "
                f"received {self.activation_id!r}."
            )
        if self.model_version != self.REQUIRED_VERSION:
            raise ValueError(
                "nested_cnn_v10 requires model.version='v10'. "
                f"Received version={self.model_version!r}; start a fresh v10 run "
                "instead of resuming an older checkpoint."
            )
        self.normalization_mode = str(model_cfg.get("normalization_mode", ""))
        if self.normalization_mode != "fixed_variance_one_bn":
            raise ValueError(
                "nested_cnn_v10 requires normalization_mode="
                "'fixed_variance_one_bn'"
            )
        self.policy_head_normalization = str(
            model_cfg.get("policy_head_normalization", "fixed_variance")
        ).strip().lower()
        if self.policy_head_normalization not in {
            "fixed_variance",
            "group_norm_8_v1",
        }:
            raise ValueError(
                "nested_cnn_v10 policy_head_normalization must be "
                "'fixed_variance' or 'group_norm_8_v1'."
            )
        if not bool(model_cfg.get("auxiliary_soft_policy", False)):
            raise ValueError("nested_cnn_v10 requires auxiliary_soft_policy=true")
        self._is_fvi_inference_copy = False
        self.bn_head_loss_weight = float(model_cfg.get("bn_head_loss_weight", 0.8))
        self.bn_epsilon = float(model_cfg.get("bn_epsilon", 1e-5))
        if not math.isfinite(self.bn_epsilon) or self.bn_epsilon <= 0.0:
            raise ValueError("bn_epsilon must be a finite positive number")
        self.model_config["bn_epsilon"] = self.bn_epsilon
        self.value_hidden_init = str(
            model_cfg.get("value_hidden_init", "fan_in_he")
        ).strip().lower()
        if self.value_hidden_init != "fan_in_he":
            raise ValueError(
                "nested_cnn_v10 requires value_hidden_init='fan_in_he'"
            )
        self.inner_block_variant = str(
            model_cfg.get("inner_block_variant", "repvgg_1x1_v1")
        ).strip().lower()
        if self.inner_block_variant != "repvgg_1x1_v1":
            raise ValueError(
                "nested_cnn_v10 requires inner_block_variant='repvgg_1x1_v1'"
            )
        self.reply_policy_head_id = str(
            model_cfg.get("reply_policy_head_id", "")
        ).strip().lower()
        if self.reply_policy_head_id != REPLY_POLICY_HEAD_ID:
            raise ValueError(
                "nested_cnn_v10 requires model.reply_policy_head_id="
                f"{REPLY_POLICY_HEAD_ID!r}; start a fresh v10 run."
            )
        self.soft_policy_temperature = float(
            model_cfg.get("soft_policy_temperature", 4.0)
        )
        self.soft_policy_loss_weight = float(
            model_cfg.get("soft_policy_loss_weight", 0.25)
        )
        if not 0.0 <= self.bn_head_loss_weight <= 1.0:
            raise ValueError("bn_head_loss_weight must be in [0, 1]")
        if self.soft_policy_temperature <= 1.0:
            raise ValueError("soft_policy_temperature must be greater than 1")
        if self.soft_policy_loss_weight < 0.0:
            raise ValueError("soft_policy_loss_weight must be non-negative")
        self.repetition_plane_mode = normalize_repetition_plane_mode(
            model_cfg.get("repetition_plane_mode", "unknown")
        )

        history_positions = int(model_cfg.get("history_positions", 8))
        if history_positions < 0:
            raise ValueError("history_positions must be >= 0")
        expected_input_planes = encoder_input_planes(history_positions)
        configured_input_planes = model_cfg.get("input_planes")
        if configured_input_planes is not None and int(configured_input_planes) != expected_input_planes:
            raise ValueError(
                "nested_cnn_v10 input_planes mismatch: encoder contract expects "
                f"{expected_input_planes}, config has {configured_input_planes}"
            )
        if input_planes is not None and int(input_planes) != expected_input_planes:
            raise ValueError(
                "nested_cnn_v10 input_planes mismatch: encoder contract expects "
                f"{expected_input_planes}, caller supplied {input_planes}"
            )
        self.input_planes = expected_input_planes
        self.history_positions = history_positions

        trunk_channels = int(model_cfg.get("trunk_channels", 192))
        bottleneck_channels = int(model_cfg.get("bottleneck_channels", 104))
        outer_blocks = int(model_cfg.get("outer_blocks", 8))
        inner_units = int(model_cfg.get("inner_residual_units", 1))
        if min(trunk_channels, bottleneck_channels, outer_blocks, inner_units) < 1:
            raise ValueError("v10 channel widths and residual block counts must be positive")
        if bottleneck_channels > trunk_channels:
            raise ValueError("bottleneck_channels must be <= trunk_channels")

        self.drop_path_rates = resolve_v10_drop_path_rates(config, model_cfg)
        self.model_config["drop_path_rates"] = dict(self.drop_path_rates)
        self.policy_head_channels = int(model_cfg.get("policy_head_channels", 96))
        self.value_head_filters = int(model_cfg.get("value_head_filters", 32))
        value_hidden_dim = int(model_cfg.get("value_hidden_dim", 192))
        moves_left_hidden_dim = int(model_cfg.get("moves_left_hidden_dim", 128))
        if min(self.policy_head_channels, self.value_head_filters, value_hidden_dim, moves_left_hidden_dim) < 1:
            raise ValueError("v10 head widths must be positive")
        self.dropout_profiles = normalize_v10_dropout_config(
            model_cfg.get("dropout", 0.08)
        )

        self.trunk_channels = trunk_channels
        self.bottleneck_channels = bottleneck_channels
        self.outer_blocks = outer_blocks

        self.stem_conv = CoordConv2d(self.input_planes, trunk_channels)
        self.stem_norm = FixedVarianceScale(1.0, trunk_channels)
        context_blocks = {
            int(i) for i in model_cfg.get("global_pool_blocks", [2, 4, 6, 8])
        }
        if any(i < 1 or i > outer_blocks for i in context_blocks):
            raise ValueError(
                f"global_pool_blocks must use 1-based ordinals in 1..{outer_blocks}"
            )
        directional_context_blocks = {
            int(i) for i in model_cfg.get("directional_context_blocks", [4])
        }
        if any(i < 1 or i > outer_blocks for i in directional_context_blocks):
            raise ValueError(
                "directional_context_blocks must use 1-based ordinals in "
                f"1..{outer_blocks}"
            )
        self.directional_context_blocks = tuple(sorted(directional_context_blocks))
        self.directional_context_diagonals = model_cfg.get(
            "directional_context_diagonals", False
        )
        if not isinstance(self.directional_context_diagonals, bool):
            raise ValueError("directional_context_diagonals must be a boolean")
        self.directional_context = nn.ModuleDict(
            {
                str(block_index): DirectionalRankFileContext(
                    trunk_channels,
                    include_diagonals=self.directional_context_diagonals,
                )
                for block_index in self.directional_context_blocks
            }
        )
        self.drop_path_schedules = {
            profile: tuple(
                torch.linspace(0.0, maximum, outer_blocks).tolist()
            )
            for profile, maximum in self.drop_path_rates.items()
        }
        self.residual_tower = nn.ModuleList(
            NestedResidualBlock(
                trunk_channels=trunk_channels,
                bottleneck_channels=bottleneck_channels,
                inner_units=inner_units,
                use_global_pool=(i + 1) in context_blocks,
                outer_index=i,
            )
            for i in range(outer_blocks)
        )
        # The single BN is training-only. The deployment heads use raw trunk
        # features through the fixed scale derived from the outer residuals.
        self.training_trunk_bn = nn.BatchNorm2d(
            trunk_channels,
            eps=self.bn_epsilon,
        )
        self.deploy_trunk_scale = FixedVarianceScale(
            1.0 / math.sqrt(outer_blocks + 1.0),
            trunk_channels
        )

        # Deployment policy head. The fixed scale following each convolution
        # replaces its old BN while preserving the activation/conv topology.
        self.policy_conv = nn.Conv2d(
            trunk_channels, self.policy_head_channels, 3, padding=1, bias=False
        )
        if self.policy_head_normalization == "group_norm_8_v1":
            if self.policy_head_channels % 8:
                raise ValueError(
                    "group_norm_8_v1 requires policy_head_channels divisible by 8"
                )
            self.policy_norm = nn.GroupNorm(
                num_groups=8,
                num_channels=self.policy_head_channels,
                affine=True,
            )
        else:
            # Keep the legacy module and parameter keys unchanged for old v10
            # checkpoint specs that omit policy_head_normalization.
            self.policy_norm = FixedVarianceScale(1.0, self.policy_head_channels)
        self.policy_global_bias = GlobalPoolBias(
            trunk_channels, self.policy_head_channels
        )
        self.policy_logits_conv = nn.Conv2d(
            self.policy_head_channels, self.ACTION_PLANES, 3, padding=1, bias=True
        )
        policy_to_az, _ = policy_index_maps()
        self.register_buffer(
            "policy_index_to_az",
            torch.as_tensor(policy_to_az, dtype=torch.long),
            persistent=False,
        )
        reply_from_squares, reply_to_squares = self._reply_policy_square_maps()
        self.register_buffer(
            "reply_from_squares",
            reply_from_squares,
            persistent=False,
        )
        self.register_buffer(
            "reply_to_squares",
            reply_to_squares,
            persistent=False,
        )
        self.soft_policy_logits_conv = nn.Conv2d(
            self.policy_head_channels, self.ACTION_PLANES, 3, padding=1, bias=True
        )

        # Preserve explicit square-wise value features plus global mean/max context.
        self.value_conv = nn.Conv2d(trunk_channels, self.value_head_filters, 1, bias=False)
        self.value_norm = FixedVarianceScale(1.0, self.value_head_filters)
        self.value_global_dim = 2 * trunk_channels
        value_input_dim = self.value_head_filters * 8 * 8 + self.value_global_dim
        self.value_norm_flat = nn.LayerNorm(value_input_dim)
        self.value_fc1 = nn.Linear(value_input_dim, value_hidden_dim)
        self.value_fc2 = nn.Linear(value_hidden_dim, 3)
        self.search_q_fc = nn.Linear(value_hidden_dim, 1)

        self.moves_left_fc1 = nn.Linear(self.value_global_dim, moves_left_hidden_dim)
        self.moves_left_norm = nn.LayerNorm(moves_left_hidden_dim)
        self.moves_left_fc2 = nn.Linear(moves_left_hidden_dim, 1)

        # Independently learned heads for the normalized training branch.
        # They are never evaluated by the ordinary inference forward.
        self.bn_policy_conv = nn.Conv2d(
            trunk_channels, self.policy_head_channels, 3, padding=1, bias=False
        )
        self.bn_policy_norm = FixedVarianceScale(1.0, self.policy_head_channels)
        self.bn_policy_global_bias = GlobalPoolBias(
            trunk_channels, self.policy_head_channels
        )
        self.bn_policy_logits_conv = nn.Conv2d(
            self.policy_head_channels, self.ACTION_PLANES, 3, padding=1, bias=True
        )
        self.bn_soft_policy_logits_conv = nn.Conv2d(
            self.policy_head_channels, self.ACTION_PLANES, 3, padding=1, bias=True
        )

        self.bn_value_conv = nn.Conv2d(
            trunk_channels, self.value_head_filters, 1, bias=False
        )
        self.bn_value_norm = FixedVarianceScale(1.0, self.value_head_filters)
        self.bn_value_norm_flat = nn.LayerNorm(value_input_dim)
        self.bn_value_fc1 = nn.Linear(value_input_dim, value_hidden_dim)
        self.bn_value_fc2 = nn.Linear(value_hidden_dim, 3)
        self.bn_search_q_fc = nn.Linear(value_hidden_dim, 1)
        self.bn_moves_left_fc1 = nn.Linear(
            self.value_global_dim, moves_left_hidden_dim
        )
        self.bn_moves_left_norm = nn.LayerNorm(moves_left_hidden_dim)
        self.bn_moves_left_fc2 = nn.Linear(moves_left_hidden_dim, 1)

        # Training-only next-ply policy head. It receives the action just
        # played in the current position's canonical policy codec, combines a
        # compact spatial trunk projection at its from/to squares with global
        # trunk context, then predicts the responder's canonical policy.
        reply_action_embedding_dim = 32
        reply_spatial_channels = 24
        reply_hidden_dim = 64
        self.reply_action_embedding = nn.Embedding(
            self.ACTION_SIZE, reply_action_embedding_dim
        )
        self.reply_spatial_projection = nn.Linear(
            trunk_channels, reply_spatial_channels, bias=True
        )
        self.reply_state_projection = nn.Linear(
            self.value_global_dim, reply_hidden_dim
        )
        self.reply_action_projection = nn.Linear(
            reply_action_embedding_dim, reply_hidden_dim, bias=False
        )
        self.reply_marker_fusion = nn.Linear(
            reply_hidden_dim + 2 * reply_spatial_channels,
            reply_hidden_dim,
        )
        self.reply_policy_projection = nn.Linear(
            reply_hidden_dim, self.ACTION_SIZE
        )
        self._initialize_weights()

        if bool(model_cfg.get("print_summary", True)):
            print(
                f"[MODEL {self.model_version}] nested_cnn_v10: "
                f"input={self.input_planes}, trunk={outer_blocks}x"
                f"({trunk_channels}/{bottleneck_channels}), "
                f"inner={inner_units}x residual unit, "
                f"policy={self.policy_head_channels}, value={self.value_head_filters}"
            )
            self._print_parameter_summary()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                # Keep the established fan-in He/FVI initialization. A
                # single-layer SiLU gain does not capture this residual graph's
                # accumulated variance, so do not rescale weights speculatively.
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                # The WDL hidden layers receive LayerNorm output. Using fan_out
                # made their pre-activation variance scale with 2432 / 192,
                # despite unit-scale inputs. Keep fan-in He for these two
                # SiLU layers; output projections below retain their explicit
                # small/zero initialization, and the MLH path keeps its
                # fan-out init before LayerNorm (which removes that amplitude).
                fan_mode = (
                    "fan_in"
                    if module is self.value_fc1 or module is self.bn_value_fc1
                    else "fan_out"
                )
                nn.init.kaiming_normal_(
                    module.weight, mode=fan_mode, nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, GlobalPoolBias):
                nn.init.zeros_(module.projection.weight)
                nn.init.zeros_(module.projection.bias)
            elif isinstance(module, GatedGlobalPoolAffine):
                module.reset_identity()
            elif isinstance(module, NestedResidualUnit):
                # Start each reparameterization path as an exact no-op. It can
                # then learn a direct pointwise correction to its 3x3 kernel.
                nn.init.zeros_(module.reparam_conv1.weight)
                nn.init.zeros_(module.reparam_conv2.weight)

        nn.init.normal_(self.policy_logits_conv.weight, std=0.01)
        nn.init.zeros_(self.policy_logits_conv.bias)
        nn.init.normal_(self.soft_policy_logits_conv.weight, std=0.01)
        nn.init.zeros_(self.soft_policy_logits_conv.bias)
        nn.init.normal_(self.bn_policy_logits_conv.weight, std=0.01)
        nn.init.zeros_(self.bn_policy_logits_conv.bias)
        nn.init.normal_(self.bn_soft_policy_logits_conv.weight, std=0.01)
        nn.init.zeros_(self.bn_soft_policy_logits_conv.bias)
        nn.init.normal_(self.value_fc2.weight, std=0.01)
        nn.init.zeros_(self.value_fc2.bias)
        nn.init.normal_(self.bn_value_fc2.weight, std=0.01)
        nn.init.zeros_(self.bn_value_fc2.bias)
        nn.init.zeros_(self.search_q_fc.weight)
        nn.init.zeros_(self.search_q_fc.bias)
        nn.init.zeros_(self.bn_search_q_fc.weight)
        nn.init.zeros_(self.bn_search_q_fc.bias)
        nn.init.normal_(self.moves_left_fc2.weight, std=0.01)
        nn.init.zeros_(self.moves_left_fc2.bias)
        nn.init.normal_(self.bn_moves_left_fc2.weight, std=0.01)
        nn.init.zeros_(self.bn_moves_left_fc2.bias)
        nn.init.normal_(self.reply_policy_projection.weight, std=0.01)
        nn.init.zeros_(self.reply_policy_projection.bias)

    @classmethod
    def _reply_policy_square_maps(cls) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode compact actions into canonical-POV origin and destination squares."""
        from src.game.backend import square_index
        from src.models.data.se_cnn_v9.policy import index_to_move

        from_squares = []
        to_squares = []
        for action_index in range(cls.ACTION_SIZE):
            move = index_to_move(action_index, is_black_turn=False)
            if move is None:
                raise RuntimeError(
                    f"Policy codec index {action_index} has no decoded move"
                )
            from_squares.append(square_index(move.origin))
            to_squares.append(square_index(move.destination))
        return (
            torch.tensor(from_squares, dtype=torch.long),
            torch.tensor(to_squares, dtype=torch.long),
        )

    def _forward_reply_policy(
        self,
        trunk: torch.Tensor,
        pooled: torch.Tensor,
        reply_action_indices: torch.Tensor,
        dropout_profile: str,
    ) -> torch.Tensor:
        batch_size = int(trunk.shape[0])
        if not torch.is_tensor(reply_action_indices):
            raise TypeError("reply_action_indices must be a Tensor with shape [B]")
        if reply_action_indices.ndim != 1 or int(reply_action_indices.shape[0]) != batch_size:
            raise ValueError(
                "reply_action_indices must have shape [B], matching the model batch"
            )
        if (
            reply_action_indices.dtype == torch.bool
            or reply_action_indices.is_floating_point()
            or reply_action_indices.is_complex()
        ):
            raise TypeError("reply_action_indices must contain integer codec indices")
        action_indices = reply_action_indices.to(
            device=trunk.device, dtype=torch.long
        ).clamp(min=0, max=self.ACTION_SIZE - 1)

        spatial = trunk.flatten(2)
        from_squares = self.reply_from_squares.index_select(0, action_indices)
        to_squares = self.reply_to_squares.index_select(0, action_indices)
        from_features = spatial.gather(
            2,
            from_squares[:, None, None].expand(-1, spatial.shape[1], 1),
        ).squeeze(2)
        to_features = spatial.gather(
            2,
            to_squares[:, None, None].expand(-1, spatial.shape[1], 1),
        ).squeeze(2)
        from_features = self.reply_spatial_projection(from_features)
        to_features = self.reply_spatial_projection(to_features)
        state_hidden = self.reply_state_projection(pooled)
        action_hidden = self.reply_action_projection(
            self.reply_action_embedding(action_indices)
        )
        state_action = F.silu(state_hidden + action_hidden, inplace=False)
        fused = torch.cat((state_action, from_features, to_features), dim=1)
        fused = F.silu(self.reply_marker_fusion(fused), inplace=False)
        fused = F.dropout(
            fused,
            p=self.dropout_profiles[dropout_profile]["opponent_reply"],
            training=self.training,
        )
        return self.reply_policy_projection(fused)

    def _inner_residual_units(self):
        for block in self.residual_tower:
            yield from block.inner_units

    def _sync_reparameterization_mode(self) -> None:
        """Honor direct writes to ``model.training`` as well as train()/eval()."""
        mode = bool(self.training)
        if mode == self._reparameterization_mode_training:
            return
        for module in self.modules():
            module.training = mode
        for unit in self._inner_residual_units():
            unit._managed_compiled_reparameterization = False
            unit.invalidate_reparameterization_cache()
        self._reparameterization_mode_training = mode

    def invalidate_reparameterization_cache(self) -> None:
        """Refresh fused eval kernels after external in-place weight updates."""
        self._sync_reparameterization_mode()
        for unit in self._inner_residual_units():
            unit.invalidate_reparameterization_cache()

    def prepare_for_compiled_inference(
        self, *, fused_weight_dtype: torch.dtype | None = None
    ):
        """Select cached fused kernels for a managed compiled eval wrapper.

        Call after loading the final weights and before ``torch.compile``.
        ``load_state_dict`` refreshes the same buffers in-place if weights are
        later reloaded through this model. Set fused_weight_dtype only on a
        dedicated server model that always uses matching CUDA autocast.
        """
        if fused_weight_dtype is not None and (
            fused_weight_dtype != torch.bfloat16 or not self.stem_conv.conv.weight.is_cuda
        ):
            raise ValueError("Fused filter prepacking requires CUDA BF16 autocast")
        self.eval()
        for unit in self._inner_residual_units():
            if unit.reparam_conv1 is not None and unit.reparam_conv2 is not None:
                # Only cache the fused filters at AMP precision. Narrowing
                # ordinary parameters changes compiled outputs on FP32 reload.
                unit._eval_weight_dtype = fused_weight_dtype
                unit.invalidate_reparameterization_cache()
                unit._managed_compiled_reparameterization = True
        return self

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load logical trainable weights and refresh eval fusion in-place."""
        self._sync_reparameterization_mode()
        try:
            has_inference_parameters = any(
                parameter.is_inference() for parameter in self.parameters()
            )
            if has_inference_parameters:
                with torch.inference_mode():
                    result = super().load_state_dict(
                        state_dict,
                        strict=strict,
                        assign=assign,
                    )
            else:
                result = super().load_state_dict(
                    state_dict,
                    strict=strict,
                    assign=assign,
                )
        finally:
            self.invalidate_reparameterization_cache()
        return result

    def _print_parameter_summary(self) -> None:
        core_inference_modules = (
            self.stem_conv,
            self.stem_norm,
            self.residual_tower,
            self.directional_context,
            self.deploy_trunk_scale,
            self.policy_conv,
            self.policy_norm,
            self.policy_global_bias,
            self.policy_logits_conv,
            self.value_conv,
            self.value_norm,
            self.value_norm_flat,
            self.value_fc1,
            self.value_fc2,
        )
        optional_inference_modules = (
            self.search_q_fc,
            self.moves_left_fc1,
            self.moves_left_norm,
            self.moves_left_fc2,
        )
        training_only_modules = (
            self.training_trunk_bn,
            self.bn_policy_norm,
            self.soft_policy_logits_conv,
            self.bn_policy_conv,
            self.bn_policy_global_bias,
            self.bn_policy_logits_conv,
            self.bn_soft_policy_logits_conv,
            self.bn_value_conv,
            self.bn_value_norm,
            self.bn_value_norm_flat,
            self.bn_value_fc1,
            self.bn_value_fc2,
            self.bn_search_q_fc,
            self.bn_moves_left_fc1,
            self.bn_moves_left_norm,
            self.bn_moves_left_fc2,
            self.reply_action_embedding,
            self.reply_spatial_projection,
            self.reply_state_projection,
            self.reply_action_projection,
            self.reply_marker_fusion,
            self.reply_policy_projection,
        )
        core_count = sum(
            parameter.numel()
            for module in core_inference_modules
            for parameter in module.parameters()
        )
        optional_count = sum(
            parameter.numel()
            for module in optional_inference_modules
            for parameter in module.parameters()
        )
        training_only_count = sum(
            parameter.numel()
            for module in training_only_modules
            for parameter in module.parameters()
        )
        inference_count = core_count + optional_count
        total_count = sum(parameter.numel() for parameter in self.parameters())
        reparam_count = sum(
            parameter.numel()
            for module in self.modules()
            if isinstance(module, NestedResidualUnit)
            for branch in (module.reparam_conv1, module.reparam_conv2)
            if branch is not None
            for parameter in branch.parameters()
        )
        reply_head_count = sum(
            parameter.numel()
            for module in (
                self.reply_action_embedding,
                self.reply_spatial_projection,
                self.reply_state_projection,
                self.reply_action_projection,
                self.reply_marker_fusion,
                self.reply_policy_projection,
            )
            for parameter in module.parameters()
        )
        print(f"  > Core policy/value inference parameters: {core_count:,}")
        print(f"  > Optional search/moves-left parameters: {optional_count:,}")
        print(
            f"  > Reparameterization branch parameters (folded for deployment): "
            f"{reparam_count:,}"
        )
        print(
            f"  > Training-only BN/soft/reply parameters: {training_only_count:,}"
        )
        print(f"  > Training-only reply-policy parameters: {reply_head_count:,}")
        print(f"  > Active direct-eval parameters before folding: {inference_count:,}")
        print(f"  > Total training parameters: {total_count:,}")

    @staticmethod
    def _global_mean_max(
        x: torch.Tensor,
        *,
        indexed_max: bool = False,
    ) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1))
        if indexed_max:
            # CUDA BF16 IL training needs an index-backed max backward. With
            # Inductor, amax's tie-count gradient fused after SiLU can produce
            # non-finite gradients. The forward maximum is unchanged; tied
            # maxima route their gradient to the first flattened square.
            maximum = torch.max(x.flatten(2), dim=-1).values
        else:
            maximum = x.amax(dim=(-2, -1))
        return torch.cat((mean, maximum), dim=1)

    def _forward_trunk(
        self,
        x: torch.Tensor,
        *,
        drop_path_profile: str = "il",
    ) -> torch.Tensor:
        trunk = F.silu(self.stem_norm(self.stem_conv(x)), inplace=False)
        # Rare V10 boards can drive residual activations far beyond the stem
        # scale, especially when replay history has unknown repetitions.
        # Bound that cumulative gain during both IL and RL training, leaving
        # healthy features untouched. The detached gate keeps this control
        # out of the backward graph and adds no checkpoint state.
        if self.training:
            stem_rms = (
                trunk.detach()
                .float()
                .square()
                .mean(dim=(1, 2, 3))
                .clamp_min(1.0)
                .sqrt()
            )
        drop_path_schedule = self.drop_path_schedules[drop_path_profile]
        for index, block in enumerate(self.residual_tower):
            trunk = block(trunk, drop_path_rate=drop_path_schedule[index])
            block_index = index + 1
            key = str(block_index)
            if key in self.directional_context:
                trunk = self.directional_context[key](trunk)
            if self.training:
                output_rms = (
                    trunk.detach()
                    .float()
                    .square()
                    .mean(dim=(1, 2, 3))
                    .clamp_min(1e-12)
                    .sqrt()
                )
                envelope_rms = 2.0 * math.sqrt(block_index + 1) * stem_rms
                scale = torch.minimum(
                    torch.ones_like(output_rms), envelope_rms / output_rms
                ).detach()
                trunk = trunk * scale.to(dtype=trunk.dtype).view(-1, 1, 1, 1)
        return trunk

    def _policy_branch(
        self,
        trunk: torch.Tensor,
        *,
        pooled: torch.Tensor | None = None,
        bn_branch: bool = False,
        dropout_profile: str = "il",
        include_soft_policy: bool = False,
        soft_policy_row_indices: torch.Tensor | None = None,
        apply_log_softmax: bool = False,
        return_policy: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        trunk_global = pooled if pooled is not None else self._global_mean_max(trunk)
        if bn_branch:
            policy_conv = self.bn_policy_conv
            policy_norm = self.bn_policy_norm
            policy_global_bias = self.bn_policy_global_bias
            policy_logits_conv = self.bn_policy_logits_conv
            soft_logits_conv = (
                self.bn_soft_policy_logits_conv if include_soft_policy else None
            )
        else:
            policy_conv = self.policy_conv
            policy_norm = self.policy_norm
            policy_global_bias = self.policy_global_bias
            policy_logits_conv = self.policy_logits_conv
            soft_logits_conv = (
                self.soft_policy_logits_conv if include_soft_policy else None
            )

        conv_features = policy_conv(trunk)
        global_bias = policy_global_bias(trunk, pooled=trunk_global)
        if not bn_branch and self.policy_head_normalization == "group_norm_8_v1":
            # New v10 profiles normalize the combined local and pooled policy
            # features. Legacy FVI keeps its original post-conv, pre-bias order.
            features = policy_norm(conv_features + global_bias)
        else:
            features = policy_norm(conv_features) + global_bias
        features = F.silu(features, inplace=False)
        if return_policy:
            policy_features = F.dropout(
                features,
                p=self.dropout_profiles[dropout_profile]["policy"],
                training=self.training,
            )
        soft_features = None
        if include_soft_policy and soft_logits_conv is not None:
            if soft_policy_row_indices is None:
                soft_features = features
            else:
                row_indices = soft_policy_row_indices.to(
                    device=features.device, dtype=torch.long
                )
                soft_features = features.index_select(0, row_indices)
            soft_features = F.dropout(
                soft_features,
                p=self.dropout_profiles[dropout_profile]["soft_policy"],
                training=self.training,
            )

        def legal_logits(conv: nn.Module, head_features: torch.Tensor) -> torch.Tensor:
            planes = conv(head_features)
            az_logits = (
                planes.permute(0, 2, 3, 1)
                .contiguous()
                .flatten(1)
            )
            return az_logits.index_select(1, self.policy_index_to_az)

        policy = None
        if return_policy:
            policy_logits = legal_logits(policy_logits_conv, policy_features)
            policy = F.log_softmax(policy_logits, dim=1) if apply_log_softmax else policy_logits
        soft_logits = None
        if soft_features is not None and soft_logits_conv is not None:
            if soft_features.shape[0] == 0:
                # Keep zero gradients connected without reducing full tensors;
                # a full BF16 reduction could overflow before multiplication by 0.
                zero = soft_features.sum() + soft_logits_conv.weight.reshape(-1)[:0].sum()
                if soft_logits_conv.bias is not None:
                    zero = zero + soft_logits_conv.bias.reshape(-1)[:0].sum()
                soft_logits = zero.mul(0.0).expand(0, self.ACTION_SIZE)
            else:
                soft_logits = legal_logits(soft_logits_conv, soft_features)
        return policy, soft_logits

    def _value_branch(
        self,
        trunk: torch.Tensor,
        *,
        pooled: torch.Tensor | None = None,
        bn_branch: bool = False,
        dropout_profile: str = "il",
        return_moves_left: bool = False,
        return_search_aux: bool = False,
        return_value: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if bn_branch:
            value_conv = self.bn_value_conv
            value_norm = self.bn_value_norm
            value_norm_flat = self.bn_value_norm_flat
            value_fc1 = self.bn_value_fc1
            value_fc2 = self.bn_value_fc2
            moves_left_fc1 = self.bn_moves_left_fc1
            moves_left_norm = self.bn_moves_left_norm
            moves_left_fc2 = self.bn_moves_left_fc2
            search_q_fc = self.bn_search_q_fc
        else:
            value_conv = self.value_conv
            value_norm = self.value_norm
            value_norm_flat = self.value_norm_flat
            value_fc1 = self.value_fc1
            value_fc2 = self.value_fc2
            moves_left_fc1 = self.moves_left_fc1
            moves_left_norm = self.moves_left_norm
            moves_left_fc2 = self.moves_left_fc2
            search_q_fc = self.search_q_fc

        trunk_global = pooled if pooled is not None else self._global_mean_max(trunk)
        value = None
        if return_value or return_search_aux:
            value_spatial = F.silu(value_norm(value_conv(trunk)), inplace=False)
            value_features = torch.cat((value_spatial.flatten(1), trunk_global), dim=1)
            value_features = value_norm_flat(value_features)
            value_hidden = F.silu(value_fc1(value_features), inplace=False)
            if return_value:
                value = value_fc2(F.dropout(
                    value_hidden,
                    p=self.dropout_profiles[dropout_profile]["wdl"],
                    training=self.training,
                ))

        moves_left = None
        if return_moves_left:
            moves_hidden = F.silu(moves_left_fc1(trunk_global), inplace=False)
            moves_hidden = moves_left_norm(moves_hidden)
            moves_left = moves_left_fc2(F.dropout(
                moves_hidden,
                p=self.dropout_profiles[dropout_profile]["moves_left"],
                training=self.training,
            ))
        if return_search_aux:
            search_hidden = F.dropout(
                value_hidden,
                p=self.dropout_profiles[dropout_profile]["search_q"],
                training=self.training,
            )
            search_q = torch.tanh(search_q_fc(search_hidden))
        else:
            search_q = None
        return value, moves_left, search_q

    def _forward_training_aux(
        self,
        trunk_raw: torch.Tensor,
        *,
        return_moves_left: bool,
        return_search_aux: bool,
        reply_action_indices: torch.Tensor | None,
        dropout_profile: str,
        include_soft_policy: bool = True,
        soft_policy_row_indices: torch.Tensor | None = None,
        reply_policy_row_indices: torch.Tensor | None = None,
        include_bn_branch: bool = True,
        include_bn_policy_branch: bool = True,
        include_bn_value_branch: bool = True,
        include_main_soft_policy: bool = True,
        include_main_value_aux: bool = True,
        include_bn_policy_logits: bool = True,
        include_bn_wdl: bool = True,
        diagnostic_bn_batch_stats: bool = False,
    ) -> dict[str, tuple | torch.Tensor | None]:
        if self._is_fvi_inference_copy:
            raise RuntimeError("The inference-only V10 copy has no training auxiliary heads.")
        if diagnostic_bn_batch_stats and self.training:
            raise ValueError("Diagnostic BN batch statistics require model.eval().")
        deployed_trunk = F.silu(self.deploy_trunk_scale(trunk_raw), inplace=False)
        indexed_bf16_il_max = (
            dropout_profile == "il"
            and deployed_trunk.is_cuda
            and deployed_trunk.dtype == torch.bfloat16
        )
        deployed_global = self._global_mean_max(
            deployed_trunk,
            indexed_max=indexed_bf16_il_max,
        )
        include_bn_policy_branch = include_bn_branch and include_bn_policy_branch
        include_bn_value_branch = include_bn_branch and include_bn_value_branch
        if include_bn_policy_branch or include_bn_value_branch:
            if diagnostic_bn_batch_stats:
                # Evaluate the auxiliary branch using this frozen cohort's
                # statistics without changing running statistics or module modes.
                bn = self.training_trunk_bn
                normalized_trunk = F.batch_norm(
                    trunk_raw, None, None, bn.weight, bn.bias,
                    training=True, momentum=0.0, eps=bn.eps,
                )
            else:
                normalized_trunk = self.training_trunk_bn(trunk_raw)
            bn_trunk = F.silu(normalized_trunk, inplace=False)
            bn_global = self._global_mean_max(
                bn_trunk,
                indexed_max=(
                    dropout_profile == "il"
                    and bn_trunk.is_cuda
                    and bn_trunk.dtype == torch.bfloat16
                ),
            )

        main_policy, main_soft = self._policy_branch(
            deployed_trunk,
            pooled=deployed_global,
            dropout_profile=dropout_profile,
            include_soft_policy=include_soft_policy and include_main_soft_policy,
            soft_policy_row_indices=soft_policy_row_indices,
        )
        main_value, main_moves, main_search = self._value_branch(
            deployed_trunk,
            pooled=deployed_global,
            dropout_profile=dropout_profile,
            return_moves_left=return_moves_left and include_main_value_aux,
            return_search_aux=return_search_aux and include_main_value_aux,
        )
        if include_bn_policy_branch:
            bn_policy, bn_soft = self._policy_branch(
                bn_trunk,
                pooled=bn_global,
                bn_branch=True,
                dropout_profile=dropout_profile,
                include_soft_policy=include_soft_policy,
                soft_policy_row_indices=soft_policy_row_indices,
                return_policy=include_bn_policy_logits,
            )
        else:
            bn_policy = bn_soft = None
        if include_bn_value_branch:
            bn_value, bn_moves, bn_search = self._value_branch(
                bn_trunk,
                pooled=bn_global,
                bn_branch=True,
                dropout_profile=dropout_profile,
                return_moves_left=return_moves_left,
                return_search_aux=return_search_aux,
                return_value=include_bn_wdl,
            )
        else:
            bn_value = bn_moves = bn_search = None
        if include_bn_policy_branch or include_bn_value_branch:
            bn_outputs = (bn_policy, bn_value, bn_moves, bn_search)
        else:
            bn_outputs = None
        reply_policy = None
        if reply_action_indices is not None:
            reply_trunk = deployed_trunk
            reply_global = deployed_global
            reply_actions = reply_action_indices
            if reply_policy_row_indices is not None:
                row_indices = reply_policy_row_indices.to(
                    device=deployed_trunk.device, dtype=torch.long
                )
                reply_trunk = deployed_trunk.index_select(0, row_indices)
                reply_global = deployed_global.index_select(0, row_indices)
                reply_actions = reply_action_indices.index_select(0, row_indices)
            reply_policy = self._forward_reply_policy(
                reply_trunk,
                reply_global,
                reply_actions,
                dropout_profile,
            )
        return {
            "main": (main_policy, main_value, main_moves, main_search),
            "bn": bn_outputs,
            "soft_policy": main_soft,
            "bn_soft_policy": bn_soft,
            "reply_policy": reply_policy,
        }

    @staticmethod
    def _add_beta_to_conv_bias(conv: nn.Conv2d, beta: torch.Tensor) -> None:
        if conv.bias is None:
            conv.bias = nn.Parameter(
                torch.zeros(
                    conv.out_channels,
                    dtype=conv.weight.dtype,
                    device=conv.weight.device,
                )
            )
        with torch.no_grad():
            conv.bias.add_(beta.detach().reshape(-1).to(dtype=conv.bias.dtype))

    @staticmethod
    def _fold_affine_post_conv(
        scale_module: FixedVarianceScale,
        conv: nn.Conv2d,
    ) -> None:
        """Fold ``scale * conv(x) + beta`` into an eval-only convolution."""
        scale = float(scale_module.scale_factor)
        if scale <= 0.0:
            raise ValueError("FVI affine folding requires a positive scale")
        if conv.bias is None:
            conv.bias = nn.Parameter(
                torch.zeros(
                    conv.out_channels,
                    dtype=conv.weight.dtype,
                    device=conv.weight.device,
                )
            )
        with torch.no_grad():
            conv.weight.mul_(scale)
            conv.bias.mul_(scale)
            conv.bias.add_(scale_module.beta.detach().to(dtype=conv.bias.dtype))

    @staticmethod
    def _fold_parallel_pointwise(
        pointwise: nn.Conv2d | None,
        spatial_conv: nn.Conv2d,
    ) -> None:
        """Add a 1x1 branch into the center of its same-width 3x3 kernel."""
        if pointwise is None:
            return
        if (
            pointwise.kernel_size != (1, 1)
            or spatial_conv.kernel_size != (3, 3)
            or pointwise.in_channels != spatial_conv.in_channels
            or pointwise.out_channels != spatial_conv.out_channels
            or pointwise.groups != spatial_conv.groups
            or pointwise.bias is not None
        ):
            raise ValueError("Incompatible inner residual reparameterization branches")
        with torch.no_grad():
            spatial_conv.weight[:, :, 1, 1].add_(
                pointwise.weight[:, :, 0, 0].to(dtype=spatial_conv.weight.dtype)
            )

    @staticmethod
    def _replace_with_inference_affine(
        parent: nn.Module,
        name: str,
        scale_module: FixedVarianceScale,
    ) -> None:
        """Retain the affine in a disposable copy when SiLU blocks folding."""
        setattr(
            parent,
            name,
            _FVIInferenceAffine(
                scale_module.scale_factor,
                scale_module.beta.detach(),
            ),
        )

    @staticmethod
    def _prepack_fvi_inference_weights(
        model: "NestedCNNV10",
        autocast_dtype: torch.dtype,
    ) -> None:
        if autocast_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "FVI inference weight prepacking supports only torch.float16 "
                "or torch.bfloat16 autocast"
            )
        try:
            device = next(model.parameters()).device
        except StopIteration as exc:
            raise RuntimeError("Cannot prepack a model without parameters") from exc
        if device.type != "cuda":
            raise RuntimeError(
                "FVI inference weight prepacking requires a CUDA model and "
                "matching CUDA autocast"
            )
        with torch.no_grad():
            for module in model.modules():
                if not isinstance(module, (nn.Conv2d, nn.Linear)):
                    continue
                module.weight = nn.Parameter(
                    module.weight.detach().to(dtype=autocast_dtype),
                    requires_grad=False,
                )
                if module.bias is not None:
                    module.bias = nn.Parameter(
                        module.bias.detach().to(dtype=autocast_dtype),
                        requires_grad=False,
                    )

    def _make_fvi_inference_copy(
        self,
        *,
        autocast_dtype: torch.dtype | None = None,
    ) -> "NestedCNNV10":
        """Fold FVI affines only across adjacent linear operations."""
        self._sync_reparameterization_mode()
        model = copy.deepcopy(self)
        # The source is eval-only and syncing above updates any directly set
        # root training flag. Deepcopy preserves all module modes. Calling
        # eval() here would rebuild the clone's version-stale reparameterized
        # kernels immediately before the loop below discards them.
        # Post-convolution affine FVI: scale the weights and set the output
        # bias to s*b + beta. These locations have no residual identity input.
        self._fold_affine_post_conv(model.stem_norm, model.stem_conv.conv)
        model.stem_norm = nn.Identity()

        for block in model.residual_tower:
            # These affines feed SiLU after residual sums, so keep scale and
            # offset before the nonlinearity instead of moving scale through it.
            self._replace_with_inference_affine(
                block, "reduce_norm", block.reduce_norm
            )
            for unit in block.inner_units:
                unit._clear_eval_reparameterization()
                self._fold_parallel_pointwise(unit.reparam_conv1, unit.conv1)
                self._fold_parallel_pointwise(unit.reparam_conv2, unit.conv2)
                unit.reparam_conv1 = None
                unit.reparam_conv2 = None
                self._replace_with_inference_affine(unit, "norm1", unit.norm1)

                # norm2 directly follows conv1, so fold its full affine into
                # conv1's weights/bias before the next SiLU.
                self._fold_affine_post_conv(unit.norm2, unit.conv1)
                unit.norm2 = nn.Identity()

            self._replace_with_inference_affine(
                block, "expand_norm", block.expand_norm
            )

            # output_norm is directly after expand, before the outer skip.
            self._fold_affine_post_conv(block.output_norm, block.expand)
            block.output_norm = nn.Identity()

        # The final trunk offset follows a sum with an identity path. Add it
        # to the last residual projection before retaining the shared scale.
        trunk_scale = model.deploy_trunk_scale
        self._add_beta_to_conv_bias(
            model.residual_tower[-1].expand,
            trunk_scale.beta.detach() / trunk_scale.scale_factor,
        )
        model.deploy_trunk_scale = _FVIInferenceScale(trunk_scale.scale_factor)

        for prefix in ("policy", "value"):
            norm = getattr(model, f"{prefix}_norm")
            conv = getattr(model, f"{prefix}_conv")
            if isinstance(norm, FixedVarianceScale):
                self._fold_affine_post_conv(norm, conv)
                setattr(model, f"{prefix}_norm", nn.Identity())
            # GroupNorm depends on each input example and cannot be folded into
            # policy_conv. Keep its exact position after policy_global_bias.

        # Newly installed inference-only affine/identity modules default to
        # training=True, so apply eval after all reparameterization branches
        # have been removed. This normalizes every submodule mode without
        # rebuilding any disposable fused kernels.
        model.eval()

        # These heads are used only by the training-auxiliary forward. Keeping
        # them in a disposable inference copy wastes resident memory without
        # changing an inference path. The source model retains every module
        # and checkpoint key for continued IL/RL training.
        for name in (
            "training_trunk_bn",
            "soft_policy_logits_conv",
            "bn_policy_conv",
            "bn_policy_norm",
            "bn_policy_global_bias",
            "bn_policy_logits_conv",
            "bn_soft_policy_logits_conv",
            "bn_value_conv",
            "bn_value_norm",
            "bn_value_norm_flat",
            "bn_value_fc1",
            "bn_value_fc2",
            "bn_search_q_fc",
            "bn_moves_left_fc1",
            "bn_moves_left_norm",
            "bn_moves_left_fc2",
            "reply_action_embedding",
            "reply_spatial_projection",
            "reply_state_projection",
            "reply_action_projection",
            "reply_marker_fusion",
            "reply_policy_projection",
            "reply_from_squares",
            "reply_to_squares",
        ):
            delattr(model, name)
        model._is_fvi_inference_copy = True
        training_scale_count = sum(
            isinstance(module, FixedVarianceScale)
            for name, module in self.named_modules()
            if name in {"bn_policy_norm", "bn_value_norm"}
        )
        scale_count_before = sum(
            isinstance(module, FixedVarianceScale) for module in self.modules()
        ) - training_scale_count
        runtime_scales = sum(
            isinstance(module, _FVIInferenceScale) for module in model.modules()
        )
        runtime_affines = sum(
            isinstance(module, _FVIInferenceAffine) for module in model.modules()
        )
        model._fvi_folded_scale_count = (
            scale_count_before - runtime_scales - runtime_affines
        )
        model._fvi_runtime_affine_count = runtime_affines
        model._fvi_runtime_scale_count = runtime_scales + runtime_affines
        model._fvi_prepacked_dtype = None
        if autocast_dtype is not None:
            self._prepack_fvi_inference_weights(model, autocast_dtype)
            model._fvi_prepacked_dtype = autocast_dtype
        return model

    def make_inference_copy(
        self,
        *,
        autocast_dtype: torch.dtype | None = None,
    ) -> "NestedCNNV10":
        """Return an eval copy, optionally prepacking weights for CUDA autocast.

        Prepacking is opt-in and accepts only the dtype used by the caller's
        CUDA autocast context. The source model and its checkpoint weights are
        left unchanged; normalization parameters remain FP32.
        """
        if self.training:
            raise RuntimeError("make_inference_copy requires model.eval()")
        if autocast_dtype is not None and autocast_dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(
                "autocast_dtype must be torch.float16, torch.bfloat16, or None"
            )
        if autocast_dtype is not None:
            try:
                source_device = next(self.parameters()).device
            except StopIteration as exc:
                raise RuntimeError(
                    "Cannot prepack a model without parameters"
                ) from exc
            if source_device.type != "cuda":
                raise RuntimeError(
                    "FVI inference weight prepacking requires a CUDA model and "
                    "matching CUDA autocast"
                )
        if self._is_fvi_inference_copy:
            existing_dtype = getattr(self, "_fvi_prepacked_dtype", None)
            if autocast_dtype is not None and existing_dtype != autocast_dtype:
                raise RuntimeError(
                    "Cannot change precision on an existing FVI inference copy; "
                    "create the requested copy from the checkpoint-loaded model"
                )
            return self
        return self._make_fvi_inference_copy(autocast_dtype=autocast_dtype)

    def train(self, mode: bool = True):
        if mode and getattr(self, "_is_fvi_inference_copy", False):
            raise RuntimeError(
                "This FVI-folded v10 copy is inference-only; train the original model."
            )
        result = super().train(mode)
        self._reparameterization_mode_training = bool(mode)
        return result

    def forward(
        self,
        x: torch.Tensor,
        apply_log_softmax: bool = True,
        policy_only: bool = False,
        return_moves_left: bool = False,
        return_search_aux: bool = False,
        return_training_aux: bool = False,
        reply_action_indices: torch.Tensor | None = None,
        dropout_profile: str = "il",
        include_soft_policy: bool = True,
        soft_policy_row_indices: torch.Tensor | None = None,
        reply_policy_row_indices: torch.Tensor | None = None,
        include_bn_branch: bool = True,
        include_bn_policy_branch: bool = True,
        include_bn_value_branch: bool = True,
        include_main_soft_policy: bool = True,
        include_main_value_aux: bool = True,
        include_bn_policy_logits: bool = True,
        include_bn_wdl: bool = True,
        diagnostic_bn_batch_stats: bool = False,
    ):
        if not isinstance(dropout_profile, str) or dropout_profile not in ("il", "rl"):
            raise ValueError(
                "dropout_profile must be exactly 'il' or 'rl', "
                f"got {dropout_profile!r}"
            )
        self._sync_reparameterization_mode()
        if x.ndim != 4:
            raise ValueError(f"Expected input shape (B,C,8,8), got {tuple(x.shape)}")
        if x.shape[1] != self.input_planes or x.shape[-2:] != (8, 8):
            raise ValueError(
                f"nested_cnn_v10 expects (B,{self.input_planes},8,8), got {tuple(x.shape)}"
            )
        if not x.is_floating_point():
            raise TypeError(f"Model input must be floating point, got {x.dtype}")
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        if reply_action_indices is not None and not return_training_aux:
            raise ValueError(
                "reply_action_indices is only supported with return_training_aux=True"
            )
        if diagnostic_bn_batch_stats and not return_training_aux:
            raise ValueError("Diagnostic BN statistics require return_training_aux=True")
        if return_training_aux:
            if policy_only:
                raise ValueError("policy_only cannot be combined with return_training_aux")
            if apply_log_softmax:
                raise ValueError(
                    "return_training_aux returns raw policy logits; set apply_log_softmax=False"
                )
            return self._forward_training_aux(
                self._forward_trunk(x, drop_path_profile=dropout_profile),
                return_moves_left=return_moves_left,
                return_search_aux=return_search_aux,
                reply_action_indices=reply_action_indices,
                dropout_profile=dropout_profile,
                include_soft_policy=include_soft_policy,
                soft_policy_row_indices=soft_policy_row_indices,
                reply_policy_row_indices=reply_policy_row_indices,
                include_bn_branch=include_bn_branch,
                include_bn_policy_branch=include_bn_policy_branch,
                include_bn_value_branch=include_bn_value_branch,
                include_main_soft_policy=include_main_soft_policy,
                include_main_value_aux=include_main_value_aux,
                include_bn_policy_logits=include_bn_policy_logits,
                include_bn_wdl=include_bn_wdl,
                diagnostic_bn_batch_stats=diagnostic_bn_batch_stats,
            )

        trunk_raw = self._forward_trunk(x, drop_path_profile=dropout_profile)
        trunk = F.silu(self.deploy_trunk_scale(trunk_raw), inplace=False)
        trunk_global = self._global_mean_max(trunk)
        policy, _ = self._policy_branch(
            trunk,
            pooled=trunk_global,
            dropout_profile=dropout_profile,
            apply_log_softmax=apply_log_softmax,
        )

        if policy_only:
            if return_search_aux and return_moves_left:
                return policy, None, None, None
            if return_search_aux:
                return policy, None, None
            return (policy, None, None) if return_moves_left else (policy, None)

        value, moves_left, search_q = self._value_branch(
            trunk,
            pooled=trunk_global,
            dropout_profile=dropout_profile,
            return_moves_left=return_moves_left,
            return_search_aux=return_search_aux,
        )
        if not return_moves_left and not return_search_aux:
            return policy, value

        if return_search_aux and return_moves_left:
            return policy, value, moves_left, search_q
        if return_search_aux:
            return policy, value, search_q
        return policy, value, moves_left

    def predict(self, board_tensor):
        """Return single-position policy probabilities and WDL value scalar."""
        return predict_single_position(self, board_tensor)
