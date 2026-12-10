"""
Training and evaluation functions for IL with WDL and move-weighted losses
"""

import queue
import re
import threading
import time
import math
from pathlib import Path
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from tqdm import tqdm
from filelock import FileLock

from src.models.data.se_cnn_v9.helpers import (
    ACTION_SIZE,
    build_hflip_inverse_index_map,
)
from src.models.data.nested_cnn_v10.encoder import (
    CASTLING_RIGHTS_PLANES,
    CURRENT_METADATA_START,
)

from .objectives import (
    ILTrainingObjective,
    ILEvaluationObjective,
    prepare_il_soft_policy_objective_target,
)
from src.common.metrics import MetricsCalculator


_IL_HFLIP_FORWARD_INDEX_MAP = None
_IL_HFLIP_FORWARD_INDEX_MAP_BY_DEVICE = {}
_IL_SOFT_POLICY_ROW_BUCKET = 128
_IL_REPLY_POLICY_ROW_BUCKET = 128

# Ordinary IL cross entropy is in the single digits. These generous ceilings
# catch corrupt targets or exploding activations while allowing noisy batches.
IL_STABILITY_MAX_LOSS = 100.0
IL_STABILITY_MAX_GRAD_NORM = 1_000.0
IL_STABILITY_MAX_LARGE_GRAD_SKIPS_PER_EPOCH = 4
IL_STABILITY_MAX_CONSECUTIVE_LARGE_GRAD_SKIPS = 1
IL_STABILITY_MAX_POLICY_BIAS_GRAD_SUM_RATIO = 0.05
IL_STABILITY_MIN_POLICY_BIAS_GRAD_SUM_ABS = 1.0e-4
IL_SPIKE_BUNDLE_RETENTION_COUNT = 5
_IL_SPIKE_BUNDLE_FILENAME_RE = re.compile(
    r"^il_spike_v2_norm_(?P<norm>[^_]+)_epoch_(?P<epoch>\d+)_"
    r"batch_(?P<batch>\d+)_(?P<created>\d+)\.pt$"
)
_IL_LEGACY_SPIKE_BUNDLE_FILENAME_RE = re.compile(
    r"^il_spike_epoch_(?P<epoch>\d+)_batch_(?P<batch>\d+)_"
    r"(?P<created>\d+)\.pt$"
)


class ILTrainingStabilityError(RuntimeError):
    """Raised before an unstable IL batch can update model parameters."""


def _check_il_training_batch_stability(
    loss, scalar_metrics, grad_norm, epoch, batch_idx, learning_rate,
    allow_scaler_overflow=False, main_policy_bias_grad_stats=None,
    allow_large_finite_grad=False,
):
    """Synchronize the safety scalars once, then reject non-finite/extreme batches."""
    keys = ('total', 'policy', 'value', 'moves_left')
    scalar_values = [
        loss.detach().float(),
        *(scalar_metrics[key].detach().float() for key in keys),
        grad_norm.detach().float(),
    ]
    if main_policy_bias_grad_stats is not None:
        scalar_values.extend(main_policy_bias_grad_stats)
    values = torch.stack(scalar_values).cpu().tolist()
    objective_loss, total_loss, policy_loss, value_loss, moves_left_loss, grad_norm_value = values[:6]
    loss_values = {
        'objective': objective_loss,
        'total': total_loss,
        'policy': policy_loss,
        'value': value_loss,
        'moves_left': moves_left_loss,
    }
    bad_losses = {
        name: value for name, value in loss_values.items()
        if not math.isfinite(value) or abs(value) > IL_STABILITY_MAX_LOSS
    }
    if bad_losses:
        raise ILTrainingStabilityError(
            f"IL stability guard stopped epoch {epoch + 1}, batch {batch_idx + 1} "
            f"before optimizer update: lr={learning_rate:.6g}, losses={loss_values}, "
            f"grad_norm={grad_norm_value:.6g}; "
            f"limits are |loss| <= {IL_STABILITY_MAX_LOSS:g}, "
            f"grad_norm <= {IL_STABILITY_MAX_GRAD_NORM:g}."
        )
    if not math.isfinite(grad_norm_value) and allow_scaler_overflow:
        # A finite loss with non-finite aggregate norm can result from a norm
        # reduction overflow even when GradScaler did not flag individual grads.
        return True, values[:6]
    if main_policy_bias_grad_stats is not None:
        bias_grad_sum, bias_grad_l1 = values[6:8]
        bias_grad_ratio = (
            abs(bias_grad_sum) / bias_grad_l1
            if bias_grad_l1 > 1.0e-12
            else 0.0
        )
        if (
            not math.isfinite(bias_grad_sum)
            or not math.isfinite(bias_grad_l1)
            or (
                bias_grad_ratio > IL_STABILITY_MAX_POLICY_BIAS_GRAD_SUM_RATIO
                and abs(bias_grad_sum) > IL_STABILITY_MIN_POLICY_BIAS_GRAD_SUM_ABS
            )
        ):
            raise ILTrainingStabilityError(
                f"IL stability guard stopped epoch {epoch + 1}, batch {batch_idx + 1} "
                f"before optimizer update: lr={learning_rate:.6g}, "
                f"main_policy_bias_grad_sum={bias_grad_sum:.6g}, "
                f"l1={bias_grad_l1:.6g}, ratio={bias_grad_ratio:.6g}; "
                "cross-entropy action-logit gradients must sum to approximately "
                f"zero (ratio limit={IL_STABILITY_MAX_POLICY_BIAS_GRAD_SUM_RATIO:g}, "
                f"absolute sum floor={IL_STABILITY_MIN_POLICY_BIAS_GRAD_SUM_ABS:g})."
            )
    if math.isfinite(grad_norm_value) and grad_norm_value > IL_STABILITY_MAX_GRAD_NORM:
        if allow_large_finite_grad:
            return 'large_finite_grad', values[:6]
        raise ILTrainingStabilityError(
            f"IL stability guard stopped epoch {epoch + 1}, batch {batch_idx + 1} "
            f"before optimizer update: lr={learning_rate:.6g}, "
            f"losses={loss_values}, grad_norm={grad_norm_value:.6g}; "
            f"limits are |loss| <= {IL_STABILITY_MAX_LOSS:g}, "
            f"grad_norm <= {IL_STABILITY_MAX_GRAD_NORM:g}."
        )
    if not math.isfinite(grad_norm_value):
        raise ILTrainingStabilityError(
            f"IL stability guard stopped epoch {epoch + 1}, batch {batch_idx + 1} "
            f"before optimizer update: lr={learning_rate:.6g}, "
            f"losses={loss_values}, grad_norm={grad_norm_value:.6g}; "
            f"limits are |loss| <= {IL_STABILITY_MAX_LOSS:g}, "
            f"grad_norm <= {IL_STABILITY_MAX_GRAD_NORM:g}."
        )
    return False, values[:6]


def validate_il_epoch_losses(losses, phase, enabled=True):
    """Reject extreme epoch-level metrics before logging or checkpoint selection."""
    if not enabled:
        return
    checked = {key: float(losses[key]) for key in ('total', 'policy', 'value', 'moves_left')}
    invalid = {
        name: value for name, value in checked.items()
        if not math.isfinite(value) or abs(value) > IL_STABILITY_MAX_LOSS
    }
    if invalid:
        raise ILTrainingStabilityError(
            f"IL stability guard rejected {phase} epoch losses: {invalid}; "
            f"each must be finite and have magnitude <= {IL_STABILITY_MAX_LOSS:g}."
        )


def _format_il_stability_batch_diagnostics(policy_logits, boards, targets, top_rows=5):
    """Report data and per-row logit/loss scale only when a v10 batch trips the guard."""
    try:
        logits = policy_logits.detach().float()
        log_probs = F.log_softmax(logits, dim=1)
        target_indices = targets.get('policy_indices')
        target_values = targets.get('policy_values')
        if target_indices is not None and target_values is not None:
            indices = target_indices.to(device=logits.device, dtype=torch.long)
            values = target_values.to(device=logits.device, dtype=logits.dtype)
            valid = (indices >= 0) & (indices < logits.size(1)) & (values > 0)
            safe_indices = indices.clamp(0, logits.size(1) - 1)
            target_mass = (values * valid.to(values.dtype)).sum(dim=1)
            row_loss = -(
                log_probs.gather(1, safe_indices)
                * torch.where(valid, values, torch.zeros_like(values))
            ).sum(dim=1) / target_mass.clamp_min(1.0e-8)
            fallback = -log_probs.gather(
                1, indices[:, :1].clamp(0, logits.size(1) - 1)
            ).squeeze(1)
            row_loss = torch.where(target_mass > 0.0, row_loss, fallback)
        else:
            moves = targets['moves'].reshape(-1).to(device=logits.device, dtype=torch.long)
            row_loss = F.cross_entropy(logits, moves, reduction='none')

        amplitude = logits.amax(dim=1) - logits.amin(dim=1)
        peak_abs_logit = logits.abs().amax(dim=1)
        quantiles = torch.tensor([0.5, 0.9, 0.99, 1.0], device=logits.device)
        loss_quantiles = torch.quantile(row_loss.float(), quantiles)
        amplitude_quantiles = torch.quantile(amplitude.float(), quantiles)
        peak_quantiles = torch.quantile(peak_abs_logit.float(), quantiles)
        top_count = min(max(1, int(top_rows)), int(row_loss.numel()))
        top_values, top_indices = torch.topk(row_loss, top_count)
        board_float = boards.detach().float()
        summary = torch.cat((torch.stack((
            board_float.amin(),
            board_float.amax(),
            (~torch.isfinite(board_float)).sum().float(),
        )), loss_quantiles, amplitude_quantiles, peak_quantiles,
            top_indices.float(), top_values.float(),
        )).cpu().tolist()
        board_min, board_max, board_nonfinite = summary[:3]
        cursor = 3
        loss_q = summary[cursor:cursor + 4]
        cursor += 4
        amplitude_q = summary[cursor:cursor + 4]
        cursor += 4
        peak_q = summary[cursor:cursor + 4]
        cursor += 4
        top_ids = summary[cursor:cursor + top_count]
        top_losses = summary[cursor + top_count:cursor + 2 * top_count]
        labels = ('p50', 'p90', 'p99', 'max')
        return (
            f"board[min={board_min:.6g}, max={board_max:.6g}, nonfinite={int(board_nonfinite)}]; "
            f"row_policy_ce={dict(zip(labels, (round(x, 6) for x in loss_q)))}; "
            f"logit_range={dict(zip(labels, (round(x, 6) for x in amplitude_q)))}; "
            f"row_peak_abs_logit={dict(zip(labels, (round(x, 6) for x in peak_q)))}; "
            f"worst_rows={[(int(i), round(v, 6)) for i, v in zip(top_ids, top_losses)]}"
        )
    except Exception as exc:
        return f"batch diagnostics unavailable ({type(exc).__name__}: {exc})"


def _task_gradient_probe_enabled(config):
    """Return whether IL should run the extra retained task-gradient probe."""
    debug_cfg = config.get("debug", {}) or {}
    il_debug_cfg = debug_cfg.get("il", {}) or {}
    if not isinstance(il_debug_cfg, dict):
        return False
    return bool(il_debug_cfg.get("task_gradient_probe", False))


def _finite_gradient_spike_capture_config(config):
    """Return the configured destination for V10 rejected-batch captures."""
    debug_cfg = config.get("debug", {}) or {}
    il_debug_cfg = debug_cfg.get("il", {}) or {}
    if not isinstance(il_debug_cfg, dict):
        return None
    if not bool(il_debug_cfg.get("capture_finite_gradient_spike_bundle", False)):
        return None

    project_root = Path(__file__).resolve().parents[3]
    configured_dir = il_debug_cfg.get("finite_gradient_spike_bundle_dir")
    output_dir = Path(configured_dir) if configured_dir else Path(
        "logs/debug/il_gradient_spikes"
    )
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    return output_dir


def _cpu_snapshot(value):
    """Copy tensors in a replay payload to independent CPU storage."""
    if torch.is_tensor(value):
        return value.detach().to(device="cpu").clone()
    if isinstance(value, dict):
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return {
            key: _cpu_snapshot(getattr(value, key))
            for key in value._fields
        }
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(item) for item in value)
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    return value


def _snapshot_spike_rng_state(device):
    state = {"cpu": torch.get_rng_state().clone()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device).clone()
    return state


def _snapshot_training_trunk_bn_state(model):
    batch_norm = getattr(model, "training_trunk_bn", None)
    if batch_norm is None:
        return None
    return {
        name: getattr(batch_norm, name).detach().clone()
        for name in ("running_mean", "running_var", "num_batches_tracked")
        if getattr(batch_norm, name, None) is not None
    }


def _il_objective_execution_metadata(
    batch_objective,
    requested_compiled_train_objective,
    requested_compiled_diagnostic_objective,
    compile_metadata,
):
    if (
        requested_compiled_diagnostic_objective is not None
        and batch_objective is requested_compiled_diagnostic_objective
    ):
        path = "compiled_diagnostic"
        compiled = True
    elif (
        requested_compiled_train_objective is not None
        and batch_objective is requested_compiled_train_objective
    ):
        path = "compiled_train"
        compiled = True
    else:
        path = "eager"
        compiled = False
    return {
        "path": path,
        "compiled": compiled,
        "compile": compile_metadata,
    }


def _il_spike_bundle_sort_key(candidate):
    return (
        -candidate["preclip_grad_norm"],
        candidate["created_unix_ns"],
        candidate["epoch"],
        candidate["batch_index"],
        candidate["path"].name,
    )


def _existing_il_spike_bundle_candidates(output_dir):
    """Read retention metadata without loading batch/model tensor storage."""
    candidates = []
    for path in output_dir.iterdir():
        if not path.is_file() or path.suffix != ".pt":
            continue

        match = _IL_SPIKE_BUNDLE_FILENAME_RE.fullmatch(path.name)
        filename_preclip_norm = None
        if match is not None:
            try:
                filename_preclip_norm = float(match.group("norm"))
                epoch = int(match.group("epoch"))
                batch_index = int(match.group("batch"))
                created_unix_ns = int(match.group("created"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(filename_preclip_norm) or filename_preclip_norm < 0.0:
                continue
        else:
            # Version-1 captures did not store their score in the name. Only
            # load files with the exact generated legacy shape and matching
            # bundle metadata. Arbitrarily renamed and unrelated files remain
            # unmanaged and are never deleted.
            match = _IL_LEGACY_SPIKE_BUNDLE_FILENAME_RE.fullmatch(path.name)
            if match is None:
                continue
            try:
                epoch = int(match.group("epoch"))
                batch_index = int(match.group("batch"))
                created_unix_ns = int(match.group("created"))
            except (TypeError, ValueError):
                continue
        # mmap + weights_only reads the small pickle metadata while leaving the
        # large board and model tensor storages untouched. This also verifies
        # that score-bearing v2 filenames really identify our saved bundle.
        bundle = None
        try:
            bundle = torch.load(
                path,
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            if (
                not isinstance(bundle, dict)
                or bundle.get("schema") != "il_finite_gradient_spike_v1"
                or bundle.get("epoch") != epoch
                or bundle.get("batch_index") != batch_index
                or bundle.get("created_unix_ns") != created_unix_ns
            ):
                continue
            preclip_grad_norm = float(bundle["preclip_grad_norm"])
            if (
                not math.isfinite(preclip_grad_norm)
                or preclip_grad_norm < 0.0
                or (
                    filename_preclip_norm is not None
                    and preclip_grad_norm != filename_preclip_norm
                )
            ):
                continue
        except Exception:
            # Legacy or user-provided files that cannot be safely identified
            # are preserved and excluded from managed retention.
            continue
        finally:
            bundle = None
        candidates.append({
            "path": path,
            "preclip_grad_norm": preclip_grad_norm,
            "epoch": epoch,
            "batch_index": batch_index,
            "created_unix_ns": created_unix_ns,
        })
    return candidates


def _prune_il_spike_bundle_candidates(candidates, retained_paths):
    for item in candidates:
        if item["path"] in retained_paths:
            continue
        try:
            item["path"].unlink(missing_ok=True)
        except OSError as exc:
            print(
                "IL spike bundle retention could not remove an outdated capture "
                f"{item['path']}: {type(exc).__name__}: {exc}"
            )


def _save_finite_gradient_spike_bundle(
    output_dir,
    model,
    config,
    *,
    epoch,
    batch_idx,
    boards,
    targets,
    soft_policy_row_indices,
    soft_policy_row_mask,
    prepared_soft_target,
    reply_policy_row_indices,
    reply_policy_row_mask,
    rng_state,
    pre_forward_bn_state,
    grad_scaler_state,
    use_amp,
    amp_dtype,
    preclip_grad_norm,
    objective_execution,
    loss_components,
):
    """Retain the five strongest rejected V10 batches for exact replay.

    The trainer calls this only after a finite oversized-gradient skip. The
    optimizer was not stepped, so the current parameters are the parameters
    that produced this batch's gradients. BatchNorm buffers are restored in
    the saved state to their values immediately before the forward pass. The
    output-directory lock covers candidate ranking, atomic save, and pruning
    so separate training processes share the same top-five set.
    """
    preclip_norm_value = float(preclip_grad_norm.detach().float().cpu().item())
    if not math.isfinite(preclip_norm_value) or preclip_norm_value < 0.0:
        raise ValueError(
            f"Spike capture requires a finite non-negative preclip norm, got {preclip_norm_value}."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".il_spike_retention.lock"
    with FileLock(str(lock_path), timeout=30.0):
        existing_candidates = _existing_il_spike_bundle_candidates(output_dir)
        created_unix_ns = max(
            time.time_ns(),
            max(
                (item["created_unix_ns"] + 1 for item in existing_candidates),
                default=0,
            ),
        )
        output_path = output_dir / (
            f"il_spike_v2_norm_{preclip_norm_value:.17e}_epoch_{epoch + 1}_"
            f"batch_{batch_idx + 1}_{created_unix_ns}.pt"
        )
        candidate = {
            "path": output_path,
            "preclip_grad_norm": preclip_norm_value,
            "epoch": int(epoch + 1),
            "batch_index": int(batch_idx + 1),
            "created_unix_ns": created_unix_ns,
        }
        retained = sorted(
            [*existing_candidates, candidate],
            key=_il_spike_bundle_sort_key,
        )[:IL_SPIKE_BUNDLE_RETENTION_COUNT]
        if not any(item["path"] == output_path for item in retained):
            _prune_il_spike_bundle_candidates(
                existing_candidates,
                {item["path"] for item in retained},
            )
            return None

        # Rank before copying the full model/batch to CPU or serializing it.
        model_state = _cpu_snapshot(model.state_dict())
        if pre_forward_bn_state is not None:
            for name, value in pre_forward_bn_state.items():
                model_state[f"training_trunk_bn.{name}"] = _cpu_snapshot(value)

        replay_config = {
            "model": _cpu_snapshot(dict(getattr(model, "model_config", {}) or {})),
            "imitation_learning": _cpu_snapshot(
                dict(config.get("imitation_learning", {}) or {})
            ),
            "reinforcement_learning": _cpu_snapshot(
                dict(config.get("reinforcement_learning", {}) or {})
            ),
        }
        bundle = {
            "schema": "il_finite_gradient_spike_v1",
            "created_unix_ns": created_unix_ns,
            "epoch": int(epoch + 1),
            "epoch_zero_based": int(epoch),
            "batch_index": int(batch_idx + 1),
            "batch_index_zero_based": int(batch_idx),
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "training_mode": bool(model.training),
            "trainable_parameter_names": [
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad
            ],
            "torch_version": str(torch.__version__),
            "config": replay_config,
            "debug": _cpu_snapshot(dict(config.get("debug", {}) or {})),
            "amp": {
                "enabled": bool(use_amp),
                "dtype": str(amp_dtype),
            },
            "grad_scaler": _cpu_snapshot(grad_scaler_state),
            "runtime_settings": {
                "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_enabled": bool(torch.backends.cudnn.enabled),
                "deterministic_algorithms": bool(
                    torch.are_deterministic_algorithms_enabled()
                ),
            },
            "preclip_grad_norm": preclip_norm_value,
            "objective_execution": _cpu_snapshot(objective_execution),
            "device": str(boards.device),
            "rng_state": _cpu_snapshot(rng_state),
            "pre_forward_bn_state": _cpu_snapshot(pre_forward_bn_state),
            "model_state_dict": model_state,
            "batch": {
                "boards": _cpu_snapshot(boards),
                "boards_memory_format": (
                    "channels_last"
                    if boards.ndim == 4
                    and boards.is_contiguous(memory_format=torch.channels_last)
                    else "contiguous"
                ),
                "targets": _cpu_snapshot(targets),
                "soft_policy_row_indices": _cpu_snapshot(soft_policy_row_indices),
                "soft_policy_row_mask": _cpu_snapshot(soft_policy_row_mask),
                "prepared_soft_target": _cpu_snapshot(prepared_soft_target),
                "reply_policy_row_indices": _cpu_snapshot(reply_policy_row_indices),
                "reply_policy_row_mask": _cpu_snapshot(reply_policy_row_mask),
            },
            "loss_components": _cpu_snapshot(loss_components),
        }

        temporary_path = output_path.with_name(output_path.name + ".tmp")
        try:
            torch.save(bundle, temporary_path)
            temporary_path.replace(output_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

        retained_paths = {item["path"] for item in retained}
        _prune_il_spike_bundle_candidates(existing_candidates, retained_paths)
    return output_path


class _DeferredILTelemetry:
    """Collect detached scalar telemetry and synchronize it in bounded groups."""

    _LOSS_KEYS = ('total', 'policy', 'value', 'moves_left')

    def __init__(self, clip_limit=None):
        self.clip_limit = clip_limit
        self.pending = []
        self.loss_totals = {key: 0.0 for key in self._LOSS_KEYS}
        self.grad_total_norm_sum = 0.0
        self.grad_clip_scale_sum = 0.0
        self.grad_clipped_batches = 0
        self.grad_scaler_skipped_batches = 0
        self.grad_oversized_skipped_batches = 0

    def append(self, scalar_metrics, grad_norm=None, grad_scaler_skipped=False):
        row = [scalar_metrics[key].detach() for key in self._LOSS_KEYS]
        if self.clip_limit is not None:
            row.append(
                torch.zeros_like(grad_norm.detach())
                if grad_scaler_skipped else grad_norm.detach()
            )
            self.grad_scaler_skipped_batches += int(bool(grad_scaler_skipped))
        self.pending.append(row)

    def append_checked_values(
        self, checked_values, grad_scaler_skipped=False
    ):
        """Accumulate host values already copied by the V10 stability guard."""
        for index, key in enumerate(self._LOSS_KEYS, start=1):
            self.loss_totals[key] += checked_values[index]
        if self.clip_limit is not None:
            total_grad_norm = 0.0 if grad_scaler_skipped else checked_values[5]
            clip_scale = min(
                1.0,
                self.clip_limit / max(total_grad_norm, 1.0e-12),
            )
            self.grad_total_norm_sum += total_grad_norm
            self.grad_clip_scale_sum += clip_scale
            self.grad_clipped_batches += int(clip_scale < 1.0 - 1.0e-6)
            self.grad_scaler_skipped_batches += int(bool(grad_scaler_skipped))

    def flush(self):
        if not self.pending:
            return
        # A single packed transfer replaces per-component/per-batch .item()
        # calls. Float64 conversion retains each source scalar's exact value.
        flat_values = [value for row in self.pending for value in row]
        packed = torch.stack(flat_values).reshape(len(self.pending), -1)
        rows = packed.cpu().tolist()
        self.pending.clear()
        for row in rows:
            for index, key in enumerate(self._LOSS_KEYS):
                self.loss_totals[key] += row[index]
            if self.clip_limit is not None:
                total_grad_norm = row[4]
                clip_scale = min(
                    1.0,
                    self.clip_limit / max(total_grad_norm, 1.0e-12),
                )
                self.grad_total_norm_sum += total_grad_norm
                self.grad_clip_scale_sum += clip_scale
                self.grad_clipped_batches += int(clip_scale < 1.0 - 1.0e-6)


def _prepare_il_aux_row_metadata(
    batch_data,
    *,
    include_soft_policy=True,
    include_reply_policy=True,
    soft_row_bucket=_IL_SOFT_POLICY_ROW_BUCKET,
):
    """Attach CPU-side compact-row selections before batches are copied to CUDA.

    Soft rows follow the shared loss helper's exact eligibility rules: at least
    two distinct in-range positive target actions and a positive finite row
    weight. Bucket padding repeats an already active row; companion tensor
    masks exclude padding without a data-dependent Python slice.
    """
    if not isinstance(batch_data, dict):
        return batch_data

    prepared = dict(batch_data)
    policy_indices = prepared.get('policy_indices')
    policy_values = prepared.get('policy_values')
    soft_present = bool(
        include_soft_policy
        and torch.is_tensor(policy_indices)
        and torch.is_tensor(policy_values)
    )
    if soft_present:
        indices = policy_indices.detach().to(device='cpu')
        if indices.dtype not in (torch.int16, torch.int32, torch.int64):
            indices = indices.to(dtype=torch.long)
        values = policy_values.detach().to(device='cpu')
        if values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            values = values.to(dtype=torch.float32)
        if indices.ndim != 2 or tuple(indices.shape) != tuple(values.shape):
            raise ValueError(
                "IL sparse policy indices and values must share shape (batch, support)"
            )
        positive = (
            (indices >= 0)
            & (indices < int(ACTION_SIZE))
            & torch.isfinite(values)
            & (values > 0.0)
        )
        sortable = torch.where(positive, indices, int(ACTION_SIZE))
        sorted_indices = torch.sort(sortable, dim=1).values
        distinct_positive = sorted_indices < int(ACTION_SIZE)
        if sorted_indices.size(1) > 1:
            distinct_positive[:, 1:] &= (
                sorted_indices[:, 1:] != sorted_indices[:, :-1]
            )
        active_soft = distinct_positive.sum(dim=1) >= 2

        row_weights = prepared.get(
            'policy_sample_weight', prepared.get('sample_weight')
        )
        if row_weights is not None:
            weights = torch.as_tensor(row_weights).detach().to(
                device='cpu', dtype=torch.float32
            ).reshape(-1)
            if weights.numel() != indices.size(0):
                raise ValueError(
                    "IL policy row weights must contain one value per batch row"
                )
            # The shared helper maps all non-finite values to zero, then clips
            # negative weights to zero.
            active_soft &= torch.isfinite(weights) & (weights > 0.0)

        soft_rows = torch.nonzero(active_soft, as_tuple=False).flatten()
        soft_count = int(soft_rows.numel())
        bucket_size = max(0, int(soft_row_bucket or 0))
        if soft_count == int(indices.size(0)):
            # None tells the model to use its existing full-batch features
            # directly, avoiding an identity gather and target reindex.
            soft_rows = None
        elif soft_count and bucket_size > 0:
            desired_size = min(
                int(indices.size(0)),
                ((soft_count + bucket_size - 1) // bucket_size) * bucket_size,
            )
            if desired_size > soft_count:
                soft_rows = torch.cat(
                    (soft_rows, soft_rows[-1:].expand(desired_size - soft_count))
                )
        prepared['_il_soft_policy_row_indices'] = soft_rows
        prepared['_il_soft_policy_row_count'] = soft_count
        if soft_rows is None:
            prepared['_il_soft_policy_row_mask'] = None
        else:
            prepared['_il_soft_policy_row_mask'] = torch.arange(
                soft_rows.numel(), dtype=torch.long
            ) < soft_count
        prepared['_il_soft_policy_targets_present'] = True
    else:
        prepared['_il_soft_policy_row_indices'] = torch.empty(0, dtype=torch.long)
        prepared['_il_soft_policy_row_count'] = 0
        prepared['_il_soft_policy_targets_present'] = False

    reply_actions = prepared.get('reply_action_indices')
    reply_targets = prepared.get('reply_target_indices')
    reply_present = bool(
        include_reply_policy
        and torch.is_tensor(reply_actions)
        and torch.is_tensor(reply_targets)
    )
    if reply_present:
        actions = reply_actions.detach().to(device='cpu', dtype=torch.long).reshape(-1)
        targets = reply_targets.detach().to(device='cpu', dtype=torch.long).reshape(-1)
        if actions.numel() != targets.numel():
            raise ValueError("IL reply actions and targets must have the same row count")
        active_reply = (
            (actions >= 0)
            & (actions < int(ACTION_SIZE))
            & (targets >= 0)
            & (targets < int(ACTION_SIZE))
        )
        reply_rows = torch.nonzero(active_reply, as_tuple=False).flatten()
        reply_count = int(reply_rows.numel())
        if reply_count == int(actions.numel()):
            prepared['_il_reply_policy_row_indices'] = None
            prepared['_il_reply_policy_row_mask'] = None
        elif reply_count == 0:
            prepared['_il_reply_policy_row_indices'] = reply_rows
            prepared['_il_reply_policy_row_mask'] = torch.empty(0, dtype=torch.bool)
        else:
            bucket_size = max(1, int(soft_row_bucket or _IL_REPLY_POLICY_ROW_BUCKET))
            desired_size = min(
                int(actions.numel()),
                ((reply_count + bucket_size - 1) // bucket_size) * bucket_size,
            )
            if desired_size > reply_count:
                reply_rows = torch.cat(
                    (reply_rows, reply_rows[-1:].expand(desired_size - reply_count))
                )
            prepared['_il_reply_policy_row_indices'] = reply_rows
            prepared['_il_reply_policy_row_mask'] = torch.arange(
                desired_size, dtype=torch.long
            ) < reply_count
        prepared['_il_reply_policy_row_count'] = reply_count
        prepared['_il_reply_policy_targets_present'] = True
    else:
        prepared['_il_reply_policy_row_indices'] = torch.empty(0, dtype=torch.long)
        prepared['_il_reply_policy_row_mask'] = torch.empty(0, dtype=torch.bool)
        prepared['_il_reply_policy_row_count'] = 0
        prepared['_il_reply_policy_targets_present'] = False

    return prepared


def _il_retained_gradient_runtime_context(enabled=True):
    """Scope PyTorch's AOT donation guard exception to IL's retained-grad pass."""
    if not enabled:
        return nullcontext()
    try:
        return torch._functorch.config.patch(donated_buffer=False)
    except AttributeError as exc:
        raise RuntimeError(
            "Compiled IL task-gradient diagnostics require PyTorch's "
            "functorch donated_buffer configuration"
        ) from exc


def _unwrap_model_for_training_capabilities(model):
    """Follow common wrappers so capability flags survive compile/DDP wrappers."""
    seen = set()
    current = model
    while id(current) not in seen:
        seen.add(id(current))
        next_model = getattr(current, "_orig_mod", None)
        if next_model is None:
            next_model = getattr(current, "module", None)
        if next_model is None and getattr(current, "_il_joint_objective", False):
            next_model = getattr(current, "model", None)
        if next_model is None:
            break
        current = next_model
    return current


def _supports_training_aux(model):
    return bool(getattr(_unwrap_model_for_training_capabilities(model), "supports_training_aux", False))


def _gradient_family(name):
    lowered = str(name).lower()
    while True:
        if lowered.startswith('_orig_mod.'):
            lowered = lowered[len('_orig_mod.'):]
        elif lowered.startswith('module.'):
            lowered = lowered[len('module.'):]
        else:
            break
    if lowered.startswith(('policy_', 'bn_policy_', 'soft_policy_', 'bn_soft_policy_')) or any(
        token in lowered
        for token in ('.policy_', '.bn_policy_', '.soft_policy_', '.bn_soft_policy_')
    ):
        return 'policy'
    if (
        lowered.startswith((
            'value_', 'bn_value_', 'moves_left_', 'bn_moves_left_',
            'bn_search_q_',
        ))
        or any(token in lowered for token in (
            '.value_', '.bn_value_', '.moves_left_', '.bn_moves_left_',
            '.bn_search_q_',
        ))
    ):
        return 'value'
    return 'backbone'


def _gradient_family_norms(model):
    sums = {'backbone': None, 'policy': None, 'value': None}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        family = _gradient_family(name)
        squared = parameter.grad.detach().float().pow(2).sum()
        sums[family] = squared if sums[family] is None else sums[family] + squared
    present = [family for family, squared in sums.items() if squared is not None]
    if not present:
        return {family: 0.0 for family in sums}
    norms = torch.stack([torch.sqrt(sums[family]) for family in present]).cpu().tolist()
    result = {family: 0.0 for family in sums}
    result.update(zip(present, norms))
    return result


def _format_finite_gradient_spike_diagnostics(
    model,
    preclip_total_norm,
    clip_limit,
    loss_components,
    top_parameters=6,
):
    """Localize a rare finite spike after clipping using its shared scale.

    Per-parameter norms are measured after global clipping and divided by the
    clipping coefficient to estimate their preclip values. This is diagnostic
    only and runs on the exceptional skip path, not on ordinary training steps.
    """
    try:
        total_norm = preclip_total_norm.detach().float().reshape(())
        if math.isfinite(float(clip_limit)) and clip_limit > 0.0:
            clip_scale = (
                float(clip_limit) / (total_norm + 1.0e-6)
            ).clamp(max=1.0)
        else:
            clip_scale = torch.ones_like(total_norm)

        parameter_names = []
        parameter_norms = []
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            parameter_names.append(str(name))
            parameter_norms.append(grad.detach().norm(2).float().reshape(()))

        component_names = []
        component_tensors = []
        for name, value in loss_components.items():
            if torch.is_tensor(value) and value.numel() == 1:
                component_names.append(str(name))
                component_tensors.append(value.detach().float().reshape(()))

        packed = torch.stack(
            [total_norm, clip_scale, *component_tensors, *parameter_norms]
        ).cpu().tolist()
        total_norm_value, clip_scale_value = packed[:2]
        cursor = 2
        component_values = packed[cursor:cursor + len(component_names)]
        cursor += len(component_names)
        postclip_norms = packed[cursor:]

        denominator = max(float(clip_scale_value), 1.0e-30)
        estimated = [
            (name, post_norm / denominator)
            for name, post_norm in zip(parameter_names, postclip_norms)
        ]
        top = sorted(estimated, key=lambda row: row[1], reverse=True)[
            :max(1, int(top_parameters))
        ]
        family_sums = {'backbone': 0.0, 'policy': 0.0, 'value': 0.0}
        for name, norm in estimated:
            family = _gradient_family(name)
            family_sums[family] += norm * norm
        family_norms = {
            family: math.sqrt(value)
            for family, value in family_sums.items()
        }
        component_summary = {
            name: round(value, 6)
            for name, value in zip(component_names, component_values)
        }
        top_summary = [
            (name, round(norm, 5))
            for name, norm in top
        ]
        family_summary = ", ".join(
            f"{key}: {value:.5g}"
            for key, value in family_norms.items()
        )
        return (
            f"gradient_localization[preclip_total={total_norm_value:.5g}, "
            f"postclip_global_scale={clip_scale_value:.5g}, "
            f"top_estimated_preclip_parameter_norms={top_summary}, "
            f"estimated_preclip_families={{{family_summary}}}, "
            f"component_losses={component_summary}]"
        )
    except Exception as exc:
        return (
            "gradient localization unavailable "
            f"({type(exc).__name__}: {exc})"
        )


def _task_gradient_probe(policy_objective, value_objective, model):
    """Measure task interaction on a shared norm or final trunk projection.

    V9 uses ``final_bn``. V10 has no trainable final trunk norm, so probe its
    last shared expansion convolution instead. This is not a full-backbone norm.
    """
    probe_owner = _unwrap_model_for_training_capabilities(model)
    probe_layer = getattr(probe_owner, 'final_norm', None)
    if probe_layer is None:
        probe_layer = getattr(probe_owner, 'final_bn', None)
    probe = getattr(probe_layer, 'weight', None)
    if probe is None:
        tower = getattr(probe_owner, 'residual_tower', None)
        if tower:
            probe = getattr(getattr(tower[-1], 'expand', None), 'weight', None)
    empty = {
        'policy_probe_norm': None,
        'value_probe_norm': None,
        'policy_value_cosine': None,
    }
    if probe is None or not probe.requires_grad:
        return empty
    policy_grad = torch.autograd.grad(
        policy_objective, probe, retain_graph=True, allow_unused=True,
    )[0]
    value_grad = torch.autograd.grad(
        value_objective, probe, retain_graph=True, allow_unused=True,
    )[0]
    policy_flat = policy_grad.detach().float().reshape(-1) if policy_grad is not None else None
    value_flat = value_grad.detach().float().reshape(-1) if value_grad is not None else None
    policy_norm = torch.linalg.vector_norm(policy_flat) if policy_flat is not None else None
    value_norm = torch.linalg.vector_norm(value_flat) if value_flat is not None else None
    cosine = (
        torch.dot(policy_flat, value_flat) / (policy_norm * value_norm)
        if policy_flat is not None and value_flat is not None
        else None
    )
    scalar_tensors = []
    scalar_names = []
    if policy_norm is not None:
        scalar_names.append('policy_probe_norm')
        scalar_tensors.append(policy_norm)
    if value_norm is not None:
        scalar_names.append('value_probe_norm')
        scalar_tensors.append(value_norm)
    if cosine is not None:
        scalar_names.append('policy_value_cosine')
        scalar_tensors.append(cosine)
    scalar_values = torch.stack(scalar_tensors).cpu().tolist() if scalar_tensors else []
    scalar_summary = dict(zip(scalar_names, scalar_values))
    policy_norm_value = scalar_summary.get('policy_probe_norm')
    value_norm_value = scalar_summary.get('value_probe_norm')
    cosine_value = scalar_summary.get('policy_value_cosine')
    return {
        'policy_probe_norm': policy_norm_value,
        'value_probe_norm': value_norm_value,
        'policy_value_cosine': (
            max(-1.0, min(1.0, cosine_value))
            if (
                cosine_value is not None
                and policy_norm_value > 0.0
                and value_norm_value > 0.0
            )
            else None
        ),
    }


class _DataLoaderTailSkip(StopIteration):
    def __init__(self, skipped_batches):
        super().__init__(skipped_batches)
        self.skipped_batches = max(0, int(skipped_batches or 0))


def _move_batch_to_device(batch_data, device, non_blocking=True):
    """Move a DataLoader batch to device, keeping board tensors channels-last."""
    if torch.is_tensor(batch_data):
        return batch_data.to(device, non_blocking=non_blocking)
    if isinstance(batch_data, dict):
        moved = {}
        for key, value in batch_data.items():
            if torch.is_tensor(value):
                if key in {
                    # Stable adaptive row IDs are consumed by the CPU sampler only
                    # after the epoch; avoid staging them on CUDA and copying
                    # them back for feedback bookkeeping.
                    'sample_id',
                    'occurrence_count',
                    'policy_mass_kept',
                    'value_occurrence_count',
                }:
                    moved[key] = value
                    continue
                if key == 'board':
                    moved[key] = value.to(
                        device,
                        memory_format=torch.channels_last,
                        non_blocking=non_blocking,
                    )
                else:
                    moved[key] = value.to(device, non_blocking=non_blocking)
            else:
                moved[key] = value
        return moved
    if isinstance(batch_data, (tuple, list)):
        moved_items = []
        for idx, value in enumerate(batch_data):
            if torch.is_tensor(value):
                if idx == 0:
                    moved_items.append(
                        value.to(
                            device,
                            memory_format=torch.channels_last,
                            non_blocking=non_blocking,
                        )
                    )
                else:
                    moved_items.append(value.to(device, non_blocking=non_blocking))
            else:
                moved_items.append(value)
        return type(batch_data)(moved_items)
    return batch_data


def _record_batch_stream(batch_data, stream):
    if torch.is_tensor(batch_data):
        if batch_data.is_cuda:
            batch_data.record_stream(stream)
    elif isinstance(batch_data, dict):
        for value in batch_data.values():
            _record_batch_stream(value, stream)
    elif isinstance(batch_data, (tuple, list)):
        for value in batch_data:
            _record_batch_stream(value, stream)


def _prepare_boards_for_model(boards, use_amp, amp_dtype):
    if use_amp:
        if boards.is_cuda and boards.dtype in (torch.float16, torch.bfloat16):
            return boards.to(dtype=amp_dtype) if boards.dtype != amp_dtype else boards
        return boards
    return boards.float() if boards.dtype != torch.float32 else boards


def _il_hflip_forward_index_map(device):
    global _IL_HFLIP_FORWARD_INDEX_MAP
    if _IL_HFLIP_FORWARD_INDEX_MAP is None:
        inverse = torch.from_numpy(build_hflip_inverse_index_map()).long()
        if int(inverse.numel()) != int(ACTION_SIZE):
            raise ValueError(f"IL horizontal-flip map length mismatch: {inverse.numel()} != {ACTION_SIZE}")
        forward = torch.empty_like(inverse)
        forward[inverse] = torch.arange(inverse.numel(), dtype=inverse.dtype)
        _IL_HFLIP_FORWARD_INDEX_MAP = forward
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    forward_map = _IL_HFLIP_FORWARD_INDEX_MAP_BY_DEVICE.get(device)
    if forward_map is None:
        forward_map = _IL_HFLIP_FORWARD_INDEX_MAP.to(
            device=device,
        )
        _IL_HFLIP_FORWARD_INDEX_MAP_BY_DEVICE[device] = forward_map
    return forward_map


def _maybe_augment_il_batch(
    boards,
    moves,
    policy_indices,
    config,
    reply_action_indices=None,
    reply_target_indices=None,
):
    """Apply exact horizontal board/policy symmetry to a random train subset."""
    aug_cfg = (config.get('imitation_learning', {}) or {}).get('augmentation', {}) or {}
    if not aug_cfg.get('enabled', False):
        return boards, moves, policy_indices, reply_action_indices, reply_target_indices
    try:
        probability = float(aug_cfg.get('horizontal_flip_prob', 0.0) or 0.0)
    except (TypeError, ValueError):
        probability = 0.0
    probability = max(0.0, min(1.0, probability))
    if probability <= 0.0 or boards.size(0) <= 0:
        return boards, moves, policy_indices, reply_action_indices, reply_target_indices

    flip_mask = torch.rand(boards.size(0), device=boards.device) < probability
    if boards.dim() == 4:
        model_cfg = config.get("model", {}) or {}
        encoder_id = str(model_cfg.get("input_encoder_id", "planes_history_v1"))
        if encoder_id == "planes_history_v2":
            history_positions = int(model_cfg.get("history_positions", 0) or 0)
            castling_start = CURRENT_METADATA_START(history_positions)
            castling_end = castling_start + CASTLING_RIGHTS_PLANES
            if int(boards.size(1)) < castling_end:
                raise ValueError(
                    "V10 IL augmentation expected four current castling-right planes "
                    f"at {castling_start}:{castling_end}, got {int(boards.size(1))} planes"
                )
            castling_planes = boards[:, castling_start:castling_end]
        elif int(boards.size(1)) >= 16:
            # Keep the established v9 16-plane-per-position layout unchanged.
            castling_planes = boards[:, 12::16]
        else:
            castling_planes = None
        if castling_planes is not None:
            # File mirroring is not an exact symmetry while either side retains
            # castling rights: the king starts on the e-file, not the centre.
            has_castling_rights = castling_planes.abs().amax(dim=(1, 2, 3)) > 0
            flip_mask &= ~has_castling_rights
    flip_rows = torch.nonzero(flip_mask, as_tuple=True)[0]
    if flip_rows.numel() == 0:
        return boards, moves, policy_indices, reply_action_indices, reply_target_indices

    flipped_boards = torch.flip(boards.index_select(0, flip_rows), dims=[3])
    boards.index_copy_(0, flip_rows, flipped_boards)
    forward_map = _il_hflip_forward_index_map(boards.device)
    if moves is not None:
        flipped_moves = moves.index_select(0, flip_rows)
        valid_moves = (flipped_moves >= 0) & (flipped_moves < int(ACTION_SIZE))
        mirrored_moves = forward_map[
            flipped_moves.long().clamp(min=0, max=int(ACTION_SIZE) - 1)
        ].to(dtype=moves.dtype)
        moves.index_copy_(
            0, flip_rows, torch.where(valid_moves, mirrored_moves, flipped_moves)
        )
    if policy_indices is not None:
        flipped_policy = policy_indices.index_select(0, flip_rows)
        valid_policy = (flipped_policy >= 0) & (flipped_policy < int(ACTION_SIZE))
        mirrored_policy = forward_map[
            flipped_policy.long().clamp(min=0, max=int(ACTION_SIZE) - 1)
        ].to(dtype=policy_indices.dtype)
        policy_indices.index_copy_(
            0, flip_rows, torch.where(valid_policy, mirrored_policy, flipped_policy)
        )
    for action_indices in (reply_action_indices, reply_target_indices):
        if action_indices is None:
            continue
        flipped_actions = action_indices.index_select(0, flip_rows)
        valid_actions = (flipped_actions >= 0) & (flipped_actions < int(ACTION_SIZE))
        mirrored_actions = forward_map[
            flipped_actions.long().clamp(min=0, max=int(ACTION_SIZE) - 1)
        ].to(dtype=action_indices.dtype)
        action_indices.index_copy_(
            0, flip_rows, torch.where(valid_actions, mirrored_actions, flipped_actions)
        )
    return boards, moves, policy_indices, reply_action_indices, reply_target_indices


def _iter_prefetched_batches(
    loader,
    device,
    non_blocking=True,
    enabled=True,
    queue_size=2,
    batch_transform=None,
):
    """
    Copy CPU batches to CUDA on a background thread and side stream.

    The previous single-threaded prefetch path still had to wait for
    DataLoader.__next__ before yielding the current GPU batch. With expensive IL
    batches that creates visible GPU idle gaps. This version lets the DataLoader
    wait and enqueue host->device copies while the main thread runs the model.
    """
    if not enabled or device.type != 'cuda' or not torch.cuda.is_available():
        for batch_data in loader:
            if batch_transform is not None:
                batch_data = batch_transform(batch_data)
            yield batch_data
        return

    queue_size = max(1, int(queue_size or 1))
    batch_queue = queue.Queue(maxsize=queue_size)
    stop_event = threading.Event()
    sentinel = object()

    def _put(item):
        while not stop_event.is_set():
            try:
                batch_queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _prefetch_worker():
        try:
            prefetch_stream = torch.cuda.Stream(device=device)
            with torch.cuda.device(device):
                for cpu_batch in loader:
                    if stop_event.is_set():
                        break
                    if batch_transform is not None:
                        cpu_batch = batch_transform(cpu_batch)
                    with torch.cuda.stream(prefetch_stream):
                        gpu_batch = _move_batch_to_device(
                            cpu_batch,
                            device,
                            non_blocking=non_blocking,
                        )
                        event = torch.cuda.Event()
                        event.record(prefetch_stream)
                    if not _put((gpu_batch, event, None)):
                        break
        except BaseException as exc:
            _put((None, None, exc))
        finally:
            _put((sentinel, None, None))

    current_stream = torch.cuda.current_stream(device)
    worker = threading.Thread(target=_prefetch_worker, name="cuda-batch-prefetch", daemon=True)
    worker.start()

    try:
        while True:
            batch, event, exc = batch_queue.get()
            if exc is not None:
                raise exc
            if batch is sentinel:
                break
            current_stream.wait_event(event)
            _record_batch_stream(batch, current_stream)
            yield batch
    finally:
        stop_event.set()
        worker.join(timeout=1.0)


def _is_dataloader_worker_failure(exc):
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "dataloader worker" in text
        or "exited unexpectedly" in text
        or ("worker" in text and "killed" in text)
        or "broken pipe" in text
        or "eoferror" in text
    )


def _make_prefetched_iterator(
    loader, device, non_blocking, enabled, queue_size, batch_transform=None
):
    return _iter_prefetched_batches(
        loader,
        device,
        non_blocking=non_blocking,
        enabled=enabled,
        queue_size=queue_size,
        batch_transform=batch_transform,
    )


def _next_resilient_batch(iterator_state, label):
    iterator = iterator_state['iterator']
    while True:
        try:
            batch = next(iterator)
            restart_skip_batches = max(
                0, int(iterator_state.get('restart_skip_batches', 0) or 0)
            )
            if restart_skip_batches:
                # The adaptive sampler repeats its deterministic epoch
                # rows when a DataLoader iterator is recreated. Drain the
                # already-committed prefix so sampler feedback remains unique.
                iterator_state['restart_skip_batches'] = restart_skip_batches - 1
                continue
            return batch
        except StopIteration:
            raise
        except BaseException as exc:
            is_worker_failure = _is_dataloader_worker_failure(exc)
            expected_batches = int(iterator_state.get('expected_batches', 0) or 0)
            processed_batches = int(iterator_state.get('processed_batches', 0) or 0)
            remaining_batches = max(0, expected_batches - processed_batches)
            tail_tolerance = max(0, int(iterator_state.get('tail_tolerance_batches', 0) or 0))
            if (
                iterator_state['enabled']
                and is_worker_failure
                and expected_batches > 0
                and 0 < remaining_batches <= tail_tolerance
            ):
                print(
                    f"\n  Warning: {label} DataLoader worker failed with "
                    f"{remaining_batches}/{expected_batches} batches left; "
                    "skipping tail batch(es); workers will be recreated next epoch."
                )
                raise _DataLoaderTailSkip(remaining_batches)

            if (
                not iterator_state['enabled']
                or not is_worker_failure
                or iterator_state['restarts'] >= iterator_state['max_restarts']
            ):
                raise

            iterator_state['restarts'] += 1
            try:
                close = getattr(iterator, 'close', None)
                if close is not None:
                    close()
            except Exception:
                pass

            print(
                f"\n  Warning: {label} DataLoader worker failed; "
                f"restarting iterator {iterator_state['restarts']}/{iterator_state['max_restarts']}..."
            )
            iterator_state['restart_skip_batches'] = (
                int(iterator_state.get('processed_batches', 0) or 0)
                if iterator_state.get('preserve_processed_batches_on_restart', False)
                else 0
            )
            iterator = _make_prefetched_iterator(
                iterator_state['loader'],
                iterator_state['device'],
                iterator_state['non_blocking'],
                iterator_state['prefetch_enabled'],
                iterator_state['queue_size'],
                iterator_state.get('batch_transform'),
            )
            iterator_state['iterator'] = iterator


def _adaptive_sampler_for_loader(loader):
    sampler = getattr(loader, "sampler", None)
    if sampler is None:
        sampler = getattr(getattr(loader, "batch_sampler", None), "sampler", None)
    if all(
        callable(getattr(sampler, name, None))
        for name in ("set_epoch", "update_feedback", "stats")
    ):
        return sampler
    return None


def train_epoch_il(
    model,
    train_loader,
    optimizer,
    scheduler,
    config,
    device,
    scaler,
    epoch=0,
    debug_log_file=None,
    profile=False,
    step_scheduler=True,
    non_blocking_transfer=True,
    progress_callback=None,
    compiled_train_objective=None,
    compiled_diagnostic_objective=None,
    compiled_objective_metadata=None,
):
    """
    đź†• v4.3: Train one epoch with WDL value head and move-weighted losses
    
    Key Changes:
    - Value predictions are now (B, 3) WDL logits
    - Win predictions use move-weighted BCE
    - Simplified loss computation via CombinedLoss
    
    Args:
        model: chess policy/value model
        train_loader: DataLoader with training data
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        config: Configuration dict
        device: torch.device
        scaler: GradScaler for mixed precision
        epoch: Current epoch number
        debug_log_file: Path to debug log (optional)
        step_scheduler: Whether to step the provided scheduler at epoch end
        non_blocking_transfer: Use async host->device copies when possible
        progress_callback: Optional cheap callback polled during the epoch
    
    Returns:
        Tuple of (losses_dict, metrics_dict, profile_stats or None)
    """
    requested_compiled_train_objective = compiled_train_objective
    requested_compiled_diagnostic_objective = compiled_diagnostic_objective
    adaptive_sampler = _adaptive_sampler_for_loader(train_loader)
    adaptive_feedback_ids = None
    adaptive_feedback_gaps = None
    adaptive_feedback_rows = 0
    if adaptive_sampler is not None:
        adaptive_sampler.set_epoch(epoch)
        feedback_capacity = len(adaptive_sampler)
        if int(getattr(adaptive_sampler, "pool_size", 0)) > 2_147_483_647:
            raise ValueError(
                "Adaptive sampler pools must fit the int32 feedback index buffer."
            )
        adaptive_feedback_ids = torch.empty(
            feedback_capacity, dtype=torch.int32
        )
        adaptive_feedback_gaps = torch.empty(
            (feedback_capacity, 2), dtype=torch.float16, device=device
        )
    model.train()
    if compiled_train_objective is None:
        compiled_train_objective = ILTrainingObjective(model, config)
    v10_aux_enabled = _supports_training_aux(model)
    model_cfg = config.get('model', {}) or {}
    bn_head_loss_weight = float(model_cfg.get('bn_head_loss_weight', 0.8)) if v10_aux_enabled else 0.0
    soft_policy_temperature = float(model_cfg.get('soft_policy_temperature', 4.0)) if v10_aux_enabled else 4.0
    soft_policy_loss_weight = float(model_cfg.get('soft_policy_loss_weight', 0.25)) if v10_aux_enabled else 0.0
    reply_policy_head_id = str(model_cfg.get('reply_policy_head_id', '') or '')
    reply_policy_enabled = (
        v10_aux_enabled
        and reply_policy_head_id == 'action_conditioned_spatial_v1'
    )
    il_cfg = config.get('imitation_learning', {}) or {}
    reply_policy_loss_weight = float(
        il_cfg.get('reply_head_loss_weight', 0.1 if reply_policy_enabled else 0.0)
    ) if reply_policy_enabled else 0.0
    if v10_aux_enabled:
        if not 0.0 <= bn_head_loss_weight <= 1.0:
            raise ValueError(f"model.bn_head_loss_weight must be in [0, 1], got {bn_head_loss_weight}")
        if soft_policy_temperature <= 0.0:
            raise ValueError(
                f"model.soft_policy_temperature must be positive, got {soft_policy_temperature}"
            )
        if soft_policy_loss_weight < 0.0:
            raise ValueError(
                f"model.soft_policy_loss_weight must be non-negative, got {soft_policy_loss_weight}"
            )
        if reply_policy_loss_weight < 0.0:
            raise ValueError(
                "imitation_learning.reply_head_loss_weight must be non-negative, "
                f"got {reply_policy_loss_weight}"
            )
    debug_cfg = config.get('debug', {}) or {}
    il_debug_cfg = debug_cfg.get('il', {}) or {}
    if not isinstance(il_debug_cfg, dict):
        il_debug_cfg = {}
    run_task_gradient_probe = _task_gradient_probe_enabled(config)
    spike_bundle_dir = (
        _finite_gradient_spike_capture_config(config)
        if v10_aux_enabled else None
    )
    model_owner = _unwrap_model_for_training_capabilities(model)
    spike_bundle_path_key = (
        str(spike_bundle_dir.resolve()) if spike_bundle_dir is not None else None
    )
    debug_enabled = bool(debug_cfg.get('enabled', False))
    log_gpu_memory = bool(
        debug_enabled and il_debug_cfg.get('log_gpu_memory', debug_cfg.get('log_gpu_memory', False))
    )
    log_grad_diagnostics = bool(debug_enabled)
    
    # WDL-only path
    # Accumulators
    telemetry = None
    total_optimization_objective = None
    total_bn_branch_loss = None
    total_soft_policy_aux_loss = None
    total_reply_policy_aux_loss = None
    grad_clip = float(config['imitation_learning'].get('grad_clip', 1.0) or 0.0)
    clip_limit = grad_clip if grad_clip > 0.0 else float('inf')
    telemetry = _DeferredILTelemetry(clip_limit=clip_limit)
    gradient_family_norms = {'backbone': 0.0, 'policy': 0.0, 'value': 0.0}
    task_gradient_diagnostics = {
        'policy_probe_norm': None,
        'value_probe_norm': None,
        'policy_value_cosine': None,
    }
    
    metrics_calc = MetricsCalculator()
    
    pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch + 1}")

    profile_stats = None
    profile_enabled = bool(profile)
    grad_diag_logged = False
    grad_diag = None
    if profile_enabled:
        timers = {
            'data': 0.0,
            'forward': 0.0,
            'backward': 0.0,
            'optim': 0.0,
            'metrics': 0.0,
        }
        batch_count = 0

        def _sync():
            if device.type == 'cuda':
                torch.cuda.synchronize()

        data_timer_start = time.perf_counter()

    if device.type == 'cuda' and torch.cuda.is_available() and (profile_enabled or log_gpu_memory):
        torch.cuda.reset_peak_memory_stats(device)
    
    # đź”Ť DIAGNOSTIC: Track target distributions (gated by config)
    first_batch_targets = True
    first_batch_predictions = True
    show_batch0_diagnostics = (
        debug_enabled and
        il_debug_cfg.get('print_batch0_diagnostics', debug_cfg.get('print_batch0_diagnostics', False))
    )
    
    # âšˇ Pre-read AMP config outside loop (avoid dict lookups per batch)
    use_amp = config['hardware'].get('use_amp', True)
    amp_dtype = torch.bfloat16 if config['hardware'].get('use_bfloat16', False) else torch.float16
    non_blocking = bool(non_blocking_transfer and device.type == 'cuda')
    hw_cfg = config.get('hardware', {}) or {}
    cuda_prefetch = bool(hw_cfg.get('cuda_prefetch_batches', True))
    cuda_prefetch_queue_size = max(
        1,
        int(hw_cfg.get('cuda_train_prefetch_queue_size', hw_cfg.get('cuda_prefetch_queue_size', 2)) or 1),
    )
    metrics_interval = max(1, int(config['imitation_learning'].get('train_metrics_interval', 16)))
    progress_interval = max(1, int(config.get('logging', {}).get('print_every', 10)))
    dataloader_restart_enabled = bool(hw_cfg.get('dataloader_restart_on_worker_failure', True))
    dataloader_max_restarts = max(0, int(hw_cfg.get('dataloader_worker_restart_limit', 2) or 0))
    dataloader_tail_tolerance = max(
        0,
        int(hw_cfg.get('dataloader_worker_failure_tail_tolerance_batches', 2) or 0),
    )
    batch_transform = None
    if v10_aux_enabled:
        batch_transform = lambda batch: _prepare_il_aux_row_metadata(
            batch,
            include_soft_policy=soft_policy_loss_weight > 0.0,
            include_reply_policy=(
                reply_policy_enabled and reply_policy_loss_weight > 0.0
            ),
        )
    iterator_state = {
        'loader': train_loader,
        'device': device,
        'non_blocking': non_blocking,
        'prefetch_enabled': cuda_prefetch,
        'queue_size': cuda_prefetch_queue_size,
        'batch_transform': batch_transform,
        'enabled': dataloader_restart_enabled,
        'max_restarts': dataloader_max_restarts,
        'restarts': 0,
        'tail_tolerance_batches': dataloader_tail_tolerance,
        'preserve_processed_batches_on_restart': adaptive_sampler is not None,
        'restart_skip_batches': 0,
    }
    iterator_state['iterator'] = _make_prefetched_iterator(
        train_loader,
        device,
        non_blocking,
        cuda_prefetch,
        cuda_prefetch_queue_size,
        batch_transform,
    )
    processed_batches = 0
    expected_batches = len(train_loader)
    accepted_batches = 0
    max_large_grad_skips = min(
        IL_STABILITY_MAX_LARGE_GRAD_SKIPS_PER_EPOCH,
        max(1, expected_batches // 100),
    )
    consecutive_large_grad_skips = 0
    while processed_batches < expected_batches:
        iterator_state['processed_batches'] = processed_batches
        iterator_state['expected_batches'] = expected_batches
        try:
            batch_data = _next_resilient_batch(iterator_state, f"train epoch {epoch}")
        except _DataLoaderTailSkip as exc:
            skipped = max(0, int(getattr(exc, 'skipped_batches', 0) or 0))
            if skipped:
                pbar.update(skipped)
            break
        except StopIteration:
            break

        batch_idx = processed_batches
        if profile_enabled:
            _sync()
            timers['data'] += time.perf_counter() - data_timer_start
        # Unpack batch
        if isinstance(batch_data, dict):
            boards = batch_data['board']
            moves = batch_data['move']
            outcomes = batch_data['value']
            sample_ids = batch_data.get('sample_id')
            if adaptive_sampler is not None and sample_ids is None:
                raise RuntimeError(
                    "The adaptive training dataset must emit sample_id for loss feedback."
                )
            # đź”§ v4.4 FIX: Get move_idx (not move_indices) from dict
            move_indices = batch_data.get('move_idx', None)
            total_moves = batch_data.get('total_moves', None)
            policy_indices = batch_data.get('policy_indices', None)
            policy_values = batch_data.get('policy_values', None)
            soft_policy_row_indices = batch_data.get(
                '_il_soft_policy_row_indices', None
            )
            soft_policy_row_mask = batch_data.get('_il_soft_policy_row_mask', None)
            reply_action_indices = batch_data.get('reply_action_indices', None)
            reply_target_indices = batch_data.get('reply_target_indices', None)
            reply_policy_row_indices = batch_data.get(
                '_il_reply_policy_row_indices', None
            )
            reply_policy_row_mask = batch_data.get('_il_reply_policy_row_mask', None)
            value_wdl = batch_data.get('value_wdl', None)
            occurrence_count = batch_data.get('occurrence_count', None)
            sample_weight = batch_data.get('sample_weight', None)
            policy_sample_weight = batch_data.get('policy_sample_weight', sample_weight)
            policy_sample_weight_is_sample_weight = policy_sample_weight is sample_weight
            value_sample_weight = batch_data.get('value_sample_weight', None)
            moves_left_log = batch_data.get('moves_left_log', None)
            policy_mass_kept = batch_data.get('policy_mass_kept', None)

        else:
            # đź”§ v4.4 FIX: Unpack move_indices from tuple
            if len(batch_data) == 5:
                boards, moves, outcomes, move_indices, total_moves = batch_data
            elif len(batch_data) == 4:
                boards, moves, outcomes, move_indices = batch_data
                total_moves = None
            else:
                boards, moves, outcomes = batch_data
                move_indices = None
            sample_ids = None
            total_moves = None
            policy_indices = None
            policy_values = None
            soft_policy_row_indices = None
            soft_policy_row_mask = None
            reply_action_indices = None
            reply_target_indices = None
            reply_policy_row_indices = None
            reply_policy_row_mask = None
            value_wdl = None
            occurrence_count = None
            sample_weight = None
            policy_sample_weight = None
            policy_sample_weight_is_sample_weight = False
            value_sample_weight = None
            moves_left_log = None
            policy_mass_kept = None

        
        # Move to device. With CUDA prefetch enabled these are already on GPU,
        # so the calls below are cheap no-ops that keep the non-prefetch path simple.
        boards = boards.to(device, memory_format=torch.channels_last, non_blocking=non_blocking)
        boards = _prepare_boards_for_model(boards, use_amp, amp_dtype)
        moves = moves.to(device, non_blocking=non_blocking)
        outcomes = outcomes.to(device, non_blocking=non_blocking)
        # Adaptive sample IDs stay on CPU: the sampler indexes its pool on
        # CPU and no model operation consumes these IDs.
        
        if move_indices is not None:
            move_indices = move_indices.to(device, non_blocking=non_blocking)
        if total_moves is not None:
            total_moves = total_moves.to(device, non_blocking=non_blocking)
        if policy_indices is not None:
            policy_indices = policy_indices.to(device, non_blocking=non_blocking)
        if policy_values is not None:
            policy_values = policy_values.to(device, non_blocking=non_blocking)
        if soft_policy_row_indices is not None:
            soft_policy_row_indices = soft_policy_row_indices.to(
                device=device, dtype=torch.long, non_blocking=non_blocking
            )
        if soft_policy_row_mask is not None:
            soft_policy_row_mask = soft_policy_row_mask.to(
                device=device, dtype=torch.bool, non_blocking=non_blocking
            )
        if reply_action_indices is not None:
            reply_action_indices = reply_action_indices.to(
                device=device, dtype=torch.long, non_blocking=non_blocking
            )
        if reply_target_indices is not None:
            reply_target_indices = reply_target_indices.to(
                device=device, dtype=torch.long, non_blocking=non_blocking
            )
        if reply_policy_row_indices is not None:
            reply_policy_row_indices = reply_policy_row_indices.to(
                device=device, dtype=torch.long, non_blocking=non_blocking
            )
        if reply_policy_row_mask is not None:
            reply_policy_row_mask = reply_policy_row_mask.to(
                device=device, dtype=torch.bool, non_blocking=non_blocking
            )
        if value_wdl is not None:
            value_wdl = value_wdl.to(device, non_blocking=non_blocking)
        if sample_weight is not None:
            sample_weight = sample_weight.to(device, non_blocking=non_blocking)
        if policy_sample_weight is not None:
            policy_sample_weight = (
                sample_weight
                if policy_sample_weight_is_sample_weight
                else policy_sample_weight.to(device, non_blocking=non_blocking)
            )
        if value_sample_weight is not None:
            value_sample_weight = value_sample_weight.to(device, non_blocking=non_blocking)
        if moves_left_log is not None:
            moves_left_log = moves_left_log.to(device, non_blocking=non_blocking)

        (
            boards,
            moves,
            policy_indices,
            reply_action_indices,
            reply_target_indices,
        ) = _maybe_augment_il_batch(
            boards,
            moves,
            policy_indices,
            config,
            reply_action_indices=reply_action_indices,
            reply_target_indices=reply_target_indices,
        )
        

        # đź”Ť DIAGNOSTIC: Print distributions for first batch
        if show_batch0_diagnostics and first_batch_targets:
            print(f"\nđź”Ť DIAGNOSTIC - Batch 0:")
            print(f"  Outcome targets (Value):")
            print(f"    Min: {outcomes.min().item():.3f}, Max: {outcomes.max().item():.3f}, Mean: {outcomes.mean().item():.3f}")
            print(f"    Unique values: {torch.unique(outcomes).cpu().numpy()[:10]}")  # First 10 unique
            print(f"    Distribution: +1: {(outcomes > 0.9).sum().item()}, 0: {(outcomes.abs() < 0.1).sum().item()}, -1: {(outcomes < -0.9).sum().item()}")
            
            first_batch_targets = False
        
        optimizer.zero_grad(set_to_none=True)

        pre_forward_rng_state = None
        pre_forward_bn_state = None
        capture_this_batch = spike_bundle_path_key is not None
        if capture_this_batch:
            pre_forward_rng_state = _snapshot_spike_rng_state(device)
            pre_forward_bn_state = _snapshot_training_trunk_bn_state(model_owner)

        if profile_enabled:
            _sync()
            t0 = time.perf_counter()
        
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            targets = {
                'moves': moves,
                'values': outcomes,  # Still scalar {-1, 0, +1}
            }
            if move_indices is not None:
                targets['move_indices'] = move_indices
            if policy_indices is not None and policy_values is not None:
                targets['policy_indices'] = policy_indices
                targets['policy_values'] = policy_values
            if value_wdl is not None:
                targets['value_wdl'] = value_wdl
            if sample_weight is not None:
                targets['sample_weight'] = sample_weight
            if policy_sample_weight is not None:
                targets['policy_sample_weight'] = policy_sample_weight
            if value_sample_weight is not None:
                targets['value_sample_weight'] = value_sample_weight
            if moves_left_log is not None:
                targets['moves_left_log'] = moves_left_log
            if total_moves is not None:
                targets['total_moves'] = total_moves
                if move_indices is not None:
                    if moves_left_log is None:
                        targets['moves_left'] = torch.clamp(
                            total_moves.reshape(-1).to(dtype=torch.float32)
                            - move_indices.reshape(-1).to(dtype=torch.float32),
                            min=0.0,
                        )
            if reply_action_indices is not None and reply_target_indices is not None:
                targets['reply_action_indices'] = reply_action_indices
                targets['reply_target_indices'] = reply_target_indices

            prepared_soft_target = None
            if (
                v10_aux_enabled
                and soft_policy_loss_weight > 0.0
                and targets.get('policy_indices') is not None
                and targets.get('policy_values') is not None
            ):
                prepared_soft_target = prepare_il_soft_policy_objective_target(
                    targets,
                    soft_policy_row_indices,
                    soft_policy_row_mask,
                    soft_policy_temperature,
                )

            batch_objective = (
                compiled_diagnostic_objective
                if (
                    batch_idx == 0
                    and run_task_gradient_probe
                    and compiled_diagnostic_objective is not None
                )
                else compiled_train_objective
            )
            objective_result = batch_objective(
                boards,
                targets,
                soft_policy_row_indices,
                prepared_soft_target,
                reply_policy_row_indices,
                reply_policy_row_mask,
            )
            if adaptive_sampler is not None and len(objective_result) < 12:
                raise RuntimeError(
                    "The adaptive sampler requires per-sample policy and value loss feedback; "
                    "enable empirical feedback for data.train_sampling.mode=adaptive."
                )
            objective_losses = objective_result[:10]
            (
                loss,
                policy_pred,
                value_pred,
                moves_left_pred,
                scalar_metrics,
                policy_objective,
                value_objective,
                bn_branch_loss,
                soft_policy_aux_loss,
                reply_policy_aux_loss,
            ) = objective_losses
            if len(objective_result) > 10:
                sampler_policy_gap, sampler_value_gap = objective_result[10:12]
            else:
                sampler_policy_gap = sampler_value_gap = None
            optimization_loss = loss

            # đź”Ť DIAGNOSTIC: Print WDL predictions for first batch
            if show_batch0_diagnostics and first_batch_predictions and batch_idx == 0:
                wdl_probs = torch.softmax(value_pred[:10], dim=1)
                value_scalars = (wdl_probs[:, 0] * 1.0 + 
                                wdl_probs[:, 1] * 0.0 + 
                                wdl_probs[:, 2] * (-1.0))
                print(f"\n  đź”Ť WDL Predictions (first 10 samples):")
                print(f"    Value pred shape: {value_pred.shape}")
                print(f"    Sample logits: {value_pred[:3].float().cpu().detach().numpy()}")
                print(f"    WDL Probs (Win/Draw/Loss) -> Scalar vs Target:")
                for i in range(10):
                    print(f"      [{i}] W:{wdl_probs[i,0]:.3f} D:{wdl_probs[i,1]:.3f} L:{wdl_probs[i,2]:.3f} "
                          f"-> Scalar:{value_scalars[i]:.3f} | Target: {outcomes[i].item():+.3f}")
                print(f"    Mean predicted scalar: {value_scalars.mean().item():.3f}")
                print(f"    Mean target: {outcomes[:10].mean().item():.3f}\n")
                first_batch_predictions = False
                

        # The diagnostic graph is compiled without donated buffers. PyTorch
        # still has a runtime guard for retained AOT backward graphs, so scope
        # its config exception to this one diagnostic batch only.
        with _il_retained_gradient_runtime_context(
            enabled=(
                batch_idx == 0
                and run_task_gradient_probe
                and compiled_diagnostic_objective is not None
            )
        ):
            if batch_idx == 0 and run_task_gradient_probe:
                task_gradient_diagnostics = _task_gradient_probe(
                    policy_objective,
                    value_objective,
                    model,
                )

            if profile_enabled:
                _sync()
                timers['forward'] += time.perf_counter() - t0
                t0 = time.perf_counter()

            # Backward pass
            scaler.scale(loss).backward()

        if profile_enabled:
            _sync()
            timers['backward'] += time.perf_counter() - t0
            t0 = time.perf_counter()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        policy_bias_grad_stats = None
        if v10_aux_enabled:
            policy_layer = getattr(
                _unwrap_model_for_training_capabilities(model),
                'policy_logits_conv',
                None,
            )
            policy_bias = getattr(policy_layer, 'bias', None)
            policy_bias_grad = getattr(policy_bias, 'grad', None)
            if policy_bias_grad is not None:
                preclip_bias_grad = policy_bias_grad.detach().float()
                policy_bias_grad_stats = (
                    preclip_bias_grad.sum(),
                    preclip_bias_grad.abs().sum(),
                )
        if accepted_batches == 0:
            gradient_family_norms = _gradient_family_norms(model)
        total_grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_limit)
        scaler_overflow = False
        large_finite_grad = False
        checked_stability_values = None
        if v10_aux_enabled:
            try:
                if policy_bias_grad_stats is None:
                    raise ILTrainingStabilityError(
                        f"IL stability guard stopped epoch {epoch + 1}, batch {batch_idx + 1} "
                        "before optimizer update: main policy-bias gradient is missing."
                    )
                stability_result, checked_stability_values = _check_il_training_batch_stability(
                    loss,
                    scalar_metrics,
                    total_grad_norm_tensor,
                    epoch,
                    batch_idx,
                    optimizer.param_groups[0]['lr'],
                    allow_scaler_overflow=bool(scaler.is_enabled()),
                    main_policy_bias_grad_stats=policy_bias_grad_stats,
                    allow_large_finite_grad=True,
                )
                scaler_overflow = stability_result is True
                large_finite_grad = stability_result == 'large_finite_grad'
            except ILTrainingStabilityError as exc:
                diagnostics = _format_il_stability_batch_diagnostics(
                    policy_pred, boards, targets
                )
                raise ILTrainingStabilityError(f"{exc} Batch evidence: {diagnostics}") from exc

        if large_finite_grad:
            oversized_gradient_skipped_batches = (
                telemetry.grad_oversized_skipped_batches + 1
            )
            consecutive_large_grad_skips += 1
            # The required pre-update guard already copied these values to CPU.
            # Reuse them on the rare skip path instead of synchronizing again.
            loss_value = checked_stability_values[0]
            preclip_norm_value = checked_stability_values[5]
            repeated = (
                oversized_gradient_skipped_batches > 1
                or consecutive_large_grad_skips > 1
            )
            escalation = (
                oversized_gradient_skipped_batches > max_large_grad_skips
                or consecutive_large_grad_skips
                > IL_STABILITY_MAX_CONSECUTIVE_LARGE_GRAD_SKIPS
            )
            label = "repeated" if repeated else "isolated"
            gradient_evidence = _format_finite_gradient_spike_diagnostics(
                model,
                total_grad_norm_tensor,
                clip_limit,
                {
                    "objective": loss,
                    "total": scalar_metrics.get("total"),
                    "policy": scalar_metrics.get("policy"),
                    "value": scalar_metrics.get("value"),
                    "moves_left": scalar_metrics.get("moves_left"),
                    "bn_branch": bn_branch_loss,
                    "soft_policy_aux": soft_policy_aux_loss,
                    "reply_policy_aux": reply_policy_aux_loss,
                },
            )
            if capture_this_batch:
                # The scaler state is unchanged during this rejected batch.
                # Read it here instead of before every forward; get_scale can
                # synchronize an enabled CUDA scaler.
                grad_scaler_state = {
                    "enabled": bool(scaler.is_enabled()),
                    "scale": float(scaler.get_scale()),
                }
                try:
                    bundle_path = _save_finite_gradient_spike_bundle(
                        spike_bundle_dir,
                        model_owner,
                        config,
                        epoch=epoch,
                        batch_idx=batch_idx,
                        boards=boards,
                        targets=targets,
                        soft_policy_row_indices=soft_policy_row_indices,
                        soft_policy_row_mask=soft_policy_row_mask,
                        prepared_soft_target=prepared_soft_target,
                        reply_policy_row_indices=reply_policy_row_indices,
                        reply_policy_row_mask=reply_policy_row_mask,
                        rng_state=pre_forward_rng_state,
                        pre_forward_bn_state=pre_forward_bn_state,
                        grad_scaler_state=grad_scaler_state,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        preclip_grad_norm=total_grad_norm_tensor,
                        objective_execution=_il_objective_execution_metadata(
                            batch_objective,
                            requested_compiled_train_objective,
                            requested_compiled_diagnostic_objective,
                            compiled_objective_metadata,
                        ),
                        loss_components={
                            "objective": loss,
                            "total": scalar_metrics.get("total"),
                            "policy": scalar_metrics.get("policy"),
                            "value": scalar_metrics.get("value"),
                            "moves_left": scalar_metrics.get("moves_left"),
                            "bn_branch": bn_branch_loss,
                            "soft_policy_aux": soft_policy_aux_loss,
                            "reply_policy_aux": reply_policy_aux_loss,
                        },
                    )
                    if bundle_path is None:
                        print(
                            "IL finite-gradient spike replay bundle not retained: "
                            f"preclip_norm={preclip_norm_value:.6g} "
                            f"did not rank in the top {IL_SPIKE_BUNDLE_RETENTION_COUNT}."
                        )
                    else:
                        print(
                            "IL finite-gradient spike replay bundle saved to "
                            f"{bundle_path}"
                        )
                except Exception as exc:
                    print(
                        "IL finite-gradient spike replay bundle could not be saved: "
                        f"{type(exc).__name__}: {exc}"
                    )
            batch_evidence = (
                _format_il_stability_batch_diagnostics(policy_pred, boards, targets)
                if escalation
                else None
            )
            # Collect evidence before clearing grads; no optimizer update or
            # loss/metric accumulation is performed for this skipped batch.
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                # unscale_ marked this optimizer as unscaled. Update with the
                # unchanged scale to clear GradScaler's per-step state without
                # backing off a healthy FP16 scale.
                scaler.update(new_scale=scaler.get_scale())
            # The forward losses were finite and in range, so any v10
            # BatchNorm running-stat update remains a valid observation of the
            # input batch even though its parameter gradients are discarded.
            telemetry.grad_oversized_skipped_batches = (
                oversized_gradient_skipped_batches
            )
            print(
                f"IL {label} finite-gradient spike at epoch {epoch + 1}, "
                f"batch {batch_idx + 1}: preclip_norm="
                f"{preclip_norm_value:.3f}, "
                f"objective_loss={loss_value:.4f}, skipped={oversized_gradient_skipped_batches}/"
                f"{max_large_grad_skips}, consecutive={consecutive_large_grad_skips}; "
                f"{gradient_evidence}; optimizer step and batch metrics/loss "
                "accumulation skipped."
            )
            if escalation:
                raise ILTrainingStabilityError(
                    f"IL stability guard stopped epoch {epoch + 1}, batch {batch_idx + 1} "
                    "after repeated finite oversized-gradient batches: "
                    f"skipped={oversized_gradient_skipped_batches}/"
                    f"{max_large_grad_skips}, consecutive={consecutive_large_grad_skips}/"
                    f"{IL_STABILITY_MAX_CONSECUTIVE_LARGE_GRAD_SKIPS}. "
                    f"The batch was discarded before optimizer update. {gradient_evidence}. "
                    f"Batch evidence: {batch_evidence}"
                )

            if profile_enabled:
                _sync()
                timers['optim'] += time.perf_counter() - t0
                t0 = time.perf_counter()
            processed_batches += 1
            if (
                processed_batches % progress_interval == 0
                or processed_batches == len(train_loader)
            ):
                telemetry.flush()
                if accepted_batches:
                    pbar.set_postfix({
                        'loss': f'{telemetry.loss_totals["total"] / accepted_batches:.4f}',
                        'policy': f'{telemetry.loss_totals["policy"] / accepted_batches:.4f}',
                        'value': f'{telemetry.loss_totals["value"] / accepted_batches:.4f}',
                    })
                if progress_callback is not None:
                    progress_callback()
            pbar.update(1)
            if profile_enabled:
                _sync()
                timers['metrics'] += time.perf_counter() - t0
                batch_count += 1
                data_timer_start = time.perf_counter()
            continue

        if not scaler_overflow:
            consecutive_large_grad_skips = 0
        if checked_stability_values is not None:
            telemetry.append_checked_values(
                checked_stability_values,
                grad_scaler_skipped=scaler_overflow,
            )
        else:
            telemetry.append(
                scalar_metrics,
                total_grad_norm_tensor,
                grad_scaler_skipped=scaler_overflow,
            )

        if log_grad_diagnostics and not grad_diag_logged:
            trainable_tensors = 0
            grad_tensors = 0
            trainable_params = 0
            grad_params = 0
            missing_grad_names = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                trainable_tensors += 1
                trainable_params += int(param.numel())
                if param.grad is not None:
                    grad_tensors += 1
                    grad_params += int(param.numel())
                elif len(missing_grad_names) < 8:
                    missing_grad_names.append(name)

            grad_diag = {
                'batch_idx': int(batch_idx),
                'trainable_tensors': int(trainable_tensors),
                'grad_tensors': int(grad_tensors),
                'trainable_params': int(trainable_params),
                'grad_params': int(grad_params),
                'missing_grad_names': missing_grad_names,
            }

            if device.type == 'cuda' and torch.cuda.is_available() and log_gpu_memory:
                grad_diag.update({
                    'peak_allocated_mb': float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)),
                    'peak_reserved_mb': float(torch.cuda.max_memory_reserved(device) / (1024 ** 2)),
                    'current_allocated_mb': float(torch.cuda.memory_allocated(device) / (1024 ** 2)),
                    'current_reserved_mb': float(torch.cuda.memory_reserved(device) / (1024 ** 2)),
                })
            grad_diag_logged = True
        
        if scaler_overflow:
            # Do not step on a non-finite norm; manually back off even when
            # GradScaler did not detect per-tensor overflow during unscale_.
            scaler.update(
                new_scale=scaler.get_scale() * scaler.get_backoff_factor()
            )
        else:
            scaler.step(optimizer)
            scaler.update()

        if (
            adaptive_sampler is not None
            and sample_ids is not None
            and sampler_policy_gap is not None
            and sampler_value_gap is not None
            and not scaler_overflow
        ):
            batch_rows = int(sample_ids.numel())
            next_row = adaptive_feedback_rows + batch_rows
            if next_row > len(adaptive_feedback_ids):
                raise RuntimeError(
                    "adaptive sampler produced more rows than its configured epoch size"
                )
            adaptive_feedback_ids[adaptive_feedback_rows:next_row].copy_(sample_ids.reshape(-1))
            adaptive_feedback_gaps[adaptive_feedback_rows:next_row, 0].copy_(
                sampler_policy_gap.detach().clamp(0.0, 8.0)
            )
            adaptive_feedback_gaps[adaptive_feedback_rows:next_row, 1].copy_(
                sampler_value_gap.detach().clamp(0.0, 8.0)
            )
            adaptive_feedback_rows = next_row
        
        if profile_enabled:
            _sync()
            timers['optim'] += time.perf_counter() - t0
            t0 = time.perf_counter()
        
        # Update train metrics on a configurable sample of batches. Validation
        # still computes full metrics; this keeps the hot training loop lighter.
        collect_metrics = (
            batch_idx % metrics_interval == 0
            or batch_idx == len(train_loader) - 1
        )
        if collect_metrics:
            if occurrence_count is not None:
                occurrence_count = occurrence_count.to(
                    device, non_blocking=non_blocking
                )
            if policy_mass_kept is not None:
                policy_mass_kept = policy_mass_kept.to(
                    device, non_blocking=non_blocking
                )
            metric_moves = moves
            if policy_indices is not None:
                soft_top_move = policy_indices[:, 0].to(dtype=moves.dtype)
                metric_moves = torch.where(soft_top_move >= 0, soft_top_move, moves)
            metric_outcomes = outcomes
            if value_wdl is not None:
                metric_outcomes = (value_wdl[:, 0] - value_wdl[:, 2]).reshape(-1, 1)
            metrics_calc.update(
                policy_pred,
                value_pred,
                metric_moves,
                metric_outcomes,
                move_indices=move_indices,
                total_moves=total_moves,
                value_max_moves=config['data'].get('max_moves_per_game', 200),
                policy_is_logits=True,
                target_policy_indices=policy_indices,
                target_policy_values=policy_values,
                target_wdl=value_wdl,
            )
            if occurrence_count is not None:
                metrics_calc.update_soft_target_stats(
                    occurrence_count=occurrence_count,
                    sample_weight=sample_weight,
                    policy_mass_kept=policy_mass_kept,
                )
            metrics_calc.update_value_phase_loss(
                value_pred,
                target_value=outcomes,
                target_wdl=value_wdl,
                move_indices=move_indices,
                sample_weight=value_sample_weight if value_sample_weight is not None else sample_weight,
            )
            metrics_calc.update_moves_left_metrics(
                moves_left_pred,
                target_moves_left_log=moves_left_log,
                move_indices=move_indices,
                total_moves=total_moves,
                sample_weight=sample_weight,
            )
        
        # Accumulate losses
        optimization_batch = optimization_loss.detach().float()
        bn_batch = bn_branch_loss.detach().float()
        soft_batch = soft_policy_aux_loss.detach().float()
        reply_batch = reply_policy_aux_loss.detach().float()
        total_optimization_objective = (
            optimization_batch
            if total_optimization_objective is None
            else total_optimization_objective + optimization_batch
        )
        total_bn_branch_loss = (
            bn_batch if total_bn_branch_loss is None else total_bn_branch_loss + bn_batch
        )
        total_soft_policy_aux_loss = (
            soft_batch
            if total_soft_policy_aux_loss is None
            else total_soft_policy_aux_loss + soft_batch
        )
        total_reply_policy_aux_loss = (
            reply_batch
            if total_reply_policy_aux_loss is None
            else total_reply_policy_aux_loss + reply_batch
        )
        
        # Update progress bar less often; formatting and terminal writes are
        # surprisingly expensive with very large IL batches.
        if batch_idx % progress_interval == 0 or batch_idx == len(train_loader) - 1:
            telemetry.flush()
            pbar.set_postfix({
                'loss': f'{telemetry.loss_totals["total"] / (accepted_batches + 1):.4f}',
                'policy': f'{telemetry.loss_totals["policy"] / (accepted_batches + 1):.4f}',
                'value': f'{telemetry.loss_totals["value"] / (accepted_batches + 1):.4f}',
            })
            if progress_callback is not None:
                progress_callback()
        pbar.update(1)
        accepted_batches += 1
        processed_batches += 1

        if profile_enabled:
            _sync()
            timers['metrics'] += time.perf_counter() - t0
            batch_count += 1
            data_timer_start = time.perf_counter()
    if adaptive_sampler is not None and adaptive_feedback_rows:
        feedback_ids = adaptive_feedback_ids[:adaptive_feedback_rows].numpy()
        feedback_gaps = adaptive_feedback_gaps[:adaptive_feedback_rows].cpu().numpy()
        adaptive_sampler.update_feedback(
            feedback_ids,
            feedback_gaps[:, 0],
            feedback_gaps[:, 1],
            unique_ids=True,
        )
    pbar.close()
    telemetry.flush()
    if accepted_batches == 0:
        raise ILTrainingStabilityError(
            f"IL stability guard stopped epoch {epoch + 1}: no batch had an "
                "accepted loss accumulation, so epoch losses and metrics are undefined."
        )
    
    # Step scheduler once per epoch (if enabled by caller).
    if scheduler is not None and step_scheduler:
        scheduler.step()
    
    # Compute final metrics
    n = accepted_batches
    
    epoch_objective_tensors = []
    epoch_objective_names = []
    for name, value in (
        ('optimization_total', total_optimization_objective),
        ('bn_branch_total', total_bn_branch_loss if v10_aux_enabled else None),
        ('soft_policy_aux', total_soft_policy_aux_loss if v10_aux_enabled else None),
        ('reply_policy_aux', total_reply_policy_aux_loss if v10_aux_enabled else None),
    ):
        if value is not None:
            epoch_objective_names.append(name)
            epoch_objective_tensors.append(value)
    epoch_objective_values = (
        torch.stack(epoch_objective_tensors).cpu().tolist()
        if epoch_objective_tensors else []
    )
    epoch_objectives = dict(zip(epoch_objective_names, epoch_objective_values))
    losses = {
        'total': telemetry.loss_totals['total'] / n,
        'policy': telemetry.loss_totals['policy'] / n,
        'value': telemetry.loss_totals['value'] / n,
        'moves_left': telemetry.loss_totals['moves_left'] / n,
        'optimization_total': epoch_objectives.get('optimization_total', 0.0) / n,
    }
    if v10_aux_enabled:
        losses['bn_branch_total'] = epoch_objectives.get('bn_branch_total', 0.0) / n
        losses['soft_policy_aux'] = epoch_objectives.get('soft_policy_aux', 0.0) / n
        losses['reply_policy_aux'] = epoch_objectives.get('reply_policy_aux', 0.0) / n
    
    validate_il_epoch_losses(losses, 'training', enabled=v10_aux_enabled)
    metrics = metrics_calc.compute()
    metrics.update({
        'grad_total_norm': telemetry.grad_total_norm_sum / n,
        'grad_clip_fraction': telemetry.grad_clipped_batches / n,
        'grad_clip_scale_mean': telemetry.grad_clip_scale_sum / n,
        'grad_scaler_skipped_batches': telemetry.grad_scaler_skipped_batches,
        'grad_oversized_skipped_batches': telemetry.grad_oversized_skipped_batches,
        'grad_backbone_norm': gradient_family_norms['backbone'],
        'grad_policy_head_norm': gradient_family_norms['policy'],
        'grad_value_head_norm': gradient_family_norms['value'],
        'grad_policy_probe_norm': task_gradient_diagnostics['policy_probe_norm'],
        'grad_value_probe_norm': task_gradient_diagnostics['value_probe_norm'],
        'grad_policy_value_cosine': task_gradient_diagnostics['policy_value_cosine'],
    })
    if adaptive_sampler is not None:
        metrics.update(
            {
                f"sampler_{key}": value
                for key, value in adaptive_sampler.stats().items()
            }
        )

    if profile_enabled:
        total_profile_time = sum(timers.values())
        profile_stats = {
            'data': timers['data'],
            'forward': timers['forward'],
            'backward': timers['backward'],
            'optim': timers['optim'],
            'metrics': timers['metrics'],
            'total': total_profile_time,
            'batches': max(1, batch_count),
        }

    if grad_diag is not None:
        if profile_stats is None:
            profile_stats = {}
        profile_stats['grad_diag'] = grad_diag

    if device.type == 'cuda' and torch.cuda.is_available() and (profile_enabled or log_gpu_memory):
        if profile_stats is None:
            profile_stats = {}
        profile_stats.update({
            'peak_allocated_mb': float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)),
            'peak_reserved_mb': float(torch.cuda.max_memory_reserved(device) / (1024 ** 2)),
            'current_allocated_mb': float(torch.cuda.memory_allocated(device) / (1024 ** 2)),
            'current_reserved_mb': float(torch.cuda.memory_reserved(device) / (1024 ** 2)),
        })
    
    return losses, metrics, profile_stats


def evaluate_il(
    model,
    val_loader,
    config,
    device,
    non_blocking_transfer=True,
    compiled_evaluation_objective=None,
):
    """
    Evaluate model with WDL value head
    
    Identical to train_epoch_il but without gradient updates
    """
    model.eval()
    v10_aux_enabled = _supports_training_aux(model)
    if compiled_evaluation_objective is None:
        compiled_evaluation_objective = ILEvaluationObjective(model, config)
    
    telemetry = _DeferredILTelemetry()
    
    metrics_calc = MetricsCalculator()
    
    # Pre-read AMP config outside loop
    use_amp = config['hardware'].get('use_amp', True)
    amp_dtype = torch.bfloat16 if config['hardware'].get('use_bfloat16', False) else torch.float16
    non_blocking = bool(non_blocking_transfer and device.type == 'cuda')
    hw_cfg = config.get('hardware', {}) or {}
    cuda_prefetch = bool(hw_cfg.get('cuda_prefetch_batches', True))
    cuda_prefetch_queue_size = max(
        1,
        int(hw_cfg.get('cuda_eval_prefetch_queue_size', hw_cfg.get('cuda_prefetch_queue_size', 2)) or 1),
    )
    metrics_interval = max(1, int(config['imitation_learning'].get('eval_metrics_interval', 32)))
    
    with torch.inference_mode():
        eval_pbar = tqdm(total=len(val_loader), desc="Evaluating")
        dataloader_restart_enabled = bool(hw_cfg.get('dataloader_restart_on_worker_failure', True))
        dataloader_max_restarts = max(0, int(hw_cfg.get('dataloader_worker_restart_limit', 2) or 0))
        dataloader_tail_tolerance = max(
            0,
            int(hw_cfg.get('dataloader_worker_failure_tail_tolerance_batches', 2) or 0),
        )
        eval_iterator_state = {
            'loader': val_loader,
            'device': device,
            'non_blocking': non_blocking,
            'prefetch_enabled': cuda_prefetch,
            'queue_size': cuda_prefetch_queue_size,
            'enabled': dataloader_restart_enabled,
            'max_restarts': dataloader_max_restarts,
            'restarts': 0,
            'tail_tolerance_batches': dataloader_tail_tolerance,
            'preserve_processed_batches_on_restart': (
                getattr(getattr(val_loader, 'dataset', None), 'dataset_id', None)
                is not None
            ),
            'restart_skip_batches': 0,
        }
        eval_iterator_state['iterator'] = _make_prefetched_iterator(
            val_loader,
            device,
            non_blocking,
            cuda_prefetch,
            cuda_prefetch_queue_size,
        )
        processed_batches = 0
        expected_batches = len(val_loader)
        while processed_batches < expected_batches:
            eval_iterator_state['processed_batches'] = processed_batches
            eval_iterator_state['expected_batches'] = expected_batches
            try:
                batch_data = _next_resilient_batch(eval_iterator_state, "validation")
            except _DataLoaderTailSkip as exc:
                skipped = max(0, int(getattr(exc, 'skipped_batches', 0) or 0))
                if skipped:
                    eval_pbar.update(skipped)
                break
            except StopIteration:
                break

            batch_idx = processed_batches
            if isinstance(batch_data, dict):
                boards = batch_data['board']
                moves = batch_data['move']
                outcomes = batch_data['value']
                move_indices = batch_data.get('move_idx', None)
                total_moves = batch_data.get('total_moves', None)
                policy_indices = batch_data.get('policy_indices', None)
                policy_values = batch_data.get('policy_values', None)
                value_wdl = batch_data.get('value_wdl', None)
                occurrence_count = batch_data.get('occurrence_count', None)
                sample_weight = batch_data.get('sample_weight', None)
                value_sample_weight = batch_data.get('value_sample_weight', None)
                moves_left_log = batch_data.get('moves_left_log', None)
                policy_mass_kept = batch_data.get('policy_mass_kept', None)
            else:
                if len(batch_data) == 5:
                    boards, moves, outcomes, move_indices, total_moves = batch_data
                elif len(batch_data) == 4:
                    boards, moves, outcomes, move_indices = batch_data
                    total_moves = None
                else:
                    boards, moves, outcomes = batch_data
                    move_indices = None
                total_moves = None
                policy_indices = None
                policy_values = None
                value_wdl = None
                occurrence_count = None
                sample_weight = None
                value_sample_weight = None
                moves_left_log = None
                policy_mass_kept = None
            
            boards = boards.to(device, memory_format=torch.channels_last, non_blocking=non_blocking)
            boards = _prepare_boards_for_model(boards, use_amp, amp_dtype)
            moves = moves.to(device, non_blocking=non_blocking)
            outcomes = outcomes.to(device, non_blocking=non_blocking)
            
            if move_indices is not None:
                move_indices = move_indices.to(device, non_blocking=non_blocking)
            if total_moves is not None:
                total_moves = total_moves.to(device, non_blocking=non_blocking)
            if policy_indices is not None:
                policy_indices = policy_indices.to(device, non_blocking=non_blocking)
            if policy_values is not None:
                policy_values = policy_values.to(device, non_blocking=non_blocking)
            if value_wdl is not None:
                value_wdl = value_wdl.to(device, non_blocking=non_blocking)
            if sample_weight is not None:
                sample_weight = sample_weight.to(device, non_blocking=non_blocking)
            if value_sample_weight is not None:
                value_sample_weight = value_sample_weight.to(device, non_blocking=non_blocking)
            if moves_left_log is not None:
                moves_left_log = moves_left_log.to(device, non_blocking=non_blocking)
            
            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                targets = {
                    'moves': moves,
                    'values': outcomes,
                }
                if move_indices is not None:
                    targets['move_indices'] = move_indices
                if policy_indices is not None and policy_values is not None:
                    targets['policy_indices'] = policy_indices
                    targets['policy_values'] = policy_values
                if value_wdl is not None:
                    targets['value_wdl'] = value_wdl
                if sample_weight is not None:
                    targets['sample_weight'] = sample_weight
                if value_sample_weight is not None:
                    targets['value_sample_weight'] = value_sample_weight
                if moves_left_log is not None:
                    targets['moves_left_log'] = moves_left_log
                if total_moves is not None:
                    targets['total_moves'] = total_moves
                    if move_indices is not None:
                        if moves_left_log is None:
                            targets['moves_left'] = torch.clamp(
                                total_moves.reshape(-1).to(dtype=torch.float32)
                                - move_indices.reshape(-1).to(dtype=torch.float32),
                                min=0.0,
                            )
                    
                (
                    loss,
                    policy_pred,
                    value_pred,
                    moves_left_pred,
                    scalar_metrics,
                ) = compiled_evaluation_objective(
                    boards,
                    targets,
                )
            telemetry.append(scalar_metrics)
            
            collect_metrics = (
                batch_idx % metrics_interval == 0
                or batch_idx == len(val_loader) - 1
            )
            if collect_metrics:
                if occurrence_count is not None:
                    occurrence_count = occurrence_count.to(
                        device, non_blocking=non_blocking
                    )
                if policy_mass_kept is not None:
                    policy_mass_kept = policy_mass_kept.to(
                        device, non_blocking=non_blocking
                    )
                metrics_calc.update(
                    policy_pred,
                    value_pred,
                    torch.where(
                        policy_indices[:, 0].to(dtype=moves.dtype) >= 0,
                        policy_indices[:, 0].to(dtype=moves.dtype),
                        moves,
                    ) if policy_indices is not None else moves,
                    (value_wdl[:, 0] - value_wdl[:, 2]).reshape(-1, 1) if value_wdl is not None else outcomes,
                    move_indices=move_indices,
                    total_moves=total_moves,
                    value_max_moves=config['data'].get('max_moves_per_game', 200),
                    policy_is_logits=True,
                    target_policy_indices=policy_indices,
                    target_policy_values=policy_values,
                    target_wdl=value_wdl,
                )
                if occurrence_count is not None:
                    metrics_calc.update_soft_target_stats(
                        occurrence_count=occurrence_count,
                        sample_weight=sample_weight,
                        policy_mass_kept=policy_mass_kept,
                    )
                metrics_calc.update_value_phase_loss(
                    value_pred,
                    target_value=outcomes,
                    target_wdl=value_wdl,
                    move_indices=move_indices,
                    sample_weight=value_sample_weight if value_sample_weight is not None else sample_weight,
                )
                metrics_calc.update_moves_left_metrics(
                    moves_left_pred,
                    target_moves_left_log=moves_left_log,
                    move_indices=move_indices,
                    total_moves=total_moves,
                    sample_weight=sample_weight,
                )
            eval_pbar.update(1)
            processed_batches += 1
            if processed_batches % metrics_interval == 0:
                telemetry.flush()
        eval_pbar.close()
        telemetry.flush()
    
    n = max(1, processed_batches)
    
    losses = {
        'total': telemetry.loss_totals['total'] / n,
        'policy': telemetry.loss_totals['policy'] / n,
        'value': telemetry.loss_totals['value'] / n,
        'moves_left': telemetry.loss_totals['moves_left'] / n,
    }
    validate_il_epoch_losses(losses, 'validation', enabled=v10_aux_enabled)

    metrics = metrics_calc.compute()
    
    return losses, metrics
