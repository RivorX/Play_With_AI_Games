"""IL-specific CSV logging, history import and plots."""

import csv
import shutil
from math import isfinite, log
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.evaluation.elo_trend import trailing_elo
from src.common.logger_helpers import (
    _CSV_RUN_SUMMARY_METADATA_KEY,
    _CSV_RESUME_METADATA_KEY,
    _clean_optional_float,
    _clean_elo_ci95,
    _format_million_count,
    _read_csv_rows_preserving_metadata,
    _read_csv_dict_rows,
    _metadata_json_payload,
    _parse_mcts_elo_by_simulations,
    _csv_float,
    _csv_int,
    _upsert_mcts_elo_by_simulations,
    _apply_sorted_legend,
)
from src.common.dashboard_layout import create_dashboard, finish_dashboard


IL_GRADIENT_METRIC_KEYS = (
    'grad_total_norm',
    'grad_clip_fraction',
    'grad_clip_scale_mean',
    'grad_oversized_skipped_batches',
    'grad_backbone_norm',
    'grad_policy_head_norm',
    'grad_value_head_norm',
    'grad_policy_probe_norm',
    'grad_value_probe_norm',
    'grad_policy_value_cosine',
)
IL_GRADIENT_COLUMNS = tuple(f'train_{key}' for key in IL_GRADIENT_METRIC_KEYS)
IL_SAMPLER_PROGRESS_METRIC_KEYS = (
    'sampler_observed_progress_mean',
    'sampler_observed_progress_top10_mean',
    'sampler_observed_progress_positive_fraction',
    'sampler_observed_progress_rows',
)
IL_SAMPLER_PROGRESS_COLUMNS = IL_SAMPLER_PROGRESS_METRIC_KEYS
IL_PHASE_NAMES = ("opening", "middlegame", "endgame")
IL_PHASE_METRIC_COLUMNS = tuple(
    f"sampler_phase_{phase}_{metric}"
    for phase in IL_PHASE_NAMES
    for metric in ("share", "mean_exposure", "soft_fraction", "learning_progress")
)


def _il_header_number(summary, key):
    value = (summary or {}).get(key)
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not isfinite(value):
        return None
    return value


def _il_header_count(summary, key):
    value = _il_header_number(summary, key)
    if value is None or value < 0:
        return None
    return _format_million_count(value)


def _il_header_percent(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not isfinite(value):
        return None
    return f"{100.0 * value:.1f}%"


def _il_header_soft_metrics(summary):
    soft_stats = (summary or {}).get("soft_stats") or {}
    train = soft_stats.get("train") or {}
    val = soft_stats.get("val") or {}
    parts = []
    train_rate = _il_header_percent(train.get("policy_soft_rate"))
    val_rate = _il_header_percent(val.get("policy_soft_rate"))
    if train_rate is not None or val_rate is not None:
        parts.append(
            f"multi-move policy T/V={train_rate or '—'}/{val_rate or '—'}"
        )

    train_effective = _il_header_number(train, "policy_target_effective_moves")
    val_effective = _il_header_number(val, "policy_target_effective_moves")
    if train_effective is not None or val_effective is not None:
        left = f"{train_effective:.2f}" if train_effective is not None else "—"
        right = f"{val_effective:.2f}" if val_effective is not None else "—"
        parts.append(f"effective moves T/V={left}/{right}")

    train_mass = _il_header_number(train, "policy_mass_kept_avg")
    val_mass = _il_header_number(val, "policy_mass_kept_avg")
    if train_mass is not None or val_mass is not None:
        left = f"{train_mass:.3f}" if train_mass is not None else "—"
        right = f"{val_mass:.3f}" if val_mass is not None else "—"
        parts.append(f"retained mass T/V={left}/{right}")

    train_occ = _il_header_number(train, "policy_occ_avg")
    val_occ = _il_header_number(val, "policy_occ_avg")
    if train_occ is not None or val_occ is not None:
        left = f"{train_occ:.2f}" if train_occ is not None else "—"
        right = f"{val_occ:.2f}" if val_occ is not None else "—"
        parts.append(f"mean observations T/V={left}/{right}")
    return parts


def _il_header_card(summary, title, *, current=False):
    summary = summary if isinstance(summary, dict) else {}
    rows = []

    source_count = summary.get("source_count")
    if source_count is None:
        source_count = summary.get("pgn_files")
    try:
        source_count = int(source_count) if source_count is not None else None
    except (TypeError, ValueError, OverflowError):
        source_count = None
    dataset_settings = (
        summary.get("il_dataset")
        or summary.get("v10_dataset")
        or {}
    )
    is_curated = bool(
        dataset_settings.get("enabled")
        or dataset_settings.get("dataset_id")
    )
    source_parts = []
    if source_count is not None and (source_count > 0 or not is_curated):
        source_parts.append(f"{source_count:,} PGN sources")
    elif is_curated:
        source_parts.append("source count not recorded")
    dataset_id = dataset_settings.get("dataset_id")
    if dataset_id:
        source_parts.append(f"dataset {str(dataset_id)[-12:]}")
    if source_parts:
        rows.append(("Source", " · ".join(source_parts)))

    raw = _il_header_count(summary, "raw_positions")
    ppg = _il_header_count(summary, "positions_per_game_positions")
    dedup = _il_header_count(summary, "sample_dedup_positions")
    stages = []
    if raw is not None:
        stages.append(f"raw {raw}")
    if ppg is not None:
        stages.append(f"after game sampling {ppg}")
    if dedup is not None:
        stages.append(f"after deduplication {dedup}")
    if stages:
        rows.append(("Preparation", " → ".join(stages)))

    epoch_count = _il_header_count(summary, "train_epoch_positions")
    epoch_total = _il_header_count(summary, "total_epoch_positions")
    validation_count = _il_header_count(summary, "val_positions")
    epoch_parts = []
    if epoch_count is not None:
        epoch_parts.append(f"{epoch_count} train / epoch")
    if validation_count is not None:
        epoch_parts.append(f"{validation_count} validation")
    if epoch_total is not None:
        epoch_parts.append(f"{epoch_total} total positions / epoch")
    if epoch_parts:
        rows.append(("Training", " · ".join(epoch_parts)))

    train_pool = _il_header_count(summary, "train_positions")
    val_pool = _il_header_count(summary, "val_positions")
    total_pool = _il_header_count(summary, "total_pool_positions")
    pool_parts = []
    if train_pool is not None:
        pool_parts.append(f"train candidates {train_pool}")
    if val_pool is not None:
        pool_parts.append(f"validation {val_pool}")
    if total_pool is not None:
        pool_parts.append(f"total {total_pool}")
    if pool_parts:
        rows.append(("Candidate pool", " · ".join(pool_parts)))

    soft_cfg = summary.get("soft_targets") or {}
    soft_enabled = soft_cfg.get("enabled")
    soft_parts = _il_header_soft_metrics(summary)
    if soft_enabled is False:
        rows.append(("Soft targets", "Off"))
    elif soft_enabled is True or soft_parts:
        mode = soft_cfg.get("mode")
        if mode:
            soft_parts.insert(0, str(mode).replace("_", " "))
        rows.append((
            "Soft targets",
            " · ".join(soft_parts) if soft_parts else "Enabled · detail not recorded",
        ))

    sampling = summary.get("train_sampling") or {}
    dataset_settings = (
        summary.get("il_dataset")
        or summary.get("v10_dataset")
        or {}
    )
    sampler_enabled = bool(sampling.get("enabled") or dataset_settings.get("enabled"))
    if sampler_enabled:
        sampler_parts = []
        sampler_mode = sampling.get("mode") or dataset_settings.get("pool_mode")
        if sampler_mode:
            sampler_parts.append(str(sampler_mode).replace("_", " "))
        train_pool_value = _il_header_number(summary, "train_positions")
        epoch_value = _il_header_number(summary, "train_epoch_positions")
        if train_pool_value is not None and epoch_value and epoch_value > 0:
            sampler_parts.append(f"actual pool/epoch={train_pool_value / epoch_value:.2f}×")
        target_exposure = dataset_settings.get("target_mean_exposure")
        try:
            if target_exposure is not None and float(target_exposure) > 0:
                sampler_parts.append(f"target exposure={float(target_exposure):g}×")
        except (TypeError, ValueError, OverflowError):
            pass
        if sampler_parts:
            rows.append(("Sampler", " · ".join(sampler_parts)))

    version = summary.get("version")
    if version:
        title = f"{title} · {version}"
    if not rows:
        rows.append(("Data", "Summary fields were not saved for this run"))
    return {"title": title, "rows": rows, "current": bool(current)}


class ILLoggerMixin:
    def _ensure_il_gradient_storage(self):
        for key in IL_GRADIENT_METRIC_KEYS:
            attr = f'train_{key}'
            if not hasattr(self, attr):
                setattr(self, attr, [])

    def import_il_history_from_csv(self, source_csv_path, completed_epoch):
        """Seed this IL logger from a previous CSV and keep rows up to completed_epoch."""
        if self.mode != "il" or source_csv_path is None:
            return False
        source_csv_path = Path(source_csv_path)
        if not source_csv_path.exists() or source_csv_path.resolve() == self.csv_path.resolve():
            return False
        try:
            completed_epoch = int(completed_epoch)
        except (TypeError, ValueError):
            return False
        if completed_epoch < 1:
            return False

        try:
            metadata_rows, rows = _read_csv_rows_preserving_metadata(source_csv_path)
        except Exception:
            return False
        if not rows:
            return False

        source_header = list(rows[0])
        epoch_idx = source_header.index('epoch') if 'epoch' in source_header else None
        if epoch_idx is None:
            return False

        _, current_rows = _read_csv_rows_preserving_metadata(self.csv_path)
        current_header = list(current_rows[0]) if current_rows else []
        # Keep the active logger schema so newly written rows still align when
        # the selected history CSV predates recently added metrics.
        header = current_header or source_header
        kept_rows = []
        for raw_row in rows[1:]:
            row = list(raw_row)
            if len(row) <= epoch_idx:
                continue
            try:
                epoch_value = int(float(row[epoch_idx]))
            except (TypeError, ValueError):
                continue
            if epoch_value <= completed_epoch:
                source_values = dict(zip(source_header, row))
                kept_rows.append([source_values.get(column, '') for column in header])

        if not kept_rows:
            return False

        # Older runs predate optimizer telemetry.  Extend both the copied
        # header and historical rows so resumed epochs remain column-aligned.
        missing_telemetry_columns = [
            column
            for column in (*IL_GRADIENT_COLUMNS, *IL_SAMPLER_PROGRESS_COLUMNS, *IL_PHASE_METRIC_COLUMNS)
            if column not in header
        ]
        if missing_telemetry_columns:
            old_width = len(header)
            header.extend(missing_telemetry_columns)
            for row in kept_rows:
                if len(row) < old_width:
                    row.extend([''] * (old_width - len(row)))
                row.extend([''] * len(missing_telemetry_columns))

        try:
            shutil.copy2(source_csv_path, self.csv_path.with_suffix(self.csv_path.suffix + ".pre_resume_copy"))
        except Exception:
            pass

        self.resume_source_csv_path = str(source_csv_path)
        self.resume_source_summary = _metadata_json_payload(metadata_rows, _CSV_RUN_SUMMARY_METADATA_KEY)
        resume_payload = _metadata_json_payload(metadata_rows, _CSV_RESUME_METADATA_KEY)
        if not isinstance(resume_payload, dict):
            resume_payload = {}
        self.resume_history_epoch = completed_epoch
        self._reset_il_plot_storage()

        try:
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(metadata_rows)
                writer.writerow(header)
                writer.writerows(kept_rows)
        except Exception:
            return False

        dict_rows = []
        for raw_row in kept_rows:
            row = list(raw_row)
            if len(row) < len(header):
                row.extend([''] * (len(header) - len(row)))
            dict_rows.append(dict(zip(header, row[:len(header)])))
        self._load_il_plot_history(dict_rows)
        for marker in resume_payload.get('final_elo_markers') or []:
            if not isinstance(marker, dict):
                continue
            try:
                marker_epoch = int(float(marker.get('epoch')))
            except (TypeError, ValueError):
                continue
            if marker_epoch < 1 or marker_epoch > completed_epoch:
                continue
            self.record_il_mode_elo(
                marker_epoch,
                marker.get('elo'),
                mode=marker.get('mode', 'nn'),
                simulations=marker.get('simulations', 0),
                label=marker.get('label'),
                update_csv=False,
                std_error=marker.get('std_error'),
                ci95=marker.get('ci95'),
            )
        existing_resume_markers = resume_payload.get('markers') or []
        if isinstance(existing_resume_markers, list):
            for marker in existing_resume_markers:
                if not isinstance(marker, dict):
                    continue
                try:
                    completed = int(marker.get('completed_epoch'))
                except (TypeError, ValueError):
                    continue
                if completed < 1 or completed > completed_epoch:
                    continue
                self.add_resume_marker(completed, marker.get('label'))
        self.add_resume_marker(completed_epoch)
        return True

    def _reset_il_plot_storage(self):
        self.iterations = []
        self.train_losses = []
        self.val_losses = []
        self.val_iterations = []
        self.train_policy_losses = []
        self.val_policy_losses = []
        self.train_value_losses = []
        self.val_value_losses = []
        self.train_moves_left_losses = []
        self.val_moves_left_losses = []
        for name in [
            'train_policy_top1', 'train_policy_top3',
            'train_policy_target_mass_top1', 'train_policy_target_mass_top3', 'train_policy_target_mass_top5',
            'train_policy_entropy', 'train_policy_effective_moves', 'train_policy_top1_prob',
            'train_policy_legal_entropy', 'train_policy_legal_effective_moves',
            'train_policy_legal_top1_prob', 'train_policy_legal_top1_margin',
            'train_policy_target_entropy', 'train_policy_target_effective_moves', 'train_policy_target_top1_mass',
            'train_policy_target_support_top1_prob', 'train_policy_target_support_top1_margin',
            'train_value_mae', 'train_value_mae_opening', 'train_value_mae_middlegame', 'train_value_mae_endgame',
            'train_value_wdl_acc', 'train_value_wdl_ce',
            'train_value_wdl_ce_opening', 'train_value_wdl_ce_middlegame', 'train_value_wdl_ce_endgame',
            'train_value_std_ratio_opening', 'train_value_std_ratio_middlegame', 'train_value_std_ratio_endgame',
            'train_moves_left_loss_opening', 'train_moves_left_loss_middlegame', 'train_moves_left_loss_endgame',
            'train_moves_left_mae', 'train_moves_left_mae_opening',
            'train_moves_left_mae_middlegame', 'train_moves_left_mae_endgame',
            'val_policy_top1', 'val_policy_top3',
            'val_policy_target_mass_top1', 'val_policy_target_mass_top3', 'val_policy_target_mass_top5',
            'val_policy_entropy', 'val_policy_effective_moves', 'val_policy_top1_prob',
            'val_policy_legal_entropy', 'val_policy_legal_effective_moves',
            'val_policy_legal_top1_prob', 'val_policy_legal_top1_margin',
            'val_policy_target_entropy', 'val_policy_target_effective_moves', 'val_policy_target_top1_mass',
            'val_policy_target_support_top1_prob', 'val_policy_target_support_top1_margin',
            'val_value_mae', 'val_value_mae_opening', 'val_value_mae_middlegame', 'val_value_mae_endgame',
            'val_value_wdl_acc', 'val_value_wdl_ce',
            'val_value_wdl_ce_opening', 'val_value_wdl_ce_middlegame', 'val_value_wdl_ce_endgame',
            'val_value_std_ratio_opening', 'val_value_std_ratio_middlegame', 'val_value_std_ratio_endgame',
            'val_moves_left_loss_opening', 'val_moves_left_loss_middlegame', 'val_moves_left_loss_endgame',
            'val_moves_left_mae', 'val_moves_left_mae_opening',
            'val_moves_left_mae_middlegame', 'val_moves_left_mae_endgame',
            'train_soft_occurrence_avg', 'train_soft_occurrence_max', 'train_soft_sample_weight_avg',
            'train_soft_policy_mass_kept_avg', 'train_soft_policy_mass_kept_min',
            'val_soft_occurrence_avg', 'val_soft_occurrence_max', 'val_soft_sample_weight_avg',
            'val_soft_policy_mass_kept_avg', 'val_soft_policy_mass_kept_min',
            *IL_SAMPLER_PROGRESS_COLUMNS,
            *IL_PHASE_METRIC_COLUMNS,
        ]:
            setattr(self, name, [])
        self.estimated_elos = []
        self.estimated_elo_errors = {}
        self.il_mode_elo_markers = []
        for key in IL_GRADIENT_METRIC_KEYS:
            setattr(self, f'train_{key}', [])
        for column in IL_SAMPLER_PROGRESS_COLUMNS:
            setattr(self, column, [])
        for column in IL_PHASE_METRIC_COLUMNS:
            setattr(self, column, [])

    def _load_il_plot_history(self, rows):
        for row in rows:
            epoch = _csv_int(row, 'epoch')
            if epoch is None:
                # Ignore legacy non-epoch rows (including old epoch=SWA rows).
                continue
            self.iterations.append(epoch)
            self.train_losses.append(_csv_float(row, 'train_loss'))
            self.train_policy_losses.append(_csv_float(row, 'train_policy_loss'))
            self.train_value_losses.append(_csv_float(row, 'train_value_loss'))
            self.train_moves_left_losses.append(_csv_float(row, 'train_moves_left_loss'))
            if _csv_float(row, 'val_loss') is not None:
                self.val_iterations.append(epoch)
                self.val_losses.append(_csv_float(row, 'val_loss'))
                self.val_policy_losses.append(_csv_float(row, 'val_policy_loss'))
                self.val_value_losses.append(_csv_float(row, 'val_value_loss'))
                self.val_moves_left_losses.append(_csv_float(row, 'val_moves_left_loss'))
            for attr, col in [
                ('train_policy_top1', 'train_policy_top1'),
                ('train_policy_top3', 'train_policy_top3'),
                ('train_policy_target_mass_top1', 'train_policy_target_mass_top1'),
                ('train_policy_target_mass_top3', 'train_policy_target_mass_top3'),
                ('train_policy_target_mass_top5', 'train_policy_target_mass_top5'),
                ('train_policy_entropy', 'train_policy_entropy'),
                ('train_policy_effective_moves', 'train_policy_effective_moves'),
                ('train_policy_top1_prob', 'train_policy_top1_prob'),
                ('train_policy_legal_entropy', 'train_policy_legal_entropy'),
                ('train_policy_legal_effective_moves', 'train_policy_legal_effective_moves'),
                ('train_policy_legal_top1_prob', 'train_policy_legal_top1_prob'),
                ('train_policy_legal_top1_margin', 'train_policy_legal_top1_margin'),
                ('train_policy_target_entropy', 'train_policy_target_entropy'),
                ('train_policy_target_effective_moves', 'train_policy_target_effective_moves'),
                ('train_policy_target_top1_mass', 'train_policy_target_top1_mass'),
                ('train_policy_target_support_top1_prob', 'train_policy_target_support_top1_prob'),
                ('train_policy_target_support_top1_margin', 'train_policy_target_support_top1_margin'),
                ('train_value_mae', 'train_value_mae'),
                ('train_value_mae_opening', 'train_value_mae_opening'),
                ('train_value_mae_middlegame', 'train_value_mae_middlegame'),
                ('train_value_mae_endgame', 'train_value_mae_endgame'),
                ('train_value_wdl_acc', 'train_value_wdl_acc'),
                ('train_value_wdl_ce', 'train_value_wdl_ce'),
                ('train_value_wdl_ce_opening', 'train_value_wdl_ce_opening'),
                ('train_value_wdl_ce_middlegame', 'train_value_wdl_ce_middlegame'),
                ('train_value_wdl_ce_endgame', 'train_value_wdl_ce_endgame'),
                ('train_value_std_ratio_opening', 'train_value_std_ratio_opening'),
                ('train_value_std_ratio_middlegame', 'train_value_std_ratio_middlegame'),
                ('train_value_std_ratio_endgame', 'train_value_std_ratio_endgame'),
                ('train_moves_left_loss_opening', 'train_moves_left_loss_opening'),
                ('train_moves_left_loss_middlegame', 'train_moves_left_loss_middlegame'),
                ('train_moves_left_loss_endgame', 'train_moves_left_loss_endgame'),
                ('train_moves_left_mae', 'train_moves_left_mae'),
                ('train_moves_left_mae_opening', 'train_moves_left_mae_opening'),
                ('train_moves_left_mae_middlegame', 'train_moves_left_mae_middlegame'),
                ('train_moves_left_mae_endgame', 'train_moves_left_mae_endgame'),
                ('train_soft_occurrence_avg', 'train_soft_occurrence_avg'),
                ('train_soft_occurrence_max', 'train_soft_occurrence_max'),
                ('train_soft_sample_weight_avg', 'train_soft_sample_weight_avg'),
                ('train_soft_policy_mass_kept_avg', 'train_soft_policy_mass_kept_avg'),
                ('train_soft_policy_mass_kept_min', 'train_soft_policy_mass_kept_min'),
            ]:
                getattr(self, attr).append(_csv_float(row, col))
            self._ensure_il_gradient_storage()
            for key, column in zip(IL_GRADIENT_METRIC_KEYS, IL_GRADIENT_COLUMNS):
                getattr(self, f'train_{key}').append(_csv_float(row, column, None))
            for column in IL_SAMPLER_PROGRESS_COLUMNS:
                getattr(self, column).append(_csv_float(row, column, None))
            for column in IL_PHASE_METRIC_COLUMNS:
                getattr(self, column).append(_csv_float(row, column, None))
            # Older CSVs lack a validity marker, so all-zero probe triplets
            # cannot be distinguished from unsupported probes. Treat them as
            # missing instead of presenting them as evidence of neutral gradients.
            policy_probe = _csv_float(row, 'train_grad_policy_probe_norm')
            value_probe = _csv_float(row, 'train_grad_value_probe_norm')
            if not (policy_probe is not None and policy_probe > 0.0) and not (
                value_probe is not None and value_probe > 0.0
            ):
                policy_probe = None
                value_probe = None
            cosine = _csv_float(row, 'train_grad_policy_value_cosine')
            if (
                policy_probe is None
                or value_probe is None
                or policy_probe <= 0.0
                or value_probe <= 0.0
            ):
                cosine = None
            self.train_grad_policy_probe_norm[-1] = policy_probe
            self.train_grad_value_probe_norm[-1] = value_probe
            self.train_grad_policy_value_cosine[-1] = cosine
            if _csv_float(row, 'val_loss') is not None:
                for attr, col in [
                    ('val_policy_top1', 'val_policy_top1'),
                    ('val_policy_top3', 'val_policy_top3'),
                    ('val_policy_target_mass_top1', 'val_policy_target_mass_top1'),
                    ('val_policy_target_mass_top3', 'val_policy_target_mass_top3'),
                    ('val_policy_target_mass_top5', 'val_policy_target_mass_top5'),
                    ('val_policy_entropy', 'val_policy_entropy'),
                    ('val_policy_effective_moves', 'val_policy_effective_moves'),
                    ('val_policy_top1_prob', 'val_policy_top1_prob'),
                    ('val_policy_legal_entropy', 'val_policy_legal_entropy'),
                    ('val_policy_legal_effective_moves', 'val_policy_legal_effective_moves'),
                    ('val_policy_legal_top1_prob', 'val_policy_legal_top1_prob'),
                    ('val_policy_legal_top1_margin', 'val_policy_legal_top1_margin'),
                    ('val_policy_target_entropy', 'val_policy_target_entropy'),
                    ('val_policy_target_effective_moves', 'val_policy_target_effective_moves'),
                    ('val_policy_target_top1_mass', 'val_policy_target_top1_mass'),
                    ('val_policy_target_support_top1_prob', 'val_policy_target_support_top1_prob'),
                    ('val_policy_target_support_top1_margin', 'val_policy_target_support_top1_margin'),
                    ('val_value_mae', 'val_value_mae'),
                    ('val_value_mae_opening', 'val_value_mae_opening'),
                    ('val_value_mae_middlegame', 'val_value_mae_middlegame'),
                    ('val_value_mae_endgame', 'val_value_mae_endgame'),
                    ('val_value_wdl_acc', 'val_value_wdl_acc'),
                    ('val_value_wdl_ce', 'val_value_wdl_ce'),
                    ('val_value_wdl_ce_opening', 'val_value_wdl_ce_opening'),
                    ('val_value_wdl_ce_middlegame', 'val_value_wdl_ce_middlegame'),
                    ('val_value_wdl_ce_endgame', 'val_value_wdl_ce_endgame'),
                    ('val_value_std_ratio_opening', 'val_value_std_ratio_opening'),
                    ('val_value_std_ratio_middlegame', 'val_value_std_ratio_middlegame'),
                    ('val_value_std_ratio_endgame', 'val_value_std_ratio_endgame'),
                    ('val_moves_left_loss_opening', 'val_moves_left_loss_opening'),
                    ('val_moves_left_loss_middlegame', 'val_moves_left_loss_middlegame'),
                    ('val_moves_left_loss_endgame', 'val_moves_left_loss_endgame'),
                    ('val_moves_left_mae', 'val_moves_left_mae'),
                    ('val_moves_left_mae_opening', 'val_moves_left_mae_opening'),
                    ('val_moves_left_mae_middlegame', 'val_moves_left_mae_middlegame'),
                    ('val_moves_left_mae_endgame', 'val_moves_left_mae_endgame'),
                    ('val_soft_occurrence_avg', 'val_soft_occurrence_avg'),
                    ('val_soft_occurrence_max', 'val_soft_occurrence_max'),
                    ('val_soft_sample_weight_avg', 'val_soft_sample_weight_avg'),
                    ('val_soft_policy_mass_kept_avg', 'val_soft_policy_mass_kept_avg'),
                    ('val_soft_policy_mass_kept_min', 'val_soft_policy_mass_kept_min'),
                ]:
                    getattr(self, attr).append(_csv_float(row, col))

            nn_elo = _csv_float(row, 'estimated_elo_nn')
            mcts_elo = _csv_float(row, 'estimated_elo_mcts')
            elo = _csv_float(row, 'estimated_elo')
            elo_is_mode_duplicate = (
                elo is not None
                and (
                    (nn_elo is not None and abs(float(elo) - float(nn_elo)) <= 0.5)
                    or (mcts_elo is not None and abs(float(elo) - float(mcts_elo)) <= 0.5)
                )
            )
            if elo is not None and not elo_is_mode_duplicate:
                self.record_estimated_elo(
                    epoch,
                    elo,
                    update_csv=False,
                    std_error=_csv_float(row, 'estimated_elo_se'),
                    ci95=(
                        _csv_float(row, 'estimated_elo_ci95_low'),
                        _csv_float(row, 'estimated_elo_ci95_high'),
                    ),
                )
            if nn_elo is not None:
                nn_label = str(row.get('estimated_elo_nn_label') or '').strip()
                if not nn_label:
                    if elo is not None and abs(float(elo) - float(nn_elo)) <= 0.5:
                        nn_label = 'Best NN'
                    else:
                        nn_label = 'NN'
                nn_marker_epoch = epoch
                self.record_il_mode_elo(
                    nn_marker_epoch,
                    nn_elo,
                    mode='nn',
                    label=nn_label,
                    update_csv=False,
                    std_error=_csv_float(row, 'estimated_elo_nn_se'),
                    ci95=(
                        _csv_float(row, 'estimated_elo_nn_ci95_low'),
                        _csv_float(row, 'estimated_elo_nn_ci95_high'),
                    ),
                )
            if mcts_elo is not None:
                mcts_label = str(row.get('estimated_elo_mcts_label') or '').strip()
                if not mcts_label:
                    if elo is not None and abs(float(elo) - float(mcts_elo)) <= 0.5:
                        mcts_label = 'Best MCTS'
                    else:
                        mcts_label = 'MCTS'
                mcts_marker_epoch = epoch
                self.record_il_mode_elo(
                    mcts_marker_epoch,
                    mcts_elo,
                    mode='mcts',
                    simulations=_csv_int(row, 'estimated_elo_mcts_simulations', 0),
                    label=mcts_label,
                    update_csv=False,
                    std_error=_csv_float(row, 'estimated_elo_mcts_se'),
                    ci95=(
                        _csv_float(row, 'estimated_elo_mcts_ci95_low'),
                        _csv_float(row, 'estimated_elo_mcts_ci95_high'),
                    ),
                )
            for simulations, sim_entry in sorted(
                _parse_mcts_elo_by_simulations(
                    row.get("estimated_elo_mcts_by_simulations")
                ).items()
            ):
                self.record_il_mode_elo(
                    epoch,
                    sim_entry["elo"],
                    mode="mcts",
                    simulations=simulations,
                    label=(
                        f"Best MCTS @{simulations}"
                        if "best" in str(row.get('estimated_elo_mcts_label') or '').lower()
                        else f"Final MCTS @{simulations}"
                    ),
                    update_csv=False,
                    std_error=sim_entry.get("se"),
                    ci95=sim_entry.get("ci95"),
                )
        self._ensure_best_nn_marker_from_regular_elo()

    def _ensure_best_nn_marker_from_regular_elo(self):
        if self.mode != "il" or not self.estimated_elos or not self.val_losses:
            return
        for marker in self.il_mode_elo_markers:
            if marker.get('mode') == 'nn' and 'best' in str(marker.get('label', '')).lower():
                return
        try:
            best_idx = min(range(len(self.val_losses)), key=lambda i: self.val_losses[i])
            best_epoch = int(self.val_iterations[best_idx]) if best_idx < len(self.val_iterations) else int(self.iterations[best_idx])
        except (TypeError, ValueError, IndexError):
            return
        try:
            source_epoch, elo = min(self.estimated_elos, key=lambda pair: abs(int(pair[0]) - best_epoch))
            marker_epoch = int(self.estimated_elos[-1][0])
        except (TypeError, ValueError):
            return
        error_info = (self.estimated_elo_errors.get(int(source_epoch), {}) or {})
        self.record_il_mode_elo(
            marker_epoch,
            elo,
            mode='nn',
            label='Best NN',
            update_csv=False,
            std_error=error_info.get('se'),
            ci95=error_info.get('ci95'),
        )

    def record_best_final_elo(self, epoch, elo):
        """Store exact final best-model Elo for the IL summary and Elo panel."""
        if self.mode != "il":
            return
        try:
            epoch = int(epoch)
            elo = float(elo)
        except (TypeError, ValueError):
            return
        self.best_final_elo_info = (epoch, elo)

    def record_il_mode_elo(
        self,
        epoch,
        elo,
        *,
        mode="nn",
        simulations=0,
        label=None,
        update_csv=True,
        std_error=None,
        ci95=None,
    ):
        """Store an IL raw-NN or MCTS Elo marker for the Elo panel."""
        if self.mode != "il" or elo is None:
            return
        try:
            epoch = int(epoch)
            elo_value = float(elo)
        except (TypeError, ValueError):
            return

        mode = "mcts" if str(mode).lower() == "mcts" else "nn"
        std_error = _clean_optional_float(std_error)
        ci_low, ci_high = _clean_elo_ci95(ci95)
        try:
            simulations = int(simulations or 0)
        except (TypeError, ValueError):
            simulations = 0
        label_text = str(label).strip() if label is not None else ""
        if not label_text:
            label_text = "MCTS" if mode == "mcts" else "NN"

        marker = {
            "epoch": epoch,
            "elo": elo_value,
            "mode": mode,
            "simulations": simulations,
            "label": label_text,
            "std_error": std_error,
            "ci95": (ci_low, ci_high),
        }

        replaced = False
        for idx, existing in enumerate(self.il_mode_elo_markers):
            if (
                int(existing.get("epoch", -1)) == epoch
                and existing.get("mode") == mode
                and (
                    mode == "nn"
                    or int(existing.get("simulations", 0) or 0) == simulations
                )
            ):
                self.il_mode_elo_markers[idx] = marker
                replaced = True
                break
        if not replaced:
            self.il_mode_elo_markers.append(marker)
            self.il_mode_elo_markers.sort(key=lambda item: (int(item["epoch"]), item["mode"], item["label"]))

        if not update_csv or not self.csv_path.exists():
            return

        try:
            metadata_rows, rows = _read_csv_rows_preserving_metadata(self.csv_path)
            if not rows:
                return
            header = list(rows[0])
            for col in (
                'estimated_elo_nn', 'estimated_elo_nn_se',
                'estimated_elo_nn_ci95_low', 'estimated_elo_nn_ci95_high',
                'estimated_elo_mcts', 'estimated_elo_mcts_se',
                'estimated_elo_mcts_ci95_low', 'estimated_elo_mcts_ci95_high',
                'estimated_elo_mcts_simulations',
                'estimated_elo_mcts_by_simulations',
                'estimated_elo_nn_label', 'estimated_elo_mcts_label',
            ):
                if col not in header:
                    header.append(col)
                    for row in rows[1:]:
                        row.append('')
            iter_col = 'epoch' if 'epoch' in header else 'iteration'
            iter_idx = header.index(iter_col)
            target_col = 'estimated_elo_mcts' if mode == "mcts" else 'estimated_elo_nn'
            target_idx = header.index(target_col)
            se_idx = header.index(f'{target_col}_se')
            ci_low_idx = header.index(f'{target_col}_ci95_low')
            ci_high_idx = header.index(f'{target_col}_ci95_high')
            sims_idx = header.index('estimated_elo_mcts_simulations')
            by_sims_idx = header.index('estimated_elo_mcts_by_simulations')
            label_col = 'estimated_elo_mcts_label' if mode == "mcts" else 'estimated_elo_nn_label'
            label_idx = header.index(label_col)

            target_row = None
            for row in rows[1:]:
                while len(row) < len(header):
                    row.append('')
                try:
                    row_epoch = int(float(row[iter_idx]))
                except (TypeError, ValueError):
                    continue
                if row_epoch == epoch:
                    target_row = row
                    break
            if target_row is None:
                target_row = [''] * len(header)
                target_row[iter_idx] = str(epoch)
                rows.append(target_row)

            target_row[target_idx] = str(int(round(elo_value)))
            if std_error is not None:
                target_row[se_idx] = f"{std_error:.1f}"
            if ci_low is not None:
                target_row[ci_low_idx] = str(int(round(ci_low)))
            if ci_high is not None:
                target_row[ci_high_idx] = str(int(round(ci_high)))
            if mode == "mcts":
                target_row[sims_idx] = str(simulations) if simulations > 0 else ''
                target_row[by_sims_idx] = _upsert_mcts_elo_by_simulations(
                    target_row[by_sims_idx],
                    simulations,
                    elo_value,
                    std_error=std_error,
                    ci95=(ci_low, ci_high),
                )
            target_row[label_idx] = label_text
            rows[0] = header
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(metadata_rows)
                writer.writerows(rows)
        except Exception:
            pass
        if self.resume_source_csv_path is not None or self.resume_markers:
            self._write_resume_metadata()

    def _il_elo_visual_data(self):
        """Return Elo data and checkpoint markers for the IL dashboard."""
        epoch_markers = []
        for epoch, label in self.elo_epoch_markers:
            try:
                epoch_markers.append((int(epoch), str(label or "")))
            except (TypeError, ValueError):
                continue
        return list(self.estimated_elos), epoch_markers, list(self.il_mode_elo_markers)

    def _plot_il_summary_panel(self, ax):
        """Compare the best and latest validation checkpoints."""
        ax.axis('off')
        valid_indices = range(min(len(self.val_losses), len(self.val_iterations)))
        if not valid_indices:
            ax.set_title('Best vs Latest Validation', fontsize=14, fontweight='bold', pad=8)
            return

        elo_points, _, mode_markers = self._il_elo_visual_data()
        def is_best_checkpoint_marker(marker):
            label = str(marker.get('label', '')).lower()
            return (
                'best' in label
                and 'epoch unavailable' not in label
                and (
                    'final' in label
                    or (marker.get('mode') == 'mcts' and '@' in label)
                )
            )

        final_best_markers = [marker for marker in mode_markers if is_best_checkpoint_marker(marker)]
        checkpoint_epochs = []
        for marker in final_best_markers:
            try:
                checkpoint_epochs.append(int(marker.get('epoch')))
            except (TypeError, ValueError):
                continue
        live_best_epoch = None
        if self.best_final_elo_info:
            try:
                live_best_epoch = int(self.best_final_elo_info[0])
            except (TypeError, ValueError):
                pass
        requested_best_epoch = (
            live_best_epoch
            if live_best_epoch is not None
            else max(checkpoint_epochs) if checkpoint_epochs else None
        )
        best_idx = next(
            (
                index for index in valid_indices
                if requested_best_epoch is not None
                and int(self.val_iterations[index]) == requested_best_epoch
            ),
            min(valid_indices, key=lambda index: self.val_losses[index]),
        )
        best_epoch = self.val_iterations[best_idx]
        latest_idx = max(
            valid_indices,
            key=lambda index: (int(self.val_iterations[index]), index),
        )
        latest_epoch = self.val_iterations[latest_idx]

        def at(series, index):
            return series[index] if len(series) > index else None

        def number(value, digits=4):
            try:
                value = float(value)
            except (TypeError, ValueError):
                return "—"
            return f"{value:.{digits}f}" if value == value else "—"

        def percent(value):
            try:
                value = float(value)
            except (TypeError, ValueError):
                return "—"
            return f"{value:.2%}" if value == value else "—"

        def elo_at(epoch, mode, *, best_column=False):
            exact_candidates = []
            best_final_candidates = []
            for marker in mode_markers:
                if marker.get('mode') != mode:
                    continue
                try:
                    label = str(marker.get('label', '')).lower()
                    if 'epoch unavailable' in label:
                        continue
                    marker_epoch = int(marker.get('epoch'))
                    is_best_final = is_best_checkpoint_marker(marker)
                    if marker_epoch == int(epoch):
                        exact_candidates.append(
                            (is_best_final, int(marker.get('simulations', 0) or 0), marker.get('elo'))
                        )
                    if best_column and is_best_final and marker_epoch == int(best_epoch):
                        best_final_candidates.append(
                            (int(marker.get('simulations', 0) or 0), marker.get('elo'))
                        )
                except (TypeError, ValueError):
                    continue
            if best_final_candidates:
                return max(best_final_candidates, key=lambda candidate: candidate[0])[1]
            if exact_candidates:
                if best_column:
                    final_candidates = [candidate for candidate in exact_candidates if candidate[0]]
                    if final_candidates:
                        exact_candidates = final_candidates
                return max(exact_candidates, key=lambda candidate: candidate[1])[2]
            if mode == 'nn':
                for point_epoch, value in reversed(elo_points):
                    try:
                        if int(point_epoch) == int(epoch):
                            return value
                    except (TypeError, ValueError):
                        continue
            if mode == 'nn' and best_column and self.best_final_elo_info:
                try:
                    if int(self.best_final_elo_info[0]) == int(epoch):
                        return self.best_final_elo_info[1]
                except (TypeError, ValueError):
                    pass
            return None

        best_nn_elo = elo_at(best_epoch, 'nn', best_column=True)
        latest_nn_elo = elo_at(latest_epoch, 'nn', best_column=(best_epoch == latest_epoch))
        best_mcts_elo = elo_at(best_epoch, 'mcts', best_column=True)
        latest_mcts_elo = elo_at(latest_epoch, 'mcts', best_column=(best_epoch == latest_epoch))
        elo_text = lambda value: number(value, digits=0) if value is not None else ''

        rows = [
            ('Validation loss', number(at(self.val_losses, best_idx)), number(at(self.val_losses, latest_idx))),
            ('Policy top-1', percent(at(self.val_policy_top1, best_idx)), percent(at(self.val_policy_top1, latest_idx))),
            ('Policy top-3', percent(at(self.val_policy_top3, best_idx)), percent(at(self.val_policy_top3, latest_idx))),
            ('Value MAE', number(at(self.val_value_mae, best_idx)), number(at(self.val_value_mae, latest_idx))),
            ('WDL accuracy', percent(at(self.val_value_wdl_acc, best_idx)), percent(at(self.val_value_wdl_acc, latest_idx))),
            ('WDL cross-entropy', number(at(self.val_value_wdl_ce, best_idx)), number(at(self.val_value_wdl_ce, latest_idx))),
            ('Estimated Elo NN', elo_text(best_nn_elo), elo_text(latest_nn_elo)),
            ('Estimated Elo MCTS', elo_text(best_mcts_elo), elo_text(latest_mcts_elo)),
        ]

        ax.set_title(
            f'Validation · Best ep {best_epoch} vs Latest ep {latest_epoch}',
            fontsize=12,
            fontweight='bold',
            pad=8,
        )
        table = ax.table(
            cellText=rows,
            colLabels=['Metric', f'Best · ep {best_epoch}', f'Latest · ep {latest_epoch}'],
            cellLoc='center',
            loc='center',
            bbox=[0.02, 0.04, 0.96, 0.92],
            colWidths=[0.46, 0.27, 0.27],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        for column, color in enumerate(('#424242', '#2E7D32', '#1565C0')):
            cell = table[0, column]
            cell.set_facecolor(color)
            cell.set_text_props(fontweight='bold', color='white')
            cell.set_height(cell.get_height() * 1.4)
        for row_index, (label, _, _) in enumerate(rows, start=1):
            background = '#F5F5F5' if row_index % 2 else '#FFFFFF'
            for column in range(3):
                table[row_index, column].set_facecolor(background)
            table[row_index, 0].set_text_props(fontweight='bold', ha='left')

    def _plot_il_elo_panel(self, ax):
        """Render Elo estimates and checkpoints."""
        elo_points, epoch_markers, mode_markers = self._il_elo_visual_data()
        has_best_final = bool(self.best_final_elo_info)
        if not elo_points and not epoch_markers and not mode_markers and not has_best_final:
            ax.axis('off')
            return

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Elo')
        ax.set_title('Estimated Elo (vs Stockfish)')
        ax.grid(True, alpha=0.3)

        if self.iterations:
            x_min, x_max = min(self.iterations), max(self.iterations)
            if x_min == x_max:
                x_min -= 1
                x_max += 1
        else:
            x_min = x_max = None

        visible_elos = elo_points
        if x_min is not None and x_max is not None:
            visible_elos = [(epoch, value) for epoch, value in elo_points if x_min <= int(epoch) <= x_max]
            if not visible_elos and elo_points:
                visible_elos = elo_points[-1:]
        if visible_elos:
            epochs, values = zip(*visible_elos)
            ax.plot(epochs, values, 'go', label='Estimated Elo', alpha=0.7, markersize=5)
            all_errors = [(self.estimated_elo_errors.get(int(x)) or {}).get('se') for x, _ in elo_points]
            trend = trailing_elo([v for _, v in elo_points], all_errors)
            by_epoch = {x: t for (x, _), t in zip(elo_points, trend)}
            if len(epochs) > 1:
                ax.plot(epochs, [by_epoch[x] for x in epochs], color='darkgreen',
                        label='Trend (last 5 estimates)', linewidth=2)
            errors = [(self.estimated_elo_errors.get(int(epoch), {}) or {}).get('se') for epoch, _ in visible_elos]
            self._plot_elo_errorbars(ax, epochs, values, errors, 'green', label='Estimated Elo ±SE')
            for reference, label in [(1200, 'Beginner'), (1500, 'Club'), (1800, 'Expert'), (2000, 'Candidate Master')]:
                if min(values) - 200 <= reference <= max(values) + 200:
                    ax.axhline(reference, color='gray', linestyle=':', alpha=0.4)
                    ax.text(epochs[0], reference + 15, label, fontsize=8, color='gray', alpha=0.6)

        for marker in mode_markers:
            try:
                epoch = int(marker.get('epoch'))
                elo = float(marker.get('elo'))
            except (TypeError, ValueError):
                continue
            mode = marker.get('mode', 'nn')
            label_text = str(marker.get('label', '')).strip()
            marker_kind = next((kind for kind in ('Best', 'Current', 'Resume', 'Final') if kind.lower() in label_text.lower()), 'Checkpoint')
            sims = int(marker.get('simulations', 0) or 0)
            suffix = f' @{sims}' if mode == 'mcts' and sims > 0 else ''
            display = f'{marker_kind} {mode.upper()}{suffix} ({int(round(elo))})'
            color = '#2563EB' if mode == 'nn' else '#7C3AED'
            ax.plot(epoch, elo, marker='D' if mode == 'nn' else 'P', markersize=9,
                    color=color, linestyle='None', label=display, zorder=6)
            self._plot_elo_errorbars(
                ax, [epoch], [elo], [marker.get('std_error')], color,
                label=f'{marker_kind} {mode.upper()}{suffix} ±SE', x_offset=0.0, alpha=0.45,
            )

        if self.best_final_elo_info:
            best_epoch, best_elo = self.best_final_elo_info
            ax.plot(best_epoch, best_elo, marker='D', markersize=9, color='#2563EB',
                    markeredgecolor='#1E3A8A', markeredgewidth=1.2, linestyle='None',
                    label=f'Best final ({int(round(best_elo))})', zorder=7)

        for marker_epoch, marker_label in epoch_markers:
            ax.axvline(marker_epoch, color='black', linestyle='--', alpha=0.55,
                       linewidth=1.4, label=marker_label)
            if visible_elos:
                _, nearest_elo = min(visible_elos, key=lambda pair: abs(int(pair[0]) - marker_epoch))
                ax.annotate(marker_label, xy=(marker_epoch, nearest_elo), xytext=(4, 8),
                            textcoords='offset points', fontsize=8, color='black')

        if x_min is not None and x_max is not None:
            for marker in mode_markers:
                try:
                    marker_epoch = int(marker.get('epoch'))
                except (TypeError, ValueError):
                    continue
                if x_min <= marker_epoch and marker_epoch >= x_max - 1:
                    x_max = marker_epoch + max(2, int((x_max - x_min) * 0.08) + 1)
            ax.set_xlim(x_min, x_max)
        _apply_sorted_legend(ax, fontsize=8, loc='lower right')

    def _plot_il(self):
        """Plot IL training progress"""
        context_lines = self._build_plot_context_lines(wrap_width=150)
        model_line = next(
            (line for line in context_lines if str(line).startswith("Model:")), ""
        )
        run_line = next(
            (line for line in context_lines if str(line).startswith("Run:")), ""
        )
        header_cards = []
        previous_summary = self.resume_source_summary
        if isinstance(previous_summary, dict) and previous_summary:
            header_cards.append(_il_header_card(
                previous_summary, "Previous run", current=False
            ))
        elif (
            str((self.run_summary_metadata or {}).get("start_mode", "")).lower() == "resume"
            or "resumed" in str(run_line).lower()
        ):
            header_cards.append({
                "title": "Previous run",
                "rows": [("Data", "Previous data summary is unavailable")],
                "current": False,
            })
        if isinstance(self.run_summary_metadata, dict):
            header_cards.append(_il_header_card(
                self.run_summary_metadata, "Current run", current=True
            ))
        else:
            header_cards.append({
                "title": "Current run",
                "rows": [("Data", "Current dataset summary has not been loaded yet")],
                "current": True,
            })
        elo_points, elo_epoch_markers, elo_mode_markers = self._il_elo_visual_data()

        def _is_finite(value):
            try:
                return isfinite(float(value))
            except (TypeError, ValueError, OverflowError):
                return False

        def _has_finite_values(*series):
            return any(
                _is_finite(value)
                for values in series
                for value in (values or ())
            )

        def _has_finite_line(xs, ys):
            return any(
                _is_finite(x_value) and _is_finite(y_value)
                for x_value, y_value in zip(xs or (), ys or ())
            )

        def _has_matching_train_val(train_series, val_series):
            train_by_epoch = {}
            for epoch, value in zip(self.iterations, train_series):
                if _is_finite(epoch) and _is_finite(value):
                    train_by_epoch[int(epoch)] = float(value)
            return any(
                _is_finite(epoch)
                and _is_finite(value)
                and int(epoch) in train_by_epoch
                for epoch, value in zip(self.val_iterations, val_series)
            )

        def _entropy_history(entropy_values, effective_move_values):
            """Use stored entropy, deriving only gaps from legacy exp(H) fields."""
            result = []
            count = max(len(entropy_values), len(effective_move_values))
            for index in range(count):
                entropy = entropy_values[index] if index < len(entropy_values) else None
                if _is_finite(entropy):
                    result.append(float(entropy))
                    continue
                effective_moves = (
                    effective_move_values[index]
                    if index < len(effective_move_values) else None
                )
                if _is_finite(effective_moves) and float(effective_moves) > 0.0:
                    result.append(log(float(effective_moves)))
                else:
                    result.append(None)
            return result

        def _section_columns(panel_count, max_columns):
            if panel_count <= 0:
                return 1
            if panel_count <= 2:
                return panel_count
            if panel_count == 3:
                return min(3, max_columns)
            if panel_count == 4:
                return min(2, max_columns)
            return max_columns

        val_epochs = self.val_iterations if self.val_iterations else []
        train_prediction_entropy = _entropy_history(
            self.train_policy_entropy, self.train_policy_effective_moves
        )
        val_prediction_entropy = _entropy_history(
            self.val_policy_entropy, self.val_policy_effective_moves
        )
        train_target_entropy = _entropy_history(
            self.train_policy_target_entropy, self.train_policy_target_effective_moves
        )
        val_target_entropy = _entropy_history(
            self.val_policy_target_entropy, self.val_policy_target_effective_moves
        )

        loss_panels = [(0, 0), (0, 1), (0, 2)]
        has_loss_gap = any(
            _has_matching_train_val(train_series, val_series)
            for train_series, val_series in (
                (self.train_losses, self.val_losses),
                (self.train_policy_losses, self.val_policy_losses),
                (self.train_value_losses, self.val_value_losses),
                (self.train_moves_left_losses, self.val_moves_left_losses),
            )
        )
        if has_loss_gap:
            loss_panels.append((0, 3))

        policy_panels = []
        has_policy_topk = any((
            _has_finite_line(self.iterations, self.train_policy_top1),
            _has_finite_line(self.iterations, self.train_policy_top3),
            _has_finite_line(val_epochs, self.val_policy_top1),
            _has_finite_line(val_epochs, self.val_policy_top3),
        ))
        if has_policy_topk:
            policy_panels.append((1, 0))
        has_policy_entropy = any((
            _has_finite_line(self.iterations, train_prediction_entropy),
            _has_finite_line(val_epochs, val_prediction_entropy),
            _has_finite_line(self.iterations, train_target_entropy),
            _has_finite_line(val_epochs, val_target_entropy),
        ))
        if has_policy_entropy:
            policy_panels.append((1, 1))
        target_coverage_series = (
            self.train_policy_target_mass_top1,
            self.train_policy_target_mass_top3,
            self.train_policy_target_mass_top5,
            self.train_policy_target_support_top1_prob,
            self.val_policy_target_mass_top1,
            self.val_policy_target_mass_top3,
            self.val_policy_target_mass_top5,
            self.val_policy_target_support_top1_prob,
        )
        if _has_finite_values(*target_coverage_series):
            policy_panels.append((1, 2))
        has_policy_gap = any(
            _has_matching_train_val(train_series, val_series)
            for train_series, val_series in (
                (self.train_policy_top1, self.val_policy_top1),
                (self.train_policy_top3, self.val_policy_top3),
            )
        )
        if has_policy_gap:
            policy_panels.append((1, 3))
        has_legal_confidence = _has_finite_values(
            self.train_policy_legal_top1_prob,
            self.val_policy_legal_top1_prob,
            self.train_policy_legal_top1_margin,
            self.val_policy_legal_top1_margin,
        )
        if has_legal_confidence:
            policy_panels.append((1, 5))

        value_panels = []
        if _has_finite_line(self.iterations, self.train_value_mae) or _has_finite_line(val_epochs, self.val_value_mae):
            value_panels.append((2, 0))
        value_phase_mae_series = (
            self.train_value_mae_opening, self.train_value_mae_middlegame,
            self.train_value_mae_endgame, self.val_value_mae_opening,
            self.val_value_mae_middlegame, self.val_value_mae_endgame,
        )
        if _has_finite_values(*value_phase_mae_series):
            value_panels.append((2, 1))
        if _has_finite_line(self.iterations, self.train_value_wdl_ce) or _has_finite_line(val_epochs, self.val_value_wdl_ce):
            value_panels.append((2, 2))
        if _has_finite_line(self.iterations, self.train_value_wdl_acc) or _has_finite_line(val_epochs, self.val_value_wdl_acc):
            value_panels.append((2, 3))
        value_std_series = (
            self.train_value_std_ratio_opening, self.train_value_std_ratio_middlegame,
            self.train_value_std_ratio_endgame, self.val_value_std_ratio_opening,
            self.val_value_std_ratio_middlegame, self.val_value_std_ratio_endgame,
        )
        if _has_finite_values(*value_std_series):
            value_panels.append((3, 0))
        value_ce_phase_series = (
            self.train_value_wdl_ce_opening, self.train_value_wdl_ce_middlegame,
            self.train_value_wdl_ce_endgame, self.val_value_wdl_ce_opening,
            self.val_value_wdl_ce_middlegame, self.val_value_wdl_ce_endgame,
        )
        if _has_finite_values(*value_ce_phase_series):
            value_panels.append((3, 1))

        moves_left_panel_specs = []
        moves_left_phase_series = {
            'opening': (
                self.train_moves_left_loss_opening, self.val_moves_left_loss_opening, '--',
            ),
            'middlegame': (
                self.train_moves_left_loss_middlegame, self.val_moves_left_loss_middlegame, '-.',
            ),
            'endgame': (
                self.train_moves_left_loss_endgame, self.val_moves_left_loss_endgame, ':',
            ),
        }
        for phase_name, panel_key in (('opening', (3, 2)), ('middlegame', (3, 3))):
            train_series, val_series, style = moves_left_phase_series[phase_name]
            if (
                _has_finite_line(self.iterations, train_series)
                or _has_finite_line(val_epochs, val_series)
            ):
                moves_left_panel_specs.append({
                    'key': panel_key,
                    'title': f"Moves-Left Loss: {phase_name.title()}",
                    'components': [(phase_name.title(), train_series, val_series, style, 2.0)],
                })

        endgame_train, endgame_val, endgame_style = moves_left_phase_series['endgame']
        overall_train = self.train_moves_left_losses
        overall_val = self.val_moves_left_losses
        has_endgame_moves = (
            _has_finite_line(self.iterations, endgame_train)
            or _has_finite_line(val_epochs, endgame_val)
        )
        has_overall_moves = (
            _has_finite_line(self.iterations, overall_train)
            or _has_finite_line(val_epochs, overall_val)
        )
        if has_endgame_moves or has_overall_moves:
            if has_endgame_moves and has_overall_moves:
                moves_title = 'Moves-Left Loss: Endgame + Overall'
            elif has_endgame_moves:
                moves_title = 'Moves-Left Loss: Endgame'
            else:
                moves_title = 'Moves-Left Loss: Overall'
            components = []
            if has_endgame_moves:
                components.append(('Endgame', endgame_train, endgame_val, endgame_style, 2.0))
            if has_overall_moves:
                components.append(('Overall', overall_train, overall_val, '-', 2.2))
            moves_left_panel_specs.append({
                'key': (3, 4),
                'title': moves_title,
                'components': components,
            })
        moves_left_panels = [spec['key'] for spec in moves_left_panel_specs]

        has_gradient_probe = any(
            _is_finite(policy_norm) and float(policy_norm) > 0.0
            and _is_finite(value_norm) and float(value_norm) > 0.0
            for policy_norm, value_norm in zip(
                self.train_grad_policy_probe_norm,
                self.train_grad_value_probe_norm,
            )
        )
        family_gradient_series = (
            self.train_grad_backbone_norm,
            self.train_grad_policy_head_norm,
            self.train_grad_value_head_norm,
        )
        has_family_gradients = any(
            _is_finite(value) and float(value) > 0.0
            for series in family_gradient_series for value in series
        )
        has_optimizer_gradients = any(
            _is_finite(value) and float(value) > 0.0
            for value in self.train_grad_total_norm
        )
        optimizer_panels = []
        if has_gradient_probe:
            optimizer_panels.append((4, 0))
        if has_family_gradients:
            optimizer_panels.append((4, 1))
        if has_optimizer_gradients:
            optimizer_panels.append((4, 2))

        soft_panel_series = (
            self.train_soft_occurrence_avg, self.train_soft_occurrence_max,
            self.train_soft_sample_weight_avg, self.train_soft_policy_mass_kept_avg,
            self.train_soft_policy_mass_kept_min, self.val_soft_occurrence_avg,
            self.val_soft_occurrence_max, self.val_soft_sample_weight_avg,
            self.val_soft_policy_mass_kept_avg, self.val_soft_policy_mass_kept_min,
        )
        outcome_panels = [(5, 0)] if _has_finite_values(*soft_panel_series) else []
        sampler_progress_series = tuple(
            getattr(self, key) for key in IL_SAMPLER_PROGRESS_METRIC_KEYS[:3]
        )
        sampler_panels = (
            [(6, 0)] if _has_finite_values(*sampler_progress_series) else []
        )
        phase_metric_series = tuple(
            getattr(self, column) for column in IL_PHASE_METRIC_COLUMNS
        )
        phase_panels = (
            [(7, 0), (7, 1), (7, 2), (7, 3)]
            if _has_finite_values(*phase_metric_series) else []
        )
        has_finite_elo = any(
            _is_finite(epoch) and _is_finite(value) for epoch, value in elo_points
        ) or any(
            _is_finite(marker.get('epoch')) and _is_finite(marker.get('elo'))
            for marker in elo_mode_markers
        ) or (
            self.best_final_elo_info is not None
            and len(self.best_final_elo_info) >= 2
            and _is_finite(self.best_final_elo_info[0])
            and _is_finite(self.best_final_elo_info[1])
        )
        has_elo_data = has_finite_elo
        if has_elo_data:
            outcome_panels.append((5, 1))
        has_validation_summary = _has_finite_line(val_epochs, self.val_losses)
        if has_validation_summary:
            outcome_panels.append((5, 2))

        sections = [
            ('Learning and Losses', loss_panels, _section_columns(len(loss_panels), 3)),
            ('Policy Quality', policy_panels, _section_columns(len(policy_panels), 3)),
            ('Value and WDL', value_panels, _section_columns(len(value_panels), 3)),
            ('Moves-Left Auxiliary Task', moves_left_panels, _section_columns(len(moves_left_panels), 3)),
            ('Optimizer Diagnostics', optimizer_panels, _section_columns(len(optimizer_panels), 3)),
            ('Data Diagnostics and Outcomes', outcome_panels, _section_columns(len(outcome_panels), 3)),
            ('Sampler Learning Progress', sampler_panels, 1),
            ('Dataset Phase Distribution · phase estimated by pieces on board', phase_panels, 2),
        ]
        fig, axes = create_dashboard(sections, width=19.0, panel_height=3.5)

        colors = {
            'train': '#2563EB',
            'val': '#DC2626',
            'policy': '#0F766E',
            'value': '#7C3AED',
            'gap': '#EA580C',
            'lr': '#475569',
            'elo': '#16A34A',
            'muted': '#64748B',
        }

        def _style_axis(ax, title, ylabel=None, percent=False):
            ax.set_facecolor('#FFFFFF')
            ax.set_title(title, fontsize=11, fontweight='bold', loc='left', pad=8)
            ax.set_xlabel('Epoch')
            if ylabel:
                ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.22, linewidth=0.8)
            for spine in ax.spines.values():
                spine.set_alpha(0.18)
            if percent:
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))

        def _set_percent_ylim(ax, values, *, min_pad=0.02, include=None):
            plot_values = [float(v) for v in values if v is not None]
            if include:
                plot_values.extend(float(v) for v in include if v is not None)
            if not plot_values:
                return
            y_min = min(plot_values)
            y_max = max(plot_values)
            pad = max(float(min_pad), (y_max - y_min) * 0.18)
            ax.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))

        def _smooth_values(ys):
            if not self.plot_smoothing_enabled or len(ys) < self.plot_smoothing_min_points:
                return ys
            smoothed = []
            prev = None
            alpha = float(self.plot_smoothing_alpha)
            for value in ys:
                try:
                    current = float(value)
                except (TypeError, ValueError):
                    smoothed.append(value)
                    continue
                if prev is None:
                    prev = current
                else:
                    prev = alpha * current + (1.0 - alpha) * prev
                smoothed.append(prev)
            return smoothed

        def _plot_line(ax, xs, ys, label, color, style='-', marker=None, linewidth=2.0, alpha=0.95, smooth=None):
            if not xs or not ys:
                return
            points = []
            for x_value, y_value in zip(xs, ys):
                try:
                    x_value = float(x_value)
                    y_value = float(y_value)
                except (TypeError, ValueError):
                    continue
                if isfinite(x_value) and isfinite(y_value):
                    points.append((x_value, y_value))
            if not points:
                return
            plot_xs, plot_ys = zip(*points)
            use_smooth = self.plot_smoothing_enabled if smooth is None else bool(smooth)
            ys_to_plot = _smooth_values(list(plot_ys)) if use_smooth else list(plot_ys)
            marker_to_plot = marker
            if (
                use_smooth
                and self.plot_smoothing_enabled
                and len(ys_to_plot) >= self.plot_smoothing_min_points
            ):
                marker_to_plot = None
            if len(plot_xs) == 1 and marker_to_plot is None:
                marker_to_plot = 'o'
            ax.plot(
                plot_xs,
                ys_to_plot,
                linestyle=style,
                marker=marker_to_plot,
                color=color,
                label=label,
                linewidth=linewidth,
                markersize=4 if marker_to_plot else 0,
                alpha=alpha,
            )

        def _epoch_map(series):
            return {int(ep): value for ep, value in zip(self.iterations, series)}

        def _val_gap(train_series, val_series):
            train_by_epoch = _epoch_map(train_series)
            xs, ys = [], []
            for ep, val in zip(val_epochs, val_series):
                try:
                    ep_i = int(ep)
                    train_val = train_by_epoch[ep_i]
                    xs.append(ep)
                    ys.append(float(val) - float(train_val))
                except (KeyError, TypeError, ValueError):
                    continue
            return xs, ys

        def _relative_val_gap(train_series, val_series):
            train_by_epoch = _epoch_map(train_series)
            xs, ys = [], []
            for ep, val in zip(val_epochs, val_series):
                try:
                    train_val = float(train_by_epoch[int(ep)])
                    val_value = float(val)
                    if abs(train_val) <= 1e-12:
                        continue
                    xs.append(ep)
                    ys.append((val_value - train_val) / abs(train_val))
                except (KeyError, TypeError, ValueError):
                    continue
            return xs, ys

        def _best_epoch_and_value(xs, ys, mode='min'):
            if not xs or not ys:
                return None, None
            pairs = []
            for epoch, value in zip(xs, ys):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if isfinite(value):
                    pairs.append((epoch, value))
            if not pairs:
                return None, None
            if mode == 'max':
                return max(pairs, key=lambda item: item[1])
            return min(pairs, key=lambda item: item[1])

        def _mark_best(ax, xs, ys, mode='min', label='best'):
            ep, val = _best_epoch_and_value(xs, ys, mode=mode)
            if ep is None:
                return
            ax.scatter(
                [ep],
                [val],
                s=54,
                facecolors='none',
                edgecolors='#111827',
                linewidths=1.2,
                zorder=5,
            )
            try:
                place_left = float(ep) >= max(float(x) for x in xs) - 0.1
            except (TypeError, ValueError):
                place_left = False
            ax.annotate(
                f"{label}: {val:.4f}" if abs(float(val)) < 10 else f"{label}: {val:.0f}",
                xy=(ep, val),
                xytext=(-8, 7) if place_left else (7, 7),
                textcoords='offset points',
                fontsize=8,
                color='#111827',
                ha='right' if place_left else 'left',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CBD5E1', alpha=0.9),
            )

        def _draw_resume_markers(ax, annotate=False):
            if not self.resume_markers:
                return
            for marker in self.resume_markers:
                try:
                    x_value = float(marker.get('x'))
                except (TypeError, ValueError):
                    continue
                ax.axvline(
                    x_value,
                    color='#111827',
                    linestyle='--',
                    linewidth=1.1,
                    alpha=0.42,
                    zorder=1,
                )
                if annotate:
                    ax.text(
                        x_value,
                        0.98,
                        str(marker.get('label') or 'resume'),
                        transform=ax.get_xaxis_transform(),
                        ha='left',
                        va='top',
                        rotation=90,
                        fontsize=7.5,
                        color='#111827',
                        bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='#CBD5E1', alpha=0.85),
                    )

        def _latest_finite(series):
            for value in reversed(list(series or [])):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if value == value:
                    return value
            return None

        def _legend_below(ax, *extra_axes, ncol=3):
            handles, labels = [], []
            for legend_ax in (ax,) + extra_axes:
                current_handles, current_labels = legend_ax.get_legend_handles_labels()
                handles.extend(current_handles)
                labels.extend(current_labels)
                existing = legend_ax.get_legend()
                if existing is not None:
                    existing.remove()
            if handles:
                ax.legend(
                    handles,
                    labels,
                    loc='upper center',
                    bbox_to_anchor=(0.5, -0.18),
                    ncol=max(1, min(int(ncol), len(labels))),
                    fontsize=7.5,
                    frameon=False,
                )

        # The dashboard helper groups these panels by their learning topic;
        # the training summary stays last as the closing read.
        # Row 1: losses
        ax = axes[0, 0]
        _plot_line(ax, self.iterations, self.train_losses, 'Train', colors['train'])
        _plot_line(ax, val_epochs, self.val_losses, 'Val', colors['val'], marker='o')
        _mark_best(ax, val_epochs, self.val_losses, mode='min', label='best val')
        _style_axis(ax, 'Total Loss + Learning Rate', 'Loss')
        if self.iterations:
            ax_lr = ax.twinx()
            lr_values = []
            try:
                for row in _read_csv_dict_rows(self.csv_path):
                    try:
                        if _csv_int(row, 'epoch') is None:
                            continue
                        lr_values.append(float(row.get('learning_rate', '')))
                    except (TypeError, ValueError):
                        lr_values.append(None)
            except Exception:
                lr_values = []
            if lr_values and len(lr_values) == len(self.iterations):
                xs = [x for x, lr in zip(self.iterations, lr_values) if lr is not None]
                ys = [lr for lr in lr_values if lr is not None]
                if xs:
                    ax_lr.plot(xs, ys, color=colors['lr'], linestyle=':', linewidth=1.8, label='LR')
                    ax_lr.set_ylabel('LR')
                    ax_lr.tick_params(axis='y', labelcolor=colors['lr'])
                    ax_lr.spines['right'].set_alpha(0.18)
        _apply_sorted_legend(ax, fontsize=8, loc='best')

        ax = axes[0, 1]
        _plot_line(ax, self.iterations, self.train_policy_losses, 'Train Policy', colors['train'])
        _plot_line(ax, val_epochs, self.val_policy_losses, 'Val Policy', colors['val'], marker='o')
        _mark_best(ax, val_epochs, self.val_policy_losses, mode='min', label='best')
        _style_axis(ax, 'Policy Loss', 'Loss')
        _apply_sorted_legend(ax, fontsize=8)

        ax = axes[0, 2]
        _plot_line(ax, self.iterations, self.train_value_losses, 'Train Value', colors['train'])
        _plot_line(ax, val_epochs, self.val_value_losses, 'Val Value', colors['val'], marker='o')
        _mark_best(ax, val_epochs, self.val_value_losses, mode='min', label='best')
        _style_axis(ax, 'Value Loss', 'Loss')
        _apply_sorted_legend(ax, fontsize=8)

        if (0, 3) in axes:
            ax = axes[0, 3]
            _style_axis(ax, 'Relative Loss Generalization Gap', 'Val − train / |train|', percent=True)
            loss_gap_series = [
                ('Total', self.train_losses, self.val_losses, '#111827'),
                ('Policy', self.train_policy_losses, self.val_policy_losses, colors['policy']),
                ('Value', self.train_value_losses, self.val_value_losses, colors['value']),
                ('Moves-left', self.train_moves_left_losses, self.val_moves_left_losses, colors['gap']),
            ]
            for label, train_series, val_series, color in loss_gap_series:
                gap_x, gap_y = _relative_val_gap(train_series, val_series)
                if gap_x:
                    _plot_line(ax, gap_x, gap_y, label, color, marker='o', smooth=False)
            ax.axhline(0.0, color=colors['muted'], linestyle=':', linewidth=1.2)
            _apply_sorted_legend(ax, fontsize=8)

        # Row 2: policy quality
        if (1, 0) in axes:
            ax = axes[1, 0]
            _plot_line(ax, self.iterations, self.train_policy_top1, 'Train Top-1', colors['train'])
            _plot_line(ax, self.iterations, self.train_policy_top3, 'Train Top-3', colors['train'], style='--', alpha=0.65)
            _plot_line(ax, val_epochs, self.val_policy_top1, 'Val Top-1', colors['val'], marker='o')
            _plot_line(ax, val_epochs, self.val_policy_top3, 'Val Top-3', colors['val'], style='--', marker='o', alpha=0.75)
            _mark_best(ax, val_epochs, self.val_policy_top1, mode='max', label='best top1')
            _style_axis(ax, 'Policy Top-k Accuracy', 'Accuracy', percent=True)
            _set_percent_ylim(
                ax,
                list(self.train_policy_top1)
                + list(self.train_policy_top3)
                + list(self.val_policy_top1)
                + list(self.val_policy_top3),
                min_pad=0.03,
            )
            _apply_sorted_legend(ax, fontsize=8)

        if (1, 1) in axes:
            ax = axes[1, 1]
            _plot_line(ax, self.iterations, train_prediction_entropy, 'Train prediction', colors['train'])
            _plot_line(ax, val_epochs, val_prediction_entropy, 'Val prediction', colors['val'], marker='o')
            _plot_line(ax, self.iterations, train_target_entropy, 'Train soft target', '#0891B2', style='--')
            _plot_line(ax, val_epochs, val_target_entropy, 'Val soft target', '#F59E0B', style='--', marker='o')
            _style_axis(ax, 'Policy Entropy', 'Entropy (nats)')
            _apply_sorted_legend(ax, fontsize=8)

        if (1, 2) in axes:
            ax = axes[1, 2]
            _plot_line(ax, self.iterations, self.train_policy_target_mass_top1, 'Train mass@1', colors['train'], alpha=0.85)
            _plot_line(ax, self.iterations, self.train_policy_target_mass_top3, 'Train mass@3', colors['train'], style='--', alpha=0.72)
            _plot_line(ax, self.iterations, self.train_policy_target_mass_top5, 'Train mass@5', colors['train'], style=':', alpha=0.72)
            _plot_line(ax, val_epochs, self.val_policy_target_mass_top1, 'Val mass@1', colors['val'], marker='o', alpha=0.85)
            _plot_line(ax, val_epochs, self.val_policy_target_mass_top3, 'Val mass@3', colors['val'], style='--', marker='o', alpha=0.72)
            _plot_line(ax, val_epochs, self.val_policy_target_mass_top5, 'Val mass@5', colors['val'], style=':', marker='o', alpha=0.72)
            if _has_finite_values(self.train_policy_target_support_top1_prob):
                _plot_line(ax, self.iterations, self.train_policy_target_support_top1_prob, 'Train support top1', '#0F766E', style='-.', alpha=0.82)
            if _has_finite_values(self.val_policy_target_support_top1_prob):
                _plot_line(ax, val_epochs, self.val_policy_target_support_top1_prob, 'Val support top1', '#B45309', style='-.', marker='o', alpha=0.82)
            _style_axis(ax, 'Soft Target Coverage + Support Confidence', 'Probability / mass', percent=True)
            _set_percent_ylim(
                ax,
                list(self.train_policy_target_mass_top1)
                + list(self.train_policy_target_mass_top3)
                + list(self.train_policy_target_mass_top5)
                + list(self.val_policy_target_mass_top1)
                + list(self.val_policy_target_mass_top3)
                + list(self.val_policy_target_mass_top5)
                + list(self.train_policy_target_support_top1_prob)
                + list(self.val_policy_target_support_top1_prob),
                min_pad=0.03,
            )
            _apply_sorted_legend(ax, fontsize=8)

        if (1, 3) in axes:
            ax = axes[1, 3]
            _style_axis(ax, 'Policy Top-k Generalization Gap', 'Val − train (percentage points)')
            top1_gap_x, top1_gap = _val_gap(self.train_policy_top1, self.val_policy_top1)
            top3_gap_x, top3_gap = _val_gap(self.train_policy_top3, self.val_policy_top3)
            if top1_gap or top3_gap:
                _plot_line(ax, top1_gap_x, top1_gap, 'Top-1', colors['policy'], marker='o', smooth=False)
                _plot_line(ax, top3_gap_x, top3_gap, 'Top-3', colors['elo'], marker='o', smooth=False)
                ax.axhline(0.0, color=colors['muted'], linestyle=':', linewidth=1.2)
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
                _apply_sorted_legend(ax, fontsize=8)

        if (1, 5) in axes:
            ax = axes[1, 5]
            _style_axis(ax, 'Legal Policy Confidence and Margin', 'Probability gap', percent=True)
            _plot_line(ax, self.iterations, self.train_policy_legal_top1_prob, 'Train top-1 prob', colors['train'])
            _plot_line(ax, val_epochs, self.val_policy_legal_top1_prob, 'Val top-1 prob', colors['val'], marker='o')
            _plot_line(ax, self.iterations, self.train_policy_legal_top1_margin, 'Train top-1 margin', colors['policy'], style='--')
            _plot_line(ax, val_epochs, self.val_policy_legal_top1_margin, 'Val top-1 margin', colors['elo'], style='--', marker='o')
            ax.set_ylim(bottom=0.0, top=1.0)
            _apply_sorted_legend(ax, fontsize=8)

        # Row 3: value
        if (2, 0) in axes:
            ax = axes[2, 0]
            _plot_line(ax, self.iterations, self.train_value_mae, 'Train MAE', colors['train'])
            _plot_line(ax, val_epochs, self.val_value_mae, 'Val MAE', colors['val'], marker='o')
            _mark_best(ax, val_epochs, self.val_value_mae, mode='min', label='best mae')
            _style_axis(ax, 'Value Scalar MAE', 'MAE')
            _apply_sorted_legend(ax, fontsize=8)

        if (2, 1) in axes:
            ax = axes[2, 1]
            _style_axis(ax, 'Value MAE by Phase', 'MAE')
            _plot_line(ax, self.iterations, self.train_value_mae_opening, 'Train Opening', colors['train'], style='--', alpha=0.72)
            _plot_line(ax, self.iterations, self.train_value_mae_middlegame, 'Train Middlegame', colors['train'], alpha=0.95)
            _plot_line(ax, self.iterations, self.train_value_mae_endgame, 'Train Endgame', colors['train'], style=':', alpha=0.72)
            _plot_line(ax, val_epochs, self.val_value_mae_opening, 'Val Opening', colors['val'], style='--', marker='o', alpha=0.72)
            _plot_line(ax, val_epochs, self.val_value_mae_middlegame, 'Val Middlegame', colors['val'], marker='o', alpha=0.95)
            _plot_line(ax, val_epochs, self.val_value_mae_endgame, 'Val Endgame', colors['val'], style=':', marker='o', alpha=0.72)
            _apply_sorted_legend(ax, fontsize=7, loc='best')

        if (2, 2) in axes:
            ax = axes[2, 2]
            _plot_line(ax, self.iterations, self.train_value_wdl_ce, 'Train WDL CE', colors['train'], smooth=False)
            _plot_line(ax, val_epochs, self.val_value_wdl_ce, 'Val WDL CE', colors['val'], marker='o', smooth=False)
            _mark_best(ax, val_epochs, self.val_value_wdl_ce, mode='min', label='best')
            _style_axis(ax, 'Value WDL Cross-Entropy', 'CE')
            _apply_sorted_legend(ax, fontsize=8)

        if (2, 3) in axes:
            ax = axes[2, 3]
            _plot_line(ax, self.iterations, self.train_value_wdl_acc, 'Train WDL accuracy', colors['train'])
            _plot_line(ax, val_epochs, self.val_value_wdl_acc, 'Val WDL accuracy', colors['val'], marker='o')
            _style_axis(ax, 'Value WDL Accuracy', 'Accuracy', percent=True)
            ax.set_ylim(0.0, 1.0)
            _mark_best(ax, val_epochs, self.val_value_wdl_acc, mode='max', label='best')
            _apply_sorted_legend(ax, fontsize=8)

        # Row 4: value diagnostics and moves-left
        if (3, 0) in axes:
            ax = axes[3, 0]
            _plot_line(ax, self.iterations, self.train_value_std_ratio_opening, 'Train Opening', colors['train'], style='--', alpha=0.72)
            _plot_line(ax, self.iterations, self.train_value_std_ratio_middlegame, 'Train Middlegame', colors['train'], alpha=0.95)
            _plot_line(ax, self.iterations, self.train_value_std_ratio_endgame, 'Train Endgame', colors['train'], style=':', alpha=0.72)
            _plot_line(ax, val_epochs, self.val_value_std_ratio_opening, 'Val Opening', colors['val'], style='--', marker='o', alpha=0.72)
            _plot_line(ax, val_epochs, self.val_value_std_ratio_middlegame, 'Val Middlegame', colors['val'], marker='o', alpha=0.95)
            _plot_line(ax, val_epochs, self.val_value_std_ratio_endgame, 'Val Endgame', colors['val'], style=':', marker='o', alpha=0.72)
            ax.axhline(1.0, color=colors['muted'], linestyle=':', linewidth=1.2)
            _style_axis(ax, 'Value Std Ratio by Phase', 'Pred std / target std')
            _apply_sorted_legend(ax, fontsize=7, loc='best')

        if (3, 1) in axes:
            ax = axes[3, 1]
            _plot_line(ax, self.iterations, self.train_value_wdl_ce_opening, 'Train Opening', colors['train'], style='--', alpha=0.75)
            _plot_line(ax, self.iterations, self.train_value_wdl_ce_middlegame, 'Train Middlegame', colors['train'], alpha=0.95)
            _plot_line(ax, self.iterations, self.train_value_wdl_ce_endgame, 'Train Endgame', colors['train'], style=':', alpha=0.75)
            _plot_line(ax, val_epochs, self.val_value_wdl_ce_opening, 'Val Opening', colors['val'], style='--', marker='o', alpha=0.75)
            _plot_line(ax, val_epochs, self.val_value_wdl_ce_middlegame, 'Val Middlegame', colors['val'], marker='o', alpha=0.95)
            _plot_line(ax, val_epochs, self.val_value_wdl_ce_endgame, 'Val Endgame', colors['val'], style=':', marker='o', alpha=0.75)
            _style_axis(ax, 'Value WDL CE by Phase', 'CE')
            _apply_sorted_legend(ax, fontsize=7, loc='best')

        for panel_spec in moves_left_panel_specs:
            ax = axes[panel_spec['key']]
            _style_axis(ax, panel_spec['title'], 'Loss')
            for label, train_series, val_series, style, linewidth in panel_spec['components']:
                _plot_line(
                    ax, self.iterations, train_series, f'Train {label}', colors['train'],
                    style=style, linewidth=linewidth,
                )
                _plot_line(
                    ax, val_epochs, val_series, f'Val {label}', colors['val'],
                    style=style, marker='o', linewidth=linewidth,
                )
            _apply_sorted_legend(ax, fontsize=7, loc='best')

        # Row 5: optimizer diagnostics.  The shared-tower probe is sampled once
        # per epoch; clipping statistics cover every optimizer batch.
        self._ensure_il_gradient_storage()

        if (4, 0) in axes:
            ax = axes[4, 0]
            _style_axis(ax, 'Policy vs Value + Moves-Left Gradient Probe', 'Probe grad norm (log)')
            policy_probe = self.train_grad_policy_probe_norm
            value_probe = self.train_grad_value_probe_norm
            cosine_values = self.train_grad_policy_value_cosine
            policy_plot = [
                float(v) if v is not None and float(v) > 0.0 else float('nan')
                for v in policy_probe
            ]
            value_plot = [
                float(v) if v is not None and float(v) > 0.0 else float('nan')
                for v in value_probe
            ]
            cosine_plot = [
                float(v) if v is not None else float('nan')
                for v in cosine_values
            ]
            _plot_line(ax, self.iterations, policy_plot, 'Policy objective', colors['train'], marker='o', smooth=False)
            _plot_line(ax, self.iterations, value_plot, 'Value + MLH objective', colors['value'], marker='o', smooth=False)
            ax.set_yscale('log')
            if _has_finite_values(cosine_values):
                cosine_ax = ax.twinx()
                _plot_line(cosine_ax, self.iterations, cosine_plot, 'Policy/value cosine', colors['gap'], style='--', marker='o', smooth=False)
                cosine_ax.axhline(0.0, color=colors['muted'], linestyle=':', linewidth=1.0)
                cosine_ax.set_ylim(-1.05, 1.05)
                cosine_ax.tick_params(axis='y', labelcolor=colors['gap'])
                cosine_ax.spines['right'].set_alpha(0.18)
                ax.text(
                    0.02, 0.96, 'cosine: + aligned, - conflicting; value objective includes moves-left loss',
                    transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color='#475569',
                )
                _legend_below(ax, cosine_ax, ncol=3)
            else:
                _apply_sorted_legend(ax, fontsize=8)

        if (4, 1) in axes:
            ax = axes[4, 1]
            _style_axis(ax, 'Gradient Norms by Parameter Family', 'Gradient norm (log)')
            _plot_line(ax, self.iterations, self.train_grad_backbone_norm, 'Shared tower', colors['train'], smooth=False)
            _plot_line(ax, self.iterations, self.train_grad_policy_head_norm, 'Policy head', colors['policy'], smooth=False)
            _plot_line(ax, self.iterations, self.train_grad_value_head_norm, 'Value heads', colors['value'], smooth=False)
            ax.set_yscale('log')
            _legend_below(ax, ncol=3)

        if (4, 2) in axes:
            ax = axes[4, 2]
            _style_axis(ax, 'Optimizer Step and Clipping', 'Total gradient norm (log)')
            _plot_line(ax, self.iterations, self.train_grad_total_norm, 'Total before clip', '#111827', smooth=False)
            ax.set_yscale('log')
            clip_ax = ax.twinx()
            _plot_line(clip_ax, self.iterations, self.train_grad_clip_fraction, 'Batches clipped', colors['val'], style='--', smooth=False)
            _plot_line(clip_ax, self.iterations, self.train_grad_clip_scale_mean, 'Mean applied scale', colors['elo'], style=':', smooth=False)
            clip_ax.set_ylim(0.0, 1.05)
            clip_ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            clip_ax.spines['right'].set_alpha(0.18)
            _legend_below(ax, clip_ax, ncol=3)

        # Row 6: data diagnostics, Elo, and final summary
        if (5, 0) in axes:
            ax = axes[5, 0]
            _plot_line(ax, self.iterations, self.train_soft_occurrence_avg, 'Train occurrence', colors['train'])
            _plot_line(ax, val_epochs, self.val_soft_occurrence_avg, 'Val occurrence', colors['val'], marker='o')
            _plot_line(ax, self.iterations, self.train_soft_occurrence_max, 'Train max occurrence', colors['train'], style=':', alpha=0.7)
            _plot_line(ax, val_epochs, self.val_soft_occurrence_max, 'Val max occurrence', colors['val'], style=':', marker='o', alpha=0.7)
            if any(float(v or 0.0) > 100.0 for v in list(self.train_soft_occurrence_max) + list(self.val_soft_occurrence_max)):
                ax.set_yscale('log')
            _style_axis(ax, 'Soft Target Compression', 'Occurrence count')
            ax2 = ax.twinx()
            _plot_line(ax2, self.iterations, self.train_soft_sample_weight_avg, 'Train weight', '#0891B2', style='--', alpha=0.75)
            _plot_line(ax2, val_epochs, self.val_soft_sample_weight_avg, 'Val weight', '#F59E0B', style='--', marker='o', alpha=0.75)
            ax2.set_ylabel('Avg sample weight')
            ax2.tick_params(axis='y', labelcolor='#0891B2')
            ax2.spines['right'].set_alpha(0.18)
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            if lines or lines2:
                _apply_sorted_legend(ax, lines + lines2, labels + labels2, fontsize=8, loc='best')
            train_occ_latest = _latest_finite(self.train_soft_occurrence_avg)
            val_occ_latest = _latest_finite(self.val_soft_occurrence_avg)
            train_weight_latest = _latest_finite(self.train_soft_sample_weight_avg)
            val_weight_latest = _latest_finite(self.val_soft_sample_weight_avg)
            train_occ_max_latest = _latest_finite(self.train_soft_occurrence_max)
            val_occ_max_latest = _latest_finite(self.val_soft_occurrence_max)
            train_target_eff_latest = _latest_finite(self.train_policy_target_effective_moves)
            val_target_eff_latest = _latest_finite(self.val_policy_target_effective_moves)
            train_target_top1_latest = _latest_finite(self.train_policy_target_mass_top1)
            val_target_top1_latest = _latest_finite(self.val_policy_target_mass_top1)
            pool_train_occ = None
            pool_val_occ = None
            pool_train_target_eff = None
            pool_val_target_eff = None
            pool_train_soft_rate = None
            pool_val_soft_rate = None
            soft_stats = (self.run_summary_metadata or {}).get('soft_stats', {}) or {}
            train_soft_stats = soft_stats.get('train') or {}
            val_soft_stats = soft_stats.get('val') or {}
            train_epoch_positions = (self.run_summary_metadata or {}).get('train_epoch_positions')
            total_epoch_positions = (self.run_summary_metadata or {}).get('total_epoch_positions')
            total_pool_positions = (self.run_summary_metadata or {}).get('total_pool_positions')
            if train_soft_stats.get('policy_occ_avg') is not None:
                pool_train_occ = float(train_soft_stats.get('policy_occ_avg') or 0.0)
            if val_soft_stats.get('policy_occ_avg') is not None:
                pool_val_occ = float(val_soft_stats.get('policy_occ_avg') or 0.0)
            if train_soft_stats.get('policy_target_effective_moves') is not None:
                pool_train_target_eff = float(train_soft_stats.get('policy_target_effective_moves') or 1.0)
            if val_soft_stats.get('policy_target_effective_moves') is not None:
                pool_val_target_eff = float(val_soft_stats.get('policy_target_effective_moves') or 1.0)
            if train_soft_stats.get('policy_soft_rate') is not None:
                pool_train_soft_rate = float(train_soft_stats.get('policy_soft_rate') or 0.0)
            if val_soft_stats.get('policy_soft_rate') is not None:
                pool_val_soft_rate = float(val_soft_stats.get('policy_soft_rate') or 0.0)
            if train_occ_latest is not None or val_occ_latest is not None:
                info_lines = [
                    "sampled avg_occ: "
                    f"T={train_occ_latest:.2f}" if train_occ_latest is not None else "sampled avg_occ: T=-",
                    f"V={val_occ_latest:.2f}" if val_occ_latest is not None else "V=-",
                ]
                weight_line = (
                    "sampled weight: "
                    f"T={train_weight_latest:.2f}" if train_weight_latest is not None else "sampled weight: T=-"
                )
                weight_line += f", V={val_weight_latest:.2f}" if val_weight_latest is not None else ", V=-"
                max_line = (
                    "sampled max_occ: "
                    f"T={train_occ_max_latest:.0f}" if train_occ_max_latest is not None else "sampled max_occ: T=-"
                )
                max_line += f", V={val_occ_max_latest:.0f}" if val_occ_max_latest is not None else ", V=-"
                eff_line = (
                    "target_eff_moves: "
                    f"T={train_target_eff_latest:.2f}" if train_target_eff_latest is not None else "target_eff_moves: T=-"
                )
                eff_line += f", V={val_target_eff_latest:.2f}" if val_target_eff_latest is not None else ", V=-"
                top1_line = (
                    "target_top1_mass: "
                    f"T={train_target_top1_latest:.3f}" if train_target_top1_latest is not None else "target_top1_mass: T=-"
                )
                top1_line += f", V={val_target_top1_latest:.3f}" if val_target_top1_latest is not None else ", V=-"
                pool_lines = []
                if pool_train_occ is not None or pool_val_occ is not None:
                    pool_line = (
                        "pool avg_occ: "
                        f"T={pool_train_occ:.2f}" if pool_train_occ is not None else "pool avg_occ: T=-"
                    )
                    pool_line += f", V={pool_val_occ:.2f}" if pool_val_occ is not None else ", V=-"
                    pool_lines.append(pool_line)
                if pool_train_soft_rate is not None or pool_val_soft_rate is not None:
                    pool_line = (
                        "pool soft_rows: "
                        f"T={100.0 * pool_train_soft_rate:.1f}%" if pool_train_soft_rate is not None else "pool soft_rows: T=-"
                    )
                    pool_line += (
                        f", V={100.0 * pool_val_soft_rate:.1f}%" if pool_val_soft_rate is not None else ", V=-"
                    )
                    pool_lines.append(pool_line)
                if pool_train_target_eff is not None or pool_val_target_eff is not None:
                    pool_line = (
                        "pool eff_moves: "
                        f"T={pool_train_target_eff:.2f}" if pool_train_target_eff is not None else "pool eff_moves: T=-"
                    )
                    pool_line += f", V={pool_val_target_eff:.2f}" if pool_val_target_eff is not None else ", V=-"
                    pool_lines.append(pool_line)
                detail_lines = [
                    (
                        "data: "
                        f"train/epoch={_format_million_count(train_epoch_positions)}, "
                        f"epoch_total={_format_million_count(total_epoch_positions)}, "
                        f"pool_total={_format_million_count(total_pool_positions)}"
                    ),
                    f"{info_lines[0]}, {info_lines[1]}",
                    eff_line,
                    top1_line,
                    weight_line,
                ]
                detail_lines[1:1] = pool_lines[:2]
                ax.text(
                    0.02,
                    0.04,
                    "\n".join(detail_lines),
                    transform=ax.transAxes,
                    ha='left',
                    va='bottom',
                    fontsize=8,
                    color='#334155',
                    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#CBD5E1', alpha=0.92),
                )

        if has_elo_data:
            ax = axes[5, 1]
            self._plot_il_elo_panel(ax)
            ax.set_facecolor('#FFFFFF')

        if has_validation_summary:
            ax = axes[5, 2]
            self._plot_il_summary_panel(ax)

        for panel_key, marker_ax in axes.items():
            if panel_key == (5, 2):
                continue
            _draw_resume_markers(marker_ax, annotate=(panel_key == (0, 0)))

        if (6, 0) in axes:
            ax = axes[6, 0]
            progress_lines = (
                ('Mean across revisits', self.sampler_observed_progress_mean, '#2563EB', '-'),
                ('Top 10% mean', self.sampler_observed_progress_top10_mean, '#7C3AED', '--'),
                ('Share improving', self.sampler_observed_progress_positive_fraction, '#16A34A', ':'),
            )
            for label, series, color, style in progress_lines:
                plot_xs = []
                plot_ys = []
                for x_value, y_value in zip(self.iterations, series):
                    if not _is_finite(x_value):
                        continue
                    plot_xs.append(float(x_value))
                    plot_ys.append(
                        float(y_value) if _is_finite(y_value) else float('nan')
                    )
                if any(_is_finite(value) for value in series):
                    ax.plot(
                        plot_xs, plot_ys, label=label, color=color,
                        linestyle=style, marker='o', linewidth=2.0,
                        markersize=4, alpha=0.92,
                    )
            _style_axis(
                ax,
                'Repeat-only Loss-drop Proxy',
                'Normalized progress',
                percent=True,
            )
            _set_percent_ylim(
                ax,
                [value for series in sampler_progress_series for value in series],
                min_pad=0.02,
                include=[0.0],
            )
            ax.axhline(0.0, color=colors['muted'], linestyle=':', linewidth=1.0)
            observed_rows = _latest_finite(self.sampler_observed_progress_rows)
            if observed_rows is not None:
                ax.text(
                    0.99, 0.97, f'Latest measured revisits: {observed_rows:,.0f}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=8,
                    color='#334155',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CBD5E1', alpha=0.9),
                )
            _legend_below(ax, ncol=3)

        if phase_panels:
            phase_colors = {
                "opening": "#0F766E",
                "middlegame": "#2563EB",
                "endgame": "#C2410C",
            }
            phase_labels = {
                "opening": "Opening · ≥22 pieces",
                "middlegame": "Middlegame · 12–21 pieces",
                "endgame": "Endgame · ≤11 pieces",
            }

            def plot_phase_metric(axis_key, metric, title, ylabel, percent=False):
                ax = axes[axis_key]
                all_values = []
                for phase in IL_PHASE_NAMES:
                    values = getattr(self, f"sampler_phase_{phase}_{metric}")
                    plot_xs = []
                    plot_ys = []
                    for x_value, y_value in zip(self.iterations, values):
                        if not _is_finite(x_value):
                            continue
                        plot_xs.append(float(x_value))
                        plot_ys.append(
                            float(y_value) if _is_finite(y_value) else float("nan")
                        )
                    if any(_is_finite(value) for value in values):
                        ax.plot(
                            plot_xs,
                            plot_ys,
                            label=phase_labels[phase],
                            color=phase_colors[phase],
                            marker="o",
                            linewidth=2.0,
                            markersize=3.5,
                        )
                    all_values.extend(values)
                _style_axis(ax, title, ylabel, percent=percent)
                if percent:
                    _set_percent_ylim(ax, all_values, min_pad=0.02, include=[0.0])
                _legend_below(ax, ncol=1)

            plot_phase_metric((7, 0), "share", "Sampled Position Mix", "Epoch share", percent=True)
            axes[7, 0].set_ylim(0.0, 1.0)
            plot_phase_metric((7, 1), "mean_exposure", "Mean Prior Exposures", "Exposure count")
            axes[7, 1].set_ylim(bottom=0.0)
            plot_phase_metric((7, 2), "soft_fraction", "Soft Target Share", "Samples with soft targets", percent=True)
            axes[7, 2].set_ylim(0.0, 1.0)
            plot_phase_metric((7, 3), "learning_progress", "Learning Progress by Phase", "Observed progress", percent=True)
            axes[7, 3].axhline(0.0, color=colors["muted"], linestyle=":", linewidth=1.0)

        finish_dashboard(
            fig,
            self.plot_path,
            'IL Training Progress',
            header={
                "model": model_line,
                "run": run_line,
                "cards": header_cards,
            },
        )

        print(f"Plot saved to: {self.plot_path}")

    def _log_il(self, iteration, train_losses=None, val_losses=None,
                train_metrics=None, val_metrics=None, lr=None, estimated_elo=None, **kwargs):
        row = [
            iteration,
            train_losses['total'],
            train_losses['policy'],
            train_losses['value'],
            train_losses.get('moves_left', ''),
            val_losses['total'] if val_losses else '',
            val_losses['policy'] if val_losses else '',
            val_losses['value'] if val_losses else '',
            val_losses.get('moves_left', '') if val_losses else '',
            lr if lr is not None else '',
            # NEW: Metrics
            train_metrics.get('policy_top1_acc', '') if train_metrics else '',
            train_metrics.get('policy_top3_acc', '') if train_metrics else '',
            train_metrics.get('policy_target_mass_top1', '') if train_metrics else '',
            train_metrics.get('policy_target_mass_top3', '') if train_metrics else '',
            train_metrics.get('policy_target_mass_top5', '') if train_metrics else '',
            train_metrics.get('policy_entropy', '') if train_metrics else '',
            train_metrics.get('policy_effective_moves', '') if train_metrics else '',
            train_metrics.get('policy_top1_prob', '') if train_metrics else '',
            train_metrics.get('policy_legal_entropy', '') if train_metrics else '',
            train_metrics.get('policy_legal_effective_moves', '') if train_metrics else '',
            train_metrics.get('policy_legal_top1_prob', '') if train_metrics else '',
            train_metrics.get('policy_legal_top1_margin', '') if train_metrics else '',
            train_metrics.get('policy_target_entropy', '') if train_metrics else '',
            train_metrics.get('policy_target_effective_moves', '') if train_metrics else '',
            train_metrics.get('policy_target_top1_mass', '') if train_metrics else '',
            train_metrics.get('policy_target_support_top1_prob', '') if train_metrics else '',
            train_metrics.get('policy_target_support_top1_margin', '') if train_metrics else '',
            train_metrics.get('value_mae', '') if train_metrics else '',
            train_metrics.get('value_mae_opening', '') if train_metrics else '',
            train_metrics.get('value_mae_middlegame', '') if train_metrics else '',
            train_metrics.get('value_mae_endgame', '') if train_metrics else '',
            train_metrics.get('value_wdl_acc', '') if train_metrics else '',
            train_metrics.get('value_wdl_ce', '') if train_metrics else '',
            train_metrics.get('value_wdl_ce_opening', '') if train_metrics else '',
            train_metrics.get('value_wdl_ce_middlegame', '') if train_metrics else '',
            train_metrics.get('value_wdl_ce_endgame', '') if train_metrics else '',
            train_metrics.get('value_std_ratio_opening', '') if train_metrics else '',
            train_metrics.get('value_std_ratio_middlegame', '') if train_metrics else '',
            train_metrics.get('value_std_ratio_endgame', '') if train_metrics else '',
            train_metrics.get('moves_left_loss_opening', '') if train_metrics else '',
            train_metrics.get('moves_left_loss_middlegame', '') if train_metrics else '',
            train_metrics.get('moves_left_loss_endgame', '') if train_metrics else '',
            train_metrics.get('moves_left_mae', '') if train_metrics else '',
            train_metrics.get('moves_left_mae_opening', '') if train_metrics else '',
            train_metrics.get('moves_left_mae_middlegame', '') if train_metrics else '',
            train_metrics.get('moves_left_mae_endgame', '') if train_metrics else '',
            val_metrics.get('policy_top1_acc', '') if val_metrics else '',
            val_metrics.get('policy_top3_acc', '') if val_metrics else '',
            val_metrics.get('policy_target_mass_top1', '') if val_metrics else '',
            val_metrics.get('policy_target_mass_top3', '') if val_metrics else '',
            val_metrics.get('policy_target_mass_top5', '') if val_metrics else '',
            val_metrics.get('policy_entropy', '') if val_metrics else '',
            val_metrics.get('policy_effective_moves', '') if val_metrics else '',
            val_metrics.get('policy_top1_prob', '') if val_metrics else '',
            val_metrics.get('policy_legal_entropy', '') if val_metrics else '',
            val_metrics.get('policy_legal_effective_moves', '') if val_metrics else '',
            val_metrics.get('policy_legal_top1_prob', '') if val_metrics else '',
            val_metrics.get('policy_legal_top1_margin', '') if val_metrics else '',
            val_metrics.get('policy_target_entropy', '') if val_metrics else '',
            val_metrics.get('policy_target_effective_moves', '') if val_metrics else '',
            val_metrics.get('policy_target_top1_mass', '') if val_metrics else '',
            val_metrics.get('policy_target_support_top1_prob', '') if val_metrics else '',
            val_metrics.get('policy_target_support_top1_margin', '') if val_metrics else '',
            val_metrics.get('value_mae', '') if val_metrics else '',
            val_metrics.get('value_mae_opening', '') if val_metrics else '',
            val_metrics.get('value_mae_middlegame', '') if val_metrics else '',
            val_metrics.get('value_mae_endgame', '') if val_metrics else '',
            val_metrics.get('value_wdl_acc', '') if val_metrics else '',
            val_metrics.get('value_wdl_ce', '') if val_metrics else '',
            val_metrics.get('value_wdl_ce_opening', '') if val_metrics else '',
            val_metrics.get('value_wdl_ce_middlegame', '') if val_metrics else '',
            val_metrics.get('value_wdl_ce_endgame', '') if val_metrics else '',
            val_metrics.get('value_std_ratio_opening', '') if val_metrics else '',
            val_metrics.get('value_std_ratio_middlegame', '') if val_metrics else '',
            val_metrics.get('value_std_ratio_endgame', '') if val_metrics else '',
            val_metrics.get('moves_left_loss_opening', '') if val_metrics else '',
            val_metrics.get('moves_left_loss_middlegame', '') if val_metrics else '',
            val_metrics.get('moves_left_loss_endgame', '') if val_metrics else '',
            val_metrics.get('moves_left_mae', '') if val_metrics else '',
            val_metrics.get('moves_left_mae_opening', '') if val_metrics else '',
            val_metrics.get('moves_left_mae_middlegame', '') if val_metrics else '',
            val_metrics.get('moves_left_mae_endgame', '') if val_metrics else '',
            train_metrics.get('soft_occurrence_avg', '') if train_metrics else '',
            train_metrics.get('soft_occurrence_max', '') if train_metrics else '',
            train_metrics.get('soft_sample_weight_avg', '') if train_metrics else '',
            train_metrics.get('soft_policy_mass_kept_avg', '') if train_metrics else '',
            train_metrics.get('soft_policy_mass_kept_min', '') if train_metrics else '',
            val_metrics.get('soft_occurrence_avg', '') if val_metrics else '',
            val_metrics.get('soft_occurrence_max', '') if val_metrics else '',
            val_metrics.get('soft_sample_weight_avg', '') if val_metrics else '',
            val_metrics.get('soft_policy_mass_kept_avg', '') if val_metrics else '',
            val_metrics.get('soft_policy_mass_kept_min', '') if val_metrics else '',
        ]

        # Elo estimation
        if estimated_elo is not None:
            try:
                row.append(int(round(float(estimated_elo))))
            except (TypeError, ValueError):
                row.append('')
                estimated_elo = None
        else:
            row.append('')
        row.extend([
            kwargs.get('estimated_elo_se', ''),
            kwargs.get('estimated_elo_ci95_low', ''),
            kwargs.get('estimated_elo_ci95_high', ''),
        ])

        row.extend([
            kwargs.get('estimated_elo_nn', ''),
            kwargs.get('estimated_elo_nn_se', ''),
            kwargs.get('estimated_elo_nn_ci95_low', ''),
            kwargs.get('estimated_elo_nn_ci95_high', ''),
            kwargs.get('estimated_elo_mcts', ''),
            kwargs.get('estimated_elo_mcts_se', ''),
            kwargs.get('estimated_elo_mcts_ci95_low', ''),
            kwargs.get('estimated_elo_mcts_ci95_high', ''),
            kwargs.get('estimated_elo_mcts_simulations', ''),
            kwargs.get('estimated_elo_mcts_by_simulations', ''),
            kwargs.get('estimated_elo_nn_label', ''),
            kwargs.get('estimated_elo_mcts_label', ''),
        ])

        def _metric_value(metrics, key):
            if not metrics:
                return None
            value = metrics.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            return None if value != value else value

        def _loss_value(losses, key):
            if not losses:
                return None
            value = losses.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            return None if value != value else value

        def _gap(val_value, train_value):
            if val_value is None or train_value is None:
                return ''
            return val_value - train_value

        current_val_loss = _loss_value(val_losses, 'total')
        current_val_top1 = _metric_value(val_metrics, 'policy_top1_acc')
        current_val_mae = _metric_value(val_metrics, 'value_mae')
        if current_val_loss is not None:
            best_val_loss_so_far = min(self.val_losses + [current_val_loss]) if self.val_losses else current_val_loss
        else:
            best_val_loss_so_far = min(self.val_losses) if self.val_losses else ''
        if current_val_top1 is not None:
            best_val_top1_so_far = max(self.val_policy_top1 + [current_val_top1]) if self.val_policy_top1 else current_val_top1
        else:
            best_val_top1_so_far = max(self.val_policy_top1) if self.val_policy_top1 else ''
        if current_val_mae is not None:
            best_val_mae_so_far = min(self.val_value_mae + [current_val_mae]) if self.val_value_mae else current_val_mae
        else:
            best_val_mae_so_far = min(self.val_value_mae) if self.val_value_mae else ''

        row.extend([
            _gap(_loss_value(val_losses, 'total'), _loss_value(train_losses, 'total')),
            _gap(_metric_value(val_metrics, 'policy_top1_acc'), _metric_value(train_metrics, 'policy_top1_acc')),
            _gap(_metric_value(val_metrics, 'policy_top3_acc'), _metric_value(train_metrics, 'policy_top3_acc')),
            _gap(_metric_value(val_metrics, 'value_mae'), _metric_value(train_metrics, 'value_mae')),
            _gap(_metric_value(val_metrics, 'value_wdl_acc'), _metric_value(train_metrics, 'value_wdl_acc')),
            best_val_loss_so_far,
            best_val_top1_so_far,
            best_val_mae_so_far,
        ])
        row.extend([
            train_metrics.get(key, '') if train_metrics else ''
            for key in IL_GRADIENT_METRIC_KEYS
        ])
        row.extend([
            train_metrics.get(column, '') if train_metrics else ''
            for column in IL_SAMPLER_PROGRESS_COLUMNS
        ])
        row.extend([
            train_metrics.get(column, '') if train_metrics else ''
            for column in IL_PHASE_METRIC_COLUMNS
        ])

        # Store for plotting
        self.iterations.append(iteration)
        self.train_losses.append(train_losses['total'])
        self.train_policy_losses.append(train_losses['policy'])
        self.train_value_losses.append(train_losses['value'])
        self.train_moves_left_losses.append(train_losses.get('moves_left'))
        self._ensure_il_gradient_storage()
        for key in IL_GRADIENT_METRIC_KEYS:
            getattr(self, f'train_{key}').append(
                train_metrics.get(key) if train_metrics else None
            )
        for column in IL_SAMPLER_PROGRESS_COLUMNS:
            getattr(self, column).append(
                train_metrics.get(column) if train_metrics else None
            )
        for column in IL_PHASE_METRIC_COLUMNS:
            getattr(self, column).append(
                train_metrics.get(column) if train_metrics else None
            )

        if train_metrics:
            self.train_policy_top1.append(train_metrics.get('policy_top1_acc'))
            self.train_policy_top3.append(train_metrics.get('policy_top3_acc'))
            self.train_policy_target_mass_top1.append(train_metrics.get('policy_target_mass_top1'))
            self.train_policy_target_mass_top3.append(train_metrics.get('policy_target_mass_top3'))
            self.train_policy_target_mass_top5.append(train_metrics.get('policy_target_mass_top5'))
            self.train_policy_entropy.append(train_metrics.get('policy_entropy'))
            self.train_policy_effective_moves.append(train_metrics.get('policy_effective_moves'))
            self.train_policy_top1_prob.append(train_metrics.get('policy_top1_prob'))
            self.train_policy_legal_entropy.append(train_metrics.get('policy_legal_entropy'))
            self.train_policy_legal_effective_moves.append(train_metrics.get('policy_legal_effective_moves'))
            self.train_policy_legal_top1_prob.append(train_metrics.get('policy_legal_top1_prob'))
            self.train_policy_legal_top1_margin.append(train_metrics.get('policy_legal_top1_margin'))
            self.train_policy_target_entropy.append(train_metrics.get('policy_target_entropy'))
            self.train_policy_target_effective_moves.append(train_metrics.get('policy_target_effective_moves'))
            self.train_policy_target_top1_mass.append(train_metrics.get('policy_target_top1_mass'))
            self.train_policy_target_support_top1_prob.append(train_metrics.get('policy_target_support_top1_prob'))
            self.train_policy_target_support_top1_margin.append(train_metrics.get('policy_target_support_top1_margin'))
            self.train_value_mae.append(train_metrics.get('value_mae'))
            self.train_value_mae_opening.append(train_metrics.get('value_mae_opening'))
            self.train_value_mae_middlegame.append(train_metrics.get('value_mae_middlegame'))
            self.train_value_mae_endgame.append(train_metrics.get('value_mae_endgame'))
            self.train_value_wdl_acc.append(train_metrics.get('value_wdl_acc'))
            self.train_value_wdl_ce.append(train_metrics.get('value_wdl_ce'))
            self.train_value_wdl_ce_opening.append(train_metrics.get('value_wdl_ce_opening'))
            self.train_value_wdl_ce_middlegame.append(train_metrics.get('value_wdl_ce_middlegame'))
            self.train_value_wdl_ce_endgame.append(train_metrics.get('value_wdl_ce_endgame'))
            self.train_value_std_ratio_opening.append(train_metrics.get('value_std_ratio_opening'))
            self.train_value_std_ratio_middlegame.append(train_metrics.get('value_std_ratio_middlegame'))
            self.train_value_std_ratio_endgame.append(train_metrics.get('value_std_ratio_endgame'))
            self.train_moves_left_loss_opening.append(train_metrics.get('moves_left_loss_opening'))
            self.train_moves_left_loss_middlegame.append(train_metrics.get('moves_left_loss_middlegame'))
            self.train_moves_left_loss_endgame.append(train_metrics.get('moves_left_loss_endgame'))
            self.train_moves_left_mae.append(train_metrics.get('moves_left_mae'))
            self.train_moves_left_mae_opening.append(train_metrics.get('moves_left_mae_opening'))
            self.train_moves_left_mae_middlegame.append(train_metrics.get('moves_left_mae_middlegame'))
            self.train_moves_left_mae_endgame.append(train_metrics.get('moves_left_mae_endgame'))
            self.train_soft_occurrence_avg.append(train_metrics.get('soft_occurrence_avg'))
            self.train_soft_occurrence_max.append(train_metrics.get('soft_occurrence_max'))
            self.train_soft_sample_weight_avg.append(train_metrics.get('soft_sample_weight_avg'))
            self.train_soft_policy_mass_kept_avg.append(train_metrics.get('soft_policy_mass_kept_avg'))
            self.train_soft_policy_mass_kept_min.append(train_metrics.get('soft_policy_mass_kept_min'))
        else:
            self.train_policy_top1.append(None)
            self.train_policy_top3.append(None)
            self.train_policy_target_mass_top1.append(None)
            self.train_policy_target_mass_top3.append(None)
            self.train_policy_target_mass_top5.append(None)
            self.train_policy_entropy.append(None)
            self.train_policy_effective_moves.append(None)
            self.train_policy_top1_prob.append(None)
            self.train_policy_legal_entropy.append(None)
            self.train_policy_legal_effective_moves.append(None)
            self.train_policy_legal_top1_prob.append(None)
            self.train_policy_legal_top1_margin.append(None)
            self.train_policy_target_entropy.append(None)
            self.train_policy_target_effective_moves.append(None)
            self.train_policy_target_top1_mass.append(None)
            self.train_policy_target_support_top1_prob.append(None)
            self.train_policy_target_support_top1_margin.append(None)
            self.train_value_mae.append(None)
            self.train_value_mae_opening.append(None)
            self.train_value_mae_middlegame.append(None)
            self.train_value_mae_endgame.append(None)
            self.train_value_wdl_acc.append(None)
            self.train_value_wdl_ce.append(None)
            self.train_value_wdl_ce_opening.append(None)
            self.train_value_wdl_ce_middlegame.append(None)
            self.train_value_wdl_ce_endgame.append(None)
            self.train_value_std_ratio_opening.append(None)
            self.train_value_std_ratio_middlegame.append(None)
            self.train_value_std_ratio_endgame.append(None)
            self.train_moves_left_loss_opening.append(None)
            self.train_moves_left_loss_middlegame.append(None)
            self.train_moves_left_loss_endgame.append(None)
            self.train_moves_left_mae.append(None)
            self.train_moves_left_mae_opening.append(None)
            self.train_moves_left_mae_middlegame.append(None)
            self.train_moves_left_mae_endgame.append(None)
            self.train_soft_occurrence_avg.append(None)
            self.train_soft_occurrence_max.append(None)
            self.train_soft_sample_weight_avg.append(None)
            self.train_soft_policy_mass_kept_avg.append(None)
            self.train_soft_policy_mass_kept_min.append(None)

        if val_losses is not None:
            self.val_iterations.append(iteration)
            self.val_losses.append(val_losses['total'])
            self.val_policy_losses.append(val_losses['policy'])
            self.val_value_losses.append(val_losses['value'])
            self.val_moves_left_losses.append(val_losses.get('moves_left'))

        if val_metrics and val_losses is not None:
            self.val_policy_top1.append(val_metrics.get('policy_top1_acc'))
            self.val_policy_top3.append(val_metrics.get('policy_top3_acc'))
            self.val_policy_target_mass_top1.append(val_metrics.get('policy_target_mass_top1'))
            self.val_policy_target_mass_top3.append(val_metrics.get('policy_target_mass_top3'))
            self.val_policy_target_mass_top5.append(val_metrics.get('policy_target_mass_top5'))
            self.val_policy_entropy.append(val_metrics.get('policy_entropy'))
            self.val_policy_effective_moves.append(val_metrics.get('policy_effective_moves'))
            self.val_policy_top1_prob.append(val_metrics.get('policy_top1_prob'))
            self.val_policy_legal_entropy.append(val_metrics.get('policy_legal_entropy'))
            self.val_policy_legal_effective_moves.append(val_metrics.get('policy_legal_effective_moves'))
            self.val_policy_legal_top1_prob.append(val_metrics.get('policy_legal_top1_prob'))
            self.val_policy_legal_top1_margin.append(val_metrics.get('policy_legal_top1_margin'))
            self.val_policy_target_entropy.append(val_metrics.get('policy_target_entropy'))
            self.val_policy_target_effective_moves.append(val_metrics.get('policy_target_effective_moves'))
            self.val_policy_target_top1_mass.append(val_metrics.get('policy_target_top1_mass'))
            self.val_policy_target_support_top1_prob.append(val_metrics.get('policy_target_support_top1_prob'))
            self.val_policy_target_support_top1_margin.append(val_metrics.get('policy_target_support_top1_margin'))
            self.val_value_mae.append(val_metrics.get('value_mae'))
            self.val_value_mae_opening.append(val_metrics.get('value_mae_opening'))
            self.val_value_mae_middlegame.append(val_metrics.get('value_mae_middlegame'))
            self.val_value_mae_endgame.append(val_metrics.get('value_mae_endgame'))
            self.val_value_wdl_acc.append(val_metrics.get('value_wdl_acc'))
            self.val_value_wdl_ce.append(val_metrics.get('value_wdl_ce'))
            self.val_value_wdl_ce_opening.append(val_metrics.get('value_wdl_ce_opening'))
            self.val_value_wdl_ce_middlegame.append(val_metrics.get('value_wdl_ce_middlegame'))
            self.val_value_wdl_ce_endgame.append(val_metrics.get('value_wdl_ce_endgame'))
            self.val_value_std_ratio_opening.append(val_metrics.get('value_std_ratio_opening'))
            self.val_value_std_ratio_middlegame.append(val_metrics.get('value_std_ratio_middlegame'))
            self.val_value_std_ratio_endgame.append(val_metrics.get('value_std_ratio_endgame'))
            self.val_moves_left_loss_opening.append(val_metrics.get('moves_left_loss_opening'))
            self.val_moves_left_loss_middlegame.append(val_metrics.get('moves_left_loss_middlegame'))
            self.val_moves_left_loss_endgame.append(val_metrics.get('moves_left_loss_endgame'))
            self.val_moves_left_mae.append(val_metrics.get('moves_left_mae'))
            self.val_moves_left_mae_opening.append(val_metrics.get('moves_left_mae_opening'))
            self.val_moves_left_mae_middlegame.append(val_metrics.get('moves_left_mae_middlegame'))
            self.val_moves_left_mae_endgame.append(val_metrics.get('moves_left_mae_endgame'))
            self.val_soft_occurrence_avg.append(val_metrics.get('soft_occurrence_avg'))
            self.val_soft_occurrence_max.append(val_metrics.get('soft_occurrence_max'))
            self.val_soft_sample_weight_avg.append(val_metrics.get('soft_sample_weight_avg'))
            self.val_soft_policy_mass_kept_avg.append(val_metrics.get('soft_policy_mass_kept_avg'))
            self.val_soft_policy_mass_kept_min.append(val_metrics.get('soft_policy_mass_kept_min'))
        elif val_losses is not None:
            excluded = {
                'val_iterations',
                'val_losses',
                'val_policy_losses',
                'val_value_losses',
                'val_moves_left_losses',
            }
            for attr, values in vars(self).items():
                if attr.startswith('val_') and attr not in excluded and isinstance(values, list):
                    values.append(None)

        # Elo estimation storage
        if estimated_elo is not None:
            # CSV already contains this value in the current row.
            self.record_estimated_elo(
                iteration, estimated_elo, update_csv=False,
                std_error=kwargs.get('estimated_elo_se'),
                ci95=(kwargs.get('estimated_elo_ci95_low'), kwargs.get('estimated_elo_ci95_high')),
            )
        with open(self.csv_path, 'a', newline='') as handle:
            csv.writer(handle).writerow(row)
