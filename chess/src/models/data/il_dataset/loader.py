"""DataLoader adapter for the durable v10 curated dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


class _ILChessDataset:
    """Attach stable pool-row IDs to the shared compact-board decoder."""

    def __init__(self, dataset, dataset_id):
        self._dataset = dataset
        self.dataset_id = str(dataset_id)
        self.epoch_sample_count = getattr(dataset, "epoch_sample_count", len(dataset))

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        sample = self._dataset[index]
        sample["sample_id"] = self._sample_id(index)
        return sample

    def __getitems__(self, indices):
        samples = self._dataset.__getitems__(indices)
        for index, sample in zip(indices, samples):
            sample["sample_id"] = self._sample_id(index)
        return samples

    def _sample_id(self, index):
        if self._dataset.return_numpy:
            return np.int64(index)
        return torch.tensor(int(index), dtype=torch.int64)

    def __getattr__(self, name):
        dataset = self.__dict__.get("_dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)


def _npy_array(path, label):
    if not path:
            raise ValueError(f"The IL curation manifest is missing {label}.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"The IL {label} file is missing: {path}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _format_count(value):
    if value is None:
        return "not recorded"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError, OverflowError):
        return "not recorded"


def _format_fraction(value):
    if value is None:
        return "not recorded"
    try:
        return f"{100.0 * float(value):.2f}%"
    except (TypeError, ValueError, OverflowError):
        return "not recorded"


def _print_table(title, headers, rows, *, right_align=()):
    rows = [[str(value) for value in row] for row in rows]
    widths = [
        max(len(str(header)), *(len(row[column]) for row in rows))
        for column, header in enumerate(headers)
    ]

    def border():
        return "+-" + "-+-".join("-" * width for width in widths) + "-+"

    def render(row, header=False):
        cells = []
        for column, value in enumerate(row):
            if column in right_align and not header:
                cells.append(value.rjust(widths[column]))
            else:
                cells.append(value.ljust(widths[column]))
        return "| " + " | ".join(cells) + " |"

    lines = [border(), render(headers, header=True), border()]
    lines.extend(render(row) for row in rows)
    lines.append(border())
    print(f"\n{title}")
    print("\n".join(lines))


def _print_curation_summary(
    curated,
    metadata,
    train_count,
    val_count,
    train_sampler,
    requested_epoch_positions,
    dropped_for_alignment,
):
    """Report only counters actually present in this cache or current loader."""
    stats = curated.get("stats") if isinstance(curated.get("stats"), dict) else {}
    settings = curated.get("settings") if isinstance(curated.get("settings"), dict) else {}
    train_pool = stats.get("train_pool") if isinstance(stats.get("train_pool"), dict) else {}
    val_pool = stats.get("validation_pool") if isinstance(stats.get("validation_pool"), dict) else {}
    train_target = stats.get("train_pool_requested", settings.get("candidate_pool_target"))
    val_target = settings.get("validation_positions")
    train_attainment = stats.get("train_pool_target_attainment")
    if train_attainment is None and train_target not in (None, 0):
        train_attainment = train_count / float(train_target)
    val_attainment = stats.get("validation_pool_target_attainment")

    eligible_train = stats.get("train_positions")
    eligible_val = stats.get("validation_positions_before_overlap_filter")
    raw_train = stats.get("raw_train_positions")
    raw_val = stats.get("raw_validation_positions")
    raw_split_total = (
        int(raw_train) + int(raw_val)
        if raw_train is not None and raw_val is not None
        else None
    )
    eligible_total = (
        int(eligible_train) + int(eligible_val)
        if eligible_train is not None and eligible_val is not None
        else None
    )
    raw_train_count = int(raw_train) if raw_train is not None else None
    raw_val_count = int(raw_val) if raw_val is not None else None
    raw_total = raw_split_total
    if raw_total is None:
        raw_total = stats.get("raw_positions", metadata.get("total_positions"))

    def kept_fraction(current, previous):
        if current is None or previous in (None, 0):
            return None
        return int(current) / float(previous)

    train_keep = (
        int(train_count) / float(eligible_train)
        if eligible_train not in (None, 0) else None
    )
    val_keep = (
        int(val_count) / float(eligible_val)
        if eligible_val not in (None, 0) else None
    )
    total_keep = (
        (int(train_count) + int(val_count)) / float(eligible_total)
        if eligible_total not in (None, 0) else None
    )
    eligible_keep_train = kept_fraction(eligible_train, raw_train_count)
    eligible_keep_val = kept_fraction(eligible_val, raw_val_count)
    eligible_keep_total = kept_fraction(eligible_total, raw_total)
    epoch_total = len(train_sampler) + int(val_count)
    pool_total = int(train_count) + int(val_count)
    epoch_keep_train = kept_fraction(len(train_sampler), train_count)
    epoch_keep_val = kept_fraction(val_count, val_count)
    epoch_keep_total = kept_fraction(epoch_total, pool_total)
    selection_rows = [
        (
            "Raw positions before game dedup",
            _format_count(raw_train_count),
            _format_count(raw_val_count),
            _format_count(raw_total),
            "—",
        ),
        (
            "Eligible positions after game dedup",
            _format_count(eligible_train),
            _format_count(eligible_val),
            _format_count(eligible_total),
            f"{_format_fraction(eligible_keep_train)} / "
            f"{_format_fraction(eligible_keep_val)} / "
            f"{_format_fraction(eligible_keep_total)}",
        ),
        (
            "Final candidate pools",
            _format_count(train_count),
            _format_count(val_count),
            _format_count(int(train_count) + int(val_count)),
            f"{_format_fraction(train_keep)} / {_format_fraction(val_keep)} / {_format_fraction(total_keep)}",
        ),
        (
            "Epoch draw / fixed validation",
            _format_count(len(train_sampler)),
            _format_count(val_count),
            _format_count(epoch_total),
            f"{_format_fraction(epoch_keep_train)} / {_format_fraction(epoch_keep_val)} / {_format_fraction(epoch_keep_total)}",
        ),
    ]
    _print_table(
        f"IL selection | {curated.get('dataset_id', 'unknown dataset')}",
        ("Stage", "Train", "Validation", "Total", "Kept T / V / all"),
        selection_rows,
        right_align=(1, 2, 3, 4),
    )
    print(
        "Kept percentages are train / validation / combined. Eligible counts follow game dedup; "
        "pool counts follow candidate selection; epoch draw is chosen at each epoch start, "
        "while validation uses its fixed full pool."
    )
    print(
        f"Targets: train={_format_count(train_target)} "
        f"({_format_fraction(train_attainment)} attained), validation cap={_format_count(val_target)} "
        f"({_format_fraction(val_attainment)} attained). Train draw requested="
        f"{_format_count(requested_epoch_positions)}; batch-alignment drop="
        f"{_format_count(dropped_for_alignment)}."
    )

    def counter_value(value):
        return "not recorded in this cache" if value is None else _format_count(value)

    soft_prepass = stats.get("soft_support_prepass")
    soft_prepass = soft_prepass if isinstance(soft_prepass, dict) else {}
    counter_rows = [
        ("Extracted games", counter_value(stats.get("raw_games")), "Games written to observation data."),
        ("Games skipped during extraction", counter_value(stats.get("games_skipped_during_extraction")), "Extraction skips; separate from later game exclusions."),
        ("Skipped games missing result", counter_value(stats.get("games_skipped_missing_result")), "Subset of extraction skips."),
        ("Duplicate trajectory games excluded", counter_value(stats.get("duplicate_trajectory_games_excluded")), "Game count; not comparable to position rows."),
        ("Included train / validation games", f"{counter_value(stats.get('train_games'))} / {counter_value(stats.get('validation_games'))}", "Game counts after split and duplicate exclusion."),
        ("Validation overlap candidate rejections", counter_value(val_pool.get("overlap_candidates_dropped")), "Candidate rejection events; may repeat across passes, so no percentage."),
        ("Soft support prepass", counter_value(soft_prepass.get("sampled_rows")), f"Sampled rows; {counter_value(soft_prepass.get('eligible_soft_positions'))} eligible soft positions seen, {counter_value(soft_prepass.get('reserve_rows'))} reserve rows."),
    ]
    _print_table(
        "Curation counters | different units or probe denominators",
        ("Counter", "Value", "Interpretation"),
        counter_rows,
        right_align=(1,),
    )

    candidate_passes = stats.get("candidate_passes")
    if isinstance(candidate_passes, dict) and any(
        isinstance(candidate_passes.get(split), (list, tuple))
        for split in ("train", "val")
    ):
        pass_rows = []
        pass_keys = (
            ("raw", "Raw candidate rows"),
            ("overlap_dropped", "Overlap rejected"),
            ("history_duplicates", "Repeated history removed"),
            ("prior_excluded", "Prior history excluded"),
            ("ranking_dropped", "Beyond target rank"),
            ("added", "Rows added to pool"),
        )
        for split, label in (("train", "Train"), ("val", "Validation")):
            passes = candidate_passes.get(split)
            if not isinstance(passes, (list, tuple)):
                continue
            for record in passes:
                if not isinstance(record, dict):
                    continue
                pass_rows.append((
                    label,
                    str(record.get("stage", "pass")),
                    *(_format_count(record.get(key)) for key, _ in pass_keys),
                ))
        if pass_rows:
            _print_table(
                "Candidate shortlist passes | per-pass counts",
                ("Split", "Stage", *(label for _, label in pass_keys)),
                pass_rows,
                right_align=tuple(range(2, 2 + len(pass_keys))),
            )
    else:
        print("\nCandidate shortlist pass counts: not recorded in this cache.")

    phase_names = (
        ("Opening-like (22+ pieces)", 0),
        ("Middlegame-like (12–21 pieces)", 1),
        ("Endgame-like (<12 pieces)", 2),
    )
    phase_counts = getattr(train_sampler, "_bucket_counts", ())
    phase_total = int(np.asarray(phase_counts, dtype=np.int64).sum())
    phase_rows = [
        (
            name,
            _format_count(phase_counts[index] if index < len(phase_counts) else 0),
            _format_fraction(
                int(phase_counts[index]) / float(phase_total) if phase_total else None
            ),
        )
        for name, index in phase_names
    ]
    _print_table(
        "Train-pool phases estimated from piece count",
        ("Phase proxy", "Pool rows", "Share of train pool"),
        phase_rows,
        right_align=(1, 2),
    )

    def metric_value(pool, key, *, fraction=False):
        value = pool.get(key)
        if fraction:
            return _format_fraction(value)
        return _format_count(value) if isinstance(value, (int, np.integer)) else (
            f"{float(value):.5f}" if isinstance(value, (float, np.floating)) else "not recorded"
        )

    def wdl_value(pool):
        values = pool.get("candidate_wdl_distribution_win_draw_loss")
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            return "not recorded"
        try:
            return "/".join(f"{100.0 * float(value):.1f}%" for value in values)
        except (TypeError, ValueError, OverflowError):
            return "not recorded"

    train_eligible_early = stats.get("train_first_20_plies")
    val_eligible_early = stats.get("validation_first_20_plies")
    train_pool_early = train_pool.get("first_20_plies")
    val_pool_early = val_pool.get("first_20_plies")

    def early_count(value):
        if isinstance(value, dict):
            value = value.get("rows", value.get("count"))
        return value

    def early_value(value, denominator):
        value = early_count(value)
        if value is None:
            return "not recorded in this cache"
        if denominator is None:
            return f"{_format_count(value)} (denominator not recorded)"
        denominator = int(denominator)
        if denominator <= 0:
            return f"{_format_count(value)} / {_format_count(denominator)} (share n/a)"
        return f"{_format_count(value)} / {_format_count(denominator)} ({_format_fraction(int(value) / float(max(1, denominator)))})"

    quality_rows = [
        ("Unique policy positions", metric_value(train_pool, "unique_policy_positions"), metric_value(val_pool, "unique_policy_positions")),
        ("Unique value contexts", metric_value(train_pool, "unique_value_contexts"), metric_value(val_pool, "unique_value_contexts")),
        ("Policy rows with multiple moves", metric_value(train_pool, "policy_multi_move_fraction", fraction=True), metric_value(val_pool, "policy_multi_move_fraction", fraction=True)),
        ("Mean policy entropy", metric_value(train_pool, "policy_entropy_mean"), metric_value(val_pool, "policy_entropy_mean")),
        ("Mean policy mass retained", metric_value(train_pool, "policy_mass_kept_mean", fraction=True), metric_value(val_pool, "policy_mass_kept_mean", fraction=True)),
        ("Soft-target rows (positive score)", metric_value(train_pool, "soft_score_positive_fraction", fraction=True), metric_value(val_pool, "soft_score_positive_fraction", fraction=True)),
        ("High soft-score rows", metric_value(train_pool, "soft_score_high_fraction", fraction=True), metric_value(val_pool, "soft_score_high_fraction", fraction=True)),
        ("Mean soft score", metric_value(train_pool, "soft_score_mean"), metric_value(val_pool, "soft_score_mean")),
        ("Candidate W/D/L target mix", wdl_value(train_pool), wdl_value(val_pool)),
        ("Eligible rows in first 20 recorded plies", early_value(train_eligible_early, eligible_train), early_value(val_eligible_early, eligible_val)),
        ("Pool rows in first 20 recorded plies", early_value(train_pool_early, train_count), early_value(val_pool_early, val_count)),
    ]
    _print_table(
        "Curated pool quality statistics",
        ("Measure", "Train pool", "Validation pool"),
        quality_rows,
    )


def _dataset_view(
    split,
    curated,
    metadata,
    config,
    *,
    game_lengths,
    game_length_shared_storage,
    is_validation,
):
    from src.models.data.nested_cnn_v10.encoder import resolve_repetition_plane_mode
    from src.models.data.se_cnn_v9.encoder import ENCODER_ID as V9_ENCODER_ID
    from src.models.data.se_cnn_v9.dataset import (
        BinaryChessDataset,
        _load_soft_target_arrays,
    )

    indices_path = split.get("indices")
    indices = _npy_array(indices_path, "validation indices" if is_validation else "train indices")
    targets = split.get("targets", {}) or {}
    if not isinstance(targets, dict):
        raise TypeError("The IL curation manifest targets must map names to .npy files.")
    target_paths = {str(name): str(path) for name, path in targets.items()}
    soft_targets = _load_soft_target_arrays(target_paths, len(indices))
    if soft_targets is None:
        raise ValueError(
            "The IL curation manifest has incomplete or misaligned soft-target arrays "
            f"for {'validation' if is_validation else 'train'}."
        )
    hardware_config = config.get("hardware", {}) or {}
    model_config = config.get("model", {}) or {}
    il_config = config.get("imitation_learning", {}) or {}
    history_positions = int(model_config.get("history_positions", 0))
    input_encoder_id = str(model_config.get("input_encoder_id", V9_ENCODER_ID))
    if input_encoder_id not in {V9_ENCODER_ID, "planes_history_v2"}:
        raise ValueError(f"The shared IL dataset cannot serve encoder {input_encoder_id!r}.")

    split_count = len(indices)
    selection_stages = [{"stage": "curated_train_pool", "total": split_count}]
    if is_validation:
        selection_stages = [{"stage": "fixed_validation", "total": split_count}]
    filter_stats = {
        "selection_stages": selection_stages,
        "binary_positions": int(metadata.get("total_positions", 0)),
        "epoch_sample_count": split_count,
        "dataset_id": str(curated["dataset_id"]),
    }
    base_dataset = BinaryChessDataset(
        metadata["binary_file"],
        indices,
        position_size=52,
        history_positions=history_positions,
        game_length_by_id=game_lengths,
        game_length_shared_storage=game_length_shared_storage,
        index_cache_path=indices_path,
        use_index_mmap=True,
        soft_targets=soft_targets,
        soft_target_paths=target_paths,
        board_dtype=hardware_config.get("dataloader_board_dtype", "float32"),
        return_numpy=bool(hardware_config.get("dataloader_return_numpy", True)),
        filter_stats=filter_stats,
        input_encoder_id=input_encoder_id,
        repetition_plane_mode=resolve_repetition_plane_mode(model_config=model_config),
        repetition_sidecar_file=(
            metadata["repetition_sidecar_file"]
            if input_encoder_id == "planes_history_v2"
            and resolve_repetition_plane_mode(model_config=model_config) == "exact"
            else None
        ),
        share_board_batches=int(
            il_config.get("dataloader_num_workers", hardware_config.get("num_workers", 0)) or 0
        ) > 0,
        include_reply_targets=not is_validation,
        include_value_occurrence_count=False,
    )
    base_dataset.filter_stats["final_count"] = split_count
    return _ILChessDataset(base_dataset, curated["dataset_id"])


def create_il_dataloaders(curated, metadata, config):
    """Load immutable arrays by mmap and build model-specific data streams."""
    from src.training.il.adaptive_sampling import AdaptiveEpochSampler
    from src.models.data.se_cnn_v9.dataset import (
        _share_game_length_lookup,
        il_collate_fn,
        il_worker_init_fn,
    )

    if int(metadata.get("position_size", 52)) != 52:
        raise ValueError("The shared IL dataset must use the 52-byte position record.")

    data_config = config.get("data", {}) or {}
    dataset_config = dict(
        data_config.get("il_dataset", {}) or {}
    )
    dataset_config.update(data_config.get("v10_dataset", {}) or {})
    train_split = curated.get("train") or {}
    val_split = curated.get("val") or {}
    game_lengths = _npy_array(curated.get("game_lengths"), "game-length lookup")
    # The compact reader's shared worker lookup uses uint16 and the legacy
    # reader has always capped this auxiliary length target at that width.
    game_lengths = np.minimum(game_lengths, np.iinfo(np.uint16).max).astype(
        np.uint16,
        copy=True,
    )
    game_lengths, game_length_shared_storage = _share_game_length_lookup(game_lengths)
    train_dataset = _dataset_view(
        train_split,
        curated,
        metadata,
        config,
        game_lengths=game_lengths,
        game_length_shared_storage=game_length_shared_storage,
        is_validation=False,
    )
    val_dataset = _dataset_view(
        val_split,
        curated,
        metadata,
        config,
        game_lengths=game_lengths,
        game_length_shared_storage=game_length_shared_storage,
        is_validation=True,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError(
            "The shared IL dataset requires non-empty train and validation splits."
        )

    sampler_feature_path = train_split.get("sampler_features", curated.get("sampler_features"))
    sampler_features = _npy_array(sampler_feature_path, "sampler features")
    if len(sampler_features) != len(train_dataset):
        raise ValueError(
            "The IL train sampler features do not align with the candidate pool: "
            f"features={len(sampler_features)}, train={len(train_dataset)}."
        )
    il_config = config.get("imitation_learning", {}) or {}
    hardware_config = config.get("hardware", {}) or {}
    configured_train_batch = max(1, int(il_config.get("batch_size", 1)))
    configured_val_batch = int(il_config.get("eval_batch_size", 0) or 0)
    if configured_val_batch <= 0:
        multiplier = float(il_config.get("eval_batch_size_multiplier", 1.0) or 1.0)
        configured_val_batch = max(1, int(round(configured_train_batch * max(1.0, multiplier))))
    val_batch_size = min(configured_val_batch, len(val_dataset))

    requested_epoch_positions = max(
        1, int(dataset_config.get("epoch_positions", 17_000_000))
    )
    available_epoch_positions = min(requested_epoch_positions, len(train_dataset))
    train_batch_size = min(configured_train_batch, available_epoch_positions)
    allow_partial_epoch_batch = bool(
        dataset_config.get("allow_partial_epoch_batch", False)
    )
    epoch_positions = available_epoch_positions
    if not allow_partial_epoch_batch and epoch_positions > train_batch_size:
        epoch_positions -= epoch_positions % train_batch_size

    train_sampler = AdaptiveEpochSampler(
        sampler_features,
        epoch_positions,
        dataset_id=curated["dataset_id"],
        seed=int(config.get("seed", 0)),
        locality_batch_size=train_batch_size,
    )
    train_dataset.epoch_sample_count = len(train_sampler)
    train_dataset.filter_stats["epoch_sample_count"] = len(train_sampler)
    train_dataset.filter_stats["requested_epoch_count"] = requested_epoch_positions
    train_dataset.filter_stats["dropped_for_batch_alignment"] = (
        available_epoch_positions - len(train_sampler)
    )
    drop_last_train_batch = not allow_partial_epoch_batch

    train_workers = max(0, int(il_config.get("dataloader_num_workers", hardware_config.get("num_workers", 0)) or 0))
    val_workers = max(0, int(hardware_config.get("val_num_workers", min(train_workers, 2)) or 0))
    prefetch = max(1, int(hardware_config.get("train_prefetch_factor", hardware_config.get("prefetch_factor", 1)) or 1))
    val_prefetch = max(1, int(hardware_config.get("val_prefetch_factor", hardware_config.get("prefetch_factor", 1)) or 1))
    loader_seed = int(config.get("seed", 0)) & ((1 << 63) - 1)
    train_generator = torch.Generator()
    train_generator.manual_seed((loader_seed + 0x13579BDF) & ((1 << 63) - 1))
    val_generator = torch.Generator()
    val_generator.manual_seed((loader_seed + 0x2468ACE0) & ((1 << 63) - 1))

    _print_curation_summary(
        curated,
        metadata,
        len(train_dataset),
        len(val_dataset),
        train_sampler,
        requested_epoch_positions,
        available_epoch_positions - len(train_sampler),
    )
    print(
        "Shared IL loaders: "
        f"batch={train_batch_size}/{val_batch_size}, train_workers={train_workers}, "
        f"validation_workers={val_workers}, train draw prepared at epoch start"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        drop_last=drop_last_train_batch,
        sampler=train_sampler,
        num_workers=train_workers,
        pin_memory=bool(hardware_config.get("pin_memory", True)),
        persistent_workers=bool(hardware_config.get("persistent_workers", True)) and train_workers > 0,
        prefetch_factor=prefetch if train_workers > 0 else None,
        in_order=True,
        generator=train_generator,
        collate_fn=il_collate_fn,
        worker_init_fn=il_worker_init_fn if train_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        drop_last=False,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=bool(hardware_config.get("val_pin_memory", hardware_config.get("pin_memory", True))),
        persistent_workers=bool(hardware_config.get("val_persistent_workers", False)) and val_workers > 0,
        prefetch_factor=val_prefetch if val_workers > 0 else None,
        in_order=True,
        generator=val_generator,
        collate_fn=il_collate_fn,
        worker_init_fn=il_worker_init_fn if val_workers > 0 else None,
    )
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError(
            "The shared IL dataset is too small for a complete train or validation batch."
        )
    return train_loader, val_loader
