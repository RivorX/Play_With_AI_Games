"""Shared model presentation helpers for train/eval scripts."""

from __future__ import annotations

from src.models.catalog import print_model_table, sort_entries_by_folder_and_elo


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_int(value):
    if value is None:
        return "n/a"
    return f"{int(value):,}"


def _fmt_percent(value):
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def _fmt_loss(value):
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def _fmt_params(value):
    if value is None:
        return "n/a"
    value = int(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def _count_params(module, trainable_only=False):
    if module is None:
        return 0
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def _format_box_table(title, headers, rows, right_align=None):
    if not headers:
        return []

    right_align = set(right_align or [])
    header_cells = [str(cell) for cell in headers]
    col_count = len(header_cells)
    normalized_rows = []

    for row in rows:
        cells = [str(cell) for cell in row]
        if len(cells) < col_count:
            cells.extend([""] * (col_count - len(cells)))
        elif len(cells) > col_count:
            cells = cells[:col_count]
        normalized_rows.append(cells)

    col_widths = [len(cell) for cell in header_cells]
    for row in normalized_rows:
        for idx, cell in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(cell))

    def border():
        return "+-" + "-+-".join("-" * width for width in col_widths) + "-+"

    def row_line(cells, header=False):
        rendered = []
        for idx, cell in enumerate(cells):
            if not header and idx in right_align:
                rendered.append(f"{cell:>{col_widths[idx]}}")
            else:
                rendered.append(f"{cell:<{col_widths[idx]}}")
        return "| " + " | ".join(rendered) + " |"

    table_lines = [border(), row_line(header_cells, header=True), border()]
    table_lines.extend(row_line(row) for row in normalized_rows)
    table_lines.append(border())

    title_line = str(title)
    width = max(len(title_line), max(len(line) for line in table_lines))
    return ["", title_line, "-" * width, *table_lines]


def _print_kv_table(title, rows):
    if not rows:
        return

    for line in _format_box_table(title, ["Field", "Value"], rows):
        print(line)


def _print_multi_column_table(title, headers, rows):
    if not headers:
        return
    right_align = {
        idx
        for idx, header in enumerate(headers)
        if str(header).strip().lower() in {
            "train",
            "val",
            "total",
            "cut",
            "kept",
            "cut from previous",
        }
    }

    for line in _format_box_table(title, headers, rows, right_align=right_align):
        print(line)


def _print_param_table(title, rows):
    if not rows:
        return

    part_w = max(len("Part"), max(len(str(part)) for part, _, _ in rows))
    params_w = max(len("Params"), max(len(str(params)) for _, params, _ in rows))
    share_w = max(len("Share"), max(len(str(share)) for _, _, share in rows))
    width = part_w + params_w + share_w + 10

    print("\n" + "=" * width)
    print(title)
    print("=" * width)
    print(f"| {'Part':<{part_w}} | {'Params':>{params_w}} | {'Share':>{share_w}} |")
    print(f"| {'-' * part_w} | {'-' * params_w} | {'-' * share_w} |")
    for part, params, share in rows:
        print(f"| {str(part):<{part_w}} | {str(params):>{params_w}} | {str(share):>{share_w}} |")
    print("=" * width)


def _build_model_rows(
    model,
    config,
    *,
    source_label=None,
    startup_mode=None,
    checkpoint_label=None,
    load_mode=None,
    device=None,
    selected_entry=None,
):
    model_cfg = getattr(model, "model_config", None) or config.get("model", {})
    architecture_id = str(
        getattr(model, "architecture_id", model_cfg.get("architecture_id", "se_cnn_v9"))
    )
    history = _safe_int(getattr(model, "history_positions", model_cfg.get("history_positions", 0)))
    input_planes = _safe_int(getattr(model, "input_planes", None))
    if input_planes is None and history is not None:
        try:
            from src.models.data.registry import get_input_encoder

            encoder_id = model_cfg.get("input_encoder_id", "planes_history_v1")
            input_planes = int(get_input_encoder(encoder_id).input_planes(history))
        except (ImportError, ValueError, TypeError):
            input_planes = None

    version = model_cfg.get("version", getattr(model, "model_version", "n/a"))
    drop_path_rates = None
    if architecture_id == "nested_cnn_v10":
        from src.models.contracts import resolve_v10_drop_path_rates

        drop_path_rates = resolve_v10_drop_path_rates(config, model_cfg)
    filters = _safe_int(model_cfg.get("trunk_channels", model_cfg.get("filters")))
    blocks = _safe_int(model_cfg.get("outer_blocks", model_cfg.get("num_residual_blocks")))
    bottleneck = _safe_int(model_cfg.get("bottleneck_channels"))
    dropout_config = model_cfg.get("dropout")
    dropout = _safe_float(dropout_config)
    drop_path_rate = _safe_float(model_cfg.get("drop_path_rate"))
    policy_channels = _safe_int(model_cfg.get("policy_head_channels", model_cfg.get("policy_head_conv_filters")))
    value_filters = _safe_int(model_cfg.get("value_head_filters"))
    value_hidden = _safe_int(model_cfg.get("value_hidden_dim"))
    moves_left_hidden = _safe_int(model_cfg.get("moves_left_hidden_dim"))
    policy_groups = _safe_int(model_cfg.get("policy_head_conv_groups"))
    use_coord_conv = bool(model_cfg.get("use_coord_conv", False))
    use_se = bool(model_cfg.get("use_se_blocks", False))
    use_se_bottleneck = bool(model_cfg.get("use_se_bottleneck", True))
    se_reduction = _safe_int(model_cfg.get("se_reduction"))
    use_layer_scale = bool(model_cfg.get("use_layer_scale", False))
    layer_scale_init = model_cfg.get("layer_scale_init")


    rows = [("Version", version), ("Model", architecture_id)]
    if source_label:
        rows.append(("Source", source_label))
    if startup_mode:
        rows.append(("Mode", startup_mode))
    if checkpoint_label:
        rows.append(("Checkpoint", str(checkpoint_label)))
    if load_mode:
        rows.append(("Load mode", load_mode))
    if device is not None:
        rows.append(("Device", str(device)))

    arch_parts = []
    if blocks is not None and filters is not None and bottleneck is not None:
        arch_parts.append(f"{blocks} nested blocks x {filters}/{bottleneck}")
        inner_units = _safe_int(model_cfg.get("inner_residual_units"))
        if inner_units is not None:
            arch_parts.append(f"{inner_units} inner units/block")
    elif blocks is not None and filters is not None:
        arch_parts.append(f"{blocks} blocks x {filters} filters")
    elif blocks is not None:
        arch_parts.append(f"{blocks} blocks")
    elif filters is not None:
        arch_parts.append(f"{filters} filters")
    if history is not None:
        arch_parts.append(f"history={history}")
    if input_planes is not None:
        arch_parts.append(f"input={input_planes} planes")
    if arch_parts:
        rows.append(("Architecture", ", ".join(arch_parts)))

    head_parts = []
    if policy_channels is not None:
        head_parts.append(f"policy={policy_channels}ch")
    if value_filters is not None and value_hidden is not None:
        head_parts.append(f"value={value_filters}ch/{value_hidden}")
    elif value_hidden is not None:
        head_parts.append(f"value={value_hidden}")
    if moves_left_hidden is not None:
        head_parts.append(f"mlh={moves_left_hidden}")
    if head_parts:
        rows.append(("Heads", ", ".join(head_parts)))

    feature_parts = []
    if use_coord_conv:
        feature_parts.append("CoordConv")
    if use_se:
        if use_se_bottleneck and se_reduction is not None:
            feature_parts.append(f"SE r={se_reduction}")
        else:
            feature_parts.append("SE")
    if use_layer_scale:
        feature_parts.append("LayerScale")
    activation_id = model_cfg.get("activation_id")
    if activation_id:
        feature_parts.append(f"activation={activation_id}")
    global_pool_blocks = model_cfg.get("global_pool_blocks")
    if global_pool_blocks:
        feature_parts.append(f"global pool={','.join(str(i) for i in global_pool_blocks)}")
    directional_blocks = model_cfg.get("directional_context_blocks")
    if directional_blocks:
        context_directions = (
            "rank/file/diagonal"
            if model_cfg.get("directional_context_diagonals", False)
            else "rank/file"
        )
        feature_parts.append(
            f"{context_directions} context="
            f"{','.join(str(i) for i in directional_blocks)}"
        )
    if isinstance(dropout_config, dict):
        profile_parts = []
        for profile_name in ("il", "rl"):
            rates = dropout_config.get(profile_name)
            if not isinstance(rates, dict):
                continue
            active_rates = []
            for head, raw_rate in rates.items():
                rate = _safe_float(raw_rate)
                if rate is not None and rate > 0.0:
                    active_rates.append(f"{head}={rate:.2f}")
            if active_rates:
                profile_parts.append(
                    f"{profile_name.upper()}[{', '.join(active_rates)}]"
                )
        if profile_parts:
            feature_parts.append("dropout=" + "; ".join(profile_parts))
    elif dropout is not None and dropout > 0:
        feature_parts.append(f"dropout={dropout:.3f}")
    if drop_path_rates is not None:
        feature_parts.append(
            "DropPath "
            f"IL={drop_path_rates['il']:.2f}/RL={drop_path_rates['rl']:.2f}"
        )
    elif drop_path_rate is not None and drop_path_rate > 0:
        feature_parts.append(f"sd={drop_path_rate:.3f}")
    if feature_parts:
        rows.append(("Features", ", ".join(feature_parts)))

    total_params = _count_params(model)
    trainable_params = _count_params(model, trainable_only=True)
    if total_params > 0:
        if trainable_params == total_params:
            rows.append(("Params", _fmt_params(total_params)))
        else:
            rows.append(("Params", f"{_fmt_params(trainable_params)} trainable / {_fmt_params(total_params)} total"))
    if policy_groups is not None and policy_groups > 1:
        rows.append(("Policy conv groups", policy_groups))
    entry = selected_entry or {}
    if entry.get("error"):
        rows.append(("Checkpoint scan", f"error: {entry['error']}"))
        return rows

    epoch = _safe_int(entry.get("epoch"))
    top1 = _safe_float(entry.get("top1"))
    val_loss = _safe_float(entry.get("val_loss"))
    policy_loss = _safe_float(entry.get("policy_loss"))
    elo = _safe_float(entry.get("elo", entry.get("estimated_elo")))
    compat = _safe_float(entry.get("compatibility_ratio"))
    strict_ok = entry.get("strict_resume_ok")

    if epoch is not None:
        rows.append(("Selected epoch", epoch + 1))
    if top1 is not None:
        rows.append(("Selected Top1", _fmt_percent(top1)))
    if val_loss is not None:
        rows.append(("Selected ValLoss", _fmt_loss(val_loss)))
    if policy_loss is not None:
        rows.append(("Selected PolLoss", _fmt_loss(policy_loss)))
    if elo is not None:
        rows.append(("Selected Elo", int(round(elo))))
    if compat is not None:
        rows.append(("Compatibility", f"{compat * 100:.2f}%"))
    if strict_ok is not None:
        rows.append(("Strict resume", "yes" if strict_ok else "no"))

    return rows


def _build_parameter_rows(model, num_blocks):
    architecture_id = str(getattr(model, "architecture_id", "se_cnn_v9"))
    total_params = _count_params(model)
    trainable_params = _count_params(model, trainable_only=True)
    frozen_params = max(0, total_params - trainable_params)

    if architecture_id == "nested_cnn_v10":
        named_parameters = list(model.named_parameters())
        groups = (
            ("Stem", ("stem_conv.", "stem_norm.")),
            ("Nested trunk + final norm", ("residual_tower.", "final_norm.")),
            ("Policy head + global context", ("policy_conv.", "policy_norm.", "policy_global_bias.", "policy_logits_conv.")),
            ("Value head", ("value_conv.", "value_norm.", "value_norm_flat.", "value_fc1.", "value_dropout.", "value_fc2.")),
            ("Search-Q head", ("search_q_fc.",)),
            ("Moves-left head", ("moves_left_fc1.", "moves_left_norm.", "moves_left_fc2.")),
        )
        core_parts = [
            (
                label,
                sum(
                    parameter.numel()
                    for name, parameter in named_parameters
                    if name.startswith(prefixes)
                ),
            )
            for label, prefixes in groups
        ]
        counted = sum(params for _, params in core_parts)
        if counted < total_params:
            core_parts.append(("Other", total_params - counted))
        rows = []
        for part, params in core_parts:
            if params <= 0:
                continue
            share = (params / total_params * 100.0) if total_params > 0 else 0.0
            rows.append((part, f"{params:,}", f"{share:6.2f}%"))
        rows.append(("Trainable", _fmt_int(trainable_params), "100.00%" if trainable_params == total_params else ""))
        if frozen_params > 0:
            share = (frozen_params / total_params * 100.0) if total_params > 0 else 0.0
            rows.append(("Frozen", _fmt_int(frozen_params), f"{share:6.2f}%"))
        rows.append(("Total", _fmt_int(total_params), "100.00%"))
        return rows

    stem_params = _count_params(getattr(model, "conv_block", None))
    tower_params = _count_params(getattr(model, "residual_tower", None))
    final_bn_params = _count_params(getattr(model, "final_bn", None))

    policy_params = sum(
        _count_params(getattr(model, name, None))
        for name in (
            "policy_conv",
            "policy_bn",
            "policy_logits_conv",
            "policy_fc",
            "policy_global_fc",
            "policy_fc1",
            "policy_fc2",
        )
    )
    value_params = sum(
        _count_params(getattr(model, name, None))
        for name in ("value_conv", "value_bn", "value_ln", "value_fc1", "value_fc2")
    )
    moves_left_params = sum(
        _count_params(getattr(model, name, None))
        for name in ("moves_left_fc1", "moves_left_ln", "moves_left_fc2")
    )

    per_block = tower_params // max(1, int(num_blocks or 1))

    core_parts = [
        ("Stem", stem_params),
        (f"Residual tower ({int(num_blocks or 0)} blocks, ~{per_block:,}/block)", tower_params),
        ("Final BN", final_bn_params),
        ("Policy head", policy_params),
        ("Value head", value_params),
        ("Moves-left head", moves_left_params),
    ]
    rows = []
    for part, params in core_parts:
        if params <= 0:
            continue
        share = (params / total_params * 100.0) if total_params > 0 else 0.0
        rows.append((part, f"{params:,}", f"{share:6.2f}%"))

    rows.append(("Trainable", _fmt_int(trainable_params), "100.00%" if trainable_params == total_params else ""))
    if frozen_params > 0:
        share = (frozen_params / total_params * 100.0) if total_params > 0 else 0.0
        rows.append(("Frozen", _fmt_int(frozen_params), f"{share:6.2f}%"))
    rows.append(("Total", _fmt_int(total_params), "100.00%"))
    return rows


def print_active_model_summary(
    model,
    config,
    *,
    title="Active Model",
    source_label=None,
    startup_mode=None,
    checkpoint_label=None,
    load_mode=None,
    device=None,
    selected_entry=None,
    include_parameters=True,
):
    """Print concise model and parameter summaries as tables."""
    model_rows = _build_model_rows(
        model,
        config,
        source_label=source_label,
        startup_mode=startup_mode,
        checkpoint_label=checkpoint_label,
        load_mode=load_mode,
        device=device,
        selected_entry=selected_entry,
    )
    _print_kv_table(title, model_rows)

    if include_parameters:
        model_cfg = getattr(model, "model_config", None) or config.get("model", {})
        num_blocks = _safe_int(
            model_cfg.get("outer_blocks", model_cfg.get("num_residual_blocks"))
        )
        param_rows = _build_parameter_rows(model, num_blocks)
        _print_param_table(f"{title} - Parameters", param_rows)


def print_selected_models_table(entries, title="Selected Models", keep_input_order=True):
    """Print selected checkpoint entries using the shared model table."""
    if not entries:
        print("\nNo selected models.")
        return

    if keep_input_order:
        ordered = list(entries)
    else:
        ordered = sort_entries_by_folder_and_elo(list(entries))
    show_compat = any(_safe_float(e.get("compatibility_ratio")) is not None for e in ordered)
    show_strict = any("strict_resume_ok" in e for e in ordered)

    print_model_table(
        ordered,
        title=title,
        show_folder=True,
        show_version=True,
        show_modified=True,
        show_swa=True,
        show_opt=True,
        show_compat=show_compat,
        show_strict=show_strict,
        group_by_folder=not keep_input_order,
    )


def print_status_table(title, rows):
    """Print a simple key/value status table."""
    _print_kv_table(title, rows)


def print_multi_column_table(title, headers, rows):
    """Print a simple fixed-width table with any number of columns."""
    _print_multi_column_table(title, headers, rows)
