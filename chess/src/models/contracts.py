"""Stable identifiers connecting a checkpoint, model, encoder and policy."""

from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real


MODEL_SPEC_SCHEMA_VERSION = 1
DEFAULT_ARCHITECTURE_ID = "se_cnn_v9"
DEFAULT_INPUT_ENCODER_ID = "planes_history_v1"
DEFAULT_POLICY_CODEC_ID = "lc0_1858_v1"
DEFAULT_VALUE_HEAD_ID = "wdl_search_aux_v1"
V10_ARCHITECTURE_ID = "nested_cnn_v10"
V10_INPUT_ENCODER_ID = "planes_history_v2"
V10_DEFAULT_REPETITION_PLANE_MODE = "unknown"
V10_DROPOUT_PROFILES = ("il", "rl")
V10_DROP_PATH_PROFILES = ("il", "rl")
V10_DEFAULT_DROP_PATH_RATES = {"il": 0.05, "rl": 0.02}
V10_DROPOUT_HEADS = (
    "policy",
    "wdl",
    "moves_left",
    "search_q",
    "soft_policy",
    "opponent_reply",
)


def normalize_v10_drop_path_rates(value=None, *, legacy_rate=None):
    """Return validated per-phase DropPath maxima, preserving scalar specs."""
    if value is None:
        if legacy_rate is not None:
            value = {profile: legacy_rate for profile in V10_DROP_PATH_PROFILES}
        else:
            value = V10_DEFAULT_DROP_PATH_RATES
    elif isinstance(value, Real) and not isinstance(value, bool):
        value = {profile: value for profile in V10_DROP_PATH_PROFILES}
    if not isinstance(value, dict):
        raise ValueError(
            "v10 drop_path_rates must be a numeric legacy rate or a mapping "
            "with explicit 'il' and 'rl' maxima."
        )
    unknown = sorted(str(key) for key in value if key not in V10_DROP_PATH_PROFILES)
    missing = sorted(set(V10_DROP_PATH_PROFILES) - set(value))
    if unknown or missing:
        details = []
        if unknown:
            details.append(f"unknown profiles: {unknown}")
        if missing:
            details.append(f"missing profiles: {missing}")
        raise ValueError("Invalid v10 drop_path_rates (" + "; ".join(details) + ").")

    normalized = {}
    for profile in V10_DROP_PATH_PROFILES:
        rate = value[profile]
        if not isinstance(rate, Real) or isinstance(rate, bool):
            raise ValueError(f"v10 drop_path_rates.{profile} must be numeric.")
        rate = float(rate)
        if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
            raise ValueError(
                f"v10 drop_path_rates.{profile} must be finite and in [0, 1)."
            )
        normalized[profile] = rate
    return normalized


def resolve_v10_drop_path_rates(config: dict | None, model_config: dict | None = None):
    """Resolve profile maxima, preferring explicit model specs over runtime config."""
    model_config = model_config or {}
    configured = model_config.get("drop_path_rates")
    if configured is not None:
        return normalize_v10_drop_path_rates(configured)
    legacy_rate = model_config.get("drop_path_rate")
    if legacy_rate is not None:
        # Old v10 specs had one scalar shared by every training run.
        return normalize_v10_drop_path_rates(None, legacy_rate=legacy_rate)

    config = config or {}
    phase_rates = {}
    for profile, section_name in (
        ("il", "imitation_learning"),
        ("rl", "reinforcement_learning"),
    ):
        phase_config = config.get(section_name, {}) or {}
        phase_rates[profile] = phase_config.get(
            "drop_path_rate", V10_DEFAULT_DROP_PATH_RATES[profile]
        )
    return normalize_v10_drop_path_rates(phase_rates)


def normalize_v10_dropout_config(value):
    """Return validated IL/RL head dropout rates, preserving legacy semantics."""
    if isinstance(value, Real) and not isinstance(value, bool):
        rate = float(value)
        if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
            raise ValueError("Legacy v10 model.dropout must be finite and in [0, 1).")
        return {
            profile: {
                head: rate if head == "wdl" else 0.0
                for head in V10_DROPOUT_HEADS
            }
            for profile in V10_DROPOUT_PROFILES
        }
    if not isinstance(value, dict):
        raise ValueError(
            "v10 model.dropout must be a legacy numeric rate or a mapping with "
            "explicit 'il' and 'rl' head profiles."
        )

    unknown_profiles = sorted(
        str(key) for key in value if key not in V10_DROPOUT_PROFILES
    )
    missing_profiles = sorted(set(V10_DROPOUT_PROFILES) - set(value))
    if unknown_profiles or missing_profiles:
        details = []
        if unknown_profiles:
            details.append(f"unknown profiles: {unknown_profiles}")
        if missing_profiles:
            details.append(f"missing profiles: {missing_profiles}")
        raise ValueError("Invalid v10 model.dropout profiles (" + "; ".join(details) + ").")

    normalized = {}
    for profile in V10_DROPOUT_PROFILES:
        rates = value[profile]
        if not isinstance(rates, dict):
            raise ValueError(f"v10 model.dropout.{profile} must be a mapping of head rates.")
        unknown_heads = sorted(
            str(key) for key in rates if key not in V10_DROPOUT_HEADS
        )
        missing_heads = sorted(set(V10_DROPOUT_HEADS) - set(rates))
        if unknown_heads or missing_heads:
            details = []
            if unknown_heads:
                details.append(f"unknown heads: {unknown_heads}")
            if missing_heads:
                details.append(f"missing heads: {missing_heads}")
            raise ValueError(
                f"Invalid v10 model.dropout.{profile} (" + "; ".join(details) + ")."
            )
        normalized[profile] = {}
        for head in V10_DROPOUT_HEADS:
            rate = rates[head]
            if not isinstance(rate, Real) or isinstance(rate, bool):
                raise ValueError(
                    f"v10 model.dropout.{profile}.{head} must be a numeric probability."
                )
            rate = float(rate)
            if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
                raise ValueError(
                    f"v10 model.dropout.{profile}.{head} must be finite and in [0, 1)."
                )
            normalized[profile][head] = rate
    return normalized

SE_CNN_V9_MODEL_KEYS = (
    "version",
    "num_residual_blocks",
    "filters",
    "policy_head_channels",
    "value_head_filters",
    "value_hidden_dim",
    "moves_left_hidden_dim",
    "dropout",
    "history_positions",
    "use_se_blocks",
    "use_se_bottleneck",
    "se_reduction",
    "drop_path_rate",
    "use_coord_conv",
    "use_layer_scale",
    "layer_scale_init",
)

NESTED_CNN_V10_MODEL_KEYS = (
    "version",
    "normalization_mode",
    "auxiliary_soft_policy",
    "bn_head_loss_weight",
    "bn_epsilon",
    "soft_policy_temperature",
    "soft_policy_loss_weight",
    "policy_head_normalization",
    "history_positions",
    "input_planes",
    "trunk_channels",
    "bottleneck_channels",
    "outer_blocks",
    "inner_residual_units",
    "global_pool_blocks",
    "directional_context_blocks",
    "directional_context_diagonals",
    "activation_id",
    "drop_path_rates",
    "policy_head_channels",
    "value_head_filters",
    "value_hidden_dim",
    "value_hidden_init",
    "inner_block_variant",
    "reply_policy_head_id",
    "optimizer_no_decay_bias_norm",
    "moves_left_hidden_dim",
    "dropout",
    "repetition_plane_mode",
)


def model_spec_from_config(config: dict) -> dict:
    model_cfg = config.get("model", {}) or {}
    architecture_id = str(
        model_cfg.get("architecture_id", DEFAULT_ARCHITECTURE_ID)
    )
    if architecture_id == DEFAULT_ARCHITECTURE_ID:
        kwargs = {
            key: deepcopy(model_cfg[key])
            for key in SE_CNN_V9_MODEL_KEYS
            if key in model_cfg
        }
    elif architecture_id == V10_ARCHITECTURE_ID:
        kwargs = {
            key: deepcopy(model_cfg[key])
            for key in NESTED_CNN_V10_MODEL_KEYS
            if key in model_cfg
        }
        repetition_plane_mode = str(
            model_cfg.get(
                "repetition_plane_mode",
                V10_DEFAULT_REPETITION_PLANE_MODE,
            )
        ).strip().lower()
        kwargs["repetition_plane_mode"] = repetition_plane_mode
        kwargs.setdefault(
            "directional_context_blocks",
            deepcopy(model_cfg.get("directional_context_blocks", [4])),
        )
        kwargs.setdefault(
            "directional_context_diagonals",
            deepcopy(model_cfg.get("directional_context_diagonals", False)),
        )
        kwargs.setdefault(
            "activation_id",
            deepcopy(model_cfg.get("activation_id", "silu_v1")),
        )
        kwargs["drop_path_rates"] = resolve_v10_drop_path_rates(
            config,
            model_cfg,
        )
        if "dropout" in kwargs:
            normalize_v10_dropout_config(kwargs["dropout"])
    else:
        raise ValueError(f"No model-spec contract registered for {architecture_id!r}")
    history_positions = int(
        model_cfg.get(
            "history_positions",
            8 if architecture_id == V10_ARCHITECTURE_ID else 0,
        )
    )
    encoder_id = str(
        model_cfg.get(
            "input_encoder_id",
            V10_INPUT_ENCODER_ID if architecture_id == V10_ARCHITECTURE_ID else DEFAULT_INPUT_ENCODER_ID,
        )
    )
    from src.models.data.registry import get_input_encoder

    encoder = get_input_encoder(encoder_id)
    expected_planes = int(encoder.input_planes(history_positions))
    configured_planes = model_cfg.get("input_planes")
    if configured_planes is not None and int(configured_planes) != expected_planes:
        raise ValueError(
            f"Configured input_planes={configured_planes} does not match "
            f"{encoder_id} contract ({expected_planes})"
        )
    return {
        "schema_version": MODEL_SPEC_SCHEMA_VERSION,
        "architecture_id": architecture_id,
        "model_kwargs": kwargs,
        "input_spec": {
            "encoder_id": encoder_id,
            "history_positions": history_positions,
            "input_planes": expected_planes,
            **(
                {"repetition_plane_mode": repetition_plane_mode}
                if architecture_id == V10_ARCHITECTURE_ID
                else {}
            ),
        },
        "policy_spec": {
            "codec_id": str(
                model_cfg.get("policy_codec_id", DEFAULT_POLICY_CODEC_ID)
            ),
            "action_size": 1858,
            "policy_planes": 73,
        },
        "value_spec": {
            "head_id": str(
                model_cfg.get("value_head_id", DEFAULT_VALUE_HEAD_ID)
            ),
            "wdl_size": 3,
        },
    }


def legacy_model_spec(checkpoint: dict | None, runtime_config: dict) -> dict:
    """Infer the v9 contract for checkpoints predating model_spec."""
    config = deepcopy(runtime_config)
    checkpoint = checkpoint or {}
    legacy = checkpoint.get("model_architecture")
    legacy_architecture_id = (
        str(legacy.get("architecture_id"))
        if isinstance(legacy, dict) and legacy.get("architecture_id")
        else None
    )
    # Old checkpoints without an explicit architecture identifier are v9.
    # Never let a newly selected runtime profile reinterpret their state dict.
    model_cfg = config.setdefault("model", {})
    architecture_id = legacy_architecture_id or DEFAULT_ARCHITECTURE_ID
    if architecture_id == V10_ARCHITECTURE_ID:
        raise ValueError(
            "nested_cnn_v10 checkpoints require self-contained model_spec metadata. "
            "Legacy V10 checkpoints are not migrated; start a fresh v10 run."
        )
    if architecture_id != DEFAULT_ARCHITECTURE_ID:
        raise ValueError(f"No legacy model-spec contract for {architecture_id!r}")
    model_cfg["architecture_id"] = architecture_id
    if isinstance(legacy, dict):
        model_cfg.update(legacy)
    model_cfg["architecture_id"] = architecture_id
    expected_encoder = DEFAULT_INPUT_ENCODER_ID
    if not isinstance(legacy, dict) or "input_encoder_id" not in legacy:
        model_cfg["input_encoder_id"] = expected_encoder
    if not isinstance(legacy, dict) or "policy_codec_id" not in legacy:
        model_cfg["policy_codec_id"] = DEFAULT_POLICY_CODEC_ID
    if not isinstance(legacy, dict) or "value_head_id" not in legacy:
        model_cfg["value_head_id"] = DEFAULT_VALUE_HEAD_ID
    if architecture_id == DEFAULT_ARCHITECTURE_ID:
        # `input_planes` was introduced by v10. Discard a value inherited from
        # the active v10 profile before inferring this older checkpoint's shape.
        model_cfg.pop("input_planes", None)
    state = checkpoint.get("model_state_dict")
    if isinstance(state, dict) and model_cfg["architecture_id"] == DEFAULT_ARCHITECTURE_ID:
        model_cfg.update(_infer_se_cnn_v9_kwargs(state))
        model_cfg["architecture_id"] = DEFAULT_ARCHITECTURE_ID
        model_cfg["input_encoder_id"] = DEFAULT_INPUT_ENCODER_ID
    return model_spec_from_config(config)


def _infer_se_cnn_v9_kwargs(state: dict) -> dict:
    """Best-effort bridge for old checkpoints that saved no architecture metadata."""
    inferred = {}
    stem_coord = state.get("conv_block.0.conv.weight")
    stem_plain = state.get("conv_block.0.weight")
    stem = stem_coord if stem_coord is not None else stem_plain
    if stem is not None and getattr(stem, "ndim", 0) == 4:
        inferred["filters"] = int(stem.shape[0])
        input_planes = int(stem.shape[1]) - (2 if stem_coord is not None else 0)
        inferred["use_coord_conv"] = stem_coord is not None
        if input_planes > 0 and input_planes % 16 == 0:
            inferred["history_positions"] = input_planes // 16 - 1

    block_ids = set()
    for key in state:
        if key.startswith("residual_tower."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                block_ids.add(int(parts[1]))
    if block_ids:
        inferred["num_residual_blocks"] = max(block_ids) + 1

    shape_fields = (
        ("policy_conv.weight", "policy_head_channels", 0),
        ("value_conv.weight", "value_head_filters", 0),
        ("value_fc1.weight", "value_hidden_dim", 0),
        ("moves_left_fc1.weight", "moves_left_hidden_dim", 0),
    )
    for tensor_key, config_key, axis in shape_fields:
        tensor = state.get(tensor_key)
        if tensor is not None:
            inferred[config_key] = int(tensor.shape[axis])

    se_bottleneck = [key for key in state if ".se.fc1.weight" in key]
    se_direct = [key for key in state if ".se.fc.weight" in key]
    inferred["use_se_blocks"] = bool(se_bottleneck or se_direct)
    if inferred["use_se_blocks"]:
        inferred["use_se_bottleneck"] = bool(se_bottleneck)
        if se_bottleneck:
            tensor = state[se_bottleneck[0]]
            inferred["se_reduction"] = max(
                1, int(tensor.shape[1]) // max(1, int(tensor.shape[0]))
            )
    inferred["use_layer_scale"] = any(
        ".layer_scale.gamma" in key for key in state
    )
    return inferred


def validate_model_spec(spec: dict) -> None:
    required = ("architecture_id", "model_kwargs", "input_spec", "policy_spec")
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError(f"Invalid model_spec; missing: {', '.join(missing)}")
    if int(spec.get("schema_version", 0)) != MODEL_SPEC_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported model_spec schema: {spec.get('schema_version')!r}"
        )
    architecture_id = str(spec["architecture_id"])
    encoder_id = str((spec.get("input_spec") or {}).get("encoder_id", ""))
    expected_encoder = {
        DEFAULT_ARCHITECTURE_ID: DEFAULT_INPUT_ENCODER_ID,
        V10_ARCHITECTURE_ID: V10_INPUT_ENCODER_ID,
    }.get(architecture_id)
    if expected_encoder is None:
        raise ValueError(f"No model-spec contract registered for {architecture_id!r}")
    if encoder_id != expected_encoder:
        raise ValueError(
            f"Architecture {architecture_id!r} requires encoder {expected_encoder!r}, "
            f"got {encoder_id!r}"
        )
    if architecture_id == V10_ARCHITECTURE_ID:
        from src.models.data.nested_cnn_v10.encoder import (
            history_positions_from_input_planes,
            input_planes as v10_input_planes,
            normalize_repetition_plane_mode,
        )

        model_kwargs = spec.get("model_kwargs") or {}
        input_spec = spec.get("input_spec") or {}
        bn_epsilon = model_kwargs.get("bn_epsilon", 1e-5)
        if (
            isinstance(bn_epsilon, bool)
            or not isinstance(bn_epsilon, Real)
            or not math.isfinite(float(bn_epsilon))
            or float(bn_epsilon) <= 0.0
        ):
            raise ValueError(
                "Invalid v10 model_spec: model_kwargs.bn_epsilon must be a "
                "finite positive number."
            )
        normalize_v10_dropout_config(model_kwargs.get("dropout", 0.08))
        normalize_v10_drop_path_rates(
            model_kwargs.get("drop_path_rates"),
            legacy_rate=model_kwargs.get("drop_path_rate"),
        )
        try:
            history_positions = int(
                input_spec.get(
                    "history_positions",
                    model_kwargs.get("history_positions", -1),
                )
            )
            input_plane_count = int(input_spec["input_planes"])
            expected_input_planes = int(v10_input_planes(history_positions))
            input_plane_history = history_positions_from_input_planes(
                input_plane_count
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid v10 model_spec input contract; current v10 requires "
                "32 current planes plus 13 planes per history position. Previous "
                "128-plane H8 v10 specs are incompatible; start a fresh v10 run."
            ) from exc
        if history_positions < 0 or input_plane_count != expected_input_planes:
            raise ValueError(
                "Invalid v10 model_spec input contract: input_planes must equal "
                f"32 + 13*history_positions ({expected_input_planes} for history "
                f"{history_positions}), got {input_plane_count}. Previous 128-plane H8 "
                "v10 specs are incompatible; start a fresh v10 run."
            )
        if input_plane_history != history_positions:
            raise ValueError(
                "Invalid v10 model_spec: input_planes encode a different number "
                "of history positions than input_spec.history_positions."
            )
        configured_input_planes = model_kwargs.get("input_planes")
        if (
            configured_input_planes is not None
            and int(configured_input_planes) != expected_input_planes
        ):
            raise ValueError(
                "Invalid v10 model_spec: model_kwargs.input_planes must match the "
                f"current 32+13*history input contract ({expected_input_planes}), "
                f"got {configured_input_planes}."
            )
        activation_id = model_kwargs.get("activation_id")
        if activation_id is None:
            raise ValueError(
                "Invalid v10 model_spec: activation_id is missing. Older v10 "
                "checkpoint specs do not record their activation graph; refusing "
                "to reinterpret them as SiLU. Start a fresh v10 run."
            )
        if str(activation_id) != "silu_v1":
            raise ValueError(
                "Invalid v10 model_spec: activation_id must be 'silu_v1'."
            )
        if (
            str(model_kwargs.get("version", "")) != "v10"
            or str(model_kwargs.get("normalization_mode", ""))
            != "fixed_variance_one_bn"
            or not bool(model_kwargs.get("auxiliary_soft_policy", False))
        ):
            raise ValueError(
                "Invalid v10 model_spec: version='v10', normalization_mode="
                "'fixed_variance_one_bn', and auxiliary_soft_policy=true are required. "
                "No older v10 checkpoint migration is supported."
            )
        policy_head_normalization = str(
            model_kwargs.get("policy_head_normalization", "fixed_variance")
        ).strip().lower()
        if policy_head_normalization not in {"fixed_variance", "group_norm_8_v1"}:
            raise ValueError(
                "Invalid v10 model_spec: policy_head_normalization must be "
                "'fixed_variance' or 'group_norm_8_v1'."
            )
        if (
            policy_head_normalization == "group_norm_8_v1"
            and int(model_kwargs.get("policy_head_channels", 96)) % 8
        ):
            raise ValueError(
                "Invalid v10 model_spec: group_norm_8_v1 requires "
                "policy_head_channels divisible by 8."
            )
        if str(model_kwargs.get("inner_block_variant", "repvgg_1x1_v1")) != "repvgg_1x1_v1":
            raise ValueError(
                "Invalid v10 model_spec: inner_block_variant must be 'repvgg_1x1_v1'."
            )
        if str(model_kwargs.get("reply_policy_head_id", "")) != "action_conditioned_spatial_v1":
            raise ValueError(
                "Invalid v10 model_spec: reply_policy_head_id must be "
                "'action_conditioned_spatial_v1'. Older v10 checkpoint specs "
                "do not contain the reply head; start a fresh v10 run."
            )
        outer_blocks = int(model_kwargs.get("outer_blocks", 8))
        directional_blocks = model_kwargs.get(
            "directional_context_blocks", [4]
        )
        if not isinstance(directional_blocks, (list, tuple)) or any(
            int(block) < 1 or int(block) > outer_blocks
            for block in directional_blocks
        ):
            raise ValueError(
                "Invalid v10 model_spec: directional_context_blocks must contain "
                "1-based ordinals within outer_blocks."
            )
        if not isinstance(
            model_kwargs.get("directional_context_diagonals", False), bool
        ):
            raise ValueError(
                "Invalid v10 model_spec: directional_context_diagonals must be boolean."
            )
        normalize_repetition_plane_mode(
            input_spec.get(
                "repetition_plane_mode",
                V10_DEFAULT_REPETITION_PLANE_MODE,
            )
        )
