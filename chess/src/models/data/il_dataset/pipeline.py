"""Shared persistent PGN preparation and encoder-specific IL data views."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

from src.models.data.nested_cnn_v10 import encoder as v10_encoder
from src.models.data.se_cnn_v9 import encoder as v9_encoder, policy
from .progress import BuildProgress


IL_PIPELINES = {
    (v9_encoder.ENCODER_ID, policy.CODEC_ID),
    (v10_encoder.ENCODER_ID, policy.CODEC_ID),
}
_DEFAULT_DATASET_PATH = "data/v10_observations"


def _model_key(config: dict) -> tuple[str, str]:
    model = (config or {}).get("model", {}) or {}
    return (
        str(model.get("input_encoder_id", v9_encoder.ENCODER_ID)),
        str(model.get("policy_codec_id", policy.CODEC_ID)),
    )


def _validate_model(config: dict) -> tuple[str, str]:
    key = _model_key(config)
    if key not in IL_PIPELINES:
        raise ValueError(
            "No shared IL data pipeline is registered for "
            f"encoder={key[0]!r}, policy={key[1]!r}; "
            f"known: {sorted(IL_PIPELINES)}"
        )
    return key


def _dataset_config(config: dict) -> dict:
    """Normalize the canonical config and accept old V10 per-project overrides."""
    data = (config or {}).get("data", {}) or {}
    canonical = data.get("il_dataset", {}) or {}
    legacy = data.get("v10_dataset", {}) or {}
    if not isinstance(canonical, dict):
        raise TypeError("data.il_dataset must be a mapping")
    if not isinstance(legacy, dict):
        raise TypeError("data.v10_dataset must be a mapping")

    settings = {**canonical, **legacy}
    canonical_sampling = canonical.get("sampling", {}) or {}
    legacy_sampling = legacy.get("sampling", {}) or {}
    if not isinstance(canonical_sampling, dict) or not isinstance(legacy_sampling, dict):
        raise TypeError("data.il_dataset.sampling and data.v10_dataset.sampling must be mappings")
    if canonical_sampling or legacy_sampling:
        settings["sampling"] = {**canonical_sampling, **legacy_sampling}
    dataset_root = Path(settings.get("path", _DEFAULT_DATASET_PATH))
    if not dataset_root.is_absolute():
        dataset_root = Path(__file__).resolve().parents[4] / dataset_root
    settings["path"] = str(dataset_root.resolve())
    return settings


def normalize_il_dataset_config(config: dict) -> dict:
    """Return a config with legacy V10 overrides normalized into the shared section."""
    if not isinstance(config, dict):
        raise TypeError("The project config must be a mapping")
    result = dict(config or {})
    result["data"] = dict(config.get("data", {}) or {})
    result["data"]["il_dataset"] = _dataset_config(config)
    result["data"].pop("v10_dataset", None)
    return result


def _metadata_from_curation(curated: dict, source_count=None) -> dict:
    metadata = {
        "il_curated": curated,
        "binary_file": curated["binary_file"],
        "repetition_sidecar_file": curated["repetition_file"],
        "repetition_sidecar_format": "u8_prior_occurrences_v1",
        "position_size": 52,
        "total_positions": int(
            curated.get(
                "total_positions",
                Path(curated["binary_file"]).stat().st_size // 52,
            )
        ),
        "dataset_id": str(curated["dataset_id"]),
        "dataset_stats": curated.get("stats", {}),
        "source_count": (
            int(source_count) if source_count is not None
            else len(curated.get("sources") or [])
        ),
    }
    return metadata


def process_pgn_files(pgn_files, config):
    """Extract observations once, then curate one dataset shared across models."""
    _validate_model(config)
    pipeline_config = normalize_il_dataset_config(config)
    dataset_config = pipeline_config["data"]["il_dataset"]

    from src.models.data.il_dataset.curation import curate_observations

    requested_dataset_id = dataset_config.get("dataset_id")
    if requested_dataset_id:
        curated = curate_observations([], pipeline_config)
        if str(curated["dataset_id"]) != str(requested_dataset_id):
            raise ValueError(
                "The requested IL dataset version does not match the loaded manifest: "
                f"requested={requested_dataset_id!r}, loaded={curated['dataset_id']!r}."
            )
        return _metadata_from_curation(curated)

    from src.models.data.il_dataset.observations import extract_observations

    shards = extract_observations(pgn_files, pipeline_config)
    curated = curate_observations(shards, pipeline_config)
    return _metadata_from_curation(curated, source_count=len(shards))


def create_dataloaders(metadata, config):
    """Create the selected model view over shared indices and soft targets."""
    _validate_model(config)
    curated = metadata.get("il_curated") or metadata.get("v10_curated")
    if not isinstance(curated, dict):
        raise ValueError(
            "IL preprocessing metadata must include a completed immutable dataset. "
            "Call process_pgn_files before create_dataloaders."
        )

    from src.models.data.il_dataset.loader import create_il_dataloaders

    loader_metadata = _metadata_from_curation(curated)
    loader_metadata["total_positions"] = int(
        metadata.get("total_positions", loader_metadata["total_positions"])
    )
    with closing(BuildProgress()) as progress:
        progress.start("Open dataset and initialize IL loaders", 1, "operation")
        loaders = create_il_dataloaders(
            curated, loader_metadata, normalize_il_dataset_config(config)
        )
        progress.advance(1)
        progress.finish("dataset attached")
        return loaders
