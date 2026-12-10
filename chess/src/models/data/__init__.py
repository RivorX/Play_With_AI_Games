from src.models.data.registry import (
    INPUT_ENCODERS,
    IL_DATA_PIPELINES,
    POLICY_CODECS,
    get_il_data_pipeline,
    get_il_data_pipeline_for_config,
    get_input_encoder,
    get_policy_codec,
    validate_data_contract,
)
from src.models.data.il_dataset.pipeline import normalize_il_dataset_config
from src.models.data.nested_cnn_v10.encoder import (
    CASTLING_RIGHTS_PLANES,
    CURRENT_ATTACK_OFFSET,
    CURRENT_ATTACK_PLANES,
    CURRENT_METADATA_PLANES,
    CURRENT_POSITION_PLANES,
    CURRENT_METADATA_START,
    EN_PASSANT_PLANE_OFFSET,
    HALFMOVE_CLOCK_OFFSET,
    PLANES_PER_POSITION,
    REPETITION_PLANE_OFFSET,
    current_attack_plane_start,
    history_positions_from_input_planes,
)


def process_pgn_files(pgn_files, config):
    pipeline = get_il_data_pipeline_for_config(config)
    return pipeline.process_pgn_files(pgn_files, config)


def create_dataloaders(metadata, config):
    pipeline = get_il_data_pipeline_for_config(config)
    return pipeline.create_dataloaders(metadata, config)

__all__ = [
    "INPUT_ENCODERS",
    "IL_DATA_PIPELINES",
    "POLICY_CODECS",
    "get_input_encoder",
    "get_policy_codec",
    "get_il_data_pipeline",
    "get_il_data_pipeline_for_config",
    "validate_data_contract",
    "normalize_il_dataset_config",
    "create_dataloaders",
    "process_pgn_files",
    "CASTLING_RIGHTS_PLANES",
    "CURRENT_ATTACK_OFFSET",
    "CURRENT_ATTACK_PLANES",
    "CURRENT_METADATA_PLANES",
    "CURRENT_POSITION_PLANES",
    "CURRENT_METADATA_START",
    "EN_PASSANT_PLANE_OFFSET",
    "HALFMOVE_CLOCK_OFFSET",
    "PLANES_PER_POSITION",
    "REPETITION_PLANE_OFFSET",
    "current_attack_plane_start",
    "history_positions_from_input_planes",
]
