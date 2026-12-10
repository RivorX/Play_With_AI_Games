"""Compatibility adapter to the shared imitation-learning data pipeline."""

from src.models.data.il_dataset.pipeline import (
    create_dataloaders,
    process_pgn_files,
)

IL_PIPELINES = {
    ("planes_history_v1", "lc0_1858_v1"): "compact_planes_v1",
}
