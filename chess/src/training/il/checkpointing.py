"""IL checkpoint runtime-state helpers."""


def build_runtime_state(
    scheduler,
    scaler,
    best_val_loss,
    patience_counter,
    estimated_elo=None,
    estimated_elo_epoch=None,
):
    """Build runtime state dictionary for checkpoint extra_state."""
    state = {
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
    }
    if estimated_elo is not None:
        try:
            state["estimated_elo"] = float(estimated_elo)
        except (TypeError, ValueError):
            pass
    if estimated_elo_epoch is not None:
        try:
            state["estimated_elo_epoch"] = int(estimated_elo_epoch)
        except (TypeError, ValueError):
            pass
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None and scaler.is_enabled():
        state["scaler_state_dict"] = scaler.state_dict()
    return state