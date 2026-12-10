"""Learning-rate schedules for imitation-learning training."""

from __future__ import annotations

import math
from collections.abc import Mapping


def normalize_il_scheduler_name(value: str | None) -> str:
    """Normalize an IL scheduler name while preserving old cosine configs."""
    if value is None:
        return "cosine"
    scheduler_name = str(value).strip().lower()
    if scheduler_name not in {"cosine", "wsd"}:
        raise ValueError(
            f"Unsupported IL scheduler {value!r}. Choose 'cosine' or 'wsd'."
        )
    return scheduler_name


def build_wsd_phase_plan(
    total_epochs: int,
    warmup_pct: float,
    decay_fraction: float,
    plateau_patience: int = 0,
    min_stable_epochs: int = 15,
    min_delta: float = 0.0015,
) -> dict[str, int | float | str | None]:
    """Validate settings and resolve WSD phase lengths for an epoch budget."""
    try:
        total_epochs = int(total_epochs)
        warmup_pct = float(warmup_pct)
        decay_fraction = float(decay_fraction)
        plateau_patience = int(plateau_patience)
        min_stable_epochs = int(min_stable_epochs)
        min_delta = float(min_delta)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("WSD scheduler settings must be numeric.") from exc

    if total_epochs < 1:
        raise ValueError("WSD requires imitation_learning.epochs >= 1.")
    if not math.isfinite(warmup_pct) or not 0.0 <= warmup_pct < 1.0:
        raise ValueError("WSD warmup_pct must be finite and in [0, 1).")
    if not math.isfinite(decay_fraction) or not 0.0 < decay_fraction < 1.0:
        raise ValueError("WSD wsd_decay_fraction must be finite and in (0, 1).")
    if plateau_patience < 0:
        raise ValueError("WSD lr_plateau_patience must be >= 0.")
    if min_stable_epochs < 0:
        raise ValueError("WSD wsd_min_stable_epochs must be >= 0.")
    if not math.isfinite(min_delta) or min_delta < 0.0:
        raise ValueError("WSD min_delta must be finite and >= 0.")

    if total_epochs == 1:
        warmup_epochs = 0
        decay_epochs = 1
    else:
        warmup_epochs = (
            max(1, int(round(total_epochs * warmup_pct)))
            if warmup_pct > 0.0
            else 0
        )
        warmup_epochs = min(warmup_epochs, total_epochs - 1)
        requested_decay_epochs = max(1, int(round(total_epochs * decay_fraction)))
        if total_epochs >= 4:
            requested_decay_epochs = max(2, requested_decay_epochs)
        max_decay_epochs = total_epochs - warmup_epochs
        if total_epochs >= 3:
            max_decay_epochs -= 1
        decay_epochs = min(requested_decay_epochs, max(1, max_decay_epochs))

    decay_start_epoch = total_epochs - decay_epochs
    return {
        "scheduler_name": "wsd",
        "total_epochs": total_epochs,
        "warmup_epochs": warmup_epochs,
        "stable_epochs": max(0, decay_start_epoch - warmup_epochs),
        "decay_epochs": decay_epochs,
        "decay_start_epoch": decay_start_epoch,
        "warmup_pct": warmup_pct,
        "decay_fraction": decay_fraction,
        "plateau_patience": plateau_patience,
        "min_stable_epochs": min_stable_epochs,
        "min_delta": min_delta,
    }


class WarmupStableDecayScheduler:
    """Epoch-based warmup, stable-rate and square-root decay schedule."""

    scheduler_name = "wsd"
    state_version = 4

    def __init__(
        self,
        optimizer,
        *,
        total_epochs: int,
        warmup_pct: float,
        decay_fraction: float,
        plateau_patience: int = 0,
        min_stable_epochs: int = 15,
        min_delta: float = 0.0015,
    ) -> None:
        self.optimizer = optimizer
        self._set_plan(
            build_wsd_phase_plan(
                total_epochs,
                warmup_pct,
                decay_fraction,
                plateau_patience,
                min_stable_epochs,
                min_delta,
            )
        )
        self.lr_multipliers = [
            float(group.get("lr_multiplier", 1.0) or 1.0)
            for group in optimizer.param_groups
        ]
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_epoch = 0
        self._last_lr: list[float] = []
        self._apply_schedule()

    def _set_plan(self, plan: Mapping[str, int | float | str | None]) -> None:
        self.total_epochs = int(plan["total_epochs"])
        self.warmup_epochs = int(plan["warmup_epochs"])
        self.stable_epochs = int(plan["stable_epochs"])
        self.decay_epochs = int(plan["decay_epochs"])
        self.decay_start_epoch = int(plan["decay_start_epoch"])
        self.warmup_pct = float(plan["warmup_pct"])
        self.decay_fraction = float(plan["decay_fraction"])
        self.plateau_patience = int(plan["plateau_patience"])
        self.min_stable_epochs = int(plan["min_stable_epochs"])
        self.min_delta = float(plan["min_delta"])
        self.plateau_bad_epochs = 0
        self.significant_improvement_reference: float | None = None
        self.last_validation_significant_improvement = False
        self.actual_decay_start_epoch: int | None = None
        self.decay_trigger: str | None = None
        self._active_decay_end_epoch = self.total_epochs

    @property
    def phase_plan(self) -> dict[str, object]:
        return {
            "scheduler_name": self.scheduler_name,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "stable_epochs": self.stable_epochs,
            "decay_epochs": self.decay_epochs,
            "decay_start_epoch": self.decay_start_epoch,
            "warmup_pct": self.warmup_pct,
            "decay_fraction": self.decay_fraction,
            "plateau_patience": self.plateau_patience,
            "min_stable_epochs": self.min_stable_epochs,
            "min_delta": self.min_delta,
            "actual_decay_start_epoch": self.actual_decay_start_epoch,
            "decay_trigger": self.decay_trigger,
            "plateau_bad_epochs": self.plateau_bad_epochs,
            "significant_improvement_reference": self.significant_improvement_reference,
        }

    @property
    def active_decay_start_epoch(self) -> int:
        if self.actual_decay_start_epoch is not None:
            return self.actual_decay_start_epoch
        return self.decay_start_epoch

    @property
    def decay_end_epoch(self) -> int:
        return self._active_decay_end_epoch

    @property
    def remaining_cooldown_epochs(self) -> int:
        return max(0, self.decay_end_epoch - self.last_epoch)

    @property
    def is_finished(self) -> bool:
        return self.last_epoch >= self.decay_end_epoch

    def is_last_scheduled_epoch(self, epoch: int) -> bool:
        return int(epoch) == self.decay_end_epoch - 1

    def _lr_factor(self, epoch: int) -> float:
        if self.warmup_epochs and epoch < self.warmup_epochs:
            return (epoch + 1) / self.warmup_epochs
        decay_start_epoch = self.active_decay_start_epoch
        if epoch < decay_start_epoch:
            return 1.0
        if epoch >= self.decay_end_epoch:
            return 0.0
        progress = (epoch - decay_start_epoch) / max(
            1, self.decay_end_epoch - decay_start_epoch
        )
        return 1.0 - math.sqrt(min(1.0, max(0.0, progress)))

    def _apply_schedule(self) -> None:
        factor = self._lr_factor(self.last_epoch)
        self._last_lr = []
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor
            self._last_lr.append(group["lr"])

    def step(self) -> None:
        self.last_epoch += 1
        self._apply_schedule()

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def rebase(self, base_lr: float) -> None:
        """Change the peak rate while keeping each group's LR multiplier."""
        base_lr = float(base_lr)
        self.base_lrs = [
            base_lr * multiplier for multiplier in self.lr_multipliers
        ]
        self._apply_schedule()

    def adopt_resume_plan(self, plan: Mapping[str, object]) -> bool:
        """Apply a new WSD plan from the loaded LR onward without restarting warmup.

        The optimizer and its moments stay untouched. A resumed schedule anchors
        its new peak to the exact loaded LR; if decay is already active, the
        remaining requested epochs take that LR to zero by the new target.
        """
        target = build_wsd_phase_plan(
            plan.get("total_epochs"),
            plan.get("warmup_pct"),
            plan.get("decay_fraction"),
            plan.get("plateau_patience", 0),
            plan.get("min_stable_epochs", self.min_stable_epochs),
            plan.get("min_delta", self.min_delta),
        )
        if self.is_finished or not self._last_lr or all(lr <= 0.0 for lr in self._last_lr):
            return False
        if int(target["total_epochs"]) <= self.last_epoch:
            return False

        previous_plateau_policy = (
            self.plateau_patience,
            self.min_stable_epochs,
            self.min_delta,
        )
        target_plateau_policy = (
            int(target["plateau_patience"]),
            int(target["min_stable_epochs"]),
            float(target["min_delta"]),
        )
        plateau_policy_changed = previous_plateau_policy != target_plateau_policy
        was_decaying = (
            self.actual_decay_start_epoch is not None
            or self.last_epoch >= self.decay_start_epoch
        )
        current_lrs = list(self._last_lr)
        prior_decay_trigger = self.decay_trigger
        prior_had_plateau_decay = self.actual_decay_start_epoch is not None

        # A resume has already passed the one-time warmup stage. Mark the new
        # warmup complete at the current epoch so the loaded LR cannot jump.
        self.total_epochs = int(target["total_epochs"])
        self.warmup_pct = float(target["warmup_pct"])
        self.warmup_epochs = min(int(target["warmup_epochs"]), self.last_epoch)
        self.decay_fraction = float(target["decay_fraction"])
        self.plateau_patience = int(target["plateau_patience"])
        self.min_stable_epochs = int(target["min_stable_epochs"])
        self.min_delta = float(target["min_delta"])
        self.base_lrs = current_lrs

        if was_decaying:
            self.decay_start_epoch = self.last_epoch
            self.decay_epochs = self.total_epochs - self.last_epoch
            self._active_decay_end_epoch = self.total_epochs
            self.actual_decay_start_epoch = (
                self.last_epoch if prior_had_plateau_decay else None
            )
            self.decay_trigger = (
                prior_decay_trigger if prior_had_plateau_decay else None
            )
        else:
            configured_decay_start = int(target["decay_start_epoch"])
            self.decay_start_epoch = max(configured_decay_start, self.last_epoch)
            self.decay_epochs = self.total_epochs - self.decay_start_epoch
            self._active_decay_end_epoch = self.total_epochs
            self.actual_decay_start_epoch = None
            self.decay_trigger = None

        self.stable_epochs = max(0, self.decay_start_epoch - self.warmup_epochs)
        if plateau_policy_changed:
            self.plateau_bad_epochs = 0
            self.significant_improvement_reference = None
        self.last_validation_significant_improvement = False
        self._apply_schedule()
        return True

    def observe_validation(
        self,
        completed_epoch: int,
        monitor_loss: float,
    ) -> bool:
        """Track meaningful stable-phase gains and start decay after a plateau.

        Small improvements accumulate against a fixed significant-improvement
        reference. Warmup validation does not seed the reference or patience.
        """
        completed_epoch = int(completed_epoch)
        monitor_loss = float(monitor_loss)
        if not math.isfinite(monitor_loss):
            raise ValueError("WSD validation monitor must be finite.")
        self.last_validation_significant_improvement = False
        if self.plateau_patience == 0 or self.actual_decay_start_epoch is not None:
            return False
        if completed_epoch < self.warmup_epochs or completed_epoch >= self.decay_start_epoch:
            return False

        if self.significant_improvement_reference is None:
            self.significant_improvement_reference = monitor_loss
            self.plateau_bad_epochs = 0
            return False

        significant_improvement = (
            self.significant_improvement_reference - monitor_loss > self.min_delta
        )
        self.last_validation_significant_improvement = significant_improvement
        if significant_improvement:
            self.significant_improvement_reference = monitor_loss
            self.plateau_bad_epochs = 0
            return False

        self.plateau_bad_epochs = min(
            self.plateau_patience,
            self.plateau_bad_epochs + 1,
        )
        stable_epochs_completed = completed_epoch - self.warmup_epochs + 1
        if (
            stable_epochs_completed < self.min_stable_epochs
            or self.plateau_bad_epochs < self.plateau_patience
        ):
            return False

        self.actual_decay_start_epoch = min(self.last_epoch, self.decay_start_epoch)
        self.decay_trigger = "validation_plateau"
        # A plateau can move decay earlier while retaining the configured run horizon.
        self._active_decay_end_epoch = self.total_epochs
        self._apply_schedule()
        return True

    def set_significant_improvement_reference(
        self, value: float | None, *, reset_bad_epochs: bool = False
    ) -> None:
        """Restore a legacy WSD plateau baseline when migrating old state."""
        if value is None:
            self.significant_improvement_reference = None
            if reset_bad_epochs:
                self.plateau_bad_epochs = 0
            return
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("WSD significant-improvement reference must be finite.")
        self.significant_improvement_reference = value
        if reset_bad_epochs:
            self.plateau_bad_epochs = 0

    def state_dict(self) -> dict[str, object]:
        return {
            "state_version": self.state_version,
            **self.phase_plan,
            "base_lrs": list(self.base_lrs),
            "lr_multipliers": list(self.lr_multipliers),
            "last_epoch": self.last_epoch,
            "remaining_cooldown_epochs": self.remaining_cooldown_epochs,
            "active_decay_end_epoch": self.decay_end_epoch,
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        if normalize_il_scheduler_name(state_dict.get("scheduler_name")) != "wsd":
            raise ValueError("WSD cannot load a checkpoint from another scheduler.")
        # Versionless WSD checkpoints predate the explicit plateau baseline and
        # use the v1 migration path.
        saved_state_version = int(state_dict.get("state_version", 1))
        if saved_state_version not in {1, 2, 3, self.state_version}:
            raise ValueError("Unsupported WSD scheduler checkpoint state version.")

        saved_multipliers = [
            float(value) for value in state_dict.get("lr_multipliers", [])
        ]
        current_multipliers = [
            float(group.get("lr_multiplier", 1.0) or 1.0)
            for group in self.optimizer.param_groups
        ]
        if len(saved_multipliers) != len(current_multipliers) or any(
            not math.isclose(saved, current, rel_tol=1e-9, abs_tol=1e-12)
            for saved, current in zip(saved_multipliers, current_multipliers)
        ):
            raise ValueError(
                "WSD checkpoint parameter-group LR multipliers do not match "
                "the current optimizer."
            )

        plan = build_wsd_phase_plan(
            state_dict.get("total_epochs"),
            state_dict.get("warmup_pct"),
            state_dict.get("decay_fraction"),
            state_dict.get("plateau_patience", 0),
            state_dict.get("min_stable_epochs", self.min_stable_epochs),
            state_dict.get("min_delta", self.min_delta),
        )
        if saved_state_version >= 3:
            try:
                warmup_epochs = int(state_dict.get("warmup_epochs"))
                stable_epochs = int(state_dict.get("stable_epochs"))
                decay_epochs = int(state_dict.get("decay_epochs"))
                decay_start_epoch = int(state_dict.get("decay_start_epoch"))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("WSD checkpoint has invalid effective phase lengths.") from exc
            if not 0 <= warmup_epochs <= int(plan["warmup_epochs"]):
                raise ValueError("WSD checkpoint has an invalid effective warmup length.")
            if decay_epochs < 1 or decay_start_epoch < warmup_epochs:
                raise ValueError("WSD checkpoint has invalid effective decay settings.")
            if decay_start_epoch + decay_epochs != int(plan["total_epochs"]):
                raise ValueError("WSD checkpoint effective decay does not reach its target.")
            if stable_epochs != max(0, decay_start_epoch - warmup_epochs):
                raise ValueError("WSD checkpoint has an inconsistent stable phase length.")
            plan["warmup_epochs"] = warmup_epochs
            plan["stable_epochs"] = stable_epochs
            plan["decay_epochs"] = decay_epochs
            plan["decay_start_epoch"] = decay_start_epoch
        base_lrs = [float(value) for value in state_dict.get("base_lrs", [])]
        if len(base_lrs) != len(current_multipliers):
            raise ValueError("WSD checkpoint base learning rates do not match optimizer groups.")
        last_epoch = max(0, int(state_dict.get("last_epoch", 0)))
        actual_decay_start_epoch = state_dict.get("actual_decay_start_epoch")
        if actual_decay_start_epoch is not None:
            actual_decay_start_epoch = int(actual_decay_start_epoch)
        decay_trigger = state_dict.get("decay_trigger")
        if decay_trigger not in {None, "validation_plateau"}:
            raise ValueError("Unsupported WSD decay trigger in scheduler state.")
        plateau_bad_epochs = int(state_dict.get("plateau_bad_epochs", 0))
        if not 0 <= plateau_bad_epochs <= int(plan["plateau_patience"]):
            raise ValueError("WSD checkpoint has invalid validation patience.")
        significant_reference = state_dict.get("significant_improvement_reference")
        if significant_reference is not None:
            significant_reference = float(significant_reference)
            if not math.isfinite(significant_reference):
                raise ValueError(
                    "WSD checkpoint has an invalid significant-improvement reference."
                )
        active_decay_start_epoch = (
            actual_decay_start_epoch
            if actual_decay_start_epoch is not None
            else int(plan["decay_start_epoch"])
        )
        if actual_decay_start_epoch is not None and not (
            int(plan["warmup_epochs"])
            <= actual_decay_start_epoch
            <= int(plan["decay_start_epoch"])
        ):
            raise ValueError("WSD checkpoint has an invalid decay trigger epoch.")
        if saved_state_version >= 4:
            try:
                active_decay_end_epoch = int(state_dict.get("active_decay_end_epoch"))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("WSD checkpoint has an invalid active decay horizon.") from exc
            if not active_decay_start_epoch < active_decay_end_epoch <= int(plan["total_epochs"]):
                raise ValueError("WSD checkpoint has an invalid active decay horizon.")
        else:
            # Existing checkpoints keep the cooldown horizon they were saved with.
            active_decay_end_epoch = (
                active_decay_start_epoch + int(plan["decay_epochs"])
            )
        remaining_cooldown = max(0, active_decay_end_epoch - last_epoch)
        saved_remaining_cooldown = int(
            state_dict.get("remaining_cooldown_epochs", remaining_cooldown)
        )
        if remaining_cooldown != saved_remaining_cooldown:
            raise ValueError("WSD checkpoint remaining cooldown is inconsistent.")
        if actual_decay_start_epoch is None and decay_trigger is not None:
            raise ValueError("WSD checkpoint has a decay trigger without its epoch.")
        if actual_decay_start_epoch is not None and decay_trigger is None:
            raise ValueError("WSD checkpoint has a trigger epoch without its cause.")

        self._set_plan(plan)
        self.lr_multipliers = saved_multipliers
        self.base_lrs = base_lrs
        self.last_epoch = last_epoch
        self.plateau_bad_epochs = plateau_bad_epochs
        self.significant_improvement_reference = significant_reference
        self.last_validation_significant_improvement = False
        self.actual_decay_start_epoch = actual_decay_start_epoch
        self.decay_trigger = decay_trigger
        self._active_decay_end_epoch = active_decay_end_epoch
        self._apply_schedule()


def restore_legacy_wsd_plateau_reference(
    scheduler: WarmupStableDecayScheduler,
    scheduler_state: Mapping[str, object],
    *,
    best_monitor_loss: float | None,
    latest_monitor_loss: float | None = None,
) -> bool:
    """Migrate v1's shared best/plateau value to the v2 WSD reference.

    Returns True when a finite baseline was restored. If only the checkpoint's
    current monitor is available, stale v1 patience is cleared because its
    comparison baseline cannot be reconstructed.
    """
    try:
        state_version = int(scheduler_state.get("state_version", 1))
    except (TypeError, ValueError, OverflowError):
        state_version = 1
    if (
        # Version 3 introduced this independent baseline. Keep that migration
        # boundary fixed as later checkpoint versions add schedule fields.
        state_version >= 3
        or scheduler.significant_improvement_reference is not None
    ):
        return scheduler.significant_improvement_reference is not None

    candidates = (
        (scheduler_state.get("wsd_plateau_reference_loss"), False),
        (best_monitor_loss, False),
        (latest_monitor_loss, True),
    )
    for candidate, reset_bad_epochs in candidates:
        try:
            value = float(candidate)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            scheduler.set_significant_improvement_reference(
                value,
                reset_bad_epochs=reset_bad_epochs,
            )
            return True

    scheduler.set_significant_improvement_reference(None, reset_bad_epochs=True)
    return False
