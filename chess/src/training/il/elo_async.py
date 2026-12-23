"""Async/sync Elo coordination for IL training."""

import copy
import gc
import json
import multiprocessing as mp
import queue
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.model import create_model, normalize_state_dict_keys
from src.evaluation.elo_trend import TrainingEloHistory
from src.evaluation.elo_runner import (
    elo_inconclusive_lines,
    elo_rating_method_line,
    run_elo_check,
)


def _resolve_async_device(main_device, configured_value):
    """Resolve async Elo worker device (`cpu`, `cuda`, or `same`)."""
    value = str(configured_value).strip().lower()
    if value in {"same", ""}:
        resolved = main_device
    elif value == "cuda":
        resolved = torch.device("cuda")
    else:
        resolved = torch.device("cpu")

    if resolved.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return resolved


def _snapshot_model_state_cpu(model):
    """Create an immutable CPU snapshot of model weights for async Elo."""
    normalized_state = normalize_state_dict_keys(model.state_dict())
    return {
        key: tensor.detach().to(device="cpu", copy=True)
        for key, tensor in normalized_state.items()
    }


def _async_elo_worker(
    epoch_num,
    model_state_cpu,
    model_spec,
    config_snapshot,
    elo_config_snapshot,
    worker_device_str,
    result_queue,
    cancel_event,
):
    """Background Elo estimation worker for IL (thread target)."""
    worker_model = None
    worker_device = torch.device("cpu")
    try:
        if cancel_event is not None and cancel_event.is_set():
            result_queue.put(
                {
                    "epoch": int(epoch_num),
                    "cancelled": True,
                }
            )
            return

        worker_config = copy.deepcopy(config_snapshot)
        worker_config.setdefault("model", {})
        worker_config["model"]["print_summary"] = False
        worker_config.setdefault("hardware", {})

        worker_device = torch.device(worker_device_str)
        if worker_device.type == "cuda" and not torch.cuda.is_available():
            worker_device = torch.device("cpu")
        worker_config["hardware"]["device"] = worker_device.type
        if worker_device.type == "cpu":
            worker_config["hardware"]["use_compile"] = False

        # The run config may contain a resumed checkpoint's filename tag (for
        # example ``latest``), which is not the architecture contract. Preserve
        # the exact immutable contract from the training model when rebuilding
        # the background Elo copy.
        worker_model = create_model(
            worker_config,
            model_spec=model_spec,
        ).to(worker_device)
        worker_model = worker_model.to(memory_format=torch.channels_last)
        worker_model.load_state_dict(model_state_cpu)
        worker_model.eval()

        elo_result = run_elo_check(
            worker_model,
            worker_config,
            worker_device,
            elo_config_snapshot,
            stop_event=cancel_event,
        )
        result_queue.put(
            {
                "epoch": int(epoch_num),
                "result": elo_result,
                "device": worker_device.type,
            }
        )
    except KeyboardInterrupt:
        result_queue.put(
            {
                "epoch": int(epoch_num),
                "cancelled": True,
            }
        )
    except Exception as exc:
        result_queue.put(
            {
                "epoch": int(epoch_num),
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
                "device": worker_device.type,
            }
        )
    finally:
        try:
            del worker_model
            del model_state_cpu
        except Exception:
            pass
        gc.collect()
        if worker_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


class ILEloCoordinator:
    """Coordinates periodic Elo estimation (sync or async) for IL."""

    def __init__(self, model, config, device, elo_config_il, logger):
        self.model = model
        self.config = config
        self.device = device
        self.logger = logger
        self.elo_config = dict(elo_config_il or {})

        self.eval_every = int(self.elo_config.get("eval_every", 5) or 0)
        self.enabled = self.eval_every > 0
        if not self.enabled:
            self.eval_every = 0
        self.async_enabled = bool(self.elo_config.get("async_in_il", True)) if self.enabled else False
        self.async_device = _resolve_async_device(device, self.elo_config.get("async_device", "cpu"))
        self.shutdown_wait_sec = float(self.elo_config.get("async_wait_on_shutdown_sec", 0.0))
        self.process_restart_limit = max(
            0,
            int(
                self.elo_config.get(
                    "il_async_process_restart_limit",
                    self.elo_config.get("async_process_restart_limit", 1),
                )
                or 0
            ),
        )

        self.mp_context = mp.get_context("spawn")
        self.result_queue = self.mp_context.Queue()
        self.worker_process = None
        self.worker_epoch = None
        self.worker_cancel_event = None
        self.worker_payload = None
        self.worker_restart_count = 0
        self.last_estimated_elo = None
        self.elo_history = TrainingEloHistory()
        self.sync_uncertainty = {}
        try:
            _, previous_elo = self.logger.get_latest_estimated_elo_with_epoch()
            if previous_elo is not None:
                self.last_estimated_elo = float(previous_elo)
        except Exception:
            pass

    def _append_async_event(self, payload, status, elo_result=None):
        """Persist the compact result/error payload beside this run's CSV."""
        csv_path = getattr(self.logger, "csv_path", None)
        if csv_path is None:
            return
        try:
            csv_path = Path(csv_path)
            event_path = csv_path.with_name(f"{csv_path.stem}_elo_events.jsonl")
            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "epoch": int(payload.get("epoch", -1)),
                "status": str(status),
                "device": payload.get("device"),
                "error": payload.get("error"),
                "error_type": payload.get("error_type"),
                "result": elo_result,
            }
            event_path.parent.mkdir(parents=True, exist_ok=True)
            with event_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                handle.flush()
        except Exception as exc:
            print(f"     [async] Could not persist Elo event: {type(exc).__name__}: {exc}")

    @staticmethod
    def _inconclusive_detail(elo_result):
        total = elo_result.get("total_games")
        rating_games = elo_result.get("rating_games")
        range_status = elo_result.get("rating_range_status")
        stop_reason = elo_result.get("precision_stop_reason")
        details = []
        if total is not None:
            details.append(f"{int(total)} valid games")
        if rating_games is not None:
            details.append(f"{int(rating_games)} rating games")
        if range_status:
            details.append(f"range={range_status}")
        if stop_reason:
            details.append(f"stop={stop_reason}")
        failed_games = elo_result.get("failed_games")
        if failed_games is not None:
            details.append(f"failed={int(failed_games)}")
        failure_counts = elo_result.get("game_failure_counts")
        if isinstance(failure_counts, dict) and failure_counts:
            counts = ", ".join(
                f"{key}:{int(value)}"
                for key, value in sorted(failure_counts.items())
            )
            details.append(f"failures=[{counts}]")
        failure_examples = elo_result.get("game_failure_examples")
        if isinstance(failure_examples, dict) and failure_examples:
            details.append(f"example={next(iter(failure_examples.values()))}")
        error_detail = elo_result.get("error_detail")
        if error_detail:
            details.append(str(error_detail))
        bracket = elo_result.get("rating_bracket")
        if isinstance(bracket, (list, tuple)) and len(bracket) == 2:
            details.append(f"bracket={bracket[0]}-{bracket[1]}")
        return ", ".join(details) or "the estimator returned no rating diagnostics"

    def print_startup_summary(self, verbose=False):
        """Print runtime Elo configuration."""
        if not self.enabled or not verbose:
            return
        print(
            f"Elo eval: every {self.eval_every} ep, "
            "levels=auto from Stockfish UCI_Elo, "
            f"initial focus={self.elo_config.get('adaptive_focus_games_per_level', 32)}/level, "
            f"mcts={self.elo_config.get('use_mcts', False)}"
        )
        if self.async_enabled:
            print(
                f"Elo async (IL): enabled, worker_device={self.async_device.type}, "
                "training continues while Elo is running"
            )

    def is_due(self, epoch_num):
        """Return True if Elo should run for given epoch number (1-based)."""
        return self.enabled and self.eval_every > 0 and (int(epoch_num) % self.eval_every == 0)

    def poll_results(self):
        """Collect finished async Elo jobs, write CSV backfills, refresh PNG if needed."""
        any_new_elo = False

        while True:
            try:
                payload = self.result_queue.get_nowait()
            except queue.Empty:
                break

            result_epoch = int(payload.get("epoch", -1))
            worker_error = payload.get("error")
            if payload.get("cancelled"):
                self._append_async_event(payload, "cancelled")
                print(f"     [async] Elo cancelled for epoch {result_epoch}.")
            elif worker_error:
                self._append_async_event(payload, "worker_error")
                print(f"     [async] Elo failed for epoch {result_epoch}: {worker_error}")
            else:
                elo_result = payload.get("result", {}) or {}
                estimated_elo = elo_result.get("estimated_elo")
                if estimated_elo is not None:
                    self.elo_history.record(result_epoch, elo_result)
                    self._append_async_event(payload, "estimated", elo_result)
                    self.last_estimated_elo = float(estimated_elo)
                    self.logger.record_estimated_elo(
                        result_epoch,
                        estimated_elo,
                        update_csv=True,
                        std_error=elo_result.get("elo_std_error"),
                        ci95=elo_result.get("elo_ci95"),
                    )
                    print(f"     [async] Epoch {result_epoch} Estimated Elo: {estimated_elo}")
                    method_line = elo_rating_method_line(elo_result, indent="       ")
                    if method_line:
                        print(method_line)
                    if elo_result.get("elo_std_error") is not None:
                        ci = elo_result.get("elo_ci95")
                        ci_str = f", approx. 95% CI {ci[0]}-{ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
                        ladder = "adaptive" if elo_result.get("adaptive") else "fixed"
                        print(f"       uncertainty: ±{elo_result['elo_std_error']} Elo SE{ci_str} ({ladder} ladder)")
                    for lvl, res in sorted(elo_result.get("results", {}).items()):
                        score_str = f"W{res['wins']}/D{res['draws']}/L{res['losses']}"
                        games = int(res.get("games", res["wins"] + res["draws"] + res["losses"]) or 0)
                        print(f"       vs SF {lvl}: {score_str} (score: {res['score']:.0%}, n={games})")
                    print(f"       time {elo_result['total_time']:.1f}s ({elo_result['total_games']} games)")
                    any_new_elo = True
                elif elo_result.get("error"):
                    self._append_async_event(payload, "estimator_error", elo_result)
                    print(
                        f"     [async] Elo failed for epoch {result_epoch}: "
                        f"{elo_result['error']} ({self._inconclusive_detail(elo_result)})"
                    )
                    for line in elo_inconclusive_lines(elo_result, indent="       "):
                        print(line)
                elif elo_result.get("cancelled"):
                    self._append_async_event(payload, "cancelled", elo_result)
                    print(f"     [async] Elo cancelled for epoch {result_epoch}.")
                elif elo_result.get("skipped"):
                    self._append_async_event(payload, "skipped", elo_result)
                    reason = elo_result.get("skip_reason") or "no reason supplied"
                    print(f"     [async] Elo skipped for epoch {result_epoch}: {reason}")
                else:
                    self._append_async_event(payload, "inconclusive", elo_result)
                    print(f"     [async] Epoch {result_epoch} Elo: no official point rating")
                    for line in elo_inconclusive_lines(elo_result, indent="       "):
                        print(line)

            if self.worker_epoch == result_epoch:
                self._clear_finished_worker()

        # Defensive cleanup in case worker ended without queue payload.
        if self.worker_process is not None and not self.worker_process.is_alive() and self.worker_epoch is not None:
            exitcode = getattr(self.worker_process, "exitcode", None)
            reason = f"process exited without payload (exitcode={exitcode})"
            if not self._restart_worker(reason):
                failed_epoch = int(self.worker_epoch)
                self._append_async_event(
                    {"epoch": failed_epoch, "error": reason, "error_type": "worker_exit"},
                    "worker_exit",
                )
                print(f"     [async] Elo worker for epoch {self.worker_epoch} finished without payload.")
                self._clear_finished_worker()

        if any_new_elo:
            self.logger.plot()

    def _close_worker_process(self, terminate_alive=False):
        worker = self.worker_process
        if worker is not None:
            try:
                worker.join(timeout=0.2)
            except Exception:
                pass
            try:
                if terminate_alive and worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=0.5)
            except Exception:
                pass
            try:
                close = getattr(worker, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass

    def _clear_finished_worker(self):
        self._close_worker_process(terminate_alive=True)
        self.worker_epoch = None
        self.worker_process = None
        self.worker_cancel_event = None
        self.worker_payload = None
        self.worker_restart_count = 0

    def _launch_worker_process(self, payload, restart_count=0):
        epoch_num = int(payload["epoch"])
        cancel_event = self.mp_context.Event()
        worker = self.mp_context.Process(
            target=_async_elo_worker,
            args=(
                epoch_num,
                payload["model_state_cpu"],
                payload["model_spec"],
                payload["worker_config"],
                payload["worker_elo_cfg"],
                payload["worker_device_str"],
                self.result_queue,
                cancel_event,
            ),
            name=f"il-elo-epoch-{epoch_num}-try-{restart_count + 1}",
        )
        worker.start()
        self.worker_process = worker
        self.worker_epoch = epoch_num
        self.worker_cancel_event = cancel_event
        self.worker_payload = payload
        self.worker_restart_count = int(restart_count)
        return worker

    def _restart_worker(self, reason):
        if self.worker_payload is None:
            return False
        if self.worker_restart_count >= self.process_restart_limit:
            return False

        epoch_num = int(self.worker_epoch or self.worker_payload.get("epoch", -1))
        next_restart = self.worker_restart_count + 1
        print(
            f"     [async] Elo process for epoch {epoch_num} died ({reason}); "
            f"restarting {next_restart}/{self.process_restart_limit}."
        )
        payload = self.worker_payload
        self._close_worker_process(terminate_alive=True)
        self.worker_process = None
        self.worker_cancel_event = None
        self._launch_worker_process(payload, restart_count=next_restart)
        return True

    def start_async(self, epoch_num):
        """Start async Elo job if worker is available."""
        if not self.async_enabled:
            return False

        if self.worker_process is not None and self.worker_process.is_alive():
            print(
                f"     [async] Worker busy (epoch {self.worker_epoch}); "
                f"skipping new Elo launch for epoch {epoch_num}."
            )
            return False
        if self.worker_process is not None:
            self._clear_finished_worker()

        model_state_cpu = _snapshot_model_state_cpu(self.model)
        model_spec = copy.deepcopy(getattr(self.model, "model_spec", None))
        if not isinstance(model_spec, dict):
            raise ValueError("Async IL Elo requires the training model's model_spec")
        worker_config = copy.deepcopy(self.config)
        worker_elo_cfg = dict(self.elo_config)
        worker_elo_cfg.setdefault("prioritize_training", True)
        worker_elo_cfg.setdefault("reserve_dataloader_workers", True)
        worker_elo_cfg.setdefault("free_threads_utilization", 0.8)
        worker_elo_cfg.setdefault("stockfish_priority", "below_normal")
        worker_elo_cfg.setdefault("stockfish_hide_window", True)
        worker_elo_cfg.setdefault("max_error_logs_per_type", 8)
        if self.last_estimated_elo is not None:
            worker_elo_cfg["adaptive_initial_elo"] = float(self.last_estimated_elo)
            worker_elo_cfg["adaptive_initial_elo_source"] = "previous IL Elo measurement"
        payload = {
            "epoch": int(epoch_num),
            "model_state_cpu": model_state_cpu,
            "model_spec": model_spec,
            "worker_config": worker_config,
            "worker_elo_cfg": worker_elo_cfg,
            "worker_device_str": self.async_device.type,
        }
        self._launch_worker_process(payload, restart_count=0)
        print(
            f"     [async] Started Elo process for epoch {epoch_num} on {self.async_device.type}. "
            "Training continues."
        )
        return True

    def evaluate_if_due(self, epoch_num):
        """Run/schedule Elo for epoch and return sync `estimated_elo` or None."""
        self.sync_uncertainty = {}
        if not self.is_due(epoch_num):
            return None

        if self.async_enabled:
            self.poll_results()
            self.start_async(epoch_num)
            return None

        print("\n     Estimating Elo (vs Stockfish)...")
        runtime_elo_config = dict(self.elo_config)
        if self.last_estimated_elo is not None:
            runtime_elo_config["adaptive_initial_elo"] = float(self.last_estimated_elo)
            runtime_elo_config["adaptive_initial_elo_source"] = "previous IL Elo measurement"
        elo_result = run_elo_check(self.model, self.config, self.device, runtime_elo_config)
        if elo_result.get("cancelled"):
            raise KeyboardInterrupt
        estimated_elo = elo_result.get("estimated_elo")
        if estimated_elo is not None:
            self.elo_history.record(epoch_num, elo_result)
            ci = elo_result.get("elo_ci95") or (None, None)
            self.sync_uncertainty = {
                "estimated_elo_se": elo_result.get("elo_std_error"),
                "estimated_elo_ci95_low": ci[0],
                "estimated_elo_ci95_high": ci[1],
            }
            self._append_async_event({"epoch": epoch_num, "device": str(self.device)}, "estimated", elo_result)
            self.last_estimated_elo = float(estimated_elo)
            print(f"     Estimated Elo: {estimated_elo}")
            method_line = elo_rating_method_line(elo_result, indent="       ")
            if method_line:
                print(method_line)
            if elo_result.get("elo_std_error") is not None:
                ci = elo_result.get("elo_ci95")
                ci_str = f", approx. 95% CI {ci[0]}-{ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
                ladder = "adaptive" if elo_result.get("adaptive") else "fixed"
                print(f"       uncertainty: ±{elo_result['elo_std_error']} Elo SE{ci_str} ({ladder} ladder)")
            for lvl, res in sorted(elo_result.get("results", {}).items()):
                score_str = f"W{res['wins']}/D{res['draws']}/L{res['losses']}"
                games = int(res.get("games", res["wins"] + res["draws"] + res["losses"]) or 0)
                print(f"       vs SF {lvl}: {score_str} (score: {res['score']:.0%}, n={games})")
            print(f"       time {elo_result['total_time']:.1f}s ({elo_result['total_games']} games)")
        elif "error" not in elo_result and not elo_result.get("skipped"):
            print("     Elo estimation: no official point rating")
            for line in elo_inconclusive_lines(elo_result, indent="       "):
                print(line)
        return estimated_elo

    def shutdown(self, interrupted=False):
        """Handle outstanding async Elo job at shutdown."""
        self.poll_results()
        if not self.async_enabled or self.worker_process is None or not self.worker_process.is_alive():
            return

        if interrupted and self.worker_cancel_event is not None:
            self.worker_cancel_event.set()
            print(f"Cancelling async Elo worker for epoch {self.worker_epoch}...")

        # Normal shutdown with zero wait should still request cancellation,
        # otherwise nested worker pools/processes can keep Python alive.
        if (not interrupted) and self.shutdown_wait_sec <= 0 and self.worker_cancel_event is not None:
            self.worker_cancel_event.set()
            print(
                f"Cancelling async Elo worker for epoch {self.worker_epoch} "
                "(shutdown wait=0)."
            )

        if (not interrupted) and self.shutdown_wait_sec > 0:
            print(
                f"Waiting up to {self.shutdown_wait_sec:.1f}s for async Elo "
                f"(epoch {self.worker_epoch})..."
            )
            self.worker_process.join(timeout=self.shutdown_wait_sec)
            self.poll_results()
        elif (not interrupted) and self.shutdown_wait_sec <= 0:
            # Give worker a brief chance to observe cancellation and exit.
            self.worker_process.join(timeout=1.0)
            self.poll_results()
        elif interrupted:
            # On Ctrl+C wait briefly so worker can stop and flush result queue.
            self.worker_process.join(timeout=2.0)
            self.poll_results()

        if self.worker_process is not None and self.worker_process.is_alive():
            print(
                f"Async Elo for epoch {self.worker_epoch} still running; "
                "terminating worker process."
            )
            try:
                self.worker_process.terminate()
                self.worker_process.join(timeout=1.0)
            except Exception:
                pass
        self._clear_finished_worker()
