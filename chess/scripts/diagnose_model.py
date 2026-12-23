"""Offline diagnostic CLI for V9 and V10. Run without arguments for the menu."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

CHESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHESS_DIR))

from src.diagnostics import activations
from src.models.checkpoints import load_checkpoint_file, normalize_state_dict_keys
from src.models.registry import create_model, resolve_model_spec

# Positions for the main pass, ablation (including calibration), gradients.
PROFILES = {"quick": (4096, 128, 64), "standard": (32768, 512, 256),
            "research": (100000, 2048, 1024)}
TESTS = ("activations", "features", "inputs", "ablation", "gradients")


def load_model(path, config_path, device):
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.setdefault("model", {})["print_summary"] = False
    checkpoint = load_checkpoint_file(path, "cpu")
    spec = resolve_model_spec(config, checkpoint)
    if spec["architecture_id"] not in {"se_cnn_v9", "nested_cnn_v10"}:
        raise ValueError(f"Obsługiwane są tylko V9/V10, checkpoint: {spec['architecture_id']}")
    model = create_model(config, model_spec=spec)
    state = normalize_state_dict_keys(checkpoint["model_state_dict"], set(model.state_dict()))
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Nieoczekiwane wagi checkpointu: {incompatible.unexpected_keys[:8]}")
    allowed_missing = {"search_q_fc.weight", "search_q_fc.bias", "moves_left_fc.weight", "moves_left_fc.bias"}
    missing_core = sorted(set(incompatible.missing_keys) - allowed_missing)
    if missing_core:
        raise ValueError(f"Brakujące wymagane wagi checkpointu: {missing_core[:12]}")
    if incompatible.missing_keys:
        print(f"Opcjonalne wagi nieobecne: {incompatible.missing_keys}")

    return model.to(device).eval(), spec, checkpoint.get("epoch"), incompatible.missing_keys


def batches(samples, size, device):
    for start in range(0, len(samples), size):
        rows = samples[start:start + size]
        x = torch.as_tensor(np.stack([s.x for s in rows]), dtype=torch.float32, device=device)
        yield x, rows


def diagnose(path, args):
    from src.diagnostics.data import load_samples

    started = time.monotonic()
    torch.manual_seed(args.seed)
    model, spec, epoch, missing = load_model(path, args.config, args.device)
    print(f"\n{path} | {spec['architecture_id']} | {args.device}", flush=True)
    samples = load_samples(spec, args.source, args.positions, args.seed)
    if not samples:
        raise ValueError("Brak pozycji do analizy.")
    digest = hashlib.sha256()
    for s in samples:
        if not len(s.legal) or (s.move != -1 and s.move not in s.legal) or s.wdl not in (-1, 0, 1, 2):
            raise ValueError(f"Niespójne etykiety dla {s.fen}")
        digest.update(f"{s.fen}|{s.move}|{s.wdl}\n".encode())
    metadata = {
        "architecture": spec["architecture_id"], "epoch": epoch,
        "checkpoint": str(path.resolve()), "device": str(args.device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "missing_optional": ", ".join(missing), "profile": args.profile,
        "source": args.source, "seed": args.seed, "positions": len(samples),
        "positions_sha256": digest.hexdigest(), "batch_size": args.batch_size,
        "policy_targets": sum(int(s.move >= 0) for s in samples),
        "wdl_targets": sum(int(s.wdl >= 0) for s in samples),
        "quiet_ratio": args.quiet_ratio, "extended": args.extended,
        "games": len({s.game_id for s in samples if s.game_id >= 0}),
        "tests": ", ".join(args.tests),
    }
    print(f"  Pozycje: {len(samples)} | ruchy: {metadata['policy_targets']} | "
          f"WDL: {metadata['wdl_targets']} | próbka {digest.hexdigest()[:12]}")
    tables = {}
    for test in args.tests:
        print(f"  [{test}]", flush=True)
        if test == "activations":
            result = activations.analyze(model, batches(samples, args.batch_size, args.device),
                                         args.quiet_ratio, args.all_layers)
        elif test == "features":
            from src.diagnostics import features
            result = features.analyze(model, batches(samples, args.batch_size, args.device))
        elif test == "inputs":
            from src.diagnostics import inputs
            subset = inputs.select(samples, spec, args.input_positions, args.seed)
            metadata["input_positions"] = len(subset)
            result = inputs.analyze(model, spec, batches(subset, args.batch_size, args.device))
        elif test == "ablation":
            from src.diagnostics import ablation
            subset = samples[:args.ablation_positions]
            metadata["ablation_positions"] = len(subset)
            if len(subset) < 2:
                raise ValueError("Ablacja wymaga przynajmniej dwóch pozycji.")
            size = min(args.batch_size, len(subset) // 2)
            result = ablation.analyze(model, list(batches(subset, size, args.device)),
                                      args.extended, args.seed)
        elif test == "gradients":
            from src.diagnostics import gradients
            subset = samples[:args.gradient_positions]
            metadata["gradient_positions"] = len(subset)
            metadata["diagnostic_update_lr"] = args.update_lr
            result = gradients.analyze(model, list(batches(subset, args.batch_size, args.device)),
                                       args.update_lr)
        if tables.keys() & result.keys():
            raise RuntimeError(f"Powtórzona nazwa tabeli w {test}")
        tables.update(result)
        print(f"  Zebrano {sum(len(rows) for rows in result.values())} wierszy w {len(result)} tabelach.")
    metadata["seconds"] = round(time.monotonic() - started, 2)
    return {"name": str(path), "metadata": metadata, "tables": tables}


def menu():
    root = CHESS_DIR / "models"
    paths = sorted((p for p in root.rglob("*.pt") if ".replay." not in p.name),
                   key=lambda p: (len(p.parts), str(p)))
    if not paths:
        raise ValueError(f"Brak checkpointów w {root}.")
    for i, path in enumerate(paths, 1):
        print(f"{i:3}. {path.relative_to(root)}")
    choices = [int(n) for n in input("Numery modeli (np. 1,2): ").split(",")]
    if any(n < 1 or n > len(paths) for n in choices):
        raise ValueError("Nieprawidłowy numer modelu.")
    return [paths[n - 1] for n in dict.fromkeys(choices)]


def main():
    parser = argparse.ArgumentParser(description="Diagnostyka checkpointów V9/V10. Bez ścieżek otwiera menu.")
    parser.add_argument("checkpoint", type=Path, nargs="*")
    parser.add_argument("--config", type=Path, default=CHESS_DIR / "config" / "default.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--profile", choices=PROFILES, help="quick / standard / research")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--source", default="auto", help="auto, random lub ścieżka do danych")
    parser.add_argument("--positions", type=int)
    parser.add_argument("--ablation-positions", type=int)
    parser.add_argument("--input-positions", type=int, help="limit pozycji do testu wrażliwości wejść")
    parser.add_argument("--gradient-positions", type=int)
    parser.add_argument("--extended", action="store_true", help="rozszerzona siatka ablacji")
    parser.add_argument("--update-lr", type=float, help="hipotetyczna względna zmiana wag dla prostego kroku SGD")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet-ratio", type=float, default=0.01)
    parser.add_argument("--all-layers", action="store_true", help="wszystkie aktywacje również w terminalu")
    parser.add_argument("--output", type=Path, help="katalog na nowy raport")
    args = parser.parse_args()
    if not args.checkpoint:
        if not sys.stdin.isatty():
            parser.error("Podaj ścieżkę checkpointu lub uruchom w terminalu interaktywnym.")
        args.checkpoint = menu()
        if not args.profile:
            for i, (name, sizes) in enumerate(PROFILES.items(), 1):
                print(f"{i}. {name} ({sizes[0]} pozycji)")
            choice = input("Profil [1]: ").strip() or "1"
            args.profile = dict(enumerate(PROFILES, 1)).get(int(choice))
            if not args.profile:
                parser.error("Nieprawidłowy profil.")
    args.profile = args.profile or "quick"
    for field, default in zip(("positions", "ablation_positions", "gradient_positions"), PROFILES[args.profile]):
        if getattr(args, field) is None:
            setattr(args, field, default)
    if args.input_positions is None:
        args.input_positions = PROFILES[args.profile][1]
    if min(args.positions, args.input_positions, args.ablation_positions, args.gradient_positions, args.batch_size) < 1:
        parser.error("Rozmiary próbek i batcha muszą być dodatnie.")
    if not 0 < args.quiet_ratio < 1 or (args.update_lr is not None and not 0 < args.update_lr < float("inf")):
        parser.error("Wymagany próg z (0, 1) i dodatni, skończony learning rate.")
    args.tests = list(dict.fromkeys(args.tests))
    if args.update_lr and "gradients" not in args.tests:
        parser.error("--update-lr wymaga testu gradients.")
    output = args.output or CHESS_DIR / "logs" / "diagnostics" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Wybierz pusty katalog raportu.")
    from src.diagnostics.report import write_report
    from src.diagnostics.data import resolve_source
    args.source = resolve_source(args.source)
    print(f"Dane: {args.source}", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    runs = [diagnose(path, args) for path in args.checkpoint]
    if len({r["metadata"]["positions_sha256"] for r in runs}) > 1:
        print("Uwaga: próbki różnią się między modelami. Sprawdź źródło i etykiety.")
    print(f"Raport: {write_report(output, runs)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        sys.exit(f"Błąd diagnostyki: {exc}")

