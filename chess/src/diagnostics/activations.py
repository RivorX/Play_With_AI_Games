"""Measure post-activation channels and masked prediction quality on the same pass."""
from collections import defaultdict

import torch
from torch.overrides import TorchFunctionMode


class ActivationStats:
    def __init__(self) -> None:
        self.sum_abs = None
        self.count = None
        self.bad = None
        self.minimum = None
        self.maximum = None

    def add(self, output: torch.Tensor) -> None:
        if not torch.is_tensor(output) or output.ndim < 2:
            return
        values = output.detach().float()
        # Conv/linear channel or feature axis is dimension 1. Reduce batch and
        # spatial dimensions while keeping units separate.
        finite = torch.isfinite(values)
        reduce_dims = (0,) + tuple(range(2, values.ndim))
        safe = torch.where(finite, values.abs(), torch.zeros_like(values))
        sums = safe.sum(dim=reduce_dims)
        counts = finite.sum(dim=reduce_dims)
        minima = torch.where(finite, values, torch.full_like(values, float("inf"))).amin(dim=reduce_dims)
        maxima = torch.where(finite, values, torch.full_like(values, float("-inf"))).amax(dim=reduce_dims)
        bad = (~finite).any(dim=reduce_dims)
        if self.sum_abs is None:
            self.sum_abs = sums
            self.count = counts
            self.minimum = minima
            self.maximum = maxima
            self.bad = bad
        else:
            self.sum_abs += sums
            self.count += counts
            self.minimum = torch.minimum(self.minimum, minima)
            self.maximum = torch.maximum(self.maximum, maxima)
            self.bad |= bad

    def flags(self, quiet_ratio):
        means = self.sum_abs / self.count.clamp_min(1)
        valid = ~self.bad
        threshold = quiet_ratio * means[valid].mean()
        zero = valid & (self.minimum == 0) & (self.maximum == 0)
        constant = valid & ~zero & (self.minimum == self.maximum)
        quiet = valid & ~zero & ~constant & (means <= threshold)
        return {"zero": zero, "stałe": constant, "ciche": quiet, "NaN/Inf": self.bad}


class PostActivationCapture(TorchFunctionMode):
    """Capture functional ReLU/SiLU outputs under their owning module."""

    def __init__(self, stats):
        super().__init__()
        self.stats = stats
        self.module_stack = []
        self.call_counts = defaultdict(int)

    def reset_counts(self):
        self.call_counts.clear()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", "")
        if name in {"relu", "silu"} and self.module_stack:
            if torch.is_tensor(result) and result.ndim >= 2:
                module_name = self.module_stack[-1] or "model"
                call_key = (module_name, name)
                ordinal = self.call_counts[call_key]
                self.call_counts[call_key] += 1
                key = f"{module_name}.{name}#{ordinal}[{result.shape[1]}]"
                self.stats[key].add(result)
        return result


def _predictions(policy, value, samples):
    from .gradients import legal_mask
    legal = legal_mask(samples, policy.shape[1], policy.device)
    logp = policy.float().masked_fill(~legal, -torch.inf).log_softmax(1)
    wdl = value.float().log_softmax(1)
    predicted = logp.argmax(1)
    entropy = -(logp.exp() * logp.masked_fill(~legal, 0)).sum(1)
    idx = torch.arange(len(samples), device=policy.device)
    moves = torch.tensor([s.move for s in samples], device=policy.device)
    results = torch.tensor([s.wdl for s in samples], device=policy.device)
    finite = torch.isfinite(policy).all(1) & torch.isfinite(value).all(1)
    return torch.stack((
        finite, entropy, predicted == moves, -logp[idx, moves], -wdl[idx, results],
        wdl.argmax(1) == results,
    ), dim=1).cpu().tolist()


def analyze(model, batches, quiet_ratio, all_layers):
    stats = defaultdict(ActivationStats)
    capture = PostActivationCapture(stats)
    hooks = []
    groups = defaultdict(list)
    anomalies = []

    def post(_module, _inputs, _out):
        capture.module_stack.pop()

    try:
        for name, module in model.named_modules():
            def pre(_module, _inputs, n=name):
                capture.module_stack.append(n)
            hooks.append(module.register_forward_pre_hook(pre))
            hooks.append(module.register_forward_hook(post))
        with torch.inference_mode(), capture:
            for x, samples in batches:
                capture.reset_counts()
                policy, value = model(x, apply_log_softmax=False)
                for sample, metrics in zip(samples, _predictions(policy, value, samples)):
                    finite, entropy, correct, ce, wdl_ce, wdl_correct = metrics
                    if not finite:
                        anomalies.append({"fen": sample.fen, "phase": sample.phase})
                        continue
                    for phase in ("all", sample.phase):
                        groups[phase].append((
                            entropy, correct if sample.move >= 0 else None,
                            ce if sample.move >= 0 else None,
                            wdl_ce if sample.wdl >= 0 else None,
                            wdl_correct if sample.wdl >= 0 else None,
                        ))
    finally:
        for hook in hooks:
            hook.remove()
    if not stats:
        raise RuntimeError("Nie zarejestrowano żadnej aktywacji ReLU ani SiLU.")

    predictions = []
    for phase, entries in groups.items():
        row = {"phase": phase, "positions": len(entries)}
        for key, values in zip(("entropy", "policy_top1", "policy_ce", "wdl_ce", "wdl_top1"), zip(*entries)):
            valid = [v for v in values if v is not None]
            row[key] = sum(valid) / len(valid) if valid else None
        predictions.append(row)

    layers = []
    totals = defaultdict(int)
    for name, item in stats.items():
        row = {"layer": name, "channels": item.count.numel()}
        for label, mask in item.flags(quiet_ratio).items():
            indices = mask.nonzero().flatten().tolist()
            row[label] = len(indices)
            row[label + "_ids"] = ", ".join(map(str, indices))
            totals[label] += len(indices)
        layers.append(row)
    print(f"  Kanały po aktywacji: {sum(row['channels'] for row in layers)} | "
          + " | ".join(f"{k}: {v}" for k, v in totals.items()))
    print(f"  Pozycje z NaN/Inf na wyjściu: {len(anomalies)}")
    ranked = sorted(layers, key=lambda row: (row["NaN/Inf"], sum(row[k] for k in totals)), reverse=True)
    for row in ranked if all_layers else ranked[:5]:
        details = [f"{k}={row[k]} [{row[k + '_ids']}]" for k in totals if row[k]]
        if details or all_layers:
            print(f"  {row['layer']}  " + (", ".join(details) or "OK"))
    return {"activations": layers, "predictions": predictions, "nonfinite_outputs": anomalies}

