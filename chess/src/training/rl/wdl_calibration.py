"""One-time WDL calibration for the transition from smoothed IL targets to RL."""

import torch
import torch.nn.functional as F

from .batch import ReplayBatch
from .correction_audit import _model_outputs, _training_aux_owner


def _rescale_wdl(rows, scale, draw_scale):
    """Transform logits or affine rows, preserving W/L symmetry and common offsets."""
    win, draw, loss = rows.unbind(0)
    center = (win + loss) * 0.5
    gap = (win - loss) * (0.5 * scale)
    return torch.stack((center + gap, center + draw_scale * (draw - center), center - gap))


def _fit_wdl(logits, classes, fit_count, fit_games, *, separate_scales):
    """Separate the decisive W/L margin from the evidence for a draw."""
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite WDL logits during IL to RL calibration")
    fit, check = logits[:fit_count], logits[fit_count:]
    win, draw, loss = fit.unbind(1)
    margin = (win - loss) * 0.5
    draw_evidence = draw - (win + loss) * 0.5
    outcome = 1 - classes[:fit_count].float()
    draws = outcome == 0
    if separate_scales:
        scales = torch.cartesian_prod(torch.linspace(1., 5., 17), torch.linspace(1., 3., 5))
    else:
        scales = torch.linspace(1., 3., 9)[:, None].expand(-1, 2)
    signed = scales[:, :1] * margin
    decisive = torch.logaddexp(signed, -signed)
    draw_odds = scales[:, 1:] * draw_evidence - decisive

    def draw_intercept(odds, rate):
        # The derivative of draw cross-entropy is mean P(draw) - observed rate.
        lo, hi = odds.new_full((len(odds), 1), -1.), odds.new_ones((len(odds), 1))
        for _ in range(10):
            mid = (lo + hi) * 0.5
            predicted = (odds + mid).sigmoid().mean(1, keepdim=True)
            lo = torch.where(predicted <= rate, mid, lo)
            hi = torch.where(predicted >= rate, mid, hi)
        return (lo + hi) * 0.5

    rate = draws.float().mean()
    odds = draw_odds + draw_intercept(draw_odds, rate)
    # Exact three-way CE = draw-vs-decisive CE plus conditional W/L CE.
    losses = F.softplus(odds) - draws.float() * odds
    losses += (~draws) * (decisive - signed * outcome)
    best = losses.mean(1).argmin()
    scale, draw_scale = scales[best].tolist()
    # Correlated plies are not independent observations of the draw rate.
    # Give the IL prediction the weight of 64 games for a small first generation.
    prior = fit.softmax(1)[:, 1].mean()
    rate = (fit_games * rate + 64 * prior) / (fit_games + 64)
    bias = float(draw_intercept(draw_odds[best].unsqueeze(0), rate).item())
    adjusted = _rescale_wdl(check.T, scale, draw_scale).T
    adjusted[:, 1] += bias
    labels = classes[fit_count:]
    target = F.one_hot(labels, 3).float()

    def errors(predictions):
        brier = (predictions.softmax(1) - target).square().sum(1).mean()
        return float(F.cross_entropy(predictions, labels)), float(brier)

    ce, brier = errors(check)
    new_ce, new_brier = errors(adjusted)
    return {
        "scale": scale, "draw_scale": draw_scale, "draw_bias": bias,
        "ce_before": ce, "ce_after": new_ce,
        "brier_before": brier, "brier_after": new_brier,
        "accepted": new_ce < ce - 1e-5 and new_brier < brier - 1e-5,
    }


@torch.no_grad()
def calibrate_il_wdl(model, replay, config, device, *, seed, separate_scales=False):
    """Use only the learner replay. Never fit on arena or audit positions."""
    owner = _training_aux_owner(model)
    rl = config["reinforcement_learning"]
    bn_weight = 0.0
    if getattr(owner, "supports_training_aux", False):
        model_cfg = getattr(owner, "model_config", None) or config.get("model", {})
        bn_weight = float(rl.get("bn_value_head_loss_weight", model_cfg.get("bn_head_loss_weight", 0.8)))
    branches = {}
    for name, attr, active in (("main", "value_fc2", bn_weight < 1.0),
                               ("bn", "bn_value_fc2", bn_weight > 0.0)):
        if not active:
            continue
        layer = getattr(owner, attr, None)
        if not isinstance(layer, torch.nn.Linear) or layer.out_features != 3 or layer.bias is None:
            return {"reason": f"unsupported_wdl_projection_{attr}"}
        branches[name] = (layer, [])
    split = replay.wdl_calibration_split(seed=seed)
    if split is None:
        return {"reason": "insufficient_completed_games_or_outcome_diversity"}
    fit, check, fit_games = split
    if min(len(fit), len(check)) < 128:
        return {"reason": "insufficient_completed_positions"}
    hardware = config["hardware"]
    amp = device.type == "cuda" and hardware.get("use_amp", True)
    dtype = torch.bfloat16 if hardware.get("use_bfloat16", False) else torch.float16
    classes = []
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for rows in (fit, check):
            for start in range(0, len(rows), 512):
                batch = ReplayBatch.from_tuple(replay.sample_from_indices(rows[start:start + 512]))
                boards = batch.boards.to(device, dtype=torch.float32, memory_format=torch.channels_last)
                with torch.amp.autocast(device.type, enabled=amp, dtype=dtype):
                    _, wdl, _, bn_wdl = _model_outputs(model, boards, use_batch_stats_for_bn=True)
                for name, (_, logits) in branches.items():
                    prediction = wdl if name == "main" else bn_wdl
                    if prediction is None:
                        raise RuntimeError(f"Missing WDL logits for active calibration branch {name!r}")
                    logits.append(prediction.float().cpu())
                classes.append(1 - batch.value_targets.flatten().sign().long())
    finally:
        # V10 switches reparameterized convolutions in train(), not just via
        # the training attribute. Restore mixed modes in parent-first order.
        model.train(modes[0][1])
        for module, training in modes[1:]:
            if module.training != training:
                module.train(training)

    targets = torch.cat(classes)
    report = {"fit_rows": len(fit), "check_rows": len(check), "fit_games": int(fit_games)}
    for name, (_, logits) in branches.items():
        report[name] = _fit_wdl(
            torch.cat(logits), targets, len(fit), fit_games, separate_scales=separate_scales,
        )
    # Fold the transformation into the last affine layer before the first
    # optimizer step. This adds no inference work or extra checkpoint state.
    for name, (layer, _) in branches.items():
        if report[name]["accepted"]:
            result = report[name]
            for rows in (layer.weight, layer.bias):
                rows.copy_(_rescale_wdl(rows, result["scale"], result["draw_scale"]))
            layer.bias[1].add_(result["draw_bias"])
    return report
