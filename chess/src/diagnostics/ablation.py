"""Read-only interventions with disjoint calibration and evaluation samples."""
from contextlib import contextmanager
import random

import torch

from .gradients import legal_mask, objectives


@contextmanager
def _intervene(module, transform):
    handle = module.register_forward_hook(lambda _, inputs, out: transform(inputs[0], out))
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def _predict(model, batches, mask):
    pairs = [model(x, apply_log_softmax=False) for x, _ in batches]
    policy, value = (torch.cat(tensors).float() for tensors in zip(*pairs))
    return policy.masked_fill(~mask, -1e30).log_softmax(1), value.log_softmax(1)


def _metrics(output, base, samples, groups):
    p, w = output
    q, v = base
    moves = torch.tensor([s.move for s in samples], device=p.device)
    wdl = torch.tensor([s.wdl for s in samples], device=p.device)
    diff = w.exp() - v.exp()
    values = {
        "policy_kl": (q.exp() * (q - p)).sum(1).clamp_min(0),
        "policy_agreement": (p.argmax(1) == q.argmax(1)).float(),
        "wdl_kl": (v.exp() * (v - w)).sum(1).clamp_min(0),
        "abs_q_change": (diff[:, 0] - diff[:, 2]).abs(),
    }
    for name, logits, targets in (("policy", p, moves), ("wdl", w, wdl)):
        valid = targets >= 0
        ce = -logits.gather(1, targets.clamp_min(0)[:, None]).flatten()
        values[name + "_ce"] = ce.masked_fill(~valid, torch.nan)
        values[name + "_accuracy"] = (logits.argmax(1) == targets).float().masked_fill(~valid, torch.nan)
    matrix = torch.stack(list(values.values()), dim=1)
    means = torch.stack([matrix[ids].nanmean(0) for ids in groups.values()]).tolist()
    return [dict(phase=k, positions=len(ids), **dict(zip(values, nums)))
            for (k, ids), nums in zip(groups.items(), means)]


def _channel_scores(model, batches, blocks):
    """Mean |activation|, variance, correlation and first-order loss change."""
    captured = {}
    totals = {}
    handles = []
    try:
        for i in blocks:
            def capture(_, inputs, output, idx=i):
                captured[idx] = output
            handles.append(model.residual_tower[i].register_forward_hook(capture))
        for x, samples in batches:
            p, w = model(x, apply_log_softmax=False)
            losses = objectives(p, w, samples, legal_mask(samples, p.shape[1], p.device))
            grads = (torch.autograd.grad(sum(losses.values()), [captured[i] for i in blocks])
                     if losses else [None] * len(blocks))
            for i, g in zip(blocks, grads):
                a = captured[i].detach().float()
                flat = a.movedim(1, -1).reshape(-1, a.shape[1])
                parts = [flat.abs().sum(0), flat.sum(0), flat.T @ flat, flat.shape[0]]
                if g is not None:
                    parts.append((a * g).sum((2, 3)).abs().sum(0) * len(samples))
                if i not in totals:
                    totals[i] = parts
                else:
                    for j, part in enumerate(parts):
                        totals[i][j] += part
            captured.clear()
    finally:
        for h in handles:
            h.remove()
    for i, (absolute, sums, gram, n, *taylor) in totals.items():
        cov = gram / n - torch.outer(sums / n, sums / n)
        var = cov.diag().clamp_min(0)
        std = var.sqrt().clamp_min(1e-8)
        corr = (cov / torch.outer(std, std)).abs().fill_diagonal_(0)
        scores = {"low_activation": absolute / n, "low_variance": var,
                  "high_correlation": -corr.mean(1)}
        if taylor:
            scores.update(low_taylor=taylor[0], high_taylor=-taylor[0])
        yield i, scores


def _interventions(model, extended):
    for i, block in enumerate(model.residual_tower, 1):
        name = f"block.{i}"
        for alpha in ((0., .25, .5, .75, 1.25, 1.5) if extended else (0., .5, 1.5)):
            yield "residual_scale", block, lambda x, y, a=alpha: x + a*(y-x), dict(module=name, alpha=alpha)
        gate = getattr(block, "se", None)
        if gate is not None:
            yield "module", gate, lambda x,y: x, dict(module=name, disable="SE")
        pool = getattr(block, "global_pool", None)
        if pool is not None:
            yield "module", pool, lambda x,y: x, dict(module=name, disable="scale+shift")
            for part in (0, 1):
                def neutral(_, out, k=part):
                    # scale = 2 sigmoid(logits), so zero logits give identity.
                    result = out.clone()
                    result.chunk(2, 1)[k].zero_()
                    return result
                yield "module", pool.projection, neutral, dict(module=name, disable=("scale", "shift")[part])
    for key, context in getattr(model, "directional_context", {}).items():
        name = f"directional.{key}"
        yield "module", context, lambda x,y: x, dict(module=name, disable="all")
        for direction in ("rank", "file", "diagonal"):
            gain = getattr(context, direction + "_gain")
            if gain is None:
                continue
            def omit(x, y, d=direction, g=gain, ctx=context):
                if d == "diagonal":
                    term = (ctx.diagonal_context_matrix @ x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(x)
                else:
                    term = x.mean(-1 if d == "rank" else -2, keepdim=True) - x.mean((-1,-2), keepdim=True)
                return y - term * g.view(1,-1,1,1)
            yield "module", context, omit, dict(module=name, disable=direction)


def analyze(model, batches, extended=False, seed=42):
    samples = [s for _, rows in batches for s in rows]
    game_ids = list(dict.fromkeys(s.game_id for s in samples))
    split = "games" if len(game_ids) > 1 and -1 not in game_ids else "positions"
    selected = set(game_ids[:max(1, len(game_ids)//3)])
    take = [s.game_id in selected if split == "games" else i < max(1,len(samples)//3)
            for i,s in enumerate(samples)]
    x = torch.cat([x for x,_ in batches])
    size = len(batches[0][1])

    def partition(flag):
        ids = [i for i, chosen in enumerate(take) if chosen == flag]
        return [(x[group], [samples[i] for i in group])
                for group in (ids[j:j+size] for j in range(0,len(ids),size))]

    calibration, evaluation = partition(True), partition(False)
    samples = [s for _, rows in evaluation for s in rows]
    groups = {"all": list(range(len(samples)))}
    for i, s in enumerate(samples):
        groups.setdefault(s.phase, []).append(i)
    mask = legal_mask(samples, model.policy_index_to_az.numel(), batches[0][0].device)
    base = _predict(model, evaluation, mask)
    tables = {"baseline": _metrics(base, base, samples, groups),
              "residual_scale": [], "module": [], "channel": []}

    def measure(table, module, transform, info):
        with _intervene(module, transform):
            output = _predict(model, evaluation, mask)
        for row in _metrics(output, base, samples, groups):
            tables[table].append({**info, **row})

    tables["ablation_split"] = [dict(split=split, calibration=sum(take), evaluation=len(samples))]
    for intervention in _interventions(model, extended):
        measure(*intervention)
    rng = random.Random(seed)
    depth = len(model.residual_tower)
    blocks = list(range(depth)) if extended else [depth//2 - 1, depth-1]
    for i, scores in _channel_scores(model, calibration, blocks):
        size = len(scores["low_activation"])
        orders = {k: v.argsort().tolist() for k,v in scores.items()}
        for j in range(3 if extended else 1):
            orders[f"random_{j}"] = rng.sample(range(size), size)
        for criterion, order in orders.items():
            for fraction in ((.01, .02, .05, .1, .15, .2, .3) if extended else (.05, .2)):
                ids = order[:max(1, round(fraction * size))]
                def zero(_, out, indices=ids):
                    changed = out.clone()
                    changed[:, indices] = 0
                    return changed
                measure("channel", model.residual_tower[i], zero,
                        dict(module=f"block.{i+1}", criterion=criterion, fraction=fraction,
                             count=len(ids), channels=",".join(map(str, ids))))
    return tables
