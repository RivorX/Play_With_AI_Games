"""Diagnostic losses on frozen cohorts. No optimizer or running statistics are changed."""
from itertools import combinations

import torch
import torch.nn.functional as F


def legal_mask(samples, width, device, field="legal"):
    mask = torch.zeros((len(samples), width), dtype=torch.bool)
    for i, sample in enumerate(samples):
        mask[i, getattr(sample, field)] = True
    return mask.to(device)


def objectives(policy, value, samples, mask):
    """Unweighted supervised probes, also used to rank activation channels."""
    losses = {}
    moves = torch.tensor([s.move for s in samples], device=policy.device)
    results = torch.tensor([s.wdl for s in samples], device=value.device)
    if any(s.move >= 0 for s in samples):
        losses["policy"] = F.cross_entropy(policy.masked_fill(~mask, -torch.inf), moves, ignore_index=-1)
    if any(s.wdl >= 0 for s in samples):
        losses["wdl"] = F.cross_entropy(value, results, ignore_index=-1)
    return losses


def _divergence(main, bn, mask, batch):
    for i, head in enumerate(("policy", "wdl")):
        a, b = main[i].detach().float(), bn[i].detach().float()
        if i == 0:
            a = a.masked_fill(~mask, -1e30)
            b = b.masked_fill(~mask, -1e30)
        p, q = a.log_softmax(1), b.log_softmax(1)
        row = {"batch": batch, "head": head,
               "kl_deploy_bn": (p.exp() * (p - q)).sum(1).mean().item(),
               "top1_agreement": (a.argmax(1) == b.argmax(1)).float().mean().item(),
               "entropy_deploy": -(p.exp() * p).sum(1).mean().item(),
               "entropy_bn": -(q.exp() * q).sum(1).mean().item()}
        if i:
            diff = p.exp() - q.exp()
            row["mean_abs_q_difference"] = (diff[:, 0] - diff[:, 2]).abs().mean().item()
        yield row


def _forward(model, x, samples):
    if not hasattr(model, "training_trunk_bn"):
        return {"main": model(x, apply_log_softmax=False, return_moves_left=True)}
    actions = None
    if any(getattr(s, "reply", -1) >= 0 for s in samples):
        actions = torch.tensor([s.reply_action if s.reply_action >= 0 else max(s.move, 0) for s in samples], device=x.device)
    return model(x, apply_log_softmax=False, return_training_aux=True,
                 return_moves_left=True, return_search_aux=any(s.search_q is not None for s in samples),
                 include_soft_policy=any(s.policy_weights for s in samples),
                 diagnostic_bn_batch_stats=True, reply_action_indices=actions)


def analyze(model, batches, update_lr=None):
    rows = {"gradients": [], "conflicts": [], "bn_divergence": [], "updates": []}
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = {"all": list(range(len(params)))}
    for i in range(len(model.residual_tower)):
        prefix = f"residual_tower.{i}."
        groups[f"block.{i+1}"] = [j for j, (name, _) in enumerate(params) if name.startswith(prefix)]
    for batch_i, (x, samples) in enumerate(batches):
        out = _forward(model, x, samples)
        mask = legal_mask(samples, out["main"][0].shape[1], x.device)
        losses = {}
        for key in ("main", "bn"):
            if out.get(key) is None:
                continue
            policy, value, moves = out[key][:3]
            branch = objectives(policy, value, samples, mask)
            ids = [i for i, s in enumerate(samples) if s.moves_left >= 0]
            if ids and moves is not None:
                target = x.new_tensor([samples[i].moves_left for i in ids])
                branch["moves_left"] = F.smooth_l1_loss(moves[ids].flatten(), target.log1p(), beta=0.25)
            q_ids = [i for i, s in enumerate(samples) if s.search_q is not None]
            if q_ids and len(out[key]) > 3 and out[key][3] is not None:
                target = x.new_tensor([samples[i].search_q for i in q_ids])
                branch["search_q"] = F.smooth_l1_loss(out[key][3][q_ids].flatten(), target)
            losses.update({f"{key}.{k}": v for k, v in branch.items()})
        if out.get("soft_policy") is not None:
            from src.training.soft_policy import (
                prepare_legal_masked_soft_policy_target, legal_masked_soft_policy_loss_from_prepared,
            )
            distribution = torch.zeros(mask.shape)
            for i, s in enumerate(samples):
                if s.policy_weights:
                    distribution[i, list(s.policy_weights)] = torch.tensor(list(s.policy_weights.values()))
            prepared = prepare_legal_masked_soft_policy_target(
                out["soft_policy"], distribution.to(x.device), legal_mask=mask,
                temperature=model.soft_policy_temperature)
            if prepared.valid_rows.any():
                for key in ("soft_policy", "bn_soft_policy"):
                    if out.get(key) is not None:
                        losses[key] = legal_masked_soft_policy_loss_from_prepared(out[key], prepared)[0]
        if out.get("reply_policy") is not None:
            ids = [i for i,s in enumerate(samples) if s.reply >= 0]
            logits = out["reply_policy"][ids]
            valid = legal_mask([samples[i] for i in ids], logits.shape[1], x.device, "reply_legal")
            labels = torch.tensor([samples[i].reply for i in ids], device=x.device)
            losses["reply"] = F.cross_entropy(logits.masked_fill(~valid, -torch.inf), labels)
        if out.get("bn") is not None:
            rows["bn_divergence"].extend(_divergence(out["main"], out["bn"], mask, batch_i))
        if not losses:
            continue
        vectors = []
        for j, loss in enumerate(losses.values()):
            grad = torch.autograd.grad(loss, [p for _,p in params], allow_unused=True,
                                       retain_graph=j+1 < len(losses))
            vectors.append([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                            for g, (_, p) in zip(grad, params)])
        names = list(losses)
        for scope, indices in groups.items():
            mat = torch.stack([torch.cat([v[k] for k in indices]) for v in vectors])
            norm = mat.norm(dim=1)
            unit = F.normalize(mat, dim=1)
            cosine = (unit @ unit.T).clamp(-1, 1).tolist()
            norms = norm.tolist()
            for name, n in zip(names, norms):
                rows["gradients"].append(dict(batch=batch_i, scope=scope, objective=name, norm=n))
            for i,j in combinations(range(len(names)), 2):
                rows["conflicts"].append(dict(batch=batch_i, scope=scope, objective_a=names[i],
                    objective_b=names[j], cosine=cosine[i][j] if norms[i] and norms[j] else None))
            if update_lr:
                # Exact formula for one plain SGD step with the sum of these probe losses.
                weights = torch.cat([params[k][1].detach().flatten() for k in indices])
                ratio = update_lr * mat.sum(0).norm() / weights.norm().clamp_min(1e-30)
                rows["updates"].append(dict(batch=batch_i, scope=scope, lr=update_lr,
                    hypothetical_sgd_ratio=ratio.item(), objective="sum of unweighted probe losses"))
    if not rows["gradients"]:
        rows["gradient_notes"] = [{"reason": "Brak etykiet. Pominięto gradienty."}]
    return rows
