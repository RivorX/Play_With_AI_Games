"""Paired sensitivity probes for the actual V9 and V10 input contracts."""
from collections import defaultdict
import random

import numpy as np
import torch

from .gradients import legal_mask


def _layout(spec):
    depth = int(spec["input_spec"]["history_positions"])
    v10 = spec["input_spec"]["encoder_id"] == "planes_history_v2"
    stride = 13 if v10 else 16
    pieces = ["pawn", "knight", "bishop", "rook", "queen", "king"]
    piece_names = [f"{side}.{p}" for side in ("own", "enemy") for p in pieces]
    fields = piece_names + (["repetition"] if v10 else
                            ["castling", "en_passant", "halfmove", "fullmove"])
    names, groups = [], {}
    for i in range(depth+1):
        key = f"history.-{depth-i}" if i < depth else "current"
        start = i * stride
        if i < depth:
            groups[key] = list(range(start, start+stride))
        names.extend(f"{key}.{f}" for f in fields)
    if depth:
        groups["history.all"] = list(range(depth*stride))
        groups["history.pieces"] = [i*stride+j for i in range(depth) for j in range(12)]
        if v10:
            groups["history.repetition"] = [i*stride+12 for i in range(depth)]
    start = depth*stride
    for j, piece in enumerate(pieces):
        groups["current."+piece] = [start+j, start+j+6]
    if v10:
        for key, labels in (
            ("castling", ["own.K", "own.Q", "enemy.K", "enemy.Q"]),
            ("metadata", ["en_passant", "halfmove", "board_extent"]),
            ("attacks", ["own", "enemy", "own_sliders", "enemy_sliders"]),
            ("occupancy", ["own", "enemy"]),
            ("check", ["sources"]), ("material", pieces[:5]),
        ):
            groups["current."+key] = list(range(len(names), len(names)+len(labels)))
            names.extend(f"current.{key}.{label}" for label in labels)
    else:
        groups["current.metadata"] = list(range(start+12, start+16))
    return depth, stride, names, groups


def select(samples, spec, limit, seed):
    """Include rare history lengths before filling the sample at random."""
    depth, stride, _, _ = _layout(spec)
    if len(samples) <= limit:
        return samples
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for i, s in enumerate(samples):
        frames = s.x[:depth*stride].reshape(depth, stride, 8, 8)
        present = np.any(frames[:, :12], axis=(1, 2, 3))
        buckets[int(present.sum())].append(i)
    chosen = set()
    for k in sorted(buckets):
        n = min(len(buckets[k]), max(1, limit//(4*len(buckets))), limit-len(chosen))
        chosen.update(rng.sample(buckets[k], n))
    chosen.update(rng.sample([i for i in range(len(samples)) if i not in chosen], limit-len(chosen)))
    return [samples[i] for i in sorted(chosen)]


def _variants(x, depth, stride, names, groups, missing):
    yield "input_history", "baseline", [], x
    for table, masks in (("input_planes", ((name, [i]) for i,name in enumerate(names))),
                         ("input_groups", groups.items())):
        for name, ids in masks:
            changed = x.clone()
            changed[:, ids] = 0
            yield table, name, ids, changed
    if depth:
        # Contrast actual missing-frame encoding with all-zero plane ablations.
        changed = x.clone()
        changed[:, :depth*stride] = 0
        if stride == 13:
            changed[:, 12:depth*stride:stride] = -1
        yield "input_history", "remove_history_native_padding", list(range(depth*stride)), changed
    if stride == 13:
        changed = x.clone()
        for i in range(depth):
            idx = i*stride+12
            changed[missing[:, i], idx] = 0
            yield "input_history", f"zero_padding_first_{i+1}", list(range(12, idx+1, stride)), changed
        idx = depth*stride+12
        changed = x.clone()
        changed[:,idx] = -1
        yield "input_history", "unknown_current_repetition", [idx], changed


def _input_gradients(model, x, mask, samples):
    """Per-board derivatives of labelled losses with respect to original inputs."""
    out = {}
    if not any(s.move >= 0 or s.wdl >= 0 for s in samples):
        return out
    with torch.enable_grad():
        raw = x.detach().requires_grad_(True)
        policy, value = model(raw, apply_log_softmax=False)
        for key, logits, targets in (
            ("policy", policy.masked_fill(~mask, -torch.inf), [s.move for s in samples]),
            ("wdl", value, [s.wdl for s in samples]),
        ):
            if max(targets) < 0:
                continue
            labels = torch.tensor(targets, device=x.device)
            loss = torch.nn.functional.cross_entropy(logits, labels, ignore_index=-1, reduction="sum")
            grad, = torch.autograd.grad(loss, raw, retain_graph=key == "policy")
            out[key] = grad.flatten(2).norm(dim=2).masked_fill(labels[:,None] < 0, torch.nan)
    return out


@torch.no_grad()
def analyze(model, spec, batches):
    depth, stride, names, groups = _layout(spec)
    results = defaultdict(list)
    gradients = defaultdict(list)
    lengths, fens, rms, handles = [], [], [], []

    def capture(_, inputs, output):
        rms.append(output.float().square().mean((1,2,3)).sqrt())

    try:
        for block in model.residual_tower:
            handles.append(block.register_forward_hook(capture))
        for x, samples in batches:
            if x.shape[1] != len(names):
                raise ValueError(f"Nieoczekiwana liczba płaszczyzn: {x.shape[1]} zamiast {len(names)}")
            frames = x[:, :depth*stride].reshape(len(x), depth, stride, 8, 8)
            missing = ~frames[:,:,:12].ne(0).any((2,3,4))
            lengths.extend((~missing).sum(1).tolist())
            fens.extend(s.fen for s in samples)
            mask = legal_mask(samples, model.policy_index_to_az.numel(), x.device)
            for key, grad in _input_gradients(model, x, mask, samples).items():
                gradients[key].append(grad.cpu())
            outputs = []
            for table, name, ids, variant in _variants(x, depth, stride, names, groups, missing):
                rms.clear()
                logits, value = model(variant, apply_log_softmax=False)
                p = logits.float().masked_fill(~mask, -1e30).log_softmax(1)
                w = value.float().log_softmax(1)
                blocks = torch.stack(rms, dim=1)
                if name == "baseline":
                    p0, w0, base = p, w, blocks
                q = w.exp() - w0.exp()
                metrics = [
                    (variant != x).flatten(1).any(1),
                    (p0.exp()*(p0-p)).sum(1).clamp_min(0),
                    (p.argmax(1) != p0.argmax(1)),
                    (w0.exp()*(w0-w)).sum(1).clamp_min(0),
                    (q[:,0]-q[:,2]).abs(), blocks[:,-1], base[:,-1],
                    *w.exp().unbind(1),
                ]
                finite = torch.isfinite(logits).all(1) & torch.isfinite(value).all(1) & torch.isfinite(blocks).all(1)
                outputs.append(((table, name, tuple(ids)), torch.stack([finite, *metrics, *blocks.unbind(1)], 1)))
            # One device transfer per batch, independent of the number of masks.
            for (key,_), values in zip(outputs, torch.stack([v for _,v in outputs]).cpu().unbind()):
                results[key].append(values)
    finally:
        for handle in handles:
            handle.remove()

    lengths = torch.tensor(lengths)
    cohorts = {f"history={n}": lengths == n for n in sorted(set(lengths.tolist()))}
    grads = {k: torch.cat(v) for k,v in gradients.items()}
    tables = defaultdict(list)
    for (table, name, ids), chunks in results.items():
        data = torch.cat(chunks)
        for cohort, selected in cohorts.items():
            total = int(selected.sum())
            changed = selected & data[:,1].bool()
            use = selected if name == "baseline" else changed
            valid = use & data[:,0].bool() & torch.isfinite(data).all(1)
            row = dict(layer=name, history=cohort, indices=",".join(map(str,ids)),
                       positions=total, changed=int(changed.sum()), nonfinite=int((use & ~valid).sum()))
            if table == "input_planes":
                for key, g in grads.items():
                    row[key+"_grad_l2"] = g[selected,ids[0]].nanmean().item()
            if valid.any():
                values = data[valid]
                metrics = ("policy_kl", "top1_change", "wdl_kl", "abs_q_change", "rms_after",
                           "rms_before", "win", "draw", "loss")
                row.update(zip(metrics, values[:,2:11].mean(0).tolist()))
                row["rms_max"] = values[:,6].max().item()
                row["peak_fen"] = fens[int(valid.nonzero()[values[:,6].argmax(),0])]
                if table == "input_history":
                    for i, val in enumerate(values[:,11:].mean(0).tolist(),1):
                        row[f"rms_block_{i}"] = val
            tables[table].append(row)
    for row in tables["input_history"]:
        if row["layer"] == "baseline":
            print(f"  {row['history']} | n={row['positions']} | RMS max={row.get('rms_max', 'NaN/Inf')}")
    return dict(tables)
