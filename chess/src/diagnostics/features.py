"""Streaming channel moments, residual and gate measurements on frozen models."""
from collections import defaultdict
import math

import torch
import torch.nn.functional as F


class Moments:
    """Merge centered cross-products, including the between-batch component."""

    def __init__(self):
        self.n = 0

    def add(self, x):
        n = len(x)
        mean = x.mean(0)
        centered = x - mean
        scatter = centered.T @ centered
        if not self.n:
            self.mean, self.scatter = mean, scatter
        else:
            delta = mean - self.mean
            self.scatter += scatter + torch.outer(delta, delta) * (self.n*n/(self.n+n))
            self.mean += delta * (n/(self.n+n))
        self.n += n

    def metrics(self, name):
        cov = self.scatter.double().cpu() / max(1, self.n-1)
        row = dict(layer=name, observations=self.n, channels=len(cov))
        if not torch.isfinite(cov).all():
            return dict(row, error="NaN/Inf")
        eig = torch.linalg.eigvalsh((cov + cov.T)*0.5).clamp_min(0).flip(0)
        eig[min(self.n-1, len(eig)):] = 0
        singular = eig.sqrt()
        p = singular / singular.sum().clamp_min(1e-30)
        row["effective_rank"] = float(torch.special.entr(p).sum().exp()) if singular.sum() else 0.
        cumulative = eig.cumsum(0)
        for level in (90, 95, 99):
            row[f"pca_{level}"] = int(torch.searchsorted(cumulative, cumulative[-1]*(level/100)))+1 if cumulative[-1] else 0
        sd = cov.diag().clamp_min(0).sqrt()
        corr = (cov / torch.outer(sd, sd).clamp_min(1e-30)).abs()
        pairs = corr.triu(1)
        row["corr_abs_mean"] = float(pairs.sum()/max(1, len(cov)*(len(cov)-1)//2))
        row["pairs_above_095"] = int((pairs > .95).sum())
        return row


def _cka(moments, names):
    # A single centered scatter matrix holds all pairs of equally wide blocks.
    n = len(names)
    cross = moments.scatter.reshape(n, -1, n, moments.scatter.shape[0]//n)
    norms = cross.square().sum((1,3)).double().cpu()
    denom = torch.outer(norms.diag().sqrt(), norms.diag().sqrt())
    return [dict(left=names[i], right=names[j], observations=moments.n,
                 linear_cka=float(norms[i,j]/denom[i,j]) if denom[i,j] else None)
            for i in range(n) for j in range(i+1, n)]


def _rms(t):
    return t.flatten(1).square().mean(1).sqrt()


@torch.inference_mode()
def analyze(model, batches):
    v10 = hasattr(model, "training_trunk_bn")
    features, gates, handles = {}, {}, []
    moments, similarities = defaultdict(Moments), defaultdict(Moments)
    residual_stats, gate_stats, stability = defaultdict(list), defaultdict(list), defaultdict(list)
    peaks, envelopes = defaultdict(list), defaultdict(list)
    directions, fens = [], []
    names = [f"block.{i+1}" for i in range(len(model.residual_tower))]

    def hook(module, fn):
        handles.append(module.register_forward_hook(fn))

    def capture(name, module):
        def save(_, inputs, output):
            # V9 uses in-place ReLU directly after several modules.
            features[name] = output.detach().float().clone()
        hook(module, save)

    def pair(name, module):
        def save(_, inputs, output):
            x = inputs[0].float()
            if name == "block.1":
                features["stem"] = x
            branch = output - x
            features[name] = output
            features[name+".branch"] = branch
            ratios = _rms(branch) / _rms(x).clamp_min(1e-12)
            cos = F.cosine_similarity(x.flatten(1), output.flatten(1))
            residual_stats[name].append(torch.stack((ratios, cos), 1).cpu())
        hook(module, save)

    try:
        for name, block in zip(names, model.residual_tower):
            pair(name, block)
            if v10:
                for j, unit in enumerate(block.inner_units):
                    pair(f"{name}.inner.{j+1}", unit)
                if block.global_pool is not None:
                    def affine(_, inputs, output, label=name):
                        logits, shift = output.chunk(2, 1)
                        gates[label+".scale"] = 2*logits.sigmoid()
                        gates[label+".shift"] = shift
                    hook(block.global_pool.projection, affine)
            elif getattr(block, "use_se", False):
                se = block.se
                def scale(_, inputs, output, label=name):
                    gates[label+".scale"] = output.flatten(1).sigmoid()
                hook(se.fc2 if se.use_bottleneck else se.fc, scale)
                if se.use_bottleneck:
                    capture(name+".se_hidden", se.fc1)
        for key, module in getattr(model, "directional_context", {}).items():
            capture("directional."+key, module)
            for direction in ("rank", "file", "diagonal"):
                gain = getattr(module, direction+"_gain")
                if gain is not None:
                    directions.extend(dict(block=int(key), direction=direction, channel=i, gain=g)
                                      for i,g in enumerate(gain.flatten().tolist()))
        for layer in ("policy_conv", "policy_logits_conv", "value_conv", "value_fc1"):
            capture("head."+layer, getattr(model, layer))
        for x, samples in batches:
            features.clear()
            gates.clear()
            model(x, apply_log_softmax=False)
            fens.extend(s.fen for s in samples)
            for name, a in features.items():
                flat = a.movedim(1,-1).reshape(-1,a.shape[1])
                moments[name].add(flat)
                if a.ndim == 4 and a.shape[-1] > 1:
                    moments[name+".global"].add(a.mean((2,3)))
                stability[name].append(_rms(a).cpu())
                peaks[name].append(a.abs().flatten(1).amax(1).cpu())
            for name, a in gates.items():
                gate_stats[name].append(a.cpu())
            if v10:
                stem = _rms(features["stem"]).clamp_min(1)
                for i, name in enumerate(names, 1):
                    a = features.get(f"directional.{i}", features[name])
                    envelopes[name].append((_rms(a) > 2*math.sqrt(i+1)*stem).cpu())
            # Same four rotating squares per board in every layer, independent of batch size.
            squares = (torch.arange(len(fens)-len(samples),len(fens),device=x.device)[:,None]*13
                       + torch.arange(4,device=x.device)*17) % 64
            index = torch.arange(len(samples),device=x.device)[:,None]
            for suffix in ("", ".branch"):
                parts = [features[n+suffix].flatten(2).transpose(1,2)[index,squares] for n in names]
                similarities[suffix].add(torch.cat(parts,2).flatten(0,1))
    finally:
        for handle in handles:
            handle.remove()

    rows, anomalies, residuals, gate_rows = [], [], [], []
    for name, stream in moments.items():
        row = stream.metrics(name)
        if name in stability:
            rms = torch.cat(stability[name])
            peak = torch.cat(peaks[name])
            row.update(rms=rms.square().mean().sqrt().item(), abs_max=peak.max().item())
            for q in (.95,.99,.999,.9999):
                row[f"rms_p{100*q:g}"] = rms.quantile(q).item()
            if name in envelopes:
                row["envelope_exceeded_eval_proxy"] = torch.cat(envelopes[name]).float().mean().item()
            seen = set()
            for idx in peak.argsort(descending=True).tolist():
                if len(seen) == 3:
                    break
                if fens[idx] in seen:
                    continue
                seen.add(fens[idx])
                anomalies.append(dict(layer=name, fen=fens[idx], abs_max=peak[idx].item(), rms=rms[idx].item()))
        rows.append(row)
    for name, chunks in residual_stats.items():
        ratios, cosine = torch.cat(chunks).T
        residuals.append(dict(layer=name, rms_ratio=ratios.mean().item(),
                              rms_ratio_p95=ratios.quantile(.95).item(), input_output_cosine=cosine.mean().item()))
    for name, chunks in gate_stats.items():
        z = torch.cat(chunks)
        row = dict(layer=name, mean=z.mean().item(), std_over_positions=z.std(0,unbiased=False).mean().item(),
                   mean_abs=z.abs().mean().item(), rms=z.square().mean().sqrt().item())
        if name.endswith(".scale"):
            row.update(low=(z < .05).float().mean().item(), high=(z > (1.95 if v10 else .95)).float().mean().item())
        gate_rows.append(row)
    return dict(layers=rows, residuals=residuals, gates=gate_rows, directional_gains=directions,
                anomalies=anomalies, cka=_cka(similarities[""], names),
                cka_residual=_cka(similarities[".branch"], names))
