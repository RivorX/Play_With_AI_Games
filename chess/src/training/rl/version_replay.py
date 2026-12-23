"""Version-aware policy rehearsal on CPU replay batches, independent of the network."""

from __future__ import annotations

import numpy as np

from .batch import ReplayBatch


class VersionReplayStats:
    """Track actual optimizer draws, not the age of rows sitting in the buffer."""

    def __init__(self):
        self._totals = {}

    def record(self, batch, *, champion=False, gaps=None, weights=None):
        view = ReplayBatch.from_tuple(batch)
        actor = view.actor_versions.numpy().reshape(-1).astype(np.int64)
        teacher = view.target_versions.numpy().reshape(-1)
        # Combine two int32 IDs into one grouping key. -1 stays unknown.
        keys = (actor << 32) | (teacher.astype(np.int64) & 0xFFFFFFFF)
        unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        if weights is None:
            # Value-only warmup contributes draws but no policy supervision.
            mass = kl_sum = np.zeros(len(unique))
        else:
            valid = np.isfinite(gaps) & np.isfinite(weights) & (weights > 0)
            mass = np.bincount(inverse, weights=np.where(valid, weights, 0.0))
            kl_sum = np.bincount(inverse, weights=np.where(valid, gaps * weights, 0.0))
        for key, count, weight, kl in zip(unique.tolist(), counts.tolist(), mass.tolist(), kl_sum.tolist()):
            target = key & 0xFFFFFFFF
            pair = (champion, key >> 32, -1 if target == 0xFFFFFFFF else target)
            rows, total, gap_sum = self._totals.get(pair, (0, 0.0, 0.0))
            self._totals[pair] = rows + count, total + weight, gap_sum + kl

    def summary(self):
        return [
            {
                "buffer": "champion" if champion else "main",
                "actor": actor, "teacher": teacher,
                "applied_draws": rows, "policy_mass": mass,
                "weighted_train_kl": gap_sum / mass if mass else None,
            }
            for (champion, actor, teacher), (rows, mass, gap_sum) in sorted(self._totals.items())
        ]

    def format_mix(self):
        """Show draw share versus effective policy mass without dumping every pair."""
        groups = {}
        for (champion, _, teacher), (rows, mass, _) in self._totals.items():
            label = "champion" if champion else (f"v{teacher}" if teacher >= 0 else "unknown")
            count, weight = groups.get(label, (0, 0.0))
            groups[label] = count + rows, weight + mass
        draws = sum(item[0] for item in groups.values())
        total = sum(item[1] for item in groups.values())
        if not total:
            return "no policy updates"
        entries = sorted(groups.items(), key=lambda item: -item[1][0])
        parts = [
            f"{name} {count / draws:.0%}/{weight / total:.0%}"
            for name, (count, weight) in entries[:6]
        ]
        if len(entries) > 6:
            parts.append(f"+{len(entries) - 6} more")
        return "teacher draws/policy weight | " + " | ".join(parts)


def weight_policy_versions(batch, *, learner_version, strength):
    """Reallocate policy mass within a sampled main batch, never in the ring.

    All positions still train, including older games. Only the version that
    actually searched the target matters after reanalysis. Bound the age at
    four updates so the oldest cohort retains at least 1/4 relative weight.
    """
    if not strength:
        return
    view = ReplayBatch.from_tuple(batch)
    versions = view.target_versions.numpy().reshape(-1)
    weights = view.policy_sample_weights.numpy().reshape(-1)
    eligible = (
        (versions >= 0) & (versions <= learner_version)
        & ~view.policy_target_proven.numpy().reshape(-1)
        & np.isfinite(weights) & (weights > 0)
    )
    targets = versions[eligible]
    if not targets.size or targets.min() == targets.max():
        return
    lag = (learner_version - targets).clip(max=4).astype(np.float32)
    base = weights[eligible]
    scaled = base * (1.0 + strength * (np.exp2(-0.5 * lag) - 1.0))
    weights[eligible] = scaled * (base.sum(dtype=np.float64) / scaled.sum(dtype=np.float64))
