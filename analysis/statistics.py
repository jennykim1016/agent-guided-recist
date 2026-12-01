"""Paired observation-weighted patient-cluster percentile bootstrap."""
import numpy as np


def paired_cluster_bootstrap(patient_ids, baseline, final, *, resamples=50000, seed=20261120):
    patients = np.asarray(patient_ids, dtype=str)
    before = np.asarray(baseline, dtype=float)
    after = np.asarray(final, dtype=float)
    if patients.ndim != 1 or before.shape != patients.shape or after.shape != patients.shape:
        raise ValueError('Expected equal-length one-dimensional arrays')
    if not len(patients) or not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Paired observations must be nonempty and finite')
    if type(resamples) is not int or resamples < 1:
        raise ValueError('resamples must be a positive integer')
    unique = sorted(set(patients.tolist()))
    delta = after - before
    sums = np.array([delta[patients == p].sum() for p in unique])
    counts = np.array([(patients == p).sum() for p in unique])
    draw = np.random.default_rng(seed).integers(0, len(unique), size=(resamples, len(unique)))
    estimates = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return dict(n=len(patients), patients=len(unique), baseline_mean=float(before.mean()),
                final_mean=float(after.mean()), mean_change=float(delta.mean()),
                percentile_95_ci=np.quantile(estimates, [.025, .975]).tolist(),
                resamples=resamples, seed=seed)
