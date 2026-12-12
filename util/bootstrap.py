import numpy as np
import pandas as pd


def participant_means(values, participants):
    return pd.Series(np.asarray(values, float)).groupby(np.asarray(participants)).mean()


def participant_bootstrap(values, n_boot, seed, ci=95.0):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    reps = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    alpha = (100.0 - ci) / 2.0
    return {'point': float(values.mean()), 'lo': float(np.percentile(reps, alpha)), 'hi': float(np.percentile(reps, 100.0 - alpha)),
            'p': float(min(1.0, 2.0 * min(np.mean(reps >= 0.0), np.mean(reps <= 0.0)))), 'n': int(len(values))}


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out
