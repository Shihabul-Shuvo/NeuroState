import numpy as np


def macro_f1(y, yhat, n_classes):
    scores = []
    for c in range(n_classes):
        tp, fp, fn = np.sum((yhat == c) & (y == c)), np.sum((yhat == c) & (y != c)), np.sum((yhat != c) & (y == c))
        scores.append(2.0 * tp / (2.0 * tp + fp + fn) if tp + fp + fn > 0 else 0.0)
    return float(np.mean(scores))


def selective_risk(conf, correct, coverage):
    order = np.argsort(-np.asarray(conf), kind='stable')
    k = max(1, int(np.ceil(coverage * len(order))))
    return float(1.0 - np.asarray(correct, float)[order[:k]].mean())


def risk_coverage(conf, correct, grid):
    return [selective_risk(conf, correct, c) for c in grid]


def expected_calibration_error(conf, correct, bins):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    idx = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    return float(sum(np.mean(idx == b) * abs(correct[idx == b].mean() - conf[idx == b].mean()) for b in range(bins) if np.any(idx == b)))


def attribution(y, near, forced, unique, args, conf=None, top=None):
    out = {'FN': 100.0 * np.mean(forced[np.isin(y, (0, 2, 3))] == 1), 'RecN': 100.0 * np.mean(forced[y == 1] == 1),
           'OC': 100.0 * np.mean(unique[near])}
    if conf is not None:
        correct = forced == y
        out.update(F1=macro_f1(y, forced, 5), SR=selective_risk(conf, correct, args.coverage),
                   ECE=expected_calibration_error(top, correct, args.ece_bins))
    return out


def coverage_error(pit, levels):
    pit = np.asarray(pit, float)
    return [float(np.mean(np.abs(pit - 0.5) <= level / 2.0) - level) for level in levels]
