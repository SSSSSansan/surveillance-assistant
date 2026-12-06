"""Метрики без torch (numpy): accuracy, macro-F1, top-2, ECE, интервал Уилсона, температурная калибровка."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar  # импорт сверху: ленивый import scipy после torch у меня ронял процесс

from eval import metrics as _m


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def softmax(logits, T=1.0):
    x = np.asarray(logits, dtype=np.float64) / T
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, y, bins=10):
    """Expected calibration error: насколько уверенность модели совпадает с долей верных ответов."""
    probs, y = np.asarray(probs), np.asarray(y)
    if len(y) == 0:
        return float("nan")
    conf, pred = probs.max(1), probs.argmax(1)
    err, n = 0.0, len(y)
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.sum() / n * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def fit_temperature(logits, y):
    """T > 0, минимизирующая NLL на валидации. Меняет только уверенность, не ответ."""
    logits, y = np.asarray(logits, dtype=np.float64), np.asarray(y)
    if len(y) < 5:
        return 1.0

    def nll(logT):
        p = softmax(logits, math.exp(logT))
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(math.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def evaluate_head(logits, y, classes, T=1.0):
    """logits [N,C], y [N] индексы -> словарь метрик. macro-F1 по классам, встретившимся в эталоне или ответах."""
    logits, y = np.asarray(logits), np.asarray(y)
    P = softmax(logits, T)
    pred = P.argmax(1)
    top2 = np.argsort(-P, axis=1)[:, :2]
    g = [classes[i] for i in y]
    p = [classes[i] for i in pred]
    n, k = len(y), int((pred == y).sum())
    lo, hi = wilson(k, n)
    return {"n": n, "accuracy": k / n if n else float("nan"), "acc_ci95": [lo, hi],
            "macro_f1": _m.macro_f1(g, p) if n else float("nan"),
            "top2": float(np.mean([y[i] in top2[i] for i in range(n)])) if n else float("nan"),
            "ece": ece(P, y), "temperature": T,
            "mean_conf": float(P.max(1).mean()) if n else float("nan"),
            "share_pred": {c: p.count(c) / n for c in sorted(set(p))} if n else {},
            "share_gold": {c: g.count(c) / n for c in sorted(set(g))} if n else {}}
