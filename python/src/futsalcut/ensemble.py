"""Multi-algorithm layer (plan §3.4): per-scorer calibration, weighted ensemble, and quick calibration.

Everything here is small, deterministic arithmetic so the web port can reproduce it exactly:
- Transform: u = log1p(max(score, 0) / scale) with a fixed per-scorer scale (scores are non-negative
  amounts: fractions, person counts, person-equivalents).
- Calibrator (Platt): P(keep | score) = sigmoid(a * u + b), 2 parameters per scorer, so the
  sensitivity slider means the same thing for every algorithm.
- Ensemble: logistic regression on the transformed scores, fitted by Newton/IRLS with L2.
  (Isotonic calibration fitted on the same data as the combiner over-fits: a pure-noise feature got
  weight; parametric calibration avoids that.)
- Quick calibration: ask the user about a few samples spread over the video's own score range (one
  scene each), then pick the threshold (and, with a clear margin, the scorer) that agrees best with the
  answers. Thresholds are searched on the logit scale: on a video the model was not fitted on the
  ensemble probability saturates near 1, and midpoints between probabilities such as 0.99995 and
  0.9999999 would be meaningless.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _logreg(X: np.ndarray, y: np.ndarray, l2: float, iters: int = 100) -> np.ndarray:
    """Weights (last = bias) of an L2-regularized logistic regression (bias unpenalized)."""
    X1 = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X1.shape[1])
    reg = np.full(X1.shape[1], l2)
    reg[-1] = 0.0
    for _ in range(iters):
        p = _sigmoid(X1 @ w)
        g = X1.T @ (p - y) + reg * w
        Hm = (X1 * (p * (1 - p) + 1e-9)[:, None]).T @ X1 + np.diag(reg)
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


@dataclass
class Calibrator:
    scale: float
    a: float
    b: float

    def transform(self, s: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(np.asarray(s, float), 0.0) / self.scale)

    def __call__(self, s: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * self.transform(s) + self.b)

    def threshold_for(self, p: float) -> float:
        """Raw score at which the calibrated probability equals p."""
        u = (np.log(p / (1 - p)) - self.b) / self.a
        return float(np.expm1(u) * self.scale)

    @classmethod
    def fit(cls, score: np.ndarray, label: np.ndarray, l2: float = 1e-3) -> "Calibrator":
        s = np.maximum(np.asarray(score, float), 0.0)
        pos = s[s > 0]
        scale = float(np.median(pos)) if len(pos) else 1.0
        u = np.log1p(s / scale)[:, None]
        w = _logreg(u, np.asarray(label, float), l2)
        return cls(scale=scale, a=float(w[0]), b=float(w[1]))


@dataclass
class Ensemble:
    names: list[str]
    calibrators: dict[str, Calibrator]
    weights: list[float]
    bias: float
    meta: dict = field(default_factory=dict)

    def features(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([self.calibrators[k].transform(scores[k]) for k in self.names], axis=1)

    def prob(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        return _sigmoid(self.features(scores) @ np.asarray(self.weights) + self.bias)

    @classmethod
    def fit(cls, scores: dict[str, np.ndarray], label: np.ndarray, names: list[str], l2: float = 1.0) -> "Ensemble":
        y = np.asarray(label, float)
        cal = {k: Calibrator.fit(scores[k], y) for k in names}
        X = np.stack([cal[k].transform(scores[k]) for k in names], axis=1)
        w = _logreg(X, y, l2)
        return cls(names=list(names), calibrators=cal, weights=[float(v) for v in w[:-1]], bias=float(w[-1]))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def pick_questions(probs: dict[str, np.ndarray], t: np.ndarray, k: int = 10, min_gap_s: float = 20.0,
                   exclude: np.ndarray | None = None, strategy: str = "spread") -> list[int]:
    """Samples to ask the user about, at least `min_gap_s` apart so each question is a different scene.

    spread (default): for k evenly spaced quantiles of the ensemble's logit (`probs["ensemble"]`, else the
    first scorer) the sample whose logit is nearest to that quantile's value. The answers then cover the
    whole range of the video's own scores, so they bracket the keep/drop boundary wherever the model's
    scale sits. On three other recordings this raised the F1 reached after ten answers from 0.68 / 0.78 / 0.27
    to 0.83 / 0.89 / 0.38 (simulation with eye labels as the answers, task-0005, docs/p4_report.md).
    disagree: where the calibrated scorers disagree most (std of the probabilities, then closeness of
    their mean to 0.5), the first design; on a video where every scorer saturates it asks about samples
    that say nothing about the boundary.
    """
    if strategy == "disagree":
        P = np.stack(list(probs.values()), axis=1)
        spread = P.std(axis=1) + 0.5 * (0.5 - np.abs(P.mean(axis=1) - 0.5))
        if exclude is not None:
            spread = np.where(exclude, -np.inf, spread)
        chosen: list[int] = []
        for i in np.argsort(-spread, kind="stable"):
            if not np.isfinite(spread[i]):
                break
            if all(abs(t[i] - t[j]) >= min_gap_s for j in chosen):
                chosen.append(int(i))
            if len(chosen) == k:
                break
        return sorted(chosen)
    z = _logit(probs["ensemble"] if "ensemble" in probs else next(iter(probs.values())))
    cand = np.arange(len(z)) if exclude is None else np.where(~np.asarray(exclude, bool))[0]
    if not len(cand):
        return []
    order = cand[np.argsort(z[cand], kind="stable")]
    chosen = []
    for j in range(k):
        target = z[order[int(np.floor((j + 0.5) / k * (len(order) - 1)))]]
        for i in cand[np.lexsort((cand, np.abs(z[cand] - target)))]:  # nearest logit first, ties by index
            if all(abs(t[i] - t[c]) >= min_gap_s for c in chosen):
                chosen.append(int(i))
                break
    return sorted(chosen)


def _best_threshold(z: np.ndarray, ans: np.ndarray, prior_z: float) -> tuple[int, float]:
    """(agreements, logit threshold) maximizing agreement; ties -> closest to `prior_z`. Thresholds are
    midpoints between answered logits, so they generalize instead of sitting on one sample."""
    vals = np.unique(z)
    cands = np.concatenate([[prior_z], (vals[:-1] + vals[1:]) / 2 if len(vals) > 1 else []])
    best = None
    for c in cands:
        agree = int(((z >= c) == ans).sum())
        key = (agree, -abs(c - prior_z))
        if best is None or key > best[0]:
            best = (key, float(c))
    return best[0][0], best[1]


def quick_calibrate(probs: dict[str, np.ndarray], answers: dict[int, bool], default: str = "ensemble",
                    switch_margin: int = 2, prior: float = 0.3) -> tuple[str, float]:
    """Use the user's answers to tune the default scorer's threshold; switch to another scorer only if
    it agrees with at least `switch_margin` more answers (a few answers are weak evidence). `prior` is the
    probability threshold kept when the answers do not decide (the model's default, 0.3). Returns the
    scorer name and the probability threshold."""
    idx = np.array(sorted(answers))
    ans = np.array([answers[i] for i in idx])
    prior_z = float(_logit(np.array([prior]))[0])
    d_agree, d_thr = _best_threshold(_logit(probs[default][idx]), ans, prior_z)
    best = (default, d_thr, d_agree)
    for name, p in probs.items():
        if name == default:
            continue
        agree, thr = _best_threshold(_logit(p[idx]), ans, prior_z)
        if agree >= d_agree + switch_margin and agree > best[2]:
            best = (name, thr, agree)
    return best[0], float(1.0 / (1.0 + np.exp(-best[1])))
