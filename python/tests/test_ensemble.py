import numpy as np

from futsalcut.ensemble import Calibrator, Ensemble, pick_questions, quick_calibrate


def test_calibrator_is_monotone_bounded_and_invertible():
    rng = np.random.default_rng(0)
    s = rng.random(500) * 10
    y = (rng.random(500) < s / 10).astype(int)
    c = Calibrator.fit(s, y)
    grid = np.linspace(0, 10, 101)
    p = c(grid)
    assert np.all(np.diff(p) >= -1e-12)
    assert 0 < p.min() and p.max() < 1
    assert abs(c(np.array([c.threshold_for(0.5)]))[0] - 0.5) < 1e-9


def test_ensemble_beats_noise_feature():
    rng = np.random.default_rng(1)
    y = (rng.random(800) < 0.2).astype(int)
    good = np.maximum(0, y * 2 + rng.normal(0, 0.5, 800))
    noise = np.abs(rng.normal(0, 1, 800))
    e = Ensemble.fit({"good": good, "noise": noise}, y, ["good", "noise"])
    assert abs(e.weights[0]) > 3 * abs(e.weights[1])
    p = e.prob({"good": good, "noise": noise})
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3


def test_questions_are_spread_and_quick_calibration_follows_answers():
    t = np.arange(300, dtype=float)
    a = np.where(t < 150, 0.9, 0.1)
    b = np.where(t < 150, 0.1, 0.9)  # disagrees everywhere
    q = pick_questions({"a": a, "b": b}, t, k=5, min_gap_s=20)
    assert len(q) == 5 and min(np.diff(q)) >= 20
    answers = {i: bool(t[i] >= 150) for i in q}  # the user agrees with b
    name, thr = quick_calibrate({"a": a, "b": b}, answers, default="a")
    assert name == "b"


def test_disagree_strategy_asks_where_the_scorers_disagree_most():
    t = np.arange(300, dtype=float)
    a = np.where(t < 150, 0.9, 0.1)
    b = np.where((t >= 100) & (t < 200), 0.1, 0.5)  # equals a's opposite only between 100 and 150
    q = pick_questions({"a": a, "b": b}, t, k=3, min_gap_s=20, strategy="disagree")
    assert len(q) == 3 and min(np.diff(q)) >= 20
    assert any(100 <= i < 150 for i in q)


def test_spread_questions_cover_the_whole_score_range_even_when_the_model_saturates():
    # a video the model was not fitted on: the ensemble probability is ~1 almost everywhere, but the ranking inside that band still
    # tells play (higher) from slow play (lower); the questions must not all land at the top
    rng = np.random.default_rng(3)
    n = 600
    t = np.arange(n, dtype=float)
    z = np.where(rng.random(n) < 0.4, rng.normal(9.0, 1.0, n), rng.normal(5.0, 1.0, n))
    p = 1 / (1 + np.exp(-z))
    assert (p > 0.95).mean() > 0.95
    q = pick_questions({"ensemble": p}, t, k=10, min_gap_s=20)
    assert len(q) == 10 and min(np.diff(q)) >= 20
    zq = np.sort(z[q])
    assert zq[0] < np.percentile(z, 25) and zq[-1] > np.percentile(z, 75)
    # the answers (play = the high component) are reproduced by a threshold between the two components, found on the logit scale
    answers = {i: bool(z[i] > 7.0) for i in q}
    name, thr = quick_calibrate({"ensemble": p}, answers)
    assert name == "ensemble"
    zt = np.log(thr / (1 - thr))
    assert 5.0 < zt < 9.0


def test_spread_questions_respect_the_exclusion_mask_and_are_deterministic():
    t = np.arange(400, dtype=float)
    p = np.linspace(0.01, 0.99, 400)
    exclude = np.zeros(400, bool)
    exclude[::2] = True
    q1 = pick_questions({"ensemble": p}, t, k=8, min_gap_s=20, exclude=exclude)
    q2 = pick_questions({"ensemble": p}, t, k=8, min_gap_s=20, exclude=exclude)
    assert q1 == q2 and len(q1) == 8 and all(not exclude[i] for i in q1)
