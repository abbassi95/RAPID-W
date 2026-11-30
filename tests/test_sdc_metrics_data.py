import json

import numpy as np
import pytest

from rapidw import QIndexSDC, localization_error, pearson_sdc, region_accuracy, top_area_min_distance
from rapidw.data import downsample_and_crop, frequency_index, load_ogw
from rapidw.experiment import ExperimentConfig, run_experiment
from rapidw.geometry import OGW_DAMAGES
from rapidw.synthetic import synthetic_sdc


def test_pearson_sdc_matches_numpy():
    rng = np.random.default_rng(0)
    b, t = rng.normal(size=(100, 36)), rng.normal(size=(100, 36))
    expected = [1 - abs(np.corrcoef(b[:, p], t[:, p])[0, 1]) for p in range(36)]
    np.testing.assert_allclose(pearson_sdc(b, t), expected)
    np.testing.assert_allclose(pearson_sdc(b, b), 0, atol=1e-12)
    np.testing.assert_allclose(pearson_sdc(b, -b), 0, atol=1e-12)
    assert pearson_sdc(b, np.ones_like(b)).tolist() == [1.0] * 36
    assert pearson_sdc(b, np.stack([t, t, b])).shape == (3, 36)


def _healthy_and_damaged(rng, n=40, length=64, paths=3):
    time = np.linspace(0, 1, length)
    base = np.sin(2 * np.pi * 5 * time)[None, :, None]
    healthy = base * (1 + 0.05 * rng.normal(size=(n, 1, paths))) + 0.01 * rng.normal(size=(n, length, paths))
    damaged = base * (1 + 0.05 * rng.normal(size=(1, 1, paths))) + 0.01 * rng.normal(size=(1, length, paths))
    damaged[0, :, 1] += 0.3 * np.cos(2 * np.pi * 9 * time)  # change only path 1
    return healthy, damaged


def test_q_index_detects_changed_path():
    healthy, damaged = _healthy_and_damaged(np.random.default_rng(1))
    q = QIndexSDC(n_components=2).fit(healthy)
    assert q.components_per_path() == [2, 2, 2]
    values = q.transform(damaged)[0]
    assert np.argmax(values) == 1
    assert values[1] > 5 * max(values[0], values[2])


def test_q_index_explained_variance_and_errors():
    healthy, _ = _healthy_and_damaged(np.random.default_rng(2))
    q = QIndexSDC(explained_variance=0.99).fit(healthy)
    assert all(1 <= k <= healthy.shape[0] for k in q.components_per_path())
    with pytest.raises(RuntimeError):
        QIndexSDC().transform(healthy)
    with pytest.raises(ValueError):
        q.transform(np.zeros((64, 5)))
    with pytest.raises(ValueError):
        QIndexSDC(n_components=0)


def test_metrics():
    assert localization_error([0, 0], [3, 4]) == pytest.approx(5)
    np.testing.assert_allclose(localization_error([[0, 0], [1, 1]], [[3, 4], [1, 1]]), [5, 0])
    a, b = region_accuracy([[5, 5], [5, 5], [5, 5]], [[6, 6], [15, 15], [45, 45]])
    assert a == pytest.approx(100 / 3) and b == pytest.approx(200 / 3)
    score = np.zeros((50, 50))
    score[10, 10], score[30, 30] = 2.0, 1.0
    assert top_area_min_distance(score, (30, 30), 0.0) == pytest.approx(np.hypot(20, 20))
    assert top_area_min_distance(score, (30, 30), 2 / 2500) == 0.0


def test_downsample_and_crop_matches_block_mean():
    x = np.arange(13108, dtype=float)[None, :]
    y = downsample_and_crop(x)
    assert y.shape == (1, 636)  # same length as the processed OGW arrays
    assert y[0, 0] == pytest.approx(np.mean(np.arange(200, 220)))


def test_frequency_index():
    assert frequency_index(40) == 0 and frequency_index(260) == 11
    with pytest.raises(ValueError):
        frequency_index(50)


def test_load_ogw_missing_and_fake(tmp_path, monkeypatch):
    monkeypatch.delenv("RAPIDW_DATA_DIR", raising=False)
    with pytest.raises(FileNotFoundError):
        load_ogw(40, tmp_path)
    np.save(tmp_path / "all_train_images.npy", np.zeros((12, 3, 20, 36, 1)))
    np.save(tmp_path / "all_X_damaged.npy", np.ones((12, 28, 20, 36, 1, 1)))
    monkeypatch.setenv("RAPIDW_DATA_DIR", str(tmp_path))
    d = load_ogw(60)
    assert d.healthy.shape == (3, 20, 36) and d.damaged.shape == (28, 20, 36)


def test_experiment_end_to_end_synthetic_signals(tmp_path):
    """Build signals whose Pearson SDC follows the synthetic model, run all methods."""
    rng = np.random.default_rng(0)
    n_s = 120
    t = np.linspace(0, 1, n_s)
    healthy = np.sin(2 * np.pi * 6 * t)[None, :, None] + 0.005 * rng.normal(size=(12, n_s, 36))
    damaged = np.repeat(healthy[:1], 28, axis=0).copy()
    for k, xy in enumerate(OGW_DAMAGES):
        s = synthetic_sdc(xy, amplitude=0.6, width=0.02)
        damaged[k] += s[None, :] * np.cos(2 * np.pi * 11 * t)[:, None] * 3
    res = run_experiment(healthy, damaged, ExperimentConfig(beta=1.02, q_components=3))
    summary = res.summary()
    assert set(summary) == {"RAPID", "E-RAPID", "RAPID-W", "RAPID-W/Q"}
    assert summary["RAPID-W"]["mean_error_cm"] <= summary["RAPID"]["mean_error_cm"]
    out = res.save(tmp_path / "res")
    data = json.loads((out / "summary.json").read_text())
    assert "RAPID-W/Q" in data["summary"]
    assert (out / "per_damage.csv").read_text().count("\n") == 1 + 4 * 28
