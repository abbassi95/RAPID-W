from itertools import combinations

import numpy as np
import pytest

from rapidw import cli
from rapidw.data import (
    RAW_SAMPLES,
    damage_index,
    downsample_and_crop,
    healthy_from_raw,
    load_ogw,
    raw_pair_indices,
)
from rapidw.geometry import OGW_PAIRS


def test_damage_index_labels():
    assert damage_index("D1") == 0
    assert damage_index("d13") == 12
    assert damage_index(28) == 27
    for bad in ("D0", "D29", "X", 0):
        with pytest.raises(ValueError):
            damage_index(bad)


def test_raw_pair_indices_follow_combinations_order():
    allp = list(combinations(range(1, 13), 2))
    idx = raw_pair_indices()
    assert len(idx) == 36
    assert [allp[i] for i in idx] == list(OGW_PAIRS)


def _fake_raw(n_baselines=2, seed=0, n_freq=1):
    """Small stand-in for all_X_healthy.npy (one frequency, float32)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_freq, 66 * RAW_SAMPLES, n_baselines)).astype(np.float32)


def test_healthy_from_raw_matches_manual_extraction():
    raw = _fake_raw(n_freq=2)
    out = healthy_from_raw(raw, f=1)
    assert out.shape == (2, 636, 36)
    p = raw_pair_indices()[7]
    expected = downsample_and_crop(raw[1, p * RAW_SAMPLES:(p + 1) * RAW_SAMPLES, :].T)
    np.testing.assert_allclose(out[:, :, 7], expected)
    with pytest.raises(ValueError):
        healthy_from_raw(np.zeros((12, 10, 3)), 0)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """Raw (40 kHz only) + processed + damaged arrays in one folder."""
    root = tmp_path_factory.mktemp("ogw")
    rng = np.random.default_rng(1)
    raw = _fake_raw(2, seed=1)
    h40 = healthy_from_raw(raw, 0)  # (2, 636, 36)
    processed = np.broadcast_to(h40[None, ..., None], (12,) + h40.shape + (1,))
    np.save(root / "all_X_healthy.npy", raw)
    np.save(root / "all_train_images.npy", np.ascontiguousarray(processed))
    damaged = h40[0][None, None] + 0.1 * rng.normal(size=(12, 28, 636, 36))
    np.save(root / "all_X_damaged.npy", damaged[..., None, None])
    return root


def test_load_raw_equals_processed(data_dir):
    a = load_ogw(40, data_dir, healthy="processed")
    b = load_ogw(40, data_dir, healthy="raw")
    assert a.healthy_source == "all_train_images.npy" and b.healthy_source == "all_X_healthy.npy"
    np.testing.assert_allclose(a.healthy, b.healthy)


def test_auto_falls_back_to_raw(data_dir, tmp_path):
    import shutil

    for name in ("all_X_healthy.npy", "all_X_damaged.npy"):
        shutil.copy(data_dir / name, tmp_path / name)
    assert load_ogw(40, tmp_path).healthy_source == "all_X_healthy.npy"
    with pytest.raises(FileNotFoundError):
        load_ogw(40, tmp_path, healthy="processed")


def test_cli_run_methods_and_plot(data_dir, capsys, tmp_path):
    png = tmp_path / "out.png"
    rc = cli.main(["run", "--data-dir", str(data_dir), "--damage", "D5",
                   "--method", "RAPID", "rapidw", "RAPID-W/Q", "--plot", str(png), "--q-components", "1"])
    assert rc == 0 and png.is_file()
    out = capsys.readouterr().out
    assert "D5 at 40 kHz" in out and "RAPID-W/Q" in out and out.count("error") == 3


def test_cli_rejects_bad_method(data_dir):
    with pytest.raises(SystemExit):
        cli.main(["run", "--data-dir", str(data_dir), "--method", "RAPID-X"])


def test_cli_evaluate_and_demo(data_dir, tmp_path, capsys):
    assert cli.main(["evaluate", "--data-dir", str(data_dir), "--q-components", "1", "--out", str(tmp_path / "r")]) == 0
    assert (tmp_path / "r" / "f040kHz" / "summary.json").is_file()
    assert cli.main(["demo"]) == 0
    assert "RAPID-W" in capsys.readouterr().out


def test_method_figures_without_data(tmp_path, monkeypatch):
    from rapidw import figures

    monkeypatch.setenv("RAPIDW_DATA_DIR", str(tmp_path / "missing"))
    files = figures.make_all(tmp_path / "figs")
    names = {f.name for f in files}
    assert {"geometry.png", "principle.png", "random_sdc_maxima.png", "beta_sensitivity.png"} <= names
