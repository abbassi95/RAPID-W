import numpy as np

from rapidw.animations import gif_all_damages, gif_beta_sweep, gif_path_buildup
from rapidw.geometry import OGW_DAMAGES
from rapidw.synthetic import synthetic_sdc


def test_gifs_from_synthetic_sdc(tmp_path):
    from PIL import Image

    sdc = np.stack([synthetic_sdc(xy, noise=0.01, rng=k) for k, xy in enumerate(OGW_DAMAGES)])
    files = [
        gif_path_buildup(sdc[26], 26, tmp_path),
        gif_beta_sweep(sdc[26], 26, tmp_path, betas=np.linspace(1.005, 1.05, 4)),
        gif_all_damages(sdc, tmp_path),
    ]
    for f in files:
        with Image.open(f) as im:
            assert im.format == "GIF" and im.n_frames > 1
