import numpy as np

from rapidw.animations import KEY_COLOURS, gif_beta_sweep, gif_explainer, gif_path_buildup
from rapidw.geometry import OGW_DAMAGES
from rapidw.synthetic import synthetic_sdc


def test_gifs_from_synthetic_sdc(tmp_path):
    from PIL import Image

    sdc = synthetic_sdc(OGW_DAMAGES[20], noise=0.01, rng=0)
    files = [
        gif_explainer(sdc, 20, tmp_path),
        gif_path_buildup(sdc, 20, tmp_path),
        gif_beta_sweep(sdc, 20, tmp_path, betas=np.linspace(1.005, 1.05, 4)),
    ]
    for f in files:
        with Image.open(f) as im:
            assert im.format == "GIF" and im.n_frames > 1
            # marker colours are reserved in the palette
            pal = np.array(im.getpalette()[: 3 * len(KEY_COLOURS)]).reshape(-1, 3)
            assert pal[0].tolist() == [255, 26, 26]
            assert im.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
