"""rapidw -- RAPID-W: weighted correction of RAPID for guided-wave damage localisation.

Implementation of Abbassi et al., "A weighted correction of RAPID
for precise damage localization in composites using guided waves and
principal component analysis", EWSHM 2024, https://doi.org/10.58286/29828
"""

from .core import (
    DEFAULT_BETA,
    DEFAULT_C,
    METHODS,
    damage_map,
    e_rapid,
    elliptical_distributions,
    localize,
    rapid,
    rapid_w,
    ratio_maps,
    weighting_function,
)
from .geometry import OGW_DAMAGES, OGW_PAIRS, OGW_TRANSDUCERS, Grid, SensorNetwork, ogw_network
from .metrics import localization_error, region_accuracy, top_area_min_distance
from .sdc import QIndexSDC, pearson_sdc

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BETA", "DEFAULT_C", "METHODS", "Grid", "SensorNetwork", "OGW_DAMAGES", "OGW_PAIRS",
    "OGW_TRANSDUCERS", "QIndexSDC", "damage_map", "e_rapid", "elliptical_distributions", "localization_error",
    "localize", "ogw_network", "pearson_sdc", "rapid", "rapid_w", "ratio_maps", "region_accuracy",
    "top_area_min_distance", "weighting_function", "__version__",
]
