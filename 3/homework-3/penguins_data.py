"""penguins_data — a tiny stand-in for sklearn.datasets.load_iris().

30 penguins, 10 per species, 4 attributes. Provenance is documented in DESCR:
three of the columns are real measurements from the Palmer Penguins dataset,
the fourth (flipper width) is synthetic because no such column exists.
"""

import numpy as np
from sklearn.utils import Bunch

FEATURE_NAMES = [
    "beak_length_mm",
    "beak_width_mm",
    "flipper_length_mm",
    "flipper_width_mm",
]
TARGET_NAMES = ["Adelie", "Chinstrap", "Gentoo"]

DESCR = """Penguin measurements, 30 rows (10 per species)

species      real species name
beak_length  bill length in mm      (real, Palmer Penguins)
beak_width   bill depth in mm       (real, Palmer Penguins)
flipper_len  flipper length in mm   (real, Palmer Penguins)
flipper_wid  flipper width in mm    (SYNTHETIC: 20 + 0.20*flipper_len
                                     + species offset + N(0, 2.2) noise,
                                     numpy default_rng(7))

The species are Adelie, Chinstrap and Gentoo. Three columns are genuine
measurements; flipper width is generated because no penguin dataset records
it. Do not report results on the fourth column as if it were observed data.
"""

_DATA = np.array(
    [
        [39.1, 18.7, 181, 56.2],
        [36.6, 17.8, 185, 57.7],
        [39.5, 16.7, 178, 55],
        [39.6, 18.8, 190, 56],
        [35.7, 16.9, 185, 56],
        [42.8, 18.5, 195, 56.8],
        [35.7, 18, 202, 60.5],
        [39.7, 18.9, 184, 59.7],
        [36.2, 17.2, 187, 56.3],
        [41.1, 17.5, 190, 56.6],
        [46.1, 13.2, 211, 66.3],
        [45.5, 13.7, 214, 66.6],
        [42.9, 13.1, 215, 66.2],
        [42.6, 13.7, 213, 63.6],
        [44.9, 13.3, 213, 65.5],
        [45.3, 13.8, 208, 66.1],
        [48.2, 15.6, 221, 64.2],
        [44.9, 13.8, 212, 64.4],
        [49.4, 15.8, 216, 62],
        [43.3, 14, 208, 61.8],
        [46.5, 17.9, 192, 55.3],
        [51.3, 18.2, 197, 59.9],
        [45.9, 17.1, 190, 56.2],
        [48.5, 17.5, 191, 59.8],
        [46.4, 17.8, 191, 59.5],
        [47.5, 16.8, 199, 60.4],
        [50.9, 19.1, 196, 54.7],
        [49.8, 17.3, 198, 59.4],
        [45.2, 16.6, 191, 59.1],
        [55.8, 19.8, 207, 62.6]
    ],
    dtype=float,
)

_TARGET = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=int)


def load_penguins(as_frame=False):
    """Return a Bunch with the same fields as sklearn.datasets.load_iris()."""
    bunch = Bunch(
        data=_DATA.copy(),
        target=_TARGET.copy(),
        frame=None,
        target_names=np.array(TARGET_NAMES),
        feature_names=list(FEATURE_NAMES),
        DESCR=DESCR,
        filename=None,
    )
    if as_frame:
        import pandas as pd
        bunch.frame = pd.DataFrame(_DATA, columns=FEATURE_NAMES).assign(
            species=np.array(TARGET_NAMES)[_TARGET]
        )
    return bunch
