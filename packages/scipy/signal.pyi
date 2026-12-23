"""Typed signal-processing functions used by the digital filter module."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

def butter(
    N: int,
    Wn: float | tuple[float, float],
    btype: str = "lowpass",
    output: Literal["sos"] = "sos",
) -> NDArray[np.float64]: ...
def sosfiltfilt(
    sos: NDArray[np.float64],
    x: NDArray[np.float32],
    axis: int = -1,
) -> NDArray[np.float32]: ...
