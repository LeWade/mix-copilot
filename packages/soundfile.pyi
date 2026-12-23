"""Typed subset of SoundFile used by the DSP package and its tests."""

from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

class SoundFileInfo(NamedTuple):
    """File properties queried by the WAV loader."""

    frames: int
    samplerate: int
    channels: int
    format: str
    subtype: str

def info(file: str | Path) -> SoundFileInfo: ...
def read(
    file: str | Path,
    *,
    dtype: Literal["float32"],
    always_2d: Literal[True],
) -> tuple[NDArray[np.float32], int]: ...
def write(
    file: str | Path,
    data: NDArray[np.float32],
    samplerate: int,
    *,
    format: str,
) -> None: ...
