"""Array type aliases, so signatures say what kind of numbers they carry."""

from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating[Any]]
