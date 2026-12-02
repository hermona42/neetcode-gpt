import numpy as np
from numpy.typing import NDArray


class Solution:

    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(z, dtype=np.float64)
        out = np.empty_like(arr)
        np.negative(arr, out=out)
        np.exp(out, out=out)
        out += 1.0
        np.reciprocal(out, out=out)
        return np.round(out, 5)

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(z, dtype=np.float64)
        out = np.empty_like(arr)
        return np.maximum(0.0, arr, out=out)