import numpy as np
from numpy.typing import NDArray


class Solution:

    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(z, dtype=np.float64)
        pos = arr >= 0
        out = np.empty_like(arr)
        out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
        exp_z = np.exp(arr[~pos])
        out[~pos] = exp_z / (1.0 + exp_z)
        return np.round(out, 5)

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(0.0, np.asarray(z, dtype=np.float64))