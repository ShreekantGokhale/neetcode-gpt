import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        # znew = z - np.max(z)
        # tot = np.sum([np.exp(i) for i in znew])
        # return np.round([(np.exp(i)/tot) for i in znew],4)
        return np.round(np.exp(z-np.max(z))/np.sum(np.exp(z-np.max(z))),4)
