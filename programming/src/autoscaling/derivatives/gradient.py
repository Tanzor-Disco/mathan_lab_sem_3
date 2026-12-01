import numpy as np
from numpy._typing import NDArray

from .partial import (DifferenceMethod, Function, Point,
                      calculate_partial_derivative)


def calculate_gradient(
    point: Point,
    function: Function,
    step: float = 1,
    method: DifferenceMethod = "central",
) -> NDArray[np.float64]:

    partials = []
    for axis in range(len(point)):
        partial = calculate_partial_derivative(
            function=function,
            axis=axis,
            step=step,
            point=point,
            method=method,
        )
        partials.append(partial)
    return np.array(partials)
