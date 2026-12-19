from _collections_abc import Callable
from typing import Literal, Tuple

import numpy as np
from numpy._typing import NDArray

Point = NDArray
Function = Callable[[Point], float]

DifferenceMethod = Literal["forward", "central"]


def get_shifted_points(point: Point, axis: int, step: float) -> Tuple[NDArray, NDArray]:
    left_point = np.array(point, dtype=float, copy=True)
    right_point = np.array(point, dtype=float, copy=True)

    left_point[axis] -= step
    right_point[axis] += step
    return left_point, right_point


def calculate_partial_derivative(
    function: Function,
    point: Point,
    axis: int,
    step: float = 0.0008603464416684491,  # optimal value found in 3.5.1
    method: DifferenceMethod = "central",
) -> float:

    if axis >= len(point) or axis < 0:
        raise IndexError(
            f"Axis {axis} out of bounds for point with {len(point)} coordinates"
        )
    if step <= 0:
        raise ValueError(f"step should be more than zero, current value: {step}")
    if method not in ("forward", "central"):
        raise ValueError(
            f"invalid method encountered: {method}, should be central or forward"
        )

    if method == "central":
        left, right = get_shifted_points(point, axis, step)
        left_val = function(left)
        right_val = function(right)

        diff = right_val - left_val
        interval_len = 2 * step
        return diff / interval_len

    _, right = get_shifted_points(point, axis, step)
    right_val = function(right)
    point_val = function(point)
    diff = right_val - point_val
    return diff / step
