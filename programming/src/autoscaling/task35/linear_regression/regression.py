import matplotlib.pyplot as plt
import numpy as np
from numpy._typing import NDArray

from src.autoscaling.task35 import constants

_lambda = constants.Constants355._lambda.value
a = constants.Constants355.a.value
b = constants.Constants355.b.value
mu1 = constants.Constants355.mu1.value
mu2 = constants.Constants355.mu2.value


def get_cost(c1: NDArray, c2: NDArray) -> NDArray:
    return (
        a * c1
        + a * c2
        + (b * _lambda) / (mu1 * c1 - _lambda)
        + (b * _lambda) / (mu2 * c2 - _lambda)
    )


def get_gradient(point: NDArray) -> NDArray:
    # derivatives can be found be differentiating the cost function
    dc1 = a - (b * _lambda * mu1) / (mu1 * point[0] - _lambda) ** 2
    dc2 = a - (b * _lambda * mu2) / (mu2 * point[1] - _lambda) ** 2

    return np.array([dc1, dc2])


def calc_step_at_iter(iter: int) -> float:
    return 0.1 / (1 + 0.01 * iter)


def calc_gradient_vector_length(gradient: NDArray) -> float:
    return np.sqrt(gradient[0] ** 2 + gradient[1] ** 2)


def gradient_descent(change_step: bool) -> NDArray:
    step = 0.1
    point = np.array([10.0, 10.0])
    gradient = get_gradient(point)
    iter = 0
    descent_history = [point.copy()]
    while calc_gradient_vector_length(gradient) > 1e-8:
        if iter >= 10_000:
            raise RuntimeError("Gradient descent did not converge")

        point -= gradient * step
        descent_history.append(point.copy())

        iter += 1
        if change_step:
            step = calc_step_at_iter(iter)
        gradient = get_gradient(point)

    return np.array(descent_history)
