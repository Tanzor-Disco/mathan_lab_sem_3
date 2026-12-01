import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy._typing import NDArray

from .partial import Function, Point, calculate_partial_derivative


def delay(point: Point) -> float:
    traffic, replicas, capacity_per_replica = point
    return 1.0 / (capacity_per_replica * replicas - traffic)


CHOSEN_POINT = np.array([2000, 9, 250], dtype=np.float64)
PRECISE_DERIVATIVE = 0.000016
STEPS = np.logspace(-14, 2, num=200)


def get_errors_for_center(
    point: Point = CHOSEN_POINT,
    function: Function = delay,
    axis=0,
) -> NDArray:
    derivatives = []
    for step in STEPS:
        derivative = calculate_partial_derivative(delay, CHOSEN_POINT, axis, step)
        error = abs(PRECISE_DERIVATIVE - derivative)
        derivatives.append(error)

    return np.array(derivatives)


def get_errors_for_forward(
    point: Point = CHOSEN_POINT, function: Function = delay, axis=0
) -> NDArray:

    derivatives = []
    for step in STEPS:
        derivative = calculate_partial_derivative(
            delay, CHOSEN_POINT, axis, step, method="forward"
        )
        error = abs(PRECISE_DERIVATIVE - derivative)
        derivatives.append(error)

    return np.array(derivatives)


def get_optimal_center_step() -> float:
    center_errors = get_errors_for_center()
    minimal_error = 2e9
    optimal_step = 0
    for error_idx, error in enumerate(center_errors):
        if error < minimal_error:
            minimal_error = error
            optimal_step = STEPS[error_idx]
    return optimal_step


def get_optimal_forward_step():
    center_errors = get_errors_for_forward()
    minimal_error = 2e9
    optimal_step = 0
    for error_idx, error in enumerate(center_errors):
        if error < minimal_error:
            minimal_error = error
            optimal_step = STEPS[error_idx]
    return optimal_step


def graph_partial_derivatives_errors(show_graph: bool):

    fig, ax = plt.subplots()

    central_errors = get_errors_for_center()
    forward_errors = get_errors_for_forward()

    ax.loglog(STEPS, forward_errors, label="Правая разность")
    ax.loglog(STEPS, central_errors, label="Центральная разность")

    ax.set_xlabel("Шаг h")
    ax.set_ylabel("Абсолютная ошибка")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    # saving
    output = Path("../figures/3_5_1_derivative_errors.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")

    if show_graph:
        plt.show()


if __name__ == "__main__":
    print(f"центральный оптимальный шаг: {get_optimal_center_step()}")
    print(f"правый оптимальный шаг: {get_optimal_forward_step()}")
    graph_partial_derivatives_errors(True)
