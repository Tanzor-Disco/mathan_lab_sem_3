from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy._typing import NDArray

from .gradient import calculate_gradient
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
        derivative = calculate_partial_derivative(function, point, axis, step)
        error = abs(PRECISE_DERIVATIVE - derivative)
        derivatives.append(error)

    return np.array(derivatives)


def get_errors_for_forward(
    point: Point = CHOSEN_POINT, function: Function = delay, axis=0
) -> NDArray:

    derivatives = []
    for step in STEPS:
        derivative = calculate_partial_derivative(
            function, point, axis, step, method="forward"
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


def graph_delay_levels():
    traffic, replicas, mu = CHOSEN_POINT
    rates = np.linspace(1550, 2450)
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for ms in range(2, 7):
        ax.plot(rates, (rates + 1000 / ms) / mu, label=f"{ms} мс")
    ax.scatter(traffic, replicas, color="black", zorder=5, label="Рабочая точка")
    ax.set(xlabel="Трафик λ, запросов/с", ylabel="Ресурс c, реплик")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.25)
    output = Path("../figures/3_1_levels.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def graph_partial_derivatives_errors(show_graph: bool):
    graph_delay_levels()

    fig, ax = plt.subplots()

    central_errors = get_errors_for_center()
    forward_errors = get_errors_for_forward()

    for method, errors in (("forward", forward_errors), ("central", central_errors)):
        i = np.argmin(errors)
        value = calculate_partial_derivative(delay, CHOSEN_POINT, 0, STEPS[i], method)
        grad = calculate_gradient(CHOSEN_POINT, delay, step=1e-5, method=method)
        print(
            f"3.5.1. {method}: h={STEPS[i]:.9g}, D={value:.15g}, ошибка={errors[i]:.6g}, градиент при h=1e-5: {grad}"
        )
    ax.loglog(STEPS, forward_errors, label="Правая разность")
    ax.loglog(STEPS, central_errors, label="Центральная разность")

    ax.set_xlabel("Шаг h, запросов/с")
    ax.set_ylabel("Абсолютная ошибка, с²/запрос")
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
