from typing import Tuple

import numpy as np
from numpy._typing import NDArray

from src.autoscaling.task35.constants import Constants353


def run_euler_simulation(
    c0: float, q0: float, u0: float, k: float, time_delta: float, num_steps: int
) -> Tuple[NDArray, NDArray, NDArray]:

    steps = np.arange(num_steps + 1) * time_delta

    u, c, q = u0, c0, q0
    prev_time = 0
    q_history = [q0]
    c_history = [c0]

    for step in steps[1:]:
        u = q / (q + 1)
        prev_time = step

        q_speed = Constants353._lambda.value - Constants353.mu.value * c * u
        c_speed = k * c * (u / u0 - 1)

        q += q_speed * time_delta
        c += c_speed * time_delta

        q_history.append(q)
        c_history.append(c)
    return steps, np.array(q_history), np.array(c_history)


def stability_boundary(u0, k, left=0.0126, right=0.013, tol=1e-10):
    """Ищем границу роста быстрой моды около равновесия для варианта 8."""
    q_eq = u0 / (1 - u0)
    c_eq = Constants353._lambda.value / (Constants353.mu.value * u0)

    def grows(dt):
        _, q, _ = run_euler_simulation(c_eq, q_eq + 1e-5, u0, k, dt, 100)
        # Сравниваем две соседние амплитуды за полный цикл смены знака.
        return abs(q[-1] - q[-2]) >= abs(q[-3] - q[-4])

    if not 0 < left < right or tol <= 0 or grows(left) or not grows(right):
        raise ValueError("Нужен интервал перехода от затухания к росту")
    while right - left > tol:
        mid = (left + right) / 2
        if grows(mid):
            right = mid
        else:
            left = mid
    return (left + right) / 2
