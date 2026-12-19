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
