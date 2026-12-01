import numpy as np

from .constants import (
    GRADIENT_STEPS,
    GRADIENT_TOLERANCE,
    MAX_ITERATIONS,
    OPTIMIZATION_SCALES,
    OPTIMIZATION_STEP,
)
from .simulation import calculate_mean_cost, get_analytical_settings


def calculate_gradient(point, steps=GRADIENT_STEPS):
    gradient = np.empty(2)
    for axis, step in enumerate(steps):
        left, right = point.copy(), point.copy()
        left[axis] -= step
        right[axis] += step
        gradient[axis] = (calculate_mean_cost(right) - calculate_mean_cost(left)) / (
            2 * step
        )
    return gradient


def gradient_descent(verbose=False):
    point = get_analytical_settings()
    value = calculate_mean_cost(point)
    history, costs = [point.copy()], [value]
    scales = np.array(OPTIMIZATION_SCALES)

    for iteration in range(MAX_ITERATIONS):
        gradient = calculate_gradient(point)
        scaled_gradient = scales * gradient
        gradient_norm = np.linalg.norm(scaled_gradient)
        if verbose:
            print(
                f"Итерация {iteration}: u0={point[0]:.9f}, k={point[1]:.6f}, "
                f"средние затраты={value:.12f}, |grad_z|={gradient_norm:.3g}",
                flush=True,
            )
        if gradient_norm < GRADIENT_TOLERANCE:
            return np.array(history), np.array(costs)

        # Обычный спуск в координатах z; возвращаем историю в (u0, k).
        direction = scales * scaled_gradient
        step = OPTIMIZATION_STEP
        for _ in range(25):
            candidate = point - step * direction
            try:
                new_value = calculate_mean_cost(candidate)
            except ValueError:
                new_value = np.inf
            # Условие Армихо и обязательное сохранение допустимой траектории.
            if new_value <= value - 1e-4 * step * gradient_norm**2:
                break
            step *= 0.5
        else:
            raise RuntimeError(
                "Не удалось подобрать шаг спуска; проверьте точность градиента"
            )
        point, value = candidate, new_value
        history.append(point.copy())
        costs.append(value)

    raise RuntimeError(f"Спуск не сошёлся за {MAX_ITERATIONS} итераций")
