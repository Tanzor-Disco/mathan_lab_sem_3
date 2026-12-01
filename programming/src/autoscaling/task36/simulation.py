from typing import Tuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .constants import (
    DAILY_AMPLITUDE,
    DELAY,
    DURATION,
    SPIKE_AMPLITUDE,
    SPIKE_END,
    SPIKE_START,
    TIME_DELTA,
    Constants36,
)


def get_analytical_settings() -> NDArray:
    traffic = Constants36.lambda0.value
    mu = Constants36.mu.value
    a, b = Constants36.a.value, Constants36.b.value
    c_star = traffic / mu + np.sqrt(b * traffic / (a * mu))
    u_star = traffic / (mu * c_star)
    k_star = traffic * (1 - u_star) ** 2 / (4 * u_star)
    return np.array([u_star, k_star])


def get_initial_state() -> Tuple[float, float]:
    # Одна постоянная история для всех сравниваемых настроек, t <= 0.
    u_star, _ = get_analytical_settings()
    q0 = u_star / (1 - u_star)
    c0 = Constants36.lambda0.value / (Constants36.mu.value * u_star)
    return q0, c0


def traffic(time):
    time = np.asarray(time)
    return Constants36.lambda0.value * (
        1
        + DAILY_AMPLITUDE * np.sin(2 * np.pi * time / DURATION)
        + SPIKE_AMPLITUDE * ((time >= SPIKE_START) & (time < SPIKE_END))
    )


@njit(cache=True)
def _run_euler_simulation(
    u0,
    k,
    q0,
    c0,
    time_delta,
    num_steps,
    delay,
    save_every,
    mu,
    lambda0,
    a,
    b,
    daily_amplitude,
    spike_amplitude,
    spike_start,
    spike_end,
    period,
):
    lag = delay / time_delta
    if abs(lag - round(lag)) < 1e-9:
        lag = float(round(lag))
    lag_whole = int(np.floor(lag))
    lag_fraction = lag - lag_whole
    # Отрицательные индексы соответствуют постоянной начальной истории.
    buffer = np.full(lag_whole + 2, q0 / (1 + q0))
    size = (num_steps + save_every - 1) // save_every + 1
    times, q_history, c_history = np.empty(size), np.empty(size), np.empty(size)
    times[0], q_history[0], c_history[0] = 0.0, q0, c0
    q, c, total, saved = q0, c0, 0.0, 1

    for n in range(num_steps):
        u = q / (1 + q)
        buffer[n % len(buffer)] = u
        delayed_u = (1 - lag_fraction) * buffer[
            (n - lag_whole) % len(buffer)
        ] + lag_fraction * buffer[(n - lag_whole - 1) % len(buffer)]
        t = n * time_delta
        load = lambda0 * (
            1
            + daily_amplitude * np.sin(2 * np.pi * t / period)
            + spike_amplitude * (spike_start <= t < spike_end)
        )
        # Метод Эйлера из 3.5; задерживается только загрузка регулятора.
        next_q = q + time_delta * (load - mu * c * u)
        next_c = c + time_delta * k * c * (delayed_u / u0 - 1)
        if (
            not np.isfinite(next_q)
            or not np.isfinite(next_c)
            or next_q < 0
            or next_c <= 0
            or max(next_q, next_c) > 1e8
        ):
            return times[:saved], q_history[:saved], c_history[:saved], np.inf
        # Трапеции на каждом шаге, до прореживания графика.
        total += 0.5 * (a * (c + next_c) + b * (q + next_q))
        q, c = next_q, next_c
        if (n + 1) % save_every == 0 or n + 1 == num_steps:
            times[saved], q_history[saved], c_history[saved] = (
                (n + 1) * time_delta,
                q,
                c,
            )
            saved += 1
    return times, q_history, c_history, total / num_steps


def run_euler_simulation(
    u0: float,
    k: float,
    time_delta: float = TIME_DELTA,
    duration: float = DURATION,
    delay: float = DELAY,
    sample_interval: float = 1.0,
) -> Tuple[NDArray, NDArray, NDArray, float]:
    if not np.isfinite([u0, k, time_delta, duration, delay, sample_interval]).all():
        raise ValueError("Параметры должны быть конечными")
    if (
        not 0 < u0 < 1
        or k <= 0
        or time_delta <= 0
        or duration <= 0
        or delay < 0
        or sample_interval <= 0
    ):
        raise ValueError("Нужны 0 < u0 < 1, k > 0, dt > 0, duration > 0, delay >= 0")
    num_steps = round(duration / time_delta)
    if not np.isclose(num_steps * time_delta, duration, rtol=0, atol=1e-8):
        raise ValueError("duration должна быть кратна time_delta")
    q0, c0 = get_initial_state()
    result = _run_euler_simulation(
        u0,
        k,
        q0,
        c0,
        time_delta,
        num_steps,
        delay,
        max(1, round(sample_interval / time_delta)),
        Constants36.mu.value,
        Constants36.lambda0.value,
        Constants36.a.value,
        Constants36.b.value,
        DAILY_AMPLITUDE,
        SPIKE_AMPLITUDE,
        SPIKE_START,
        SPIKE_END,
        DURATION,
    )
    if not np.isfinite(result[3]):
        raise ValueError("Недопустимая траектория: q < 0, c <= 0 или расходимость")
    return result


def calculate_mean_cost(point: NDArray, time_delta: float = TIME_DELTA) -> float:
    # Сохраняем только концы траектории, но считаем затраты на всей сетке.
    *_, mean_cost = run_euler_simulation(
        *point, time_delta=time_delta, sample_interval=DURATION
    )
    return mean_cost
