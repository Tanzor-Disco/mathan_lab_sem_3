import numpy as np

from src.autoscaling.task35.constants import Constants354
from src.autoscaling.task35.euler_simulation import run_euler_simulation


def find_flapping_limit(u0: float, dt=0.0005, duration=1.0) -> float:
    mu = Constants354.mu.value
    _lambda = Constants354._lambda.value

    q_balance = u0 / (1 - u0)
    c_balance = _lambda / (mu * u0)

    q0 = q_balance + 0.01
    c0 = c_balance

    flapping_limit_analytical = (_lambda * (1 - u0) ** 2) / (
        4 * u0
    )  # formula derived in Section 3.3.3

    experiment_k_values = np.linspace(
        0.8 * flapping_limit_analytical, 2.0 * flapping_limit_analytical, 241
    )
    for k in experiment_k_values:
        _, q_history, _ = run_euler_simulation(c0, q0, u0, k, dt, round(duration / dt))
        deviation = q_history - q_balance
        signs = np.sign(deviation[np.abs(deviation) > 1e-10])
        diff = 0
        for sign_idx, sign in enumerate(signs):
            if sign_idx == 0 or sign == 0:
                continue
            if sign != signs[sign_idx - 1]:
                diff += 1
        if diff >= 2:
            return k

    raise ValueError("Flapping didn't occur")


def compare_flapping_thresholds():
    print("3.5.4. Сравнение порогов флаппинга с теорией из п. 3.3.4")
    _lambda = Constants354._lambda.value
    print(f"{'u0':>6} | {'Аналитический':>15} | {'Численный':>12} | {'Ошибка (%)':>12}")
    print("-" * 54)

    for u0 in (0.6, 0.75, 0.9):
        analytical = _lambda * (1 - u0) ** 2 / (4 * u0)
        numerical = find_flapping_limit(u0)

        error = abs(numerical - analytical) / analytical * 100

        print(f"{u0:6.2f} | {analytical:15.4f} | " f"{numerical:12.4f} | {error:12.2f}")

    print(
        "При шаге 0.00025 с:",
        [find_flapping_limit(u, dt=0.00025) for u in (0.6, 0.75, 0.9)],
    )
    print("При u0=0.9 за 2 с:", find_flapping_limit(0.9, duration=2.0))


if __name__ == "__main__":
    compare_flapping_thresholds()
