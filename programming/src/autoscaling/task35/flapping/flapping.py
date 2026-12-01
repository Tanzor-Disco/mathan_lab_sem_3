import numpy as np

from src.autoscaling.task35.constants import Constants354
from src.autoscaling.task35.euler_simulation import run_euler_simulation


def find_flapping_threshold(u0: float, time_delta: float) -> float:
    traffic = Constants354._lambda.value
    mu = Constants354.mu.value

    q_eq = u0 / (1 - u0)
    c_eq = traffic / (mu * u0)
    k_star = traffic * (1 - u0) ** 2 / (4 * u0)

    for k in np.linspace(0.8 * k_star, 2.0 * k_star, 241):
        _, q_history, _ = run_euler_simulation(
            c0=c_eq,
            q0=q_eq + 0.01,
            u0=u0,
            k=float(k),
            time_delta=time_delta,
            num_steps=round(1.0 / time_delta),
        )

        deviation = q_history - q_eq
        signs = np.sign(deviation[np.abs(deviation) > 1e-10])

        if np.count_nonzero(signs[1:] != signs[:-1]) >= 2:
            return float(k)

    raise ValueError(f"Колебания не обнаружены при u0={u0}")


def compare_flapping_thresholds() -> None:
    print("3.5.4. Сравнение порогов флаппинга с теорией из п. 3.3.4")
    traffic = Constants354._lambda.value

    for u0 in (0.6, 0.75, 0.9):
        k_star = traffic * (1 - u0) ** 2 / (4 * u0)
        k_numeric = find_flapping_threshold(u0, time_delta=0.0005)

        print(f"u0={u0:.2f} | теория: {k_star:.2f} | симуляция: {k_numeric:.2f}")
    print()


if __name__ == "__main__":
    compare_flapping_thresholds()
