from pathlib import Path

import matplotlib.pyplot as plt

from src.autoscaling.task35.constants import Constants353

from .simulation import run_euler_simulation, stability_boundary


def graph_euler_stability(show_graph: bool) -> None:
    u0 = 0.75
    k = 10.0
    q_eq = u0 / (1 - u0)
    c_eq = Constants353._lambda.value / (Constants353.mu.value * u0)

    a = Constants353._lambda.value * (1 - u0) ** 2 / u0
    limit = 4 / (a + (a**2 - 4 * k * a) ** 0.5)
    estimate = stability_boundary(u0, k)
    print(
        f"3.5.3. Граница Эйлера: теория {limit:.12f}, опыт {estimate:.12f} с, ошибка {abs(estimate-limit):.3e}"
    )
    duration = 1.2
    fig, (ax_q, ax_c) = plt.subplots(2, 1, sharex=True)

    for dt in (0.012, 0.015):
        times, q_history, c_history = run_euler_simulation(
            c0=c_eq,
            q0=q_eq + 0.01,
            u0=u0,
            k=k,
            time_delta=dt,
            num_steps=round(duration / dt),
        )

        label = f"Δt = {dt:g} с"
        ax_q.plot(times, q_history - q_eq, label=label)
        ax_c.plot(times, c_history - c_eq, label=label)

    ax_q.set_ylabel("Отклонение очереди q − q*")
    ax_c.set_ylabel("Отклонение числа реплик c − c*")
    ax_c.set_xlabel("Время, с")

    for ax in (ax_q, ax_c):
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()

    output = Path("../figures/3_5_3_euler_simulation.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")

    if show_graph:
        plt.show()


if __name__ == "__main__":
    graph_euler_stability(True)
