from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .constants import DELAY, DURATION, SPIKE_START, TIME_DELTA
from .optimization import gradient_descent
from .simulation import calculate_mean_cost, run_euler_simulation, traffic


def graph_realistic_conditions(show_graph: bool):
    print("3.6. Настройка при переменном трафике и задержке", flush=True)
    print(
        f"Длительность={DURATION:g} с, dt={TIME_DELTA:g} с, задержка={DELAY:g} с",
        flush=True,
    )
    history, costs = gradient_descent(verbose=True)
    initial, found = history[0], history[-1]
    print(f"Исходные: u0={initial[0]:.9f}, k={initial[1]:.6f}, Φ={costs[0]:.12f}")
    print(f"Найденные: u0={found[0]:.9f}, k={found[1]:.6f}, Φ={costs[-1]:.12f}")
    print(
        f"Снижение затрат: {costs[0] - costs[-1]:.12f} "
        f"({100 * (costs[0] - costs[-1]) / costs[0]:.9f} %)",
        flush=True,
    )
    # Проверяем обе настройки на тех же полных сутках с вдвое меньшим dt.
    print(
        "Проверка временного шага: настройка | Φ(dt) | Φ(dt/2) | разность", flush=True
    )
    for label, point, value in (
        ("Исходная", initial, costs[0]),
        ("Найденная", found, costs[-1]),
    ):
        refined = calculate_mean_cost(point, time_delta=TIME_DELTA / 2)
        print(
            f"{label}: {value:.12f} | {refined:.12f} | {abs(value-refined):.3e}",
            flush=True,
        )

    output = Path("../figures")
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output / "3_6_optimization.csv",
        np.column_stack((history, costs)),
        delimiter=",",
        header="u0,k,mean_cost",
        comments="",
    )

    # Полные суточные прогоны в каждой точке сетки, без замены стационарной формулой.
    u_values = np.linspace(min(history[:, 0]) - 0.0003, max(history[:, 0]) + 0.0003, 15)
    k_values = np.linspace(max(1, min(history[:, 1]) - 8), max(history[:, 1]) + 8, 15)
    surface = np.empty((len(k_values), len(u_values)))
    for row, k in enumerate(k_values):
        for column, u0 in enumerate(u_values):
            try:
                surface[row, column] = calculate_mean_cost(np.array([u0, k]))
            except ValueError:
                surface[row, column] = np.nan
        print(f"Линии уровня: строка {row + 1}/{len(k_values)}", flush=True)

    fig, ax = plt.subplots()
    levels = ax.contour(u_values, k_values, np.ma.masked_invalid(surface), levels=18)
    ax.clabel(levels, fontsize=7, fmt="%.6f")
    ax.plot(history[:, 0], history[:, 1], "o-", markersize=3, label="Градиентный спуск")
    ax.scatter(*initial, color="black", label="Аналитические настройки", zorder=4)
    ax.scatter(*found, color="red", marker="x", label="Найденные настройки", zorder=5)
    ax.set(
        xlabel="Целевая загрузка u₀",
        ylabel="k, 1/с",
        title="3.6. Средние затраты за сутки",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "3_6_cost_contours.pdf", bbox_inches="tight")

    plot_trajectories(initial, found, output)

    if show_graph:
        plt.show()
    else:
        plt.close("all")
    return history, costs


def plot_trajectories(initial, found, output):
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), layout="constrained")
    for label, point in (("Аналитические настройки", initial), ("После спуска", found)):
        # На суточном графике шаг в секунду скрывает переход после скачка.
        times, queue, replicas, _ = run_euler_simulation(*point, sample_interval=0.02)
        window = (times >= SPIKE_START - 0.04) & (times <= SPIKE_START + 0.5)
        axes[1].plot(times[window] - SPIKE_START, queue[window], ".-", label=label)
        axes[2].plot(times[::50] / 3600, replicas[::50], label=label)
        print(
            f"{label}: максимум очереди на отрезке всплеска при выборке 0.02 с — {queue[window].max():.6f}"
        )
    axes[0].plot(times[::50] / 3600, traffic(times[::50]))
    axes[0].set(xlabel="Время, ч", ylabel="λ(t), запросов/с")
    axes[1].set(xlabel="Время от начала всплеска, с", ylabel="Очередь q, запросов")
    axes[2].set(ylabel="Ресурс c, реплик", xlabel="Время, ч")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend()
    axes[2].legend()
    fig.savefig(output / "3_6_trajectories.pdf", bbox_inches="tight")
