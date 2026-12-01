from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .regression import MU, TRAFFIC, A, B, cost, gradient_descent


def graph_gradient_descent(show_graph: bool):
    exact = (TRAFFIC + np.sqrt(B * TRAFFIC * MU / A)) / MU

    print(
        "3.5.5. Градиентный спуск с постоянным и убывающим шагом. Сравнение с аналитическим минимумом"
    )
    print(f"Аналитически: c={exact.round(6)}, Φ={cost(exact):.6f}")

    runs = (
        ("Постоянный шаг", gradient_descent(lambda n: 0.2)),
        ("Убывающий шаг", gradient_descent(lambda n: 0.2 / (1 + n / 50))),
    )

    c1, c2 = np.meshgrid(
        np.linspace(9.5, 10.8, 200),
        np.linspace(8.4, 10.3, 200),
    )

    fig, ax = plt.subplots()
    ax.contour(c1, c2, cost(np.stack((c1, c2), axis=-1)), levels=18, colors="0.7")

    for label, path in runs:
        c = path[-1]
        print(f"{label}: итераций={len(path) - 1}, c={c.round(6)}, Φ={cost(c):.6f}")
        ax.plot(path[:, 0], path[:, 1], "o-", markersize=3, label=label)

    ax.scatter(10, 10, color="black", label="Старт", zorder=3)
    ax.scatter(*exact, color="red", marker="x", label="Аналитический минимум", zorder=4)
    ax.set(xlabel="c₁", ylabel="c₂")
    ax.legend()
    fig.tight_layout()
    output = Path("../figures/3_5_5_linear_regression.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")

    print()

    if show_graph:
        plt.show()
