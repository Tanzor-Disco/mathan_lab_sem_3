from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .regression import _lambda, a, b, get_cost, gradient_descent, mu1, mu2


def graph_gradient_descent(show_graph: bool) -> None:
    # Analytical minimum derived in Section 3.4
    exact = np.array(
        [
            (_lambda + np.sqrt(b * _lambda * mu1 / a)) / mu1,
            (_lambda + np.sqrt(b * _lambda * mu2 / a)) / mu2,
        ]
    )

    constant_history = gradient_descent(False)
    decreasing_history = gradient_descent(True)

    runs = (
        ("Постоянный шаг", constant_history),
        ("Убывающий шаг", decreasing_history),
    )

    print("3.5.5. Сравнение методов градиентного спуска")
    print(f"Аналитический минимум: " f"c={exact.round(6)}, Φ={get_cost(*exact):.6f}")

    # Grid for cost function contour lines
    c1, c2 = np.meshgrid(
        np.linspace(9.5, 10.8, 200),
        np.linspace(8.4, 10.3, 200),
    )

    costs = get_cost(c1, c2)

    fig, ax = plt.subplots(figsize=(9, 7))

    contours = ax.contour(
        c1,
        c2,
        costs,
        levels=25,
        colors="0.7",
    )

    ax.clabel(contours, fontsize=8, fmt="%.2f")

    for label, history in runs:
        final_point = history[-1]

        print(
            f"{label}: "
            f"итераций={len(history) - 1}, "
            f"c={final_point.round(6)}, "
            f"Φ={get_cost(*final_point):.6f}"
        )

        ax.plot(
            history[:, 0],
            history[:, 1],
            "o-",
            markersize=3,
            linewidth=1.5,
            label=label,
        )

    ax.scatter(
        10,
        10,
        color="black",
        label="Начальная точка",
        zorder=4,
    )

    ax.scatter(
        *exact,
        color="red",
        marker="x",
        s=80,
        label="Аналитический минимум",
        zorder=5,
    )

    ax.set_xlabel("Количество реплик c₁")
    ax.set_ylabel("Количество реплик c₂")
    ax.set_title("3.5.5. Траектории градиентного спуска")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    output = Path("../figures/3_5_5_linear_regression.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output, bbox_inches="tight")

    print()

    if show_graph:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    graph_gradient_descent(True)
