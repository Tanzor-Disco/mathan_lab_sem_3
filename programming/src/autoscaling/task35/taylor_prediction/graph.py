from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .prediction import (
    RESERVE,
    calculate_accurate_delay,
    calculate_taylor_delay_prediction,
)


def get_taylor_prediciton_errors(order: int = 1):
    steps = np.linspace(0.0, RESERVE - 0.1, 500)
    point = steps[None, :]
    return steps, np.abs(
        calculate_accurate_delay(point)
        - calculate_taylor_delay_prediction(point, order)
    )


def graph_taylor_prediciton_errors(show_graph: bool):
    fig, ax = plt.subplots(figsize=(7, 3.9), layout="constrained")
    point = np.array([RESERVE / 2])
    for order in (1, 2, 3):
        steps, errors = get_taylor_prediciton_errors(order)
        ax.plot(steps, errors * 1000, label=f"Порядок {order}")
        prediction = calculate_taylor_delay_prediction(point, order)
        error = abs(prediction - calculate_accurate_delay(point))
        print(
            f"3.5.2. h={point[0]:g}, P{order}={prediction*1000:g} мс, ошибка {error*1000:g} мс"
        )
    ax.axvline(point[0], color="0.45", ls=":", label="h = s/2")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set(xlabel="Прирост трафика h, запросов/с", ylabel="Абсолютная ошибка, мс")
    ax.grid(alpha=0.3)
    ax.legend()
    output = Path("../figures/3_5_2_taylor_prediction.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    if show_graph:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    graph_taylor_prediciton_errors(True)
