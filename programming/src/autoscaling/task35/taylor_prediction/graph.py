from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..constants import Constants352
from .prediction import (
    calculate_accurate_delay,
    calculate_second_order_prediction,
    calculate_taylor_delay_prediction,
    calculate_third_order_prediction,
    max_amount_per_second,
)

RESERVE = max_amount_per_second - Constants352._lambda.value


def get_taylor_prediciton_errors(predict=calculate_taylor_delay_prediction):
    errors = []
    steps = np.linspace(0.0, RESERVE - 0.1, 500)
    for step in steps:
        point = np.array([step])
        error = abs(calculate_accurate_delay(point) - predict(point))
        errors.append(error)

    return steps, np.array(errors)


def graph_taylor_prediciton_errors(show_graph: bool):
    fig, ax = plt.subplots(figsize=(7, 3.9), layout="constrained")
    point = np.array([RESERVE / 2])
    predictions = (
        calculate_taylor_delay_prediction,
        calculate_second_order_prediction,
        calculate_third_order_prediction,
    )
    for order, predict in enumerate(predictions, start=1):
        steps, errors = get_taylor_prediciton_errors(predict)
        ax.plot(steps, errors * 1000, label=f"Порядок {order}")
        prediction = predict(point)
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
