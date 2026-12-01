from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy._typing import NDArray

from .prediction import (calculate_accurate_delay,
                         calculate_taylor_delay_prediction)


def get_taylor_prediciton_errors() -> Tuple[NDArray, NDArray]:
    errors = []
    steps = np.linspace(0.0, 249.9, 500)
    for step in steps:
        point = np.array([step])
        error = abs(
            calculate_accurate_delay(point) - calculate_taylor_delay_prediction(point)
        )
        errors.append(error)

    return steps, np.array(errors)


def graph_taylor_prediciton_errors(show_graph: bool):
    steps, errors = get_taylor_prediciton_errors()

    fig, ax = plt.subplots()
    ax.plot(steps, errors * 1000, label="Прогноз Тейлора первого порядка")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("Прирост трафика h, запросов/с")
    ax.set_ylabel("Абсолютная ошибка, мс")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output = Path("../figures/3_5_2_taylor_prediction.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")

    if show_graph:
        plt.show()


if __name__ == "__main__":
    graph_taylor_prediciton_errors(True)
