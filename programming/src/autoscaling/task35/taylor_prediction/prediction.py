from numpy.typing import NDArray

from src.autoscaling.task35.constants import Constants352

RESERVE = Constants352.mu.value * Constants352.c.value - Constants352._lambda.value


def calculate_accurate_delay(point: NDArray):
    return 1 / (RESERVE - point[0])


def calculate_taylor_delay_prediction(point: NDArray, order: int = 1):
    """Полином из п. 3.2.3 в точке h = point[0]."""
    if order < 0:
        raise ValueError("Порядок должен быть неотрицательным")
    return sum((point[0] / RESERVE) ** j for j in range(order + 1)) / RESERVE
