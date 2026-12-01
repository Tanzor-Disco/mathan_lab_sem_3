import numpy as np
from numpy._typing import NDArray

from src.autoscaling.task35.constants import Constants352
from src.autoscaling.task35.derivatives import calculate_partial_derivative

max_amount_per_second = Constants352.mu.value * Constants352.c.value
TAILOR_START_TRAFFIC_INCREASE = 0.0


def calculate_accurate_delay(point: NDArray) -> float:
    traffic_increase = point[0]
    return 1 / (max_amount_per_second - (Constants352._lambda.value + traffic_increase))


def calculate_taylor_delay_prediction(point: NDArray):
    # using only the initial value and first derivative in taylor
    traffic_increase = point[0]
    start_point = np.array([TAILOR_START_TRAFFIC_INCREASE])

    accurate_start_value = calculate_accurate_delay(start_point)
    start_first_derivative = calculate_partial_derivative(
        function=calculate_accurate_delay, point=start_point, axis=0
    )
    return accurate_start_value + start_first_derivative * traffic_increase


if __name__ == "__main__":
    point = np.array([2.0])
    accurate = calculate_accurate_delay(point)
    pred = calculate_taylor_delay_prediction(point)
    print(f"accurate: {accurate}, pred: {pred}")
