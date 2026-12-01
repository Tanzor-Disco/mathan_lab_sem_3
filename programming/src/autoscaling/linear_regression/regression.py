import matplotlib.pyplot as plt
import numpy as np

TRAFFIC = 2000.0
MU = np.array([250.0, 300.0])
A, B = 3.0, 2.0


def cost(c):
    reserve = MU * c - TRAFFIC
    return np.sum(A * c + B * TRAFFIC / reserve, axis=-1)


def gradient_descent(step_at):
    c = np.array([10.0, 10.0])
    history = [c.copy()]

    for iteration in range(10_000):
        reserve = MU * c - TRAFFIC
        gradient = A - B * TRAFFIC * MU / reserve**2

        if np.linalg.norm(gradient) < 1e-8:
            return np.array(history)

        c = c - step_at(iteration) * gradient
        if np.any(MU * c <= TRAFFIC):
            raise ValueError("Шаг вывел точку за допустимую область")

        history.append(c)

    raise RuntimeError("Спуск не сошёлся за 10 000 итераций")
