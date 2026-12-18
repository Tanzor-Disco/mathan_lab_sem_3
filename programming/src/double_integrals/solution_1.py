import numpy as np


def section_1_midpoint(f, a, b, n):
    """Метод средних прямоугольников"""

    hx = a / n
    hy = b / n

    x = (np.arange(n) + 0.5) * hx
    y = (np.arange(n) + 0.5) * hy

    X, Y = np.meshgrid(x, y)

    result = hx * hy * np.sum(f(X, Y))

    return result


def section_1_trapezoid(f, a, b, n):
    """Метод трапеций."""

    hx = a / n
    hy = b / n

    x = np.linspace(0, a, n + 1)
    y = np.linspace(0, b, n + 1)

    X, Y = np.meshgrid(x, y)

    weights = np.ones(n + 1)
    weights[0] = 0.5
    weights[-1] = 0.5

    W = np.outer(weights, weights)

    result = hx * hy * np.sum(W * f(X, Y))

    return result
