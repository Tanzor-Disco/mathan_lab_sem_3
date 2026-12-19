"""Метод средних прямоугольников в прямоугольной области новых координат."""

from math import pi, prod

import numpy as np


def midpoint(g, lengths, n):
    """Интеграл g по [0,L1] × [0,L2] × [0,L3], n частей на каждой оси."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("n должно быть положительным целым")
    steps = tuple(length / n for length in lengths)
    centers = np.arange(n) + 0.5
    x, y, z = np.meshgrid(*(centers * h for h in steps), indexing="ij", sparse=True)
    # Даже если g не зависит от одной из координат, суммируем все n³ ячеек.
    values = np.broadcast_to(g(x, y, z), (n, n, n))
    return float(values.sum(dtype=float) * prod(steps))


def rotation(a, b, c, n, *, volume=False):
    """Поворот сохраняет квадрат расстояния и объём при любом угле."""

    def g(u, v, w):
        return 1.0 if volume else u**2 + v**2 + w**2

    return midpoint(g, (a, b, c), n)


def cylinder(radius, height, n, *, volume=False):
    """Полуцилиндр y >= 0. Якобиан равен r."""

    def g(r, theta, z):
        return r if volume else (1 + r**2 + z) * r

    return midpoint(g, (radius, pi, height), n)


def hemisphere(radius, n, *, volume=False):
    """Верхний полушар. Полярный угол phi отсчитывается от оси z."""

    def g(r, theta, phi):
        jacobian = r**2 * np.sin(phi)
        return jacobian if volume else (r * np.cos(phi)) ** 2 * jacobian

    return midpoint(g, (radius, 2 * pi, pi / 2), n)
