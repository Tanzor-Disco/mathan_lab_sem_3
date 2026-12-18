"""Раздел 2, вариант 8. Запуск из programming: python -m src.triple_integrals.experiments"""

from math import log2, pi
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .solution import cylinder, hemisphere, rotation

FIGURES = Path(__file__).resolve().parents[3] / "figures"
A, B, C, ALPHA = 1, 2, 3, -pi / 3
R, H = 3, 2
GRIDS = (8, 16, 32, 64)
INK, BLUE, TEAL = "#18364b", "#225e9b", "#00776f"


def scene(ax, names, lengths, azimuth):
    """Ортогональная проекция на две ортонормированные оси экрана."""
    t, elevation = azimuth, 0.48
    screen = np.array(
        [
            [np.cos(t), -np.sin(t), 0],
            [
                np.sin(t) * np.sin(elevation),
                np.cos(t) * np.sin(elevation),
                np.cos(elevation),
            ],
        ]
    )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.13)
    for endpoint, name in zip(np.diag(lengths), names):
        xy = screen @ endpoint
        ax.plot([0, xy[0]], [0, xy[1]], alpha=0)
        ax.annotate("", xy, (0, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
        ax.annotate(
            f"${name}$",
            xy,
            11 * xy / np.linalg.norm(xy),
            textcoords="offset points",
            ha="center",
            va="center",
            color=INK,
            fontsize=12,
        )
    return screen


def box(ax, angle, names):
    screen = scene(ax, names, (3.7, 3.5, 4.1), 0.36 if angle else -0.65)
    u = A * np.array([np.cos(angle), np.sin(angle), 0])
    v = B * np.array([-np.sin(angle), np.cos(angle), 0])
    w = np.array([0, 0, C])
    bottom = np.array([np.zeros(3), u, u + v, v])
    for face, color in [
        (bottom + w, "#9eddd3"),
        (bottom[[0, 1, 1, 0]] + [0 * w, 0 * w, w, w], "#abd3ef"),
        (bottom[[1, 2, 2, 1]] + [0 * w, 0 * w, w, w], "#75b6d0"),
    ]:
        ax.fill(*(screen @ face.T), color=color, alpha=0.6)
    for i, point in enumerate(bottom):
        nxt = bottom[(i + 1) % 4]
        for start, end in [(point, nxt), (point + w, nxt + w), (point, point + w)]:
            ax.plot(*(screen @ np.array([start, end]).T), color=BLUE, lw=1.2)
    for point, label, offset in [
        (u / 2, "a=1", (0, -11)),
        (u + v / 2, "b=2", (8, -12)),
        (u + v + w / 2, "c=3", (19, 0)),
    ]:
        ax.annotate(
            f"${label}$",
            screen @ point,
            offset,
            textcoords="offset points",
            ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )


def plot_domains():
    fig = Figure(figsize=(6.6, 2.85), layout="constrained")
    left, right = fig.subplots(1, 2)
    box(left, ALPHA, "xyz")
    box(right, 0, "uvw")
    fig.savefig(FIGURES / "triple_1_domain.pdf")

    for number in (2, 3):
        fig = Figure(figsize=(5.4, 3.0), layout="constrained")
        ax = fig.subplots()
        screen = scene(ax, "xyz", (4.25, 6.8, 4.3), 0.48)

        def curve(x, y, z, **style):
            coords = screen @ np.array(np.broadcast_arrays(x, y, z))
            ax.plot(*coords, **style)
            return coords

        t = np.linspace(0, pi, 161)
        x, y = R * np.cos(t), R * np.sin(t)
        if number == 2:
            for z in [0, H]:
                arc = curve(x, y, z, color=BLUE)
                ax.fill(*arc, color="#81d3ca", alpha=0.38)
                curve([-R, R], 0, z, color=BLUE)
            for q in np.linspace(0, pi, 13):
                curve(
                    R * np.cos(q),
                    R * np.sin(q),
                    [0, H],
                    color=BLUE,
                    lw=1 if q in (0, pi) else 0.5,
                )
            ax.fill(
                *(screen @ np.array([[-R, R, R, -R], [0] * 4, [0, 0, H, H]])),
                color="#91c5ec",
                alpha=0.45,
            )
            ax.annotate(
                "$H=2$",
                screen @ [R, 0, H / 2],
                (9, 0),
                textcoords="offset points",
                ha="left",
            )
            ax.annotate("$y=0$", screen @ [-1.6, 0, 0.8], ha="center")
        else:
            base = curve(np.r_[x, -x], np.r_[y, -y], 0, color=TEAL)
            ax.fill(*base, color="#81d3ca", alpha=0.35)
            for q in np.linspace(0, pi, 10, endpoint=False):
                curve(x * np.cos(q), x * np.sin(q), y, color=BLUE, lw=0.7)
            for q in np.linspace(0, pi / 2, 6)[1:-1]:
                curve(
                    np.r_[x, -x] * np.cos(q),
                    np.r_[y, -y] * np.cos(q),
                    R * np.sin(q),
                    color=BLUE,
                    lw=0.65,
                )
            ax.annotate(
                "$z=0$",
                screen @ [-1, -2, 0],
                (0, -25),
                textcoords="offset points",
                ha="center",
            )
        curve([0, R], 0, 0, color=INK, lw=2)
        ax.annotate(
            "$R=3$",
            screen @ [R / 2, 0, 0],
            (0, -14),
            textcoords="offset points",
            ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
        fig.savefig(FIGURES / f"triple_{number}_domain.pdf")


def plot_error(number, errors):
    fig = Figure(figsize=(6.6, 2.45), layout="constrained")
    ax = fig.subplots()
    h = 1 / np.array(GRIDS)
    ax.loglog(h, errors, "o-", color=TEAL, lw=2, ms=6)
    ax.set_xticks(h, [f"1/{n}" for n in GRIDS])
    ax.set_yticks(errors, [f"{e:.5g}".replace(".", ",") for e in errors])
    ax.minorticks_off()
    ax.grid(color="#dce4e9")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.05, y=0.1)
    ax.set(xlabel="Нормированный шаг h = 1/n", ylabel="Абсолютная ошибка ΔI")
    fig.savefig(FIGURES / f"triple_{number}_error.pdf")


def experiment(number, method, params, exact, volume):
    print(
        f"\n2.{number}  {method.__name__}{params}   I = {exact:.12f}   V = {volume:.12f}"
    )
    print(
        " n    h             I_n              ΔI          δI           V_n              ΔV          δV         p"
    )
    errors = []
    for n in GRIDS:
        value = method(*params, n)
        size = method(*params, n, volume=True)
        di, dv = abs(value - exact), abs(size - volume)
        order = f"{log2(errors[-1]/di):.5f}" if errors else "—"
        print(
            f"{n:2}  {1/n:.6f}  {value:15.10f}  {di:.5e}  {di/exact:.5e}  "
            f"{size:15.10f}  {dv:.5e}  {dv/volume:.5e}  {order}"
        )
        errors.append(di)
    plot_error(number, errors)


def run_section_2():
    FIGURES.mkdir(exist_ok=True)
    plot_domains()
    experiment(1, rotation, (A, B, C), A * B * C * (A**2 + B**2 + C**2) / 3, A * B * C)
    experiment(
        2, cylinder, (R, H), pi * H * R**2 * (2 + R**2 + H) / 4, pi * R**2 * H / 2
    )
    experiment(3, hemisphere, (R,), 2 * pi * R**5 / 15, 2 * pi * R**3 / 3)


if __name__ == "__main__":
    run_section_2()
