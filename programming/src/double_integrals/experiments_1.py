from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .solution_1 import section_1_midpoint, section_1_trapezoid

SECTION_1_A = 1
SECTION_1_B = 2

SECTION_1_GRIDS = [4, 8, 16, 32, 64]

SECTION_1_FIGURES = Path(__file__).resolve().parents[3] / "figures"


def section_1_rectangle(x, y):
    """Подынтегральная функция первого интеграла."""

    return x**2 + x * y + y**2


def section_1_transformed(xi, eta):
    """Преобразованная функция второго интеграла."""

    a = SECTION_1_A
    b = SECTION_1_B

    x = a * xi
    y = b * (1 - xi) * eta

    jacobian = a * b * (1 - xi)

    return (x + y) * jacobian


def section_1_plot_domains():
    """Построение областей интегрирования."""

    a = SECTION_1_A
    b = SECTION_1_B

    fig, axes = plt.subplots(1, 2, figsize=(8, 5))

    axes[0].fill(
        [0, a, a, 0],
        [0, 0, b, b],
        color="lightblue",
        edgecolor="steelblue",
        linewidth=2,
    )

    axes[0].set_title("Прямоугольник")

    axes[1].fill(
        [0, a, 0],
        [0, 0, b],
        color="lightblue",
        edgecolor="steelblue",
        linewidth=2,
    )

    axes[1].set_title("Треугольник")

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.set_xlim(-0.2, a + 0.2)
        ax.set_ylim(-0.2, b + 0.2)
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        SECTION_1_FIGURES / "domains.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def section_1_experiment(f, a, b, exact, name):
    """Вычисление интеграла обоими методами и построение графика."""

    methods = [
        ("Средние прямоугольники", section_1_midpoint),
        ("Трапеции", section_1_trapezoid),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    print(f"\nИнтеграл {name}")
    print(f"Аналитическое значение: {exact:.10f}")

    for method_name, method in methods:
        steps = []
        errors = []

        previous_error = None

        print(f"\n{method_name}")

        print(
            f"{'n':>4} "
            f"{'h':>10} "
            f"{'I_n':>16} "
            f"{'Абс. ошибка':>16} "
            f"{'Отн. ошибка':>16} "
            f"{'R_n':>10}"
        )

        for n in SECTION_1_GRIDS:
            # Шаг сетки
            hx = a / n
            hy = b / n
            h = max(hx, hy)

            result = method(f, a, b, n)

            abs_error = abs(result - exact)
            rel_error = abs_error / abs(exact)

            if previous_error is not None and abs_error != 0:
                ratio = f"{previous_error / abs_error:.3f}"
            else:
                ratio = "—"

            print(
                f"{n:4d} "
                f"{h:10.6f} "
                f"{result:16.10f} "
                f"{abs_error:16.6e} "
                f"{rel_error:16.6e} "
                f"{ratio:>10}"
            )

            steps.append(h)
            errors.append(abs_error)

            previous_error = abs_error

        if name == "I1":
            ax.loglog(
                steps,
                errors,
                marker="o",
                label=method_name,
            )
        else:
            marker = "o" if method == section_1_midpoint else "s"
            size = 10 if method == section_1_midpoint else 5

            ax.plot(
                steps,
                errors,
                marker=marker,
                markersize=size,
                fillstyle="none",
                label=method_name,
            )

    ax.set_xlabel("Шаг сетки h")
    ax.set_ylabel("Абсолютная ошибка")
    ax.set_title(f"Зависимость абсолютной ошибки от шага для {name}")

    if name == "I2":
        ax.set_ylim(-0.1, 0.1)
        ax.set_yticks([0])

    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        SECTION_1_FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_section_1():
    """Запуск всех заданий первого раздела."""

    a = SECTION_1_A
    b = SECTION_1_B

    SECTION_1_FIGURES.mkdir(exist_ok=True)

    section_1_plot_domains()

    exact_1 = a * b * (4 * a**2 + 3 * a * b + 4 * b**2) / 12
    exact_2 = a * b * (a + b) / 6

    section_1_experiment(
        section_1_rectangle,
        a,
        b,
        exact_1,
        "I1",
    )

    section_1_experiment(
        section_1_transformed,
        1,
        1,
        exact_2,
        "I2",
    )


if __name__ == "__main__":
    run_section_1()
