# autoscaling package contains solutions for task 3.5

from .derivatives import graph_partial_derivatives_errors
from .euler_simulation import graph_euler_stability
from .flapping import compare_flapping_thresholds
from .linear_regression import graph_gradient_descent
from .taylor_prediction import graph_taylor_prediciton_errors


def launch_autoscaling_solutions(show_graphs: bool):
    graph_partial_derivatives_errors(show_graphs)
    graph_taylor_prediciton_errors(show_graphs)
    graph_euler_stability(show_graphs)
    compare_flapping_thresholds()
    graph_gradient_descent(show_graphs)


if __name__ == "__main__":
    launch_autoscaling_solutions(show_graphs=True)
