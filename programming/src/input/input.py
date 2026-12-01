from src.autoscaling import launch_autoscaling_solutions
from src.autoscaling.task36 import graph_realistic_conditions

from .prompt import USER_PROMPT


def execute_user_command():
    command = input(USER_PROMPT)
    match command:
        case "3.5":
            launch_autoscaling_solutions(show_graphs=True)
        case "3.6":
            graph_realistic_conditions(show_graph=True)
        case "all":
            launch_autoscaling_solutions(show_graphs=False)
            graph_realistic_conditions(show_graph=False)
        case _:
            raise ValueError("invalid command encountered")
