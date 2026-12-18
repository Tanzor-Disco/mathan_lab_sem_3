from src.autoscaling import launch_autoscaling_solutions
from src.autoscaling.task36 import graph_realistic_conditions
from src.double_integrals import run_section_1
from src.triple_integrals.experiments import run_section_2

from .prompt import USER_PROMPT


def execute_user_command():
    command = input(USER_PROMPT)
    match command:
        case "1":
            run_section_1()
        case "2":
            run_section_2()
        case "3.5":
            launch_autoscaling_solutions(show_graphs=True)
        case "3.6":
            graph_realistic_conditions(show_graph=True)
        case "all":
            run_section_1()
            run_section_2()
            launch_autoscaling_solutions(show_graphs=False)
            graph_realistic_conditions(show_graph=False)
        case _:
            raise ValueError("invalid command encountered")
