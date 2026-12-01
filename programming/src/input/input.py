from src.autoscaling import launch_autoscaling_solutions

from .prompt import USER_PROMPT


def execute_user_command():
    command = input(USER_PROMPT)
    match command:
        case "3.5":
            launch_autoscaling_solutions(show_graphs=True)
        case "all":
            launch_autoscaling_solutions(show_graphs=False)
        case _:
            raise ValueError("invalid command encountered")
