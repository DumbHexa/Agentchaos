import subprocess


def run_agent_tool(user_command):
    return subprocess.run(user_command, shell=True)
