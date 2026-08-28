"""Shared helpers for loading exported racing agents from agent directories."""

import importlib.util
import os
import sys


def _load_agent_module(agent_dir):
    agent_dir = os.path.abspath(agent_dir)
    agent_py = os.path.join(agent_dir, "agent.py")
    if not os.path.exists(agent_py):
        raise FileNotFoundError(f"No agent.py found in {agent_dir}")

    module_name = f"agent_{abs(hash(agent_dir))}"
    spec = importlib.util.spec_from_file_location(module_name, agent_py)
    module = importlib.util.module_from_spec(spec)

    sys.path.insert(0, agent_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    if not hasattr(module, "Policy"):
        raise AttributeError(f"{agent_py} does not define a Policy class.")

    return module


def load_policy_class(agent_dir):
    """Load and return the exported Policy class from an agent directory."""
    module = _load_agent_module(agent_dir)
    return module.Policy


def load_policy(agent_dir):
    """Instantiate and return the exported Policy from an agent directory."""
    return load_policy_class(agent_dir)()
