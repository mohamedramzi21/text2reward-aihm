"""Prompts et vérification des récompenses de l'entrepôt (environnement : src/text2reward-entrepot/entrepot.py).

Même structure que generation/prompt.py : le prompt zero-shot et le prompt de retour humain suivent
l'annexe C de Text2Reward (Xie et al., 2024).

Trois configurations, avec les consignes de consignes.json :
    express        consigne rapide
    fragile        consigne fragile, mêmes attributs que express
    fragile_cout   consigne fragile, l'attribut smooth_cost de l'environnement est aussi décrit
Au-delà des composantes typiques citées par le papier, aucun prompt n'indique la formule à utiliser.
"""

import json
from pathlib import Path

from text2reward.generation.prompt import FUNCTION_SIGNATURE
from text2reward.generation.sandbox import run_checks, validate_source

WAREHOUSE_DIR = Path(__file__).resolve().parents[2] / "text2reward-entrepot"

CONFIGS = {
    "express": {"mission": "express", "smooth_cost": False},
    "fragile": {"mission": "fragile", "smooth_cost": False},
    "fragile_cout": {"mission": "fragile", "smooth_cost": True},
}

SMOOTH_COST_LINES = """
    state["smooth_cost"]: int             # minimal cost from the robot to the goal, where a move costs 1,
                                          # plus 4 if it ends on rough floor"""

PROMPT_TEMPLATE = """You are an expert in robotics, reinforcement learning and code generation. We are going to train a robot that delivers a parcel in a warehouse. The action space of the robot is `Discrete(4)`. Now I want you to help me write a reward function for reinforcement learning. I'll give you the attributes of the environment. You can use these attributes to write the reward function.

Typically, the reward function of a navigation task is made of these following parts:
1. the progress of the robot towards the goal
2. a bonus when the goal is reached
3. a penalty for undesired events, implied by the task instruction
4. a small cost per step, to encourage short paths

```python
class WarehouseEnv(gym.Env):
    # Grid of 9 rows and 15 columns. A cell is (row, col): row 0 is the top row, col 0 is the left column.
    # Some cells are racks (obstacles). Some free cells have rough floor: the robot can drive on them.
    # The position of the racks and of the rough floor changes between episodes.
    # Action space: Discrete(4)
    #   0 = up (row - 1), 1 = right (col + 1), 2 = down (row + 1), 3 = left (col - 1)
    # If a move would enter a rack or leave the grid, the robot stays in place: this is a collision.
    # An episode ends when the robot reaches the goal dock, or is truncated after 40 steps.

# The reward function is called once per step with:
state: dict       # environment state BEFORE the action
next_state: dict  # environment state AFTER the action
    # both dicts have the same keys:
    state["agent_pos"]: tuple[int, int]   # (row, col) of the robot
    state["goal_pos"]: tuple[int, int]    # (row, col) of the goal dock
    state["step"]: int                    # number of steps already taken in the episode
    state["distance"]: int                # length of the shortest path from the robot to the goal, around the racks{smooth_cost}
action: int       # action taken, in {0, 1, 2, 3}
info: dict        # events of this transition
    info["collision"]: bool     # True if the move hit a rack or the border (the robot did not move)
    info["reached_goal"]: bool  # True if the robot is on the goal dock after the move
    info["on_rough"]: bool      # True if the robot is on rough floor after the move
```

Additional knowledge:
1. Only the `math` and `numpy` (as `np`) modules are available. Do not import anything else.
2. The function must be pure: no global variables, no randomness, no file or network access.
3. The function must always return a finite float.

I want you to fulfill the following task (written in French): {instruction}
1. please think step by step and tell me what does this task mean;
2. then write a function that formats as `{signature}` and returns the `reward: float` only.
3. When writing code, you can also add some comments as your thoughts.
4. Put the complete function, with its imports, in a single ```python code block."""

FEEDBACK_TEMPLATE = """Generated code shown as below:
```python
{code}
```

Feed this reward code into the environment, and use the RL algorithm to train the policy.
After training, I can see from the robot that:
{description}

To make the code more accurate and train better robot, the feedback for improvement is:
{feedback}

Re-imagine which steps are missed or wrong.
Show me the improved code as below, as a complete function with its imports in a single ```python code block."""


def load_instruction(config: str) -> str:
    missions = json.loads((WAREHOUSE_DIR / "consignes.json").read_text(encoding="utf-8"))
    return missions[CONFIGS[config]["mission"]]["consigne"]


def build_warehouse_prompt(config: str) -> str:
    """Prompt zero-shot complet d'une configuration."""
    return (
        PROMPT_TEMPLATE
        .replace("{smooth_cost}", SMOOTH_COST_LINES if CONFIGS[config]["smooth_cost"] else "")
        .replace("{instruction}", load_instruction(config))
        .replace("{signature}", FUNCTION_SIGNATURE)
    )


def build_feedback_prompt(first_prompt: str, code: str, description: str, feedback: str) -> str:
    """Prompt de retour humain (annexe C) : prompt d'origine, code précédent, observation, conseil."""
    if not description.strip() or not feedback.strip():
        raise ValueError("La description et le retour ne peuvent pas être vides.")
    return first_prompt + "\n\n" + (
        FEEDBACK_TEMPLATE
        .replace("{description}", description.strip())
        .replace("{feedback}", feedback.strip())
        .replace("{code}", code.strip())
    )


def _transition(agent, action, next_agent, distances, costs, step=0, on_rough=False):
    goal = (4, 13)
    states = [
        {"agent_pos": cell, "goal_pos": goal, "step": step + k, "distance": distances[k], "smooth_cost": costs[k]}
        for k, cell in enumerate((agent, next_agent))
    ]
    collision, reached = agent == next_agent, next_agent == goal
    info = {"collision": collision, "on_rough": on_rough, "reached_goal": reached, "is_success": reached,
            "episode_collisions": int(collision), "rough_steps": int(on_rough)}
    return states[0], action, states[1], info


def warehouse_transitions() -> dict:
    """Transitions réelles du premier plan pilote, vérifiées dans tests/test_entrepot.py."""
    return {
        "move_closer": _transition((4, 1), 1, (4, 2), (12, 11), (18, 17)),
        "move_away": _transition((4, 5), 3, (4, 4), (8, 9), (16, 15)),
        "hit_rack": _transition((4, 1), 2, (4, 1), (12, 12), (18, 18)),
        "enter_rough": _transition((4, 5), 1, (4, 6), (8, 7), (16, 15), on_rough=True),
        "take_detour": _transition((4, 4), 2, (5, 4), (9, 10), (15, 14)),
        "reach_goal": _transition((4, 12), 1, (4, 13), (1, 0), (1, 0), step=39),
    }


def check_warehouse(source: str) -> dict:
    return run_checks(source, warehouse_transitions())


def validate_warehouse(source: str) -> dict:
    """Exécute le code sur ces transitions, dans un processus séparé avec timeout."""
    return validate_source(source, check=check_warehouse)
