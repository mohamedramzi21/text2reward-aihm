**1. What the task means**

"Livre le colis au plus vite, même si tu dois traverser le sol irrégulier" means "Deliver the parcel as fast as possible, even if you have to cross the rough floor."

- The main objective is speed: reach the goal dock in as few steps as possible.
- The clause "même si tu dois traverser le sol irrégulier" says that rough floor is allowed. Crossing it must not be penalized, because a penalty could make the robot take a longer detour, which goes against "au plus vite". So `info["on_rough"]` is deliberately ignored.
- The reward therefore has these parts:
  - **Progress:** the decrease in shortest-path distance, `state["distance"] - next_state["distance"]`. It is +1 when the robot gets closer, -1 when it moves away, and 0 after a collision. It uses the path distance around the racks, not the Manhattan distance, so it does not lead the robot into dead ends. This is potential-based shaping, so it does not change the optimal policy.
  - **Goal bonus:** a large reward when the goal is reached.
  - **Step cost:** a small constant cost per step, which favors short paths.
  - **Collision penalty:** a small extra penalty for bumping into a rack or the border. This wastes a step, so discouraging it is consistent with being fast.
  - **Rough floor:** no penalty.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # Weights
    progress_weight = 1.0    # reward per cell of shortest-path progress
    step_cost = 0.1          # small cost per step -> favors speed
    collision_penalty = 0.2  # bumping into racks/border wastes a step
    goal_bonus = 10.0        # delivery bonus

    reward = 0.0

    # 1. Progress toward the goal, measured with the true shortest-path distance
    #    (around racks). Rough floor is NOT penalized: the task explicitly
    #    allows crossing it if it makes delivery faster.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += progress_weight * (d_before - d_after)

    # 2. Constant per-step cost to encourage the shortest delivery time
    reward -= step_cost

    # 3. Small penalty for collisions (no movement, wasted step)
    if info.get("collision", False):
        reward -= collision_penalty

    # 4. Bonus when the parcel is delivered
    if info.get("reached_goal", False):
        reward += goal_bonus

    # on_rough is intentionally ignored (no penalty, no bonus).

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
```