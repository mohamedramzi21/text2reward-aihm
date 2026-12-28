## 1. What the task means

The French instruction says: *"Deliver the parcel as quickly as possible, even if you have to cross the rough floor."*

- **Main objective:** reach the goal dock in as few steps as possible. Speed matters, so I use a per-step cost and progress shaping.
- **Rough floor is explicitly allowed.** The phrase "même si tu dois traverser le sol irrégulier" ("even if you have to cross rough floor") means rough floor is not an undesired event. I must not penalize `info["on_rough"]`, because that would make the robot take detours and conflict with "as fast as possible". The reward ignores it completely.
- **Collisions** are not mentioned, but they waste a step. The step cost and the lack of progress already discourage them, so I add only a very small extra penalty.

## 2. Reward design

1. **Progress:** `distance(state) - distance(next_state)`. This is the change in shortest-path distance, which accounts for racks. It is potential-based shaping with γ=1, so it does not change the optimal policy. It gives +1 for a step toward the goal, -1 for a step away, and 0 for a collision or no progress.
2. **Goal bonus:** a large positive reward when the goal is reached.
3. **Penalties:** a tiny extra penalty for collisions, and none for rough floor.
4. **Step cost:** a small constant cost per step, which favors short paths.

## 3. Code

```python
def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    import math
    import numpy as np  # available if needed

    reward = 0.0

    # 1. Progress toward the goal: reduction in shortest-path distance (around racks).
    #    Potential-based shaping, so it does not change the optimal policy.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += 1.0 * (d_before - d_after)

    # 2. Bonus for delivering the parcel (reaching the goal dock).
    if info.get("reached_goal", False):
        reward += 20.0

    # 3. Undesired events:
    #    - Collisions waste a step, so add a small extra penalty.
    #    - Rough floor is explicitly allowed by the task ("even if you have to
    #      cross rough floor"), so info["on_rough"] is NOT penalized.
    if info.get("collision", False):
        reward -= 0.2

    # 4. Small per-step cost to encourage the fastest delivery.
    reward -= 0.1

    # Make sure the result is a finite float.
    if not math.isfinite(reward):
        reward = 0.0
    return float(reward)
```