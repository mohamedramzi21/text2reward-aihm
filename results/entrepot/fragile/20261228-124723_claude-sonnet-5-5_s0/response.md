**1. What the task means**

"Livre le colis en évitant le sol irrégulier, même si le trajet est plus long" means "Deliver the parcel while avoiding rough floor, even if the route is longer."

- The main goal is still to reach the goal dock.
- Rough floor is drivable, but the robot should not drive on it. This is an undesired event, so it needs a penalty.
- "Even if the route is longer" sets the priority. Avoiding rough floor matters more than path length. The penalty for one rough step must therefore be larger than the cost of a realistic detour. Otherwise the agent would take the shortcut over rough floor.
- `state["distance"]` is the shortest path ignoring roughness. The progress term must therefore not be strong enough to pay for crossing rough cells.

**Design (numbers chosen so that avoiding rough floor wins)**

- Progress: `0.1 * (distance_before - distance_after)`. This is potential-based, so a detour has no net progress cost. It is only a mild guide.
- Step cost: `-0.05` per step. A detour of 20 extra steps costs about 1.0.
- Rough penalty: `-2.0` for each step ending on rough floor. This is more than the cost of a long detour, so the detour is preferred.
- Collision: a small penalty of `-0.1`.
- Goal bonus: `+10`. This is still clearly positive even if the robot is forced over a few rough cells, so the task remains solvable.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1. Progress toward the goal (potential-based on shortest-path distance).
    #    Kept small so it never justifies stepping on rough floor.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += 0.1 * (d_before - d_after)

    # 2. Goal bonus
    if info.get("reached_goal", False):
        reward += 10.0

    # 3. Penalties for undesired events
    # Rough floor: strong penalty per step spent on it, larger than the cost of
    # a long detour (step cost 0.05 * ~20 steps = 1.0 < 2.0), so the robot
    # prefers a longer path over crossing rough floor.
    if info.get("on_rough", False):
        reward -= 2.0

    # Collision with rack / border: mild penalty
    if info.get("collision", False):
        reward -= 0.1

    # 4. Small cost per step to avoid wandering
    reward -= 0.05

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
```