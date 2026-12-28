## What the task means

"Livre le colis en évitant le sol irrégulier, même si le trajet est plus long" means: *deliver the parcel while avoiding the uneven (rough) floor, even if the route is longer.*

- The main objective is still to reach the goal dock within 40 steps.
- Rough floor is drivable but undesirable. Avoiding it has priority over path length, so a longer smooth detour is better than a shorter route across rough cells.
- This differs from the environment's `smooth_cost`, which charges only +4 for a rough cell. That trades rough floor against distance at a fixed rate, whereas the task asks for rough floor to be avoided more strongly.

## Design

1. **Progress:** potential-based shaping on `smooth_cost`, `phi = -smooth_cost`. It is policy-invariant, so it guides without changing which route is best. Its sum over an episode is the same for every route, so route preference comes from the explicit terms below.
2. **Goal bonus:** a large `+20` on reaching the goal.
3. **Rough-floor penalty:** `-3` for every step that ends on rough floor. A detour costs `0.1` per extra step, so the robot accepts detours of up to about 30 extra steps to avoid one rough cell. The 40-step limit is the practical bound.
4. **Collision penalty:** a small `-0.3`, since bumping into a rack or the border wastes a step.
5. **Step cost:** a small `-0.1` per step, to favour shorter paths among equally smooth ones.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1) Progress: potential-based shaping on the smooth cost (phi = -smooth_cost).
    #    Using smooth_cost (not plain distance) already steers toward smooth routes.
    #    The sum of this term over an episode is path-independent, so it only guides.
    prev_cost = float(state["smooth_cost"])
    next_cost = float(next_state["smooth_cost"])
    reward += 0.5 * (prev_cost - next_cost)

    # 2) Goal bonus: delivering the parcel is the main objective.
    if info.get("reached_goal", False):
        reward += 20.0

    # 3) Rough floor penalty: strong, so that a longer smooth detour is preferred
    #    over a shorter path through rough floor (3.0 >> 0.1 step cost).
    if info.get("on_rough", False):
        reward -= 3.0

    # 4) Collision penalty: small, the robot just wastes a step.
    if info.get("collision", False):
        reward -= 0.3

    # 5) Small per-step cost to encourage short paths among equally smooth ones.
    reward -= 0.1

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
```