**1. What the task means**

"Deliver the parcel while avoiding uneven floor, even if the route is longer."

- The main goal is to reach the goal dock.
- Rough floor is drivable but undesirable. Stepping on it is the "undesired event" that needs a penalty.
- "Even if the route is longer" means the rough-floor penalty must outweigh the cost of a detour. The robot should go around rough cells whenever a way around exists, and cross them only if there is no alternative.
- So the rough penalty per step must be clearly larger than the per-step cost plus the progress lost by detouring.
- Reaching the goal must still be worth it, even if the robot is forced across some rough cells. The goal bonus must therefore be large.

**Design**

- Progress: `0.3 * (distance_before - distance_after)`. This is potential-based shaping, so it does not change which policy is optimal. `distance` ignores rough floor, so the rough penalty is what steers the robot away from it.
- Goal bonus: `+20`.
- Rough floor: `-2.0` for each step that ends on a rough cell. One rough step costs as much as about 40 extra steps at the step cost of 0.05, so a detour is always preferred over crossing.
- Step cost: `-0.05`. Over a 40-step episode it totals at most 2, so it cannot outweigh the goal bonus.
- Collision: `-0.2`, a small penalty to discourage bumping into racks or the border.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1. Progress towards the goal (potential-based shaping on shortest-path distance).
    #    Positive when getting closer, negative when moving away.
    d_before = float(state["distance"])
    d_after = float(next_state["distance"])
    reward += 0.3 * (d_before - d_after)

    # 2. Goal bonus: large enough that reaching the goal stays worthwhile
    #    even if some rough floor had to be crossed.
    if info.get("reached_goal", False):
        reward += 20.0

    # 3. Undesired events.
    #    Rough floor: strong penalty per step spent on it. It is much larger than
    #    the step cost and the progress lost on a detour, so the agent prefers a
    #    longer path around rough cells ("even if the route is longer").
    if info.get("on_rough", False):
        reward -= 2.0

    #    Collision with a rack or border: mild penalty.
    if info.get("collision", False):
        reward -= 0.2

    # 4. Small per-step cost to encourage reasonably short paths
    #    (kept small so it never outweighs the rough-floor penalty).
    reward -= 0.05

    reward = float(reward)
    if not math.isfinite(reward):
        return 0.0
    return reward
```