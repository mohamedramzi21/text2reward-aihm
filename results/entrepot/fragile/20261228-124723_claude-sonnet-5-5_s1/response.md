## Meaning of the task

"Deliver the parcel while avoiding the uneven floor, even if the path is longer."

- **Main goal:** reach the goal dock. This still gets the large bonus.
- **Implicit constraint:** do not drive on rough floor (`info["on_rough"]`). The robot *can* drive there, so the environment will not block it. The reward must discourage it.
- **"Even if the path is longer":** avoiding rough floor has priority over path length. A detour must therefore cost less than crossing rough floor. The rough penalty has to be larger than the cumulative step cost and shaping loss of any reasonable detour.
- **Shaping caveat:** `state["distance"]` ignores rough floor, so the progress term would reward stepping onto rough shortcuts. The rough penalty per step must clearly exceed the progress gain per step, and it does here.

## Reward design

1. Progress: `0.1 * (distance_before - distance_after)`. This is potential-like, so a detour only loses a little.
2. Goal bonus: `+20` on reaching the goal. Even after some unavoidable rough steps, the total stays positive, so the robot still prefers delivering.
3. Rough penalty: `-1.5` for every step that ends on rough floor. This outweighs the maximum plausible detour cost (about 40 steps × 0.02 = 0.8) and the progress gain (0.1) per step.
4. Collision penalty: `-0.2`, a small discouragement of bumping into racks or borders.
5. Step cost: `-0.02`, to encourage short paths among the rough-free ones.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1. Progress toward the goal (shortest-path distance around racks).
    #    Small scale so that it never outweighs the rough-floor penalty.
    d_before = float(state.get("distance", 0))
    d_after = float(next_state.get("distance", 0))
    reward += 0.1 * (d_before - d_after)

    # 2. Goal bonus: delivering the parcel remains the main objective.
    if info.get("reached_goal", False):
        reward += 20.0

    # 3. Penalty for driving on rough floor (the undesired event).
    #    Larger than any plausible detour cost (<= ~40 steps * 0.02) plus the
    #    progress gain of a rough shortcut, so the robot prefers a longer
    #    rough-free path whenever one exists.
    if info.get("on_rough", False):
        reward -= 1.5

    # 4. Mild collision penalty (hitting a rack or the border).
    if info.get("collision", False):
        reward -= 0.2

    # 5. Small per-step cost to keep paths short among safe ones.
    reward -= 0.02

    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```