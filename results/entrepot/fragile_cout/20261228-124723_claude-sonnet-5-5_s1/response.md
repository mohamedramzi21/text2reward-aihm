## What the task means

"Livre le colis en évitant le sol irrégulier, même si le trajet est plus long" means: deliver the parcel to the goal dock while avoiding rough floor, even if that makes the path longer.

- Reaching the goal is still the main objective.
- Rough floor (`info["on_rough"]`) is the undesired event, and it must be penalized strongly. Avoiding it matters more than path length, so the penalty per rough step must be much larger than the per-step cost. A detour of several extra steps is then still better than crossing one rough cell.
- Progress should be measured with `smooth_cost`, not `distance`. `smooth_cost` already accounts for rough floor, so its gradient guides the robot along detours around rough cells. With `distance`, the shaping would push the robot straight across rough patches.
- The remaining parts are standard: a goal bonus, a small step cost, and a small collision penalty.

## Reward design

1. **Progress:** `0.3 * (smooth_cost_before - smooth_cost_after)`. This is potential-based, so it telescopes and does not change which path is optimal. It is dense guidance toward a cheap route.
2. **Goal bonus:** `+10` when the goal is reached.
3. **Rough penalty:** `-3` for each step that ends on rough floor. The detour cost is only about `0.05` per extra step, so detours are strongly preferred. The robot still crosses rough floor if there is no alternative, because the goal bonus outweighs the penalty.
4. **Collision penalty:** `-0.2`.
5. **Step cost:** `-0.05`.

```python
import math
import numpy as np


def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    reward = 0.0

    # 1) Progress term: use smooth_cost (accounts for rough floor), so the shaping
    #    favours routes that go around rough cells even if they are longer.
    #    Potential-based difference: it does not change the optimal policy by itself.
    progress = float(state["smooth_cost"]) - float(next_state["smooth_cost"])
    reward += 0.3 * progress

    # 2) Goal bonus
    if info.get("reached_goal", False):
        reward += 10.0

    # 3) Main undesired event: standing on rough floor after the move.
    #    The penalty is much larger than the step cost, so a detour is preferred
    #    over crossing rough floor, but the goal is still worth reaching if
    #    rough floor is unavoidable.
    if info.get("on_rough", False):
        reward -= 3.0

    # 4) Small penalty for bumping into racks / border
    if info.get("collision", False):
        reward -= 0.2

    # 5) Small per-step cost to encourage reasonably short paths
    reward -= 0.05

    # Safety: always return a finite float
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```