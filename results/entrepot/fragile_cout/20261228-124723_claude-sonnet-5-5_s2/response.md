## What the task means

"Livre le colis en évitant le sol irrégulier, même si le trajet est plus long" means: deliver the parcel to the goal dock and avoid rough floor, even if that means a longer path.

- Reaching the goal is still the main objective.
- Rough floor is an undesired event to penalize. Its penalty should outweigh the benefit of a shorter path, so the robot prefers a longer smooth route to a short rough one.
- `distance` (shortest path in steps) is the wrong progress measure here, because it ignores rough floor and would push the robot across it. `smooth_cost` already counts rough cells as expensive (1 + 4), so I use it for progress.
- A naive difference of `smooth_cost` would reward a rough move. If a rough move is optimal, `smooth_cost` drops by 5. So I subtract the real cost of the move taken (1, or 5 on rough floor). The progress term is then 0 for an optimal move and negative for a wasteful move or a step onto rough floor.

## Reward design

1. **Progress:** `0.2 * (smooth_cost_before - smooth_cost_after - move_cost)`. This is potential-based shaping on the rough-aware cost.
2. **Goal bonus:** +10 when the goal is reached.
3. **Penalties:**
   - Extra penalty for being on rough floor (−0.5 on top of the cost already in the progress term), so avoiding it is clearly favored.
   - Small penalty for collisions (−0.2).
4. **Step cost:** −0.05 per step, to encourage short paths among the smooth ones.

```python
def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    import math
    import numpy as np

    # --- Read quantities safely ---
    sc_before = float(state.get("smooth_cost", 0))
    sc_after = float(next_state.get("smooth_cost", 0))

    collision = bool(info.get("collision", False))
    reached = bool(info.get("reached_goal", False))
    on_rough = bool(info.get("on_rough", False))

    # --- 1. Progress on the rough-aware cost (potential-based shaping) ---
    # A move costs 1, plus 4 if it ends on rough floor (same as smooth_cost definition).
    # Subtracting the real cost of the move taken makes the term:
    #   = 0 for an optimal move (rough or not), < 0 for a wasteful move.
    # So stepping on rough floor is never rewarded as "progress".
    move_cost = 1.0 + (4.0 if on_rough else 0.0)
    progress = (sc_before - sc_after) - move_cost
    reward = 0.2 * progress

    # --- 2. Goal bonus ---
    if reached:
        reward += 10.0

    # --- 3. Penalties for undesired events ---
    # Extra penalty on rough floor, so a longer smooth path is preferred.
    if on_rough:
        reward -= 0.5
    # Small penalty for hitting a rack / border
    if collision:
        reward -= 0.2

    # --- 4. Small per-step cost ---
    reward -= 0.05

    # Ensure finite float
    reward = float(np.clip(reward, -100.0, 100.0))
    if not math.isfinite(reward):
        reward = 0.0
    return reward
```