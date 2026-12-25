## What the task means

The agent must reach the goal in as few steps as possible and avoid bumping into walls or the border. A bump leaves the agent in place, so it wastes a step and is exactly the undesired event to penalize. The reward therefore has four parts:

1. **Progress:** reward for getting closer to the goal. Manhattan distance can mislead when walls block the straight path, so I use the true shortest-path distance, computed by BFS from the goal around the walls. The shaping term is the change in this distance, which is potential-based (Φ = −distance) and so does not change which policy is optimal.
2. **Goal bonus:** a large positive reward on reaching the goal.
3. **Collision penalty:** an extra negative reward when `info["collision"]` is true.
4. **Step cost:** a small negative reward every step, which favors short paths.

The scales are chosen so that moving closer gives a net positive reward (+0.5 − 0.05), moving away or bumping gives a net negative reward, and the goal bonus dominates everything else.

```python
def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    # Weights
    GOAL_BONUS = 10.0        # reaching the goal
    PROGRESS_W = 0.5         # per unit of shortest-path distance gained
    STEP_COST = 0.05         # small per-step cost -> short paths
    COLLISION_PENALTY = 0.5  # extra penalty for bumping into wall/border

    size = int(state["grid_size"])
    walls = state["walls"]
    goal = tuple(state["goal_pos"])

    # BFS from the goal over free cells: true walking distance, wall-aware.
    dist = {goal: 0}
    queue = [goal]
    head = 0
    while head < len(queue):
        r, c = queue[head]
        head += 1
        d = dist[(r, c)]
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                nxt = (nr, nc)
                if nxt not in walls and nxt not in dist:
                    dist[nxt] = d + 1
                    queue.append(nxt)

    def path_dist(pos):
        pos = tuple(pos)
        if pos in dist:
            return float(dist[pos])
        # Fallback (unreachable cell): Manhattan distance
        return float(abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))

    d_before = path_dist(state["agent_pos"])
    d_after = path_dist(next_state["agent_pos"])

    # Progress shaping: positive when getting closer, negative when moving away.
    # A collision gives zero progress, so it only incurs step cost + penalty.
    reward = PROGRESS_W * (d_before - d_after)

    # Per-step cost
    reward -= STEP_COST

    # Penalty for undesired event: collision
    if info.get("collision", False):
        reward -= COLLISION_PENALTY

    # Goal bonus
    if info.get("reached_goal", False):
        reward += GOAL_BONUS

    return float(reward)
```