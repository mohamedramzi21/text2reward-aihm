## What the task means

The agent must reach the goal in as few steps as possible and avoid bumping into walls or the border.

- **Progress:** Walls can make Manhattan distance misleading, because a wall can block the straight path. I use the true shortest-path distance, computed by BFS from the goal around walls. The shaping is potential-based, `0.99·φ(s') − φ(s)` with `φ = −dist`. This rewards moving closer and penalises moving away, and it does not change which policy is optimal.
- **Goal bonus:** A large one-time reward (+10) when `info["reached_goal"]` is true.
- **Undesired events:** A collision is penalised (−1). A collision also yields no progress, so it already costs the step cost and a little shaping loss.
- **Step cost:** A small constant (−0.05) per step encourages short paths.

```python
def compute_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    import math  # allowed module (used for finiteness check)

    n = int(state["grid_size"])
    walls = set(state["walls"])
    goal = tuple(next_state["goal_pos"])

    # --- BFS shortest-path distance to the goal, respecting walls (no extra imports) ---
    def distance_map(goal_cell):
        dist = {goal_cell: 0}
        queue = [goal_cell]
        head = 0
        while head < len(queue):
            r, c = queue[head]
            head += 1
            for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in walls and (nr, nc) not in dist:
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    queue.append((nr, nc))
        return dist

    dmap = distance_map(goal)

    def dist_to_goal(pos):
        pos = tuple(pos)
        if pos in dmap:
            return float(dmap[pos])
        # Fallback if unreachable: Manhattan distance
        return float(abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]))

    d_before = dist_to_goal(state["agent_pos"])
    d_after = dist_to_goal(next_state["agent_pos"])

    gamma = 0.99
    # 1. Potential-based progress shaping, phi = -distance
    shaping = 0.5 * (gamma * (-d_after) - (-d_before))

    # 2. Goal bonus
    goal_bonus = 10.0 if info.get("reached_goal", False) else 0.0

    # 3. Collision penalty (bumping into wall or border)
    collision_penalty = -1.0 if info.get("collision", False) else 0.0

    # 4. Small per-step cost to encourage short paths
    step_cost = -0.05

    reward = shaping + goal_bonus + collision_penalty + step_cost
    if not math.isfinite(reward):
        return 0.0
    return float(reward)
```