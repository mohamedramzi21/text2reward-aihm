"""Comportement qu'une récompense encourage, sans entraînement ni appel au LLM.

Pour chaque plan pilote et chaque paire de quais, on calcule exactement (programmation dynamique, horizon
de 40 pas, gamma de l'entraînement) le trajet qui rapporte le plus de points. On voit ainsi si la récompense
traduit la consigne. Ce n'est pas un résultat d'apprentissage : PPO peut trouver un moins bon trajet.
Les plans de test ne sont pas utilisés.

Usage :
    python -m text2reward.entrepot.comportement       toutes les récompenses de results/entrepot
"""

import argparse
import sys

from text2reward.entrepot.contrat import WAREHOUSE_DIR
from text2reward.entrepot.generer import WAREHOUSE_RESULTS
from text2reward.generation.sandbox import load_reward

GAMMA = 0.98


def _warehouse():
    if str(WAREHOUSE_DIR) not in sys.path:
        sys.path.append(str(WAREHOUSE_DIR))  # append : le paquet text2reward principal reste prioritaire
    import entrepot
    return entrepot


def best_path(reward_fn, plan, start, goal) -> list:
    """Trajet optimal pour cette récompense, sous forme de liste de cases."""
    env = _warehouse()
    distances, costs = plan.distances(goal), plan.smooth_costs(goal)
    cells = [cell for cell in distances if cell in costs]
    values = dict.fromkeys(cells, 0.0)
    policy = []
    for step in reversed(range(env.LIMIT)):
        new_values, choice = {}, {}
        for cell in cells:
            if cell == goal:
                new_values[cell] = 0.0
                continue
            state = {"agent_pos": cell, "goal_pos": goal, "step": step,
                     "distance": distances[cell], "smooth_cost": costs[cell]}
            options = []
            for action in env.MOVES:
                following = plan.move(cell, action)
                next_state = {"agent_pos": following, "goal_pos": goal, "step": step + 1,
                              "distance": distances[following], "smooth_cost": costs[following]}
                collision, rough, reached = following == cell, following in plan.rough, following == goal
                info = {"collision": collision, "on_rough": rough, "reached_goal": reached, "is_success": reached,
                        "episode_collisions": int(collision), "rough_steps": int(rough)}
                reward = reward_fn(state, action, next_state, info)
                options.append((reward + GAMMA * values[following], following))
            new_values[cell], choice[cell] = max(options, key=lambda option: option[0])
        values = new_values
        policy.insert(0, choice)

    path = [start]
    while path[-1] != goal and len(path) <= env.LIMIT:
        path.append(policy[len(path) - 1][path[-1]])
    return path


def behaviour(reward_fn) -> dict:
    """Bilan des trajets optimaux sur les plans pilotes."""
    env = _warehouse()
    result = {"trajets": 0, "livres": 0, "sans_secousse": 0, "plus_courts": 0}
    for plan in env.PILOT_PLANS:
        for start_col, goal_col in env.DOCKS:
            start, goal = (env.LANE, start_col), (env.LANE, goal_col)
            path = best_path(reward_fn, plan, start, goal)
            delivered = path[-1] == goal
            result["trajets"] += 1
            result["livres"] += delivered
            result["sans_secousse"] += delivered and not any(cell in plan.rough for cell in path[1:])
            result["plus_courts"] += delivered and len(path) - 1 == plan.distances(goal)[start]
    return result


def main() -> None:
    argparse.ArgumentParser(description="Comportement encouragé par chaque récompense.").parse_args()
    rewards = {f"existante/{f.stem}": load_reward(f) for f in sorted((WAREHOUSE_DIR / "recompenses").glob("*.py"))}
    for file in sorted(WAREHOUSE_RESULTS.glob("*/*/reward.py")):
        rewards[f"{file.parent.parent.name}/{file.parent.name}"] = load_reward(file)
    print(f"{'récompense':<56}{'livrés':>9}{'sans secousse':>15}{'plus courts':>13}")
    for name, reward_fn in rewards.items():
        r = behaviour(reward_fn)
        print(f"{name:<56}{r['livres']:>6}/{r['trajets']}{r['sans_secousse']:>12}/{r['trajets']}"
              f"{r['plus_courts']:>10}/{r['trajets']}")


if __name__ == "__main__":
    main()
