"""Récompenses de référence, écrites à la main (signature : docs/interfaces.md).

A, sparse_reward : un signal seulement à l'arrivée.
B, dense_manual_reward : la récompense experte, équivalent de l'« Oracle » du papier Text2Reward.

B = PROGRESS_WEIGHT * (d(s) - d(s')) + GOAL_BONUS [arrivée] - COLLISION_PENALTY [collision] - STEP_COST

d est la longueur du plus court chemin autour des murs. La distance de Manhattan pénaliserait les
détours obligatoires par les portes : une experte qui connaît la grille ne ferait pas ce choix.
Les poids sont fixés à la main avant tout entraînement, sans réglage sur les résultats.
"""

from functools import lru_cache

GOAL_BONUS = 10.0
PROGRESS_WEIGHT = 1.0
COLLISION_PENALTY = 1.0
STEP_COST = 0.1


@lru_cache(maxsize=None)
def path_lengths(goal: tuple, walls: frozenset, grid_size: int) -> dict:
    """Longueur du plus court chemin de chaque case atteignable jusqu'à la cible (parcours en largeur)."""
    lengths = {goal: 0}
    frontier = [goal]
    while frontier:
        following = []
        for row, col in frontier:
            for cell in ((row - 1, col), (row, col + 1), (row + 1, col), (row, col - 1)):
                inside = 0 <= cell[0] < grid_size and 0 <= cell[1] < grid_size
                if inside and cell not in walls and cell not in lengths:
                    lengths[cell] = lengths[(row, col)] + 1
                    following.append(cell)
        frontier = following
    return lengths


def sparse_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    """Condition A : 1 à l'arrivée, 0 sinon."""
    return 1.0 if info["reached_goal"] else 0.0


def dense_manual_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    """Condition B : progression, bonus d'arrivée, pénalité de collision et coût par pas."""
    lengths = path_lengths(state["goal_pos"], state["walls"], state["grid_size"])
    reward = PROGRESS_WEIGHT * (lengths[state["agent_pos"]] - lengths[next_state["agent_pos"]])
    if info["reached_goal"]:
        reward += GOAL_BONUS
    if info["collision"]:
        reward -= COLLISION_PENALTY
    return float(reward - STEP_COST)
