"""Récompenses de référence de l'entrepôt, équivalent de l'« Oracle » du papier Text2Reward.

Elles utilisent toute la connaissance de l'environnement, avec les mêmes poids que la récompense B de la
grille (reward/baselines.py).

express : r = progression en distance + 10 [arrivée] - 1 [collision] - 0.1
fragile : r = progression en smooth_cost + 10 [arrivée] - 1 [collision] - p [sol irrégulier] - 0.1

Le premier poids choisi, p = 1 (fragile_reward_v1), a échoué : 0 % de réussite. Traverser une case
irrégulière fait baisser smooth_cost de 5, donc rapporte 5 - 1 = +4, contre +1 pour une case normale : la
récompense attirait le robot vers la zone à éviter. Avec p = 4, le surcoût de smooth_cost, une case
irrégulière rapporte +1 comme les autres. L'échec a été constaté sur les plans de test ; la correction vient
de ce calcul, et les plans pilotes la confirment.
"""

from text2reward.reward.baselines import COLLISION_PENALTY, GOAL_BONUS, PROGRESS_WEIGHT, STEP_COST

ROUGH_PENALTY = 4.0
ROUGH_PENALTY_V1 = 1.0


def _common(progress: float, info: dict) -> float:
    reward = PROGRESS_WEIGHT * progress - STEP_COST
    if info["reached_goal"]:
        reward += GOAL_BONUS
    if info["collision"]:
        reward -= COLLISION_PENALTY
    return float(reward)


def express_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    return _common(state["distance"] - next_state["distance"], info)


def _fragile(state: dict, next_state: dict, info: dict, penalty: float) -> float:
    reward = _common(state["smooth_cost"] - next_state["smooth_cost"], info)
    return reward - penalty if info["on_rough"] else reward


def fragile_reward(state: dict, action: int, next_state: dict, info: dict) -> float:
    return _fragile(state, next_state, info, ROUGH_PENALTY)


def fragile_reward_v1(state: dict, action: int, next_state: dict, info: dict) -> float:
    """Première version, conservée comme échec documenté."""
    return _fragile(state, next_state, info, ROUGH_PENALTY_V1)
