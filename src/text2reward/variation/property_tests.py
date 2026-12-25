"""Tests de propriétés d'une récompense, avant tout entraînement.

VARIATION DU PROJET : cette étape n'est pas dans Text2Reward. Le papier vérifie seulement que le code
s'exécute ; un code sans erreur peut quand même encourager un mauvais comportement.

Propriétés (celles de la fiche du projet), testées pour toutes les paires (position, cible) de la grille :
    finite     la récompense est toujours un nombre fini
    progress   depuis une même case, se rapprocher de la cible rapporte plus que s'en éloigner
    collision  une collision rapporte moins que se rapprocher, et ne rapporte jamais de points (<= 0),
               sinon l'agent pourrait en accumuler en restant contre un mur

« Se rapprocher » n'est testé que si la distance de Manhattan ET le plus court chemin autour des murs
sont d'accord : on n'impose au LLM aucune des deux distances.
La grille est celle de sandbox.py (murs d'exemple), pas les paires de test de l'environnement.

Usage :
    python -m text2reward.variation.property_tests results/generated/<run_id>
"""

import argparse
import math
from pathlib import Path

from text2reward.generation.sandbox import (
    GRID_SIZE,
    MAX_STEPS,
    SAMPLE_WALLS,
    load_reward_from_source,
    run_checks,
    validate_source,
)

MOVES = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
ACTION_NAMES = {0: "up", 1: "right", 2: "down", 3: "left"}
PROPERTIES = ("finite", "progress", "collision")
MAX_COUNTEREXAMPLES = 3
TIMEOUT_S = 180.0
EPSILON = 1e-9


def move(cell, action, walls, size=GRID_SIZE):
    """Règles de docs/interfaces.md. Retourne (case d'arrivée, collision)."""
    row, col = cell[0] + MOVES[action][0], cell[1] + MOVES[action][1]
    if not (0 <= row < size and 0 <= col < size) or (row, col) in walls:
        return cell, True
    return (row, col), False


def path_distances(goal, walls) -> dict:
    """Longueur du plus court chemin de chaque case atteignable jusqu'à la cible (BFS)."""
    distances = {goal: 0}
    frontier = [goal]
    while frontier:
        following = []
        for cell in frontier:
            for action in MOVES:
                neighbour, collision = move(cell, action, walls)
                if not collision and neighbour not in distances:
                    distances[neighbour] = distances[cell] + 1
                    following.append(neighbour)
        frontier = following
    return distances


def direction(cell, next_cell, goal, distances) -> str | None:
    """'closer' ou 'farther' si les deux distances sont d'accord, None sinon."""
    if cell not in distances:
        return None
    path_change = distances[next_cell] - distances[cell]
    manhattan_change = sum(abs(a - g) - abs(b - g) for a, b, g in zip(next_cell, cell, goal))
    if path_change < 0 and manhattan_change < 0:
        return "closer"
    if path_change > 0 and manhattan_change > 0:
        return "farther"
    return None


def call_reward(function, cell, action, next_cell, goal, collision, walls):
    common = {"goal_pos": goal, "walls": walls, "grid_size": GRID_SIZE, "max_steps": MAX_STEPS}
    reached = next_cell == goal
    return function(
        {"agent_pos": cell, "step": 0, **common},
        action,
        {"agent_pos": next_cell, "step": 1, **common},
        {"collision": collision, "reached_goal": reached, "is_success": reached,
         "episode_collisions": int(collision)},
    )


def test_properties(function, walls=SAMPLE_WALLS) -> dict:
    """Teste les trois propriétés. Retourne, pour chacune, le nombre de cas, d'échecs et des contre-exemples."""
    results = {name: {"checked": 0, "violations": 0, "counterexamples": []} for name in PROPERTIES}

    def record(name, ok, message):
        result = results[name]
        result["checked"] += 1
        if not ok:
            result["violations"] += 1
            if len(result["counterexamples"]) < MAX_COUNTEREXAMPLES:
                result["counterexamples"].append(message())

    cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if (r, c) not in walls]
    for goal in cells:
        distances = path_distances(goal, walls)
        for cell in cells:
            if cell == goal:
                continue
            where = f"agent at {cell}, goal at {goal}"
            closer, farther, collisions = [], [], []
            for action in MOVES:
                next_cell, collision = move(cell, action, walls)
                name = ACTION_NAMES[action]
                try:
                    value = float(call_reward(function, cell, action, next_cell, goal, collision, walls))
                    problem = f"returned {value}"
                except Exception as error:
                    value, problem = math.nan, f"raised {type(error).__name__}: {error}"
                record("finite", math.isfinite(value),
                       lambda: f"{where}, action {name}: the function {problem}")
                if not math.isfinite(value):
                    continue
                if collision:
                    collisions.append((name, value))
                else:
                    kind = direction(cell, next_cell, goal, distances)
                    if kind == "closer":
                        closer.append((name, value))
                    elif kind == "farther":
                        farther.append((name, value))

            for good, good_value in closer:
                for bad, bad_value in farther:
                    record("progress", good_value > bad_value + EPSILON,
                           lambda: f"{where}: moving {good} (closer to the goal) gives {good_value:.4f}, but "
                                   f"moving {bad} (farther from the goal) gives {bad_value:.4f}")
                for hit, hit_value in collisions:
                    record("collision", good_value > hit_value + EPSILON,
                           lambda: f"{where}: moving {hit} hits an obstacle and gives {hit_value:.4f}, but "
                                   f"moving {good} (closer to the goal) gives only {good_value:.4f}")
            for hit, hit_value in collisions:
                record("collision", hit_value <= EPSILON,
                       lambda: f"{where}: moving {hit} hits an obstacle and still gives a positive reward "
                               f"{hit_value:.4f}, which can be collected at every step")
    return results


test_properties.__test__ = False  # ce n'est pas un test pytest


def run_property_checks(source: str) -> dict:
    """Vérifie d'abord l'exécution (étape du papier), puis les propriétés."""
    report = run_checks(source)
    report["execution_ok"] = report["ok"]
    report["properties"] = None
    if report["ok"]:
        report["properties"] = test_properties(load_reward_from_source(source))
        report["ok"] = all(result["violations"] == 0 for result in report["properties"].values())
    return report


def validate_properties(source: str) -> dict:
    """Même vérification dans un processus séparé, avec timeout."""
    report = validate_source(source, timeout_s=TIMEOUT_S, check=run_property_checks)
    report.setdefault("execution_ok", False)
    report.setdefault("properties", None)
    return report


def count_violations(report: dict) -> int:
    return sum(result["violations"] for result in report["properties"].values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Teste les propriétés d'une récompense générée.")
    parser.add_argument("run_dir", help="Dossier contenant reward.py")
    args = parser.parse_args()

    report = validate_properties((Path(args.run_dir) / "reward.py").read_text(encoding="utf-8"))
    print("OK" if report["ok"] else "ÉCHEC")
    for error in report["errors"]:
        print(f"  ERREUR : {error}")
    for name, result in (report["properties"] or {}).items():
        print(f"  {name:<10} {result['violations']} échec(s) sur {result['checked']} cas")
        for example in result["counterexamples"]:
            print(f"    - {example}")


if __name__ == "__main__":
    main()
