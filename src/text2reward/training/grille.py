"""Grille 7 x 7 : entraîne PPO avec les récompenses A, B et C (protocole : docs/interfaces.md, sections 4 et 5).

Usage :
    python -m text2reward.training.grille                       15 entraînements : 3 conditions x 5 graines
    python -m text2reward.training.grille --conditions B --seeds 0
Puis python -m text2reward.training.courbes pour regrouper les résultats.
"""

import argparse

import numpy as np

from text2reward.environment.gridworld import FREE_CELLS, GRID_SIZE, SPLITS, GridWorldEnv
from text2reward.generation.generate import REPO_ROOT
from text2reward.generation.sandbox import load_reward
from text2reward.reward.baselines import dense_manual_reward, sparse_reward
from text2reward.training.commun import CONFIG, RAW, train, write_csv

# Première récompense générée, choisie avant tout entraînement (docs/llm-results.md).
REWARD_C = REPO_ROOT / "results" / "generated" / "20261126-095655_claude-sonnet-5-5_s0"
CONDITIONS = {"A": lambda: sparse_reward, "B": lambda: dense_manual_reward, "C": lambda: load_reward(REWARD_C)}


def greedy_actions(model) -> dict:
    """Action déterministe de la politique pour chaque couple (case de l'agent, cible)."""
    pairs = [(cell, goal) for cell in FREE_CELLS for goal in FREE_CELLS if cell != goal]
    observations = np.array([[*cell, *goal] for cell, goal in pairs], dtype=np.float32) / (GRID_SIZE - 1)
    actions, _ = model.predict(observations, deterministic=True)
    return dict(zip(pairs, actions.tolist()))


def run_episodes(model, split: str) -> list[dict]:
    """Un épisode par paire du split, sans exploration."""
    actions = greedy_actions(model)
    env = GridWorldEnv(sparse_reward, split=split)
    episodes = []
    for start, goal in SPLITS[split]:
        env.reset(options={"pair": (start, goal)})
        agent, steps, done = start, 0, False
        while not done:
            observation, _, terminated, truncated, info = env.step(actions[(agent, goal)])
            agent = tuple(int(round(x * (GRID_SIZE - 1))) for x in observation[:2])
            steps, done = steps + 1, terminated or truncated
        episodes.append({"start": start, "goal": goal, "success": info["is_success"], "steps": steps,
                         "collisions": info["episode_collisions"]})
    return episodes


def summarize(episodes: list[dict]) -> dict:
    """Métriques de docs/interfaces.md, indépendantes de la récompense."""
    successes = [episode["steps"] for episode in episodes if episode["success"]]
    return {
        "success_rate": round(len(successes) / len(episodes), 4),
        "steps_on_success": round(float(np.mean(successes)), 3) if successes else "",
        "collisions": round(float(np.mean([episode["collisions"] for episode in episodes])), 3),
    }


def main() -> None:
    settings = CONFIG["grille"]
    parser = argparse.ArgumentParser(description="Entraîne PPO sur la grille avec A, B et C.")
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["seeds"])
    parser.add_argument("--steps", type=int, default=settings["total_steps"])
    parser.add_argument("--split", choices=list(SPLITS), default="test", help="Split évalué pendant et après.")
    parser.add_argument("--out", default="grille", help="Sous-dossier de results/raw/entrainement.")
    args = parser.parse_args()

    for condition in args.conditions:
        reward_fn = CONDITIONS[condition]()
        for seed in args.seeds:
            model, curve, cpu_seconds = train(
                lambda: GridWorldEnv(reward_fn, split="train"), seed, args.steps, settings["eval_every"],
                lambda trained: summarize(run_episodes(trained, args.split)))
            episodes = run_episodes(model, args.split)
            name, folder = f"{condition}_graine{seed}", RAW / args.out
            tags = {"condition": condition, "seed": seed}
            write_csv(folder / "courbes" / f"{name}.csv", [{**tags, **row} for row in curve])
            write_csv(folder / "episodes" / f"{name}.csv", [{**tags, **episode} for episode in episodes])
            write_csv(folder / "bilans" / f"{name}.csv",
                      [{**tags, "train_steps": model.num_timesteps, **summarize(episodes), "cpu_seconds": cpu_seconds}])
            print(name, summarize(episodes), f"{cpu_seconds} s CPU", flush=True)


if __name__ == "__main__":
    main()
