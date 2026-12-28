"""Entrepôt : entraîne PPO avec les récompenses de référence et les 9 récompenses écrites par le LLM.

Environnement, plans et réglages sont ceux de src/text2reward-entrepot ; seule la récompense change.
Une livraison est réussie si elle respecte la consigne :
    express   colis livré par un trajet de longueur minimale
    fragile   colis livré sans passer sur le sol irrégulier

Usage :
    python -m text2reward.training.entrepot
    python -m text2reward.training.entrepot --rewards expert_express --seeds 0
Puis python -m text2reward.training.courbes pour regrouper les résultats.
"""

import argparse

import numpy as np

from text2reward.entrepot.comportement import _warehouse
from text2reward.entrepot.contrat import CONFIGS
from text2reward.entrepot.expert import express_reward, fragile_reward, fragile_reward_v1
from text2reward.entrepot.generer import WAREHOUSE_RESULTS
from text2reward.generation.sandbox import load_reward
from text2reward.training.commun import CONFIG, RAW, train, write_csv


def available_rewards() -> dict:
    """nom -> (mission, groupe, chargeur). Les itérations de retour humain ne sont pas incluses."""
    rewards = {"expert_express": ("express", "expert", lambda: express_reward),
               "expert_fragile": ("fragile", "expert", lambda: fragile_reward),
               "expert_fragile_v1": ("fragile", "expert_v1", lambda: fragile_reward_v1)}
    for config, options in CONFIGS.items():
        runs = [run for run in sorted((WAREHOUSE_RESULTS / config).glob("*/")) if "_iter" not in run.name]
        for k, run in enumerate(runs):
            rewards[f"llm_{config}_{k}"] = (options["mission"], f"llm_{config}", lambda run=run: load_reward(run))
    return rewards


def make_env(mission: str, reward_fn, plans):
    env = _warehouse().WarehouseEnv(mission, plans)
    env.reward_fn = reward_fn
    return env


def run_episodes(model, mission: str, plans=None) -> list[dict]:
    """Un épisode par plan (de test par défaut) et paire de quais, sans exploration."""
    warehouse = _warehouse()
    plans = plans or warehouse.TEST_PLANS
    envs = [make_env(mission, lambda *_: 0.0, plans)
            for _ in range(len(plans) * len(warehouse.DOCKS))]
    cases = [(plan, dock) for plan in range(len(plans)) for dock in range(len(warehouse.DOCKS))]
    observations = [env.reset(options={"plan": plan, "docks": dock})[0] for env, (plan, dock) in zip(envs, cases)]
    shortest = [env.distances[env.pos] for env in envs]
    delivered, active = [False] * len(envs), list(range(len(envs)))
    while active:
        actions, _ = model.predict(np.array([observations[i] for i in active]), deterministic=True)
        still_active = []
        for i, action in zip(active, actions):
            observations[i], _, terminated, truncated, _ = envs[i].step(int(action))
            delivered[i] = terminated
            if not (terminated or truncated):
                still_active.append(i)
        active = still_active
    return [{"plan": plan, "dock": dock, "delivered": done, "steps": env.steps, "rough_steps": env.exposure,
             "collisions": env.collisions,
             "success": done and (env.steps == best if mission == "express" else env.exposure == 0)}
            for env, (plan, dock), best, done in zip(envs, cases, shortest, delivered)]


def summarize(episodes: list[dict]) -> dict:
    def rate(key):
        return round(float(np.mean([episode[key] for episode in episodes])), 4)

    return {"success_rate": rate("success"), "delivery_rate": rate("delivered"),
            "rough_steps": rate("rough_steps"), "collisions": rate("collisions")}


def main() -> None:
    settings, rewards = CONFIG["entrepot"], available_rewards()
    parser = argparse.ArgumentParser(description="Entraîne PPO sur l'entrepôt : référence et LLM.")
    parser.add_argument("--rewards", nargs="+", choices=list(rewards), default=list(rewards))
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["seeds"])
    parser.add_argument("--steps", type=int, default=settings["total_steps"])
    args = parser.parse_args()

    for name in args.rewards:
        mission, group, loader = rewards[name]
        reward_fn = loader()
        for seed in args.seeds:
            model, curve, cpu_seconds = train(
                lambda: make_env(mission, reward_fn, _warehouse().TRAIN_PLANS), seed, args.steps,
                settings["eval_every"], lambda trained: summarize(run_episodes(trained, mission)))
            episodes = run_episodes(model, mission)
            tags, file = {"group": group, "reward": name, "seed": seed}, f"{name}_graine{seed}.csv"
            folder = RAW / "entrepot"
            write_csv(folder / "courbes" / file, [{**tags, **row} for row in curve])
            write_csv(folder / "episodes" / file, [{**tags, **episode} for episode in episodes])
            write_csv(folder / "bilans" / file,
                      [{**tags, "train_steps": model.num_timesteps, **summarize(episodes), "cpu_seconds": cpu_seconds}])
            print(name, seed, summarize(episodes), f"{cpu_seconds} s CPU", flush=True)


if __name__ == "__main__":
    main()
