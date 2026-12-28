"""Entraîner deux politiques PPO puis enregistrer les trajectoires déterministes de test."""

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "1"

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from entrepot import DOCKS, HEIGHT, LANE, LIMIT, MISSIONS, ROOT, TEST_PLANS, TRAIN_PLANS, WIDTH
from entrepot import WarehouseEnv, reward_source


N_ENVS = 8
PPO_OPTIONS = dict(n_steps=128, batch_size=128, n_epochs=6, learning_rate=0.0007,
                   gamma=0.98, ent_coef=0.01)
ROLLOUT = PPO_OPTIONS["n_steps"] * N_ENVS


def train(mission, steps, seed, device, destination):
    env = DummyVecEnv([lambda: WarehouseEnv(mission) for _ in range(N_ENVS)])
    try:
        model = PPO("MlpPolicy", env, device=device, seed=seed, verbose=0, **PPO_OPTIONS)
        name = f"{mission}-{seed}"
        print(f"Apprentissage {name} | {model.device} | {steps} pas", flush=True)
        start = perf_counter()
        model.learn(total_timesteps=steps)
        seconds = round(perf_counter() - start, 2)
        model.save(destination / f"{name}.zip")
        print(f"{model.num_timesteps} pas en {seconds} s", flush=True)
        return model, seconds
    finally:
        env.close()


def evaluate(model, mission, seed):
    """Un épisode par plan et sens de livraison. Seul PPO choisit les actions."""
    env = WarehouseEnv(mission, TEST_PLANS)
    rows = []
    for index, plan in enumerate(TEST_PLANS):
        for dock in range(len(DOCKS)):
            obs, _ = env.reset(options={"plan": index, "docks": dock})
            path = [env.pos]
            actions = []
            for _ in range(LIMIT):
                action, _ = model.predict(obs, deterministic=True)
                actions.append(int(action))
                obs, _, delivered, timed_out, _ = env.step(action)
                path.append(env.pos)
                if delivered or timed_out:
                    break
            rows.append({
                "mission": mission, "seed": seed, "plan": index, "dock": dock,
                "delivered": delivered, "steps": env.steps, "rough": env.exposure,
                "collisions": env.collisions, "min_steps": plan.distances(env.goal)[path[0]],
                "min_safe": plan.distances(env.goal, avoid_rough=True)[path[0]],
                "path": path, "actions": actions,
            })
    env.close()
    return rows


def save_results(destination, rows, settings):
    payload = {
        "width": WIDTH, "height": HEIGHT, "lane": LANE, "docks": DOCKS,
        "plans": [{"racks": sorted(p.racks), "rough": sorted(p.rough)} for p in TEST_PLANS],
        "train_plans": len(TRAIN_PLANS), "limit": LIMIT,
        "missions": {key: {**value, "code": reward_source(key)} for key, value in MISSIONS.items()},
        "settings": settings, "rows": rows,
    }
    (destination / "trajectoires.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    columns = [key for key in rows[0] if key not in ("path", "actions")]
    with (destination / "mesures.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "experiences" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.steps <= 0 or args.steps % ROLLOUT:
        parser.error(f"Le nombre de pas doit être un multiple positif de {ROLLOUT}.")
    if min(args.seeds) < 0 or max(args.seeds) >= 2**32 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Les graines doivent être distinctes, entre 0 et 4294967295.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponible. Vérifie le GPU attribué au noyau Jupyter et sa version de PyTorch.")
    torch.set_num_threads(1)
    device = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"Calcul sur {device}", flush=True)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Le dossier de sortie doit être vide. Choisis un nouveau dossier avec --out.")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"steps": args.steps, "seeds": args.seeds, "device": device,
                "ppo": PPO_OPTIONS, "n_envs": N_ENVS, "seconds": {}}
    rows = []
    for seed in args.seeds:
        for mission in MISSIONS:
            model, seconds = train(mission, args.steps, seed, args.device, args.out)
            settings["seconds"][f"{mission}-{seed}"] = seconds
            attempts = evaluate(model, mission, seed)
            rows.extend(attempts)
            success = sum(r["delivered"] for r in attempts)
            smooth = sum(r["delivered"] and not r["rough"] for r in attempts)
            print(f"{success}/{len(attempts)} livraisons, dont {smooth} sans secousse.", flush=True)
    save_results(args.out, rows, settings)
    print(f"Résultats enregistrés dans {args.out}")


if __name__ == "__main__":
    main()
