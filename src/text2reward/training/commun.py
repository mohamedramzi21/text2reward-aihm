"""Entraînement PPO commun aux deux expériences : seule la récompense change d'une condition à l'autre."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from text2reward.generation.generate import REPO_ROOT

CONFIG = json.loads((REPO_ROOT / "configs" / "ppo.json").read_text(encoding="utf-8"))
RESULTS = REPO_ROOT / "results" / "entrainement"      # tableaux regroupés, versionnés
RAW = REPO_ROOT / "results" / "raw" / "entrainement"  # un fichier par entraînement, ignoré par Git


class CurveCallback(BaseCallback):
    """Évalue la politique à intervalles réguliers. Sert aux courbes, jamais à choisir un modèle."""

    def __init__(self, evaluate, every: int):
        super().__init__()
        self.evaluate, self.every, self.rows, self.next_eval = evaluate, every, [], 0

    def _on_rollout_start(self) -> None:
        # Le compteur est un multiple du nombre de pas d'une collecte : la mise à jour est terminée ici.
        if self.num_timesteps >= self.next_eval:
            self.rows.append({"steps": self.num_timesteps, **self.evaluate(self.model)})
            self.next_eval += self.every

    def _on_step(self) -> bool:
        return True


def train(make_env, seed: int, total_steps: int, eval_every: int, evaluate):
    """Entraîne une politique. Retourne (modèle, courbe, temps CPU d'apprentissage en secondes)."""
    torch.set_num_threads(1)
    env = DummyVecEnv([make_env] * CONFIG["n_envs"])
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **CONFIG["ppo"])
    timed = _CpuTimer(evaluate)
    callback = CurveCallback(timed, eval_every)
    start = _cpu()
    model.learn(total_timesteps=total_steps, callback=callback)
    cpu_seconds = _cpu() - start - timed.seconds
    env.close()
    callback.rows.append({"steps": model.num_timesteps, **evaluate(model)})
    return model, callback.rows, round(cpu_seconds, 1)


def _cpu() -> float:
    times = os.times()
    return times.user + times.system


class _CpuTimer:
    """Mesure le temps passé dans l'évaluation, pour le retirer du temps d'apprentissage."""

    def __init__(self, function):
        self.function, self.seconds = function, 0.0

    def __call__(self, model):
        start = _cpu()
        try:
            return self.function(model)
        finally:
            self.seconds += _cpu() - start


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
