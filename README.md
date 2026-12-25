# Text2Reward : une récompense écrite par un LLM, à petite échelle

> Projet académique (Interactive Robot Learning, Sorbonne Université) inspiré de « Text2Reward: Reward Shaping
> with Language Models for Reinforcement Learning » (Xie et al., ICLR 2024).

## Question

Une récompense dense écrite par un LLM à partir d'une phrase entraîne-t-elle un agent aussi bien qu'une
récompense dense écrite à la main ?

Un agent se déplace dans une grille 7 x 7 divisée en quatre pièces et doit atteindre une cible en 40 pas au plus.
La même politique (PPO) est entraînée avec trois récompenses :

| Condition | Récompense | Emplacement |
|---|---|---|
| A, sparse | 1 à l'arrivée, 0 sinon | `reward/baselines.py`, `sparse_reward` |
| B, dense manuelle | écrite à la main, équivalent de l'« Oracle » du papier | `reward/baselines.py`, `dense_manual_reward` |
| C, générée | fonction Python écrite par le LLM | `results/generated/<run_id>/reward.py` |

Variation du projet, absente du papier : des tests automatiques vérifient le comportement encouragé par la
récompense et renvoient des contre-exemples au LLM (voir [`docs/llm-reward.md`](docs/llm-reward.md)).

Le projet reproduit le mécanisme de Text2Reward, pas ses expériences robotiques.

## Installation

```bat
conda create -n t2r python=3.11
conda activate t2r
pip install -r requirements.txt
pip install -e .
```

Une clé API n'est nécessaire que pour générer de nouvelles récompenses : copier `.env.example` en `.env` et y
mettre sa clé. Le fichier `.env` n'est jamais versionné.

## Utilisation

```bat
python -m pytest tests
python -m text2reward.environment.gridworld
python -m text2reward.run_llm --n-samples 5
```

La première commande lance les tests, sans clé API. La deuxième affiche la grille. La troisième génère cinq
récompenses avec le LLM, les vérifie et les corrige si besoin.

## Documentation

- [`docs/interfaces.md`](docs/interfaces.md) : contrat entre l'environnement, les récompenses et l'entraînement
- [`docs/architecture.md`](docs/architecture.md) : modules et choix de conception
- [`docs/llm-reward.md`](docs/llm-reward.md) et [`docs/llm-results.md`](docs/llm-results.md) : partie LLM et résultats
- [`ROADMAP.md`](ROADMAP.md) : avancement

## Référence

Tianbao Xie et al., [Text2Reward: Reward Shaping with Language Models for Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2024/file/9941833e8327910ef25daeb9005e4748-Paper-Conference.pdf), ICLR 2024.
