# Architecture

```text
consigne -> generation (LLM) -> récompense C --+
                                               |
          reward/baselines.py : A et B --------+--> environment (reward_fn) --> PPO --> évaluation
```

## Modules

| Module | Rôle |
|---|---|
| `environment/gridworld.py` | grille, transitions, fin d'épisode, split train / test |
| `reward/baselines.py` | récompenses A (sparse) et B (dense manuelle) |
| `generation/` | prompt, appel au LLM, exécution protégée, correction par retour d'exécution |
| `variation/` | tests de propriétés et correction par contre-exemples |
| `run_llm.py` | enchaîne toute la partie LLM |
| `entrepot/` | récompenses de l'entrepôt : prompts, génération, retour humain, références expertes |
| `training/` | entraînement PPO, évaluation, tableaux et courbes |

Le protocole est fixé dans `interfaces.md`, les résultats sont dans `entrainement.md`.

## Choix de conception

**Le LLM écrit du code Python.** C'est l'idée centrale du papier : une récompense libre, pas des poids à choisir
dans une liste fermée. En contrepartie, le code est vérifié et exécuté dans un processus séparé avant usage.

**La récompense est injectée dans l'environnement.** `GridWorldEnv(reward_fn=...)` ne connaît ni A, ni B, ni C :
la récompense est la seule différence entre les conditions.

**Grille en quatre pièces.** Les murs séparent quatre pièces reliées par quatre portes. Les 40 cases libres
donnent 1560 paires (départ, cible) : 1248 pour `train`, 312 pour `test`. Toutes sont réalisables, en 12 pas au
plus par le plus court chemin. Dans 296 paires (19 %), ce chemin est plus long que la distance de Manhattan : l'agent
doit faire un détour par une porte.

**La récompense B utilise le plus court chemin.** Dans le papier, la référence est une récompense écrite par des
experts. Une experte qui connaît la grille tient compte des murs :

```text
B = 1.0 * (d(s) - d(s')) + 10 [arrivée] - 1 [collision] - 0.1
```

où d est la longueur du plus court chemin jusqu'à la cible. Les poids sont fixés avant tout entraînement. Les
récompenses générées utilisent aussi le plus court chemin : B et C ont donc une forme proche, à prendre en compte
dans l'analyse.

## Vérifications (`tests/test_env.py`)

- contrat Gymnasium et stable-baselines3 ;
- aucune paire commune entre `train` et `test`, tirage dans le bon split, reproductibilité par graine ;
- collisions, arrivée, limite de pas ;
- toutes les paires sont réalisables par le plus court chemin ;
- valeurs de A et B, et propriétés de B ;
- les 11 récompenses générées restent valides sur cette grille.
