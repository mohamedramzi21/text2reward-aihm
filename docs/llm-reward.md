# Partie LLM : de la consigne à la récompense

## Chaîne

```text
consigne -> prompt.py -> generate.py -> sandbox.py <-> repair.py -> C : <run_id>/reward.py
                                                                     |
                                    property_tests.py <-> refine.py -> variation : <run_id>/variation/reward.py
```

| Étape | Fichier | Origine |
|---|---|---|
| Prompt zero-shot : description Python de l'environnement et consigne | `generation/prompt.py` | papier, §2.2 et annexe C |
| Écriture libre du code de récompense par le LLM | `generation/generate.py` | papier, §2.2 |
| Exécution du code avant l'entraînement | `generation/sandbox.py` | papier, §2.2 |
| Renvoi des erreurs d'exécution au LLM | `generation/repair.py` | papier, §2.2 |
| Tests de propriétés et contre-exemples | `variation/` | **variation du projet, absente du papier** |

## Écarts avec le papier

- Boucle de correction limitée à 3 corrections. Le papier continue jusqu'à ce que le code n'ait plus d'erreur.
- Claude au lieu de GPT-4, grille 7 x 7 au lieu de simulations robotiques.
- Zero-shot seulement : ni few-shot (§2.2), ni retour humain (§2.3).

## Variation

Le papier vérifie que le code s'exécute, pas qu'il encourage le bon comportement. Avant l'entraînement,
trois propriétés sont testées sur toutes les paires (position, cible) d'une grille d'exemple :

| Propriété | Condition, depuis une même case |
|---|---|
| `finite` | la récompense est un nombre fini |
| `progress` | r(se rapprocher) > r(s'éloigner) |
| `collision` | r(collision) < r(se rapprocher), et r(collision) <= 0 |

En cas d'échec, jusqu'à 3 contre-exemples chiffrés par propriété sont renvoyés au LLM. C et la variation
partent de la même génération : seule cette étape les sépare. Si C passe déjà les tests, les deux codes
sont identiques et aucune différence de réussite n'est attendue.

Limites : ces propriétés sont nécessaires mais ne garantissent pas une bonne politique. Pendant la correction,
les murs sont ceux de `sandbox.py`, pas ceux de l'environnement. `tests/test_env.py` vérifie ensuite que les
récompenses générées respectent aussi les propriétés sur la grille de l'environnement.

## Commandes

```bat
python -m pytest tests\test_llm_reward.py
python -m text2reward.run_llm
python -m text2reward.run_llm --n-samples 5
```

La première n'appelle pas l'API. La deuxième traite les runs existants. La troisième ajoute 5 générations
et affiche les taux d'échec avant et après chaque correction.

## Pour l'entraînement

```python
from text2reward.generation.sandbox import load_reward

reward_c = load_reward("results/generated/<run_id>")
reward_variation = load_reward("results/generated/<run_id>/variation")
```
