# Résultats de la partie LLM

11 générations zero-shot avec la même consigne et le même prompt (948 tokens), température par défaut :
6 avec `claude-sonnet-5-5` (1 le 26/11, 5 le 25/12) et 5 avec `claude-haiku-5-5` (25/12). Aucun run n'a été écarté.

## Taux d'échec

| Modèle | Exécution, avant | Exécution, après correction | Propriétés, avant | Propriétés, après |
|---|---|---|---|---|
| Sonnet | 0/6 | 0/6 | 0/6 | 0/6 |
| Haiku | 1/5 | 0/5 | 0/5 | 0/5 |
| Total | 1/11 | 0/11 | 0/11 | 0/11 |

Les propriétés sont testées après la correction par exécution. Pour chaque run : 6560 cas `finite`,
2497 cas `progress`, 4328 cas `collision`.

## Le run en échec

`20261225-103156_claude-haiku-5-5_s4` importait `deque` depuis `collections`, alors que le prompt n'autorise
que `math` et `numpy`. L'erreur a été renvoyée au LLM, qui a remplacé la file par une liste. Le reste du code
est inchangé, et une seule correction a suffi (2634 tokens en entrée, 1202 en sortie).
C'est une violation des règles du prompt, détectée par l'analyse statique : ce code aurait fonctionné en
Python sans restriction.

## Analyse

- **Correction par exécution (papier).** L'échec disparaît, dans le même sens que le papier (erreurs de 10 % à
  presque 0). Avec 1 échec sur 11, on ne peut pas estimer un taux ni confirmer ce chiffre.
- **Variation.** Aucun contre-exemple n'a été trouvé, donc aucune correction n'a eu lieu : la récompense de la
  variation est identique à C pour les 11 runs. Entraîner les deux donnerait la même expérience.
- **Pourquoi (hypothèse, non testée).** Le prompt cite déjà la progression, le bonus d'arrivée, la pénalité
  et le coût par pas. La tâche est simple, et les propriétés testées correspondent à ces indications.
- **Distance.** Les 11 récompenses calculent le plus court chemin autour des murs (BFS), sans que le prompt
  le demande. Si la récompense B utilise la distance de Manhattan, un écart entre B et C peut venir de là.

## Limites

- Une seule consigne, une seule tâche, peu de générations.
- La boucle de contre-exemples est testée avec un faux LLM (`tests/test_llm_reward.py`), mais aucun vrai run
  ne l'a déclenchée.
- Aucune politique n'est encore entraînée : ces résultats ne disent rien du taux de réussite.

## Récompense à entraîner pour la condition C

`results/generated/20261126-095655_claude-sonnet-5-5_s0` : c'est la première générée. Elle est retenue pour
son ordre de génération, avant tout entraînement, et non pour ses performances.
