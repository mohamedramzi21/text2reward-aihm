# Entrepôt : récompenses écrites par le LLM

Neuf récompenses générées le 28/12/2026 avec `claude-sonnet-5-5`, en zero-shot, pour l'environnement de
`src/text2reward-entrepot/`. Comme dans le papier (§3.4), chaque configuration a 3 essais. Aucun n'a été écarté.
Prompts, réponses brutes, codes et métadonnées : `results/entrepot/<config>/<run_id>/`.

## Configurations

| Configuration | Consigne | Attributs décrits au LLM |
|---|---|---|
| `express` | livrer au plus vite | distance au quai, collision, arrivée, sol irrégulier |
| `fragile` | éviter le sol irrégulier | les mêmes |
| `fragile_cout` | éviter le sol irrégulier | les mêmes, plus `smooth_cost` |

Le prompt suit l'annexe C du papier. Il cite des composantes typiques (progression, bonus, pénalité, coût par
pas), mais n'indique ni la formule ni l'attribut à utiliser.

## Résultats

Les 9 codes s'exécutent du premier coup : aucune correction n'a été nécessaire.

`comportement.py` calcule, sans entraînement, le trajet qui rapporte le plus de points sur les 6 plans pilotes
(24 trajets par récompense, gamma = 0.98) :

| Récompenses | Livrés | Sans secousse | Trajet le plus court |
|---|---|---|---|
| `express`, 3 essais | 24/24 chacun | 0/24 | 24/24 |
| `fragile`, 3 essais | 24/24 chacun | 24/24 | 0/24 |
| `fragile_cout`, 3 essais | 24/24 chacun | 24/24 | 0/24 |

- **La consigne change la récompense.** La même description d'environnement donne deux comportements opposés.
- **Sans `smooth_cost`**, le LLM réduit le poids de la progression (0.1 à 0.3, contre 1.0 en express) : s'éloigner
  pour faire le détour coûte alors peu.
- **Avec `smooth_cost`**, les 3 essais l'utilisent pour mesurer la progression, sans qu'on le leur demande.

## Objectif correct et apprentissage

`recompenses/premier_essai.py` encourage lui aussi le bon trajet (24/24 sans secousse) dans ce calcul. Pourtant, après
entraînement, PPO ne livre que 84 colis sur 120, dont 60 sans secousse. Sa difficulté vient donc de
l'apprentissage, pas de l'objectif : une bonne récompense doit aussi guider l'agent pas à pas.
Les tableaux de ce document ne disent donc pas si PPO apprendra ces trajets.

## Limites

- Le tableau ci-dessus est un calcul. Les résultats d'apprentissage sont dans `entrainement.md`.
- Un seul modèle et une seule formulation par consigne.
- `smooth_cost` a été ajouté à l'environnement par l'équipe : le LLM l'utilise, il ne l'a pas inventé.

## Retour humain (papier, §2.3)

Prêt, mais pas encore utilisé. La personne regarde les trajets sans lire le
code, puis décrit ce qu'elle voit :

```bat
python -m text2reward.entrepot.retour_humain results\entrepot\fragile\<run_id> --description "ce que fait le robot" --feedback "ce qu'il devrait faire"
```

Le retour ne doit pas donner la formule ni le nom d'un attribut, sinon c'est la personne qui écrit la récompense.

## Commandes

```bat
python -m pytest tests\test_entrepot.py
python -m text2reward.entrepot.comportement
python -m text2reward.entrepot.generer
```

Seule la dernière appelle l'API : 9 générations, 9378 tokens en entrée et 16043 en sortie, soit environ 0.18 $.
