# Journal d'usage de l'IA (Walid Bouanzoul)

Outil : Claude (Anthropic), en conversation, puis avec accès au dossier du projet.

| Date | Usage | Vérification |
|---|---|---|
| 26/11/2026 | Aide au découpage des tâches. Code proposé par Claude pour `interfaces.md`, `prompt.py`, `generate.py` et `sandbox.py` | Exécuté pas à pas sur le PC de Walid |
| 25/12/2026 | Code écrit par Claude : `repair.py`, `variation/`, `run_llm.py`, tests, petites modifications de `sandbox.py` et `generate.py` | 17 tests réussis sur le PC de Walid |
| 25/12/2026 | 5 générations Haiku lancées par Claude. Les 5 générations Sonnet ont été lancées par Walid | Prompts, réponses et rapports gardés dans `results/generated/` |
| 25/12/2026 | `llm-reward.md`, `llm-results.md` et ce journal rédigés par Claude | À relire par Walid |
| 25/12/2026 | Code écrit par Claude : `gridworld.py`, `baselines.py`, `tests/test_env.py`. Mise à jour de `README.md`, `ROADMAP.md`, `architecture.md` et `interfaces.md` | 52 tests réussis sur le PC de Walid |
| 28/12/2026 | Code écrit par Claude : `src/text2reward/entrepot/`, `tests/test_entrepot.py`, adaptations de `generate.py`, `repair.py` et `sandbox.py`. 9 générations Sonnet pour l'entrepôt lancées par Claude, `entrepot-llm.md` rédigé par Claude | 60 tests réussis dans l'espace de travail de Claude. Prompts et réponses brutes gardés dans `results/entrepot/` |
| 28/12/2026 | Code écrit par Claude : `training/`, `entrepot/expert.py`, `configs/ppo.json`, `tests/test_training.py`. 75 entraînements lancés par Claude dans son espace de travail, dont 5 avec une première référence experte ratée. `entrainement.md` rédigé par Claude | 66 tests réussis sur le PC de Walid |

Claude est aussi le LLM étudié dans l'expérience : il écrit les récompenses de la condition C.
