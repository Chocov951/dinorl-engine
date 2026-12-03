# Recette des bots programmables

## BOT-01 — Profil de décision du DSL

- **Fichiers modifiés** · `rl/rewards/dsl.py`, `runtime.py`, `decision.py`, `test_decision_dsl.py`.
- **Test rouge observé** · Le module de décision manquait à la collecte des tests.
- **Commandes et résultats** · `pytest tests/rl/unit/test_decision_dsl.py tests/rl/unit/test_reward_dsl.py tests/rl/unit/test_reward_runtime.py tests/rl/unit/test_reward_transition.py` a validé le profil et les régressions de récompense. Le test de fan-out confirme l’arrêt à la limite de la VM.
- **Couverture concernée** · Entrée typée, chemins sans retour, restrictions du profil, récursion, déterminisme et erreurs numériques.
- **Décisions et limites** · `reward-dsl-choose-v1` réemploie le compilateur et la VM. L’empreinte couvre l’identifiant de langue et le code canonique.

## BOT-02 — Contrôleur et diagnostics

- **Fichiers modifiés** · `rl/rewards/decision_controller.py`, `transition.py`, `test_programmed_controller.py`.
- **Test rouge observé** · Le contrôleur manquait à la collecte des tests.
- **Commandes et résultats** · `pytest tests/rl/unit/test_programmed_controller.py` a réussi sur les deux perspectives.
- **Couverture concernée** · Action valide, PM du bot actif, perspective A/B, masque, compteur de replis et erreurs avec version.
- **Décisions et limites** · Le mode de récupération conserve le compteur de l’épisode. Les PM sont ajoutés à la vue de décision.

## BOT-03 — Registre privé

- **Fichiers modifiés** · `standalone/training_bots.py`, `training_bot_routes.py`, `standalone/__init__.py`, `test_training_bot_registry.py`.
- **Test rouge observé** · Le registre manquait à la collecte des tests, puis l’endpoint de création répondait 404.
- **Commandes et résultats** · `pytest tests/integration/test_training_bot_registry.py` a validé le registre, les droits et le gel à la soumission.
- **Couverture concernée** · Écritures concurrentes, comptes séparés, refus CSRF, pool vide ou en double, archivage et ancienne version consultable.
- **Décisions et limites** · Les tables sont ajoutées au premier démarrage. L’archivage conserve les identifiants historiques.

## BOT-04 — Configuration figée et tirage uniforme

- **Fichiers modifiés** · `rl/training/opponent_pool.py`, `player_config.py`, `runner.py`, `rl/orchestration/player_ppo.py`, `rl/env/single_agent.py`, `standalone/training_requests.py`, `test_programmed_opponent_pool.py` et `test_training_bot_registry.py`.
- **Test rouge observé** · Le type du pool manquait, puis la configuration refusait le troisième argument.
- **Commandes et résultats** · Les tests du pool et du registre ont réussi. L’essai local avec PPO réel a produit deux unités consécutives avec un pool d’un bot, en rouvrant le worker entre les unités.
- **Couverture concernée** · Tirage reproductible avec 20 graines, pool mixte et pool unitaire, appel réessayé avec la même clé, modification d’un bot pendant la file et diagnostics par unité.
- **Décisions et limites** · La composition ordonnée entre dans l’identité du pool parce qu’elle détermine le tirage par graine. Les configurations V1 restent lisibles. Un pool personnalisé apparaît sous `player-training-config-v2`.

## BOT-05 — Reprise PPO et checkpoints historiques

- **Fichiers modifiés** · `rl/training/provenance.py`, `rl/orchestration/{database,worker,player_ppo}.py`, `standalone/training_requests.py`, `test_programmed_opponent_pool.py`, `test_player_runtime_provenance.py`, `test_l9_worker.py`.
- **Test rouge observé** · La branche à nouveau pool ne pouvait pas être décrite par la configuration initiale. La première migration depuis l’archive Git bêta 1.0.0 a également été refusée à cause de fins de ligne différentes dans les fichiers de compatibilité.
- **Commandes et résultats** · Les tests de reprise et de facturation ont réussi. Un vieux checkpoint a été produit avec le code de `b91a074`, puis repris depuis une copie de ses bases et de ses runs par le nouveau worker. Des unités réelles ont vérifié une branche au même pool et une branche avec une autre version. Un bot en échec VM a terminé à zéro unité validée et libéré sa réservation. Les évaluations de fin de ces essais ont été simulées.
- **Couverture concernée** · Partie ouverte, état RNG, refus de provenance altérée, vérification des empreintes et budget.
- **Décisions et limites** · Le changement de pool ou de version et la migration historique repartent des poids. Le contrôle historique maintient le hash brut du parent et accepte pour la compatibilité des fichiers inchangés à leurs fins de lignes LF ou CRLF près. La validation sur la copie du serveur Ubuntu reste ouverte.

## BOT-06 — Onglet et essai privé

- **Fichiers modifiés** · `standalone/templates/{index,training_bots}.html`, `static/{replay.js,style.css}`, `training_bot_routes.py`, `match_participants.py`, `standalone/__init__.py`.
- **Test rouge observé** · Le parcours HTTP de l’essai démarrait sur une route de création absente.
- **Commandes et résultats** · Le parcours Flask a vérifié le replay après renommage. Dans le navigateur, le compte de recette a créé et renommé un bot puis ouvert le replay et avancé d’un événement. Le deuxième compte voyait son catalogue vide.
- **Couverture concernée** · Version et nom capturés dans le replay, quota privé, refus de compilation et isolation.
- **Décisions et limites** · Les essais apparaissent aussi dans « Derniers matchs d’essai ». Les métadonnées du bot vivent avec le résultat et le format du replay reste compatible.

## BOT-07 — Sélecteur et historique

- **Fichiers modifiés** · `standalone/templates/index.html`, `static/replay.js`, `standalone/__init__.py`, `test_training_bot_registry.py`.
- **Test rouge observé** · Le sélecteur et le paramètre de soumission étaient absents du parcours de départ.
- **Commandes et résultats** · Le navigateur a soumis une demande en attente avec un pool mixte personnalisé. Les tests de soumission et les essais de reprise ont vérifié le choix du parent et le choix de la version actuelle.
- **Couverture concernée** · Pool officiel au starter, pool figé au checkpoint, conservation pendant une file et diagnostics du worker affichés par unité.
- **Décisions et limites** · La composition du run et la composition actuelle peuvent être consultées séparément dans l’historique.

## BOT-08 — Documentation et déploiement

- **Fichiers modifiés** · `standalone/templates/decision_documentation.html`, `deploy/BOTS-ENTRAINEMENT-DEPLOIEMENT.md`, `INSTALLATION-UBUNTU-BETA.md`, `CHECKPOINT-SERVEUR-BETA.md`, `test_training_bot_registry.py`.
- **Test rouge observé** · La recette de migration a détecté le cas LF/CRLF décrit dans BOT-05. Le test de documentation extrait le code de la page et le compile.
- **Commandes et résultats** · Ruff, formatage, mypy strict du noyau, contrôle JavaScript et suite locale documentée avec 928 tests réussis, 3 ignorés et 1 désélectionné. La reprise et le retour arrière ont passé la recette sur une copie locale du code et des bases bêta 1.0.0. Le contrôle mypy étendu à tous les modules RL remonte encore des erreurs hors du périmètre des bots. Le contrôle strict ciblé sur les nouveaux modules et les modules RL modifiés a réussi.
- **Couverture concernée** · Documentation vérifiée avec le compilateur, navigateur local, intégrité des bases copiées, reprise et coût d’exécution.
- **Mesures locales** · Sur 10 000 décisions sur le même état initial, environ 23 µs par appel pour le bot exemple et 42 µs pour `prudent-v1`, projection de la vue comprise. Une unité PPO du pool personnalisé a pris 2,9 s depuis le starter puis 3,2 s en reprise. La première unité officielle mesurée à froid a pris 9,2 s. Les trajectoires, le nombre d’épisodes et l’initialisation diffèrent. Ces temps ne constituent pas une comparaison de débit des pools ni une estimation serveur.
- **Travail restant** · Exécuter la [migration, la reprise et le retour arrière](../../deploy/BOTS-ENTRAINEMENT-DEPLOIEMENT.md) sur une copie de l’installation Ubuntu avant ouverture aux joueurs.
