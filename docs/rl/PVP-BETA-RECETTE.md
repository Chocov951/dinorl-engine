# Recette du PvP de la bêta standalone

## Compte rendu des tickets

Les tickets backend ont été validés par des tests d’intégration sur des bases
isolées. La recette utilise des checkpoints de test au format réel et exécute
l’inférence des deux manches. Le PPO n’est pas entraîné pendant la recette.

| Ticket | Fichiers modifiés | Test rouge observé | Commandes et résultats | Couverture, décisions et travail restant |
|---|---|---|---|---|
| PVP-01 | Plan d’implémentation et spécification RL | Sans objet pour la rédaction | Relecture des contrats | Activation limitée à la bêta standalone. |
| PVP-02 | `pvp_publications.py`, `training_summary.py`, `pvp_routes.py` | Le catalogue répondait 404 | Tests d’intégration du catalogue et du parcours PvP | Classement partagé. Le plus récent sert de défaut sans diagnostic complet. |
| PVP-03 | `pvp_publications.py`, `training_worker.py` | Le test du parcours a révélé une fixture de récupération sans indicateur de format | Tests PvP et publication historique | Export safetensors rechargeable, rejet du modèle altéré et intégration idempotente d’un ancien export. |
| PVP-04 | `match/runner.py`, `pvp_matches.py` | Contrôlé par le test du parcours PvP | Test avec deux contrôleurs PPO masqués | Initiatives A puis B, score sur deux et replays identiques lors d’une réexécution. |
| PVP-05 | `pvp_routes.py`, `pvp_matches.py`, `jobs.py`, `standalone/__init__.py` | Même test d’intégration que le parcours PvP | Tests d’accès, de quota, d’idempotence et de reprise | Troisième compte autorisé à voir les replays publics. Interruption après l’aller sans résultat partiel. |
| PVP-06 | `pvp.html`, `index.html`, `pvp.js`, `replay.js`, `tutorial.js`, `style.css` | Contrôle d’interface réalisé en recette navigateur | Vérification de la syntaxe JavaScript et recette navigateur | Publication pour deux comptes, ancien lien, aller et retour, historiques des deux joueurs et bulle du tutoriel sur un agent sans checkpoint. |
| PVP-07 | Tests d’intégration et ce document | Sans objet pour la consignation des résultats | Suite complète, couverture, Ruff et mypy | Sauvegarde et restauration locales de la base web, du scheduler et des runs. Déploiement et recette sur la copie du serveur Ubuntu à réaliser. |

```powershell
node --check src/dinorl_engine/standalone/static/pvp.js
node --check src/dinorl_engine/standalone/static/replay.js
node --check src/dinorl_engine/standalone/static/tutorial.js
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
.\.venv\Scripts\mypy.exe --strict src/dinorl_engine/core src/dinorl_engine/standalone/pvp_publications.py src/dinorl_engine/standalone/pvp_matches.py src/dinorl_engine/standalone/pvp_routes.py
.\.venv\Scripts\python.exe -m pytest -q --cov=dinorl_engine.core --cov-report=term
```

La suite locale compte 975 réussites, 3 tests ignorés et 98 % de couverture
du noyau. La purge garde le score et marque chacun des deux replays comme
indisponible. Une copie restaurée conserve le fil et recharge les artefacts
pour reproduire la confrontation.

## Mise à jour du serveur bêta

1. Suivre la procédure de mise à jour dans
   [le guide Ubuntu](../../deploy/INSTALLATION-UBUNTU-BETA.md). Laisser les
   entraînements et demandes actives se terminer sur l’ancienne version.
   Capturer sa provenance si la continuité d’anciens entraînements doit être
   testée, selon [le guide des bots](../../deploy/BOTS-ENTRAINEMENT-DEPLOIEMENT.md).
2. Sauvegarder ensemble la base web, le scheduler et la racine des runs.
   Cette dernière contient les snapshots historiques dans `snapshots` et
   les nouvelles publications dans `pvp-publications`.
3. Démarrer le web et le worker de la nouvelle version, avec la même base et
   la même racine des runs. Le web crée les nouvelles tables. Le worker
   vérifie et répertorie les anciens snapshots terminés au fil de ses cycles.
   Les rejets apparaissent dans le journal du worker et les fichiers
   historiques sont conservés.
4. Sur une copie de la bêta, publier une unité existante avec deux comptes,
   lancer un duel et consulter le retour avec un troisième compte. Vérifier
   la présence d’un ancien snapshot dans le catalogue et les deux historiques
   participants avant d’ouvrir la version aux testeurs.
5. Pour revenir en arrière, arrêter le web et le worker, puis restaurer
   ensemble la version précédente et sa sauvegarde coordonnée. Rejouer la
   vérification de connexion et rouvrir un replay historique.
