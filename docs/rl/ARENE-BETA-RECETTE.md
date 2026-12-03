# Recette de l’arène de la bêta standalone

## Compte rendu des tickets

| Ticket | Fichiers modifiés | Test rouge observé | Commandes et résultats | Couverture, décisions et travail restant |
|---|---|---|---|---|
| ARENE-01 | Spécifications, `arena.py`, routes et initialisation web | `/api/arena` répondait 404 | Tests d’intégration de prise de titre | Un seul règne actif, propriété et empreinte de la publication vérifiées, désactivation du compte du maître. |
| ARENE-02 | `arena.py`, `pvp_routes.py`, `jobs.py` | Contrôlé par le test du parcours arène | Tests du défi et de ses refus | Un défi actif à la fois, quota du challenger, idempotence, titre périmé, refus de se défier soi-même. |
| ARENE-03 | `arena.py`, `pvp_matches.py`, `training_worker.py` | La recette navigateur a révélé le résultat `draw` à la limite des manches | Tests des scores 2,5–3,5, 3–3 et 3,5–2,5 et d’une interruption après la troisième manche | Les nuls valent 0,5 en arène et en PvP. Les trois seeds sont conservées lors de la reprise. Un échec ne modifie ni le titre ni les compteurs. |
| ARENE-04 | `arena.py`, accès aux matchs et historique | Contrôlé par le test du parcours arène | Trois comptes en intégration et en navigateur | Six replays publics pour les comptes connectés, entrée groupée pour les participants, matchs privés protégés et score conservé après purge. |
| ARENE-05 | `arena.html`, `index.html`, `arena.js`, `pvp.js`, `replay.js`, `tutorial.js` | Le test local de navigation a signalé la suppression de l’onglet hors bêta | Syntaxe JavaScript et recette navigateur | Ancien lien `#private` redirigé vers la section privée dans la bêta. La bulle Arène remplace l’ancienne présentation dans la bêta. |
| ARENE-06 | Tests d’intégration et ce document | Sans objet pour le compte rendu | Suite locale, contrôles statiques, sauvegarde et restauration locales | Recette sur des données locales isolées. Déploiement et recette sur une copie du serveur Ubuntu à réaliser. |

```powershell
node --check src/dinorl_engine/standalone/static/arena.js
node --check src/dinorl_engine/standalone/static/pvp.js
node --check src/dinorl_engine/standalone/static/replay.js
node --check src/dinorl_engine/standalone/static/tutorial.js
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
.\.venv\Scripts\mypy.exe --strict src/dinorl_engine/core src/dinorl_engine/standalone/arena.py src/dinorl_engine/standalone/pvp_matches.py src/dinorl_engine/standalone/pvp_routes.py
.\.venv\Scripts\python.exe -m pytest -q --cov=dinorl_engine.core --cov-report=term
```

Le navigateur a joué un défi avec deux publications de recette au format
safetensors. Le score de 3–3 a conservé le maître et augmenté uniquement son
compteur d’égalités. Le sixième replay s’ouvre et les deux joueurs voient
le défi dans leurs historiques. Un troisième compte a pu ouvrir un replay
depuis l’arène. Le tutoriel affiche la bulle Arène. Aucun entraînement PPO
n’a été lancé pour cette vérification dans le navigateur.

La suite locale compte 978 tests réussis, 3 ignorés et 98 % de couverture du
noyau. Ruff, mypy et les vérifications de syntaxe JavaScript passent.

## Mise à jour du serveur

1. Laisser les demandes et les entraînements en cours se terminer, puis suivre
   [le guide de mise à jour Ubuntu](../../deploy/INSTALLATION-UBUNTU-BETA.md).
   Sauvegarder ensemble la base web, le scheduler et la racine des runs.
2. Démarrer le web de la nouvelle version, qui crée les tables de l’arène,
   puis le worker. Le premier titre est vacant tant qu’un joueur muni d’une
   publication valide ne le réclame pas.
3. Sur une copie du serveur, vérifier la prise de titre, un défi et ses six
   replays avec trois comptes. Arrêter et relancer le worker pendant un défi
   et vérifier que le résultat final n’apparaît qu’une fois.
4. Pour le retour arrière, restaurer ensemble la version précédente et sa
   sauvegarde coordonnée. Vérifier la connexion et les replays déjà présents
   avant la mise à jour.
