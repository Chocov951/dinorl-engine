# DinoRL Engine

Moteur déterministe du **Duel de raptors**. Ce dépôt hébergera le noyau de règles,
les contrôleurs scriptés, l'exécution de matchs, les replays et le service HTTP de
DinoRL.

Le noyau du jeu est livré jusqu'au lot moteur L7. Les lots **RL-L0** à
**RL-L3** ajoutent les contrats versionnés, les schémas JSON stricts, le
wrapper Gymnasium mono-agent avec masque d'actions, la récompense de référence
et une unité CPU `MaskablePPO` de 2 048 transitions. RL-L3 ajoute la matrice
vectorisée `DummyVecEnv`/`SubprocVecEnv` pour 2, 4 et 8 environnements. Les
suites serveur `RL-S0`, `RL-S1` et `RL-S2` se lancent sur un commit propre ; leurs
archives résultantes s'importent avec
`python -m dinorl_engine.server_checks import <archive>`. La CLI d'entraînement
générale reste déclarative jusqu'aux lots suivants.

Sur PythonAnywhere, le profil versionné `pythonanywhere` réutilise le build CPU
Torch fourni par la plateforme dans un virtualenv créé avec
`--system-site-packages`. Il s'exécute avec
`python -m dinorl_engine.server_checks run --suite RL-Sx --profile pythonanywhere`.

## Diagnostic local RL-S5

La comparaison complète RL-S5 peut être lancée localement pour diagnostiquer
les architectures, avec reprise et progression visuelle :

```powershell
.venv\Scripts\python.exe -m dinorl_engine.server_checks local-rl-s5 `
  --output-dir "$env:USERPROFILE\Downloads\dinorl-rl-s5-local" `
  --progress
```

Le rapport `rl-s5-local-diagnostic.json` est volontairement non importable :
seule une mesure sur le serveur cible peut sélectionner l'architecture selon
la spécification.

La variante MLP V2 locale exclut le CNN et compare trois nouveaux MLP au
`mlp-v1` dans un tournoi sans self-play :

```powershell
.venv\Scripts\python.exe -m dinorl_engine.server_checks local-rl-s5-v2 `
  --output-dir "benchmarks\server\RL-S5" `
  --progress `
  --json
```

Elle réutilise les checkpoints finaux de `.rl-s5-local-work`, reprend ses
propres entraînements dans `.rl-s5-v2-local-work` et écrit
`rl-s5-v2-local-diagnostic.json`.

## RL-S5b — checkpoint serveur A

Après que les douze checkpoints RL-S5 sont disponibles, le protocole RL-S5b
fige leur hash dans un pool, puis exécute la matrice stochastique appariée. La
configuration versionnée est [configs/rl/s5b.yaml](configs/rl/s5b.yaml) ; elle
est écrite en JSON, qui est un sous-ensemble valide de YAML, pour ne pas
ajouter de dépendance au serveur.

Sur le serveur, depuis la racine du dépôt :

```bash
python -m dinorl_engine.rl s5b freeze-pool --config configs/rl/s5b.yaml --json
# Reprendre avec le chemin `pool` retourné :
python -m dinorl_engine.rl s5b cross-evaluate \
  --pool artifacts/rl/s5b/rl-s5b-default/pools/<pool_sha256>.json --json
python -m dinorl_engine.rl s5b archive \
  --run artifacts/rl/s5b/rl-s5b-default \
  --output-dir . --json
```

`cross-evaluate` reprend chaque paire/seed terminée sans la rejouer. Il produit
`crossplay.json`, `crossplay.csv`, `crossplay-report.md` et le manifeste de
campagne, sans modifier les poids. L’archive `server-results-RL-S5b-A-*.tar.gz`
ne contient aucun poids et s’importe localement avec :

```powershell
.venv\Scripts\python.exe -m dinorl_engine.server_checks import "<archive>.tar.gz"
```

Ne pas lancer `s5b continue`, `s5b self-play` ou `s5b train-exploiters` avant
l’import et l’analyse du checkpoint serveur A.

## Contrats RL

Les schémas machine v1 se trouvent dans [`schemas/rl/`](schemas/rl/) :
configuration d'expérience, exécution, progression, évaluation, manifeste de
checkpoint de confiance et manifeste de snapshot publié. Les exemples valides
associés sont dans [`fixtures/rl/contracts/`](fixtures/rl/contracts/). Tous les
objets interdisent les propriétés inconnues et sont hashés à partir d'un JSON
UTF-8 compact, trié et sans valeurs non finies.

## Interface autonome locale

Depuis la racine du dépôt, après installation :

```powershell
.\.venv\Scripts\python.exe -m dinorl_engine.standalone
```

Ouvrir `http://127.0.0.1:5000/`. Choisir deux bots scriptés et une seed,
puis lancer le combat et utiliser le lecteur. L'historique local conserve les
combats dans la base SQLite `src/instance/matches.sqlite3`.
L’onglet **Documentation** contient les références du langage de récompense
et du profil de décision des bots, dont les coordonnées, le terrain et
`step_towards` pour contourner les murs.
Cette commande lance le mode local sans authentification et écoute uniquement sur
la machine. Le mode bêta avec comptes et protections utilise une configuration
distincte ; voir `deploy/STANDALONE-BETA.md`.

L'entraînement joueur reste expérimental et désactivé par défaut. Pour préparer
le parcours local uniquement, démarrer l'application et le worker dans deux
consoles depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe -m dinorl_engine.standalone --training-config configs\rl\s6.yaml --training-scheduler src\instance\rl-scheduler.sqlite3 --training-root src\instance\rl-runs
```

```powershell
.\.venv\Scripts\python.exe -m dinorl_engine.standalone.training_worker --database src\instance\matches.sqlite3 --scheduler src\instance\rl-scheduler.sqlite3 --root src\instance\rl-runs --config configs\rl\s6.yaml
```

Dans **Mes agents → Entraînement → Adversaires d’entraînement**, choisis
**Self-play** pour opposer l’agent à une copie figée de ses poids. La première
partie utilise les poids du starter ou du checkpoint de départ. Après chaque
unité validée, les nouvelles parties utilisent le dernier checkpoint validé.
Les parties en cours conservent leur adversaire et son tirage aléatoire lors
d’une interruption. La création d’une branche en self-play recharge les poids
de départ et initialise de nouvelles parties et un nouvel optimiseur. Les
diagnostics utilisent le pool de référence de la bêta.

Chaque diagnostic de la bêta joue **200 matchs**, à raison de 50 contre Agressif,
50 contre Bouffeur, 50 contre Prudent et 50 contre random-legal. Par adversaire,
les 25 aller-retours sont tirés de la seed de référence du serveur
(`evaluation_seed` dans `configs/rl/s6.yaml`). Chaque aller-retour partage
sa seed de carte et inverse l’initiative. Les actions de l’agent évalué sont
échantillonnées avec un flux reproductible par partie. Les checkpoints
sont comparés avec le même calendrier. Les rapports indiquent les seeds et
les versions des bots utilisés. Les rapports historiques gardent leurs scores.

Le worker traite réellement toutes les demandes en attente des bases indiquées,
y compris les entraînements et les évaluations. Vérifier ces files avant de le
démarrer. Il peut être interrompu et relancé avec les mêmes chemins. Les diagnostics
déterministes ne valident pas seuls la publication : une évaluation stochastique
distincte doit être demandée sur un checkpoint ayant réussi les deux diagnostics
requis, puis la publication doit être demandée explicitement. La publication et
l'essai privé d'un snapshot ont été vérifiés avec des évaluations simulées et
doivent encore être exercés avec des résultats réels. Les matchs privés sont mis en file et
joués par le worker : depuis les checkpoints, choisir un adversaire puis « Tester
ce checkpoint » ; actualiser les matchs privés pour consulter le replay. Ce test
diagnostique joue l'agent en A et premier, sans remplacer un aller-retour officiel.
Après publication, « Lancer un aller-retour » demande au worker une confrontation
officielle contre l'un des trois bots : deux manches avec initiative inversée,
score sur deux points et un replay par manche. Les deux manches et leur score
ne sont enregistrés qu'ensemble. Ce parcours a été testé localement avec des
résultats simulés ; il reste à vérifier avec un snapshot réellement éligible.
Ces tests locaux ne constituent pas une mesure de capacité serveur ni une
autorisation d'ouverture de la bêta partagée.

La rétention des replays est de sept jours par défaut ; elle ne s'exécute pas
automatiquement. Pour inspecter un lot avant toute purge :

```powershell
.\.venv\Scripts\python.exe -m dinorl_engine.standalone.retention --database src\instance\matches.sqlite3 --dry-run --batch-size 100
```

Retirer `--dry-run` pour purger le lot sélectionné. Les résumés, hashes et
tailles restent conservés ; répéter la commande pour les lots suivants.

## Prérequis

- CPython 3.12 ;
- `pip`.

## Installation de développement

Sous Linux ou macOS :

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.lock
.venv/bin/python -m pip install --no-deps -e .
```

Sous Windows PowerShell :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.lock
.venv\Scripts\python -m pip install --no-deps -e .
```

## Vérifications

```bash
ruff check src tests
ruff format --check src tests
mypy --strict src/dinorl_engine/core src/dinorl_engine/rl src/dinorl_engine/server_checks
pytest
```

Les règles fonctionnelles et le plan d'implémentation se trouvent dans [`docs/`](docs/).
