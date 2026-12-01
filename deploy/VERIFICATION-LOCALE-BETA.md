# Parcours joueur sur une base locale isolée

Cette procédure démarre un serveur de développement limité à `127.0.0.1`. Elle
ne valide ni l'hébergement partagé, ni la sécurité HTTPS, ni la capacité du futur
serveur. Le worker exécute réellement les demandes qu'il trouve dans les chemins
indiqués ; ne le pointez pas vers une file dont vous ne souhaitez pas lancer le
contenu.

Depuis PowerShell, à la racine du dépôt, choisissez un nouveau répertoire de test.
L'exemple ci-dessous s'arrête si ce nom existe déjà, afin de préserver ses données :

```powershell
if (Test-Path -LiteralPath 'src\instance\beta-v1-validation') { throw 'Choisissez un autre répertoire de test.' }
[System.IO.Directory]::CreateDirectory((Join-Path (Get-Location) 'src\instance')) | Out-Null
New-Item -ItemType Directory -Path 'src\instance\beta-v1-validation'
```

Dans cette première console, démarrez l'interface :

```powershell
.\.venv\Scripts\python.exe -m dinorl_engine.standalone --database src\instance\beta-v1-validation\web.sqlite3 --training-config configs\rl\s6.yaml --training-scheduler src\instance\beta-v1-validation\scheduler.sqlite3 --training-root src\instance\beta-v1-validation\runs --timezone UTC --port 5000
```

Ouvrez `http://127.0.0.1:5000/`. Dans une seconde console PowerShell, depuis la
même racine, démarrez le worker avec les mêmes chemins et le même fuseau :

```powershell
.\.venv\Scripts\python.exe -m dinorl_engine.standalone.training_worker --database src\instance\beta-v1-validation\web.sqlite3 --scheduler src\instance\beta-v1-validation\scheduler.sqlite3 --root src\instance\beta-v1-validation\runs --config configs\rl\s6.yaml --timezone UTC
```

Dans l'interface, créez un agent, choisissez une seed, le budget et les paramètres
de récompense et PPO, puis lancez son entraînement. Le worker exécute aussi un
diagnostic au départ, toutes les cinq unités et à la fin. Les diagnostics ne sont
pas facturés en unités d'entraînement. Actualisez le suivi, consultez un checkpoint
et demandez un match privé pour lire son replay. Vous pouvez annuler ou continuer
une exécution depuis un checkpoint disponible.

Lorsqu'un checkpoint possède deux diagnostics déterministes consécutifs réussis,
demandez son évaluation de publication depuis son état. Une évaluation stochastique
sera effectuée, avec extension si nécessaire. Si elle réussit, demandez explicitement
la publication. Après création du snapshot, vous pourrez demander un test privé ou
un aller-retour officiel contre un bot et lire les deux replays. Aucun nombre
d'unités ne garantit que le checkpoint sera publiable.

Les nouvelles demandes figent les empreintes des fichiers du moteur, de Python
et des dépendances. Ne modifiez pas ces éléments pendant un entraînement : une
différence bloque ses calculs suivants et sa publication. Les checkpoints plus
anciens dont la provenance n'est pas connue restent utilisables en privé, mais
ne peuvent pas obtenir une nouvelle publication comme s'ils étaient vérifiés.

Arrêtez chaque console avec `Ctrl+C` après les opérations voulues. Une reprise du
worker avec les mêmes chemins traite les demandes restées en attente. Conservez
la base web, la base du planificateur, le répertoire `runs`, la configuration et les
poids starter ensemble si vous souhaitez garder ou restaurer ces essais. Une
restauration serveur doit aussi révoquer les sessions et suivre la procédure de
`STANDALONE-BETA.md`.

Pour relancer les vérifications automatiques sans entraîner PPO ni lancer les
benchmarks ou le corpus de 900 combats :

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m ruff format --check src tests
.\.venv\Scripts\python.exe -m mypy --strict src/dinorl_engine/core
.\.venv\Scripts\python.exe -m pytest --ignore=tests/performance --ignore=tests/rl/integration/test_ppo_unit.py --ignore=tests/rl/integration/test_atomic_ppo_runner.py -k 'not test_every_ordered_bot_pair_terminates_on_the_100_seed_corpus' -q
```

Cette sélection est volontairement incomplète : les tests PPO réels et les
mesures exclues doivent être exécutés séparément lorsque vous l'autorisez.
