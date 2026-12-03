# Préparation du déploiement standalone privé

Le [checkpoint serveur](CHECKPOINT-SERVEUR-BETA.md) liste les étapes nécessaires
avant d'inviter le premier groupe. Le serveur de développement Flask est réservé
aux essais locaux.

Pour une installation neuve sur Ubuntu, suivre le
[guide d'installation pas à pas](INSTALLATION-UBUNTU-BETA.md).

Utiliser Python 3.12, un serveur WSGI maintenu et un proxy HTTPS. Exposer
`deploy.standalone_wsgi:application` uniquement derrière ce proxy, en gardant
SQLite et les secrets hors du répertoire servi et accessibles au seul compte de
service. Les variables obligatoires sont `DINORL_SESSION_SECRET` (secret aléatoire
persistant d'au moins 32 caractères) et `DINORL_DATABASE` (chemin absolu vers la
base persistante). La bêta joueur exige aussi les trois chemins absolus
`DINORL_TRAINING_CONFIG`, `DINORL_TRAINING_SCHEDULER` et `DINORL_TRAINING_ROOT`.
Le démarrage échoue si l'un manque ; la base du planificateur doit être distincte
de la base web. Le fichier de configuration et les poids starter qu'il référence
doivent correspondre aux empreintes attendues. `DINORL_TIMEZONE` vaut `Europe/Paris`
par défaut ; installer
les données de fuseaux du système sur le serveur. Le cookie de session exige HTTPS.

Le worker doit utiliser les mêmes chemins et le même fuseau que WSGI ; ne démarrer
qu'un worker par base de planification. Exemple à adapter à la supervision choisie :

```sh
python -m dinorl_engine.standalone.training_worker --database "$DINORL_DATABASE" --scheduler "$DINORL_TRAINING_SCHEDULER" --root "$DINORL_TRAINING_ROOT" --config "$DINORL_TRAINING_CONFIG" --timezone "$DINORL_TIMEZONE"
```

Définir explicitement `DINORL_TIMEZONE` pour les deux processus. Cette commande
exécute les entraînements et matchs en attente ; ne pas la lancer sur une copie
contenant une file de production pendant un essai de restauration.
Le fuseau est enregistré dans la base web lors de la première initialisation du
registre d'entraînement : une autre valeur est refusée au démarrage. Pour une base
préexistante qui ne contient pas encore ce réglage, confirmer le fuseau auparavant
utilisé avant de la démarrer avec cette version ; ne pas modifier cette valeur
directement sans prévoir la migration des dates de quota existantes.

Créer les comptes individuellement sur le serveur, sans mettre les mots de passe
dans l'historique du shell :

```sh
python -m dinorl_engine.standalone.accounts --database /chemin/absolu/beta.sqlite3 --username alice
```

Le mot de passe est demandé deux fois sans affichage. L'inscription publique est
désactivée. Les combats sont privés à leur propriétaire dans ce mode ; les
anciens matchs locaux sans propriétaire ne sont pas exposés. Les quotas portent
sur 20 succès par jour et sur une demande en cours par compte.

Pour remplacer un mot de passe oublié, utiliser la même commande en ajoutant
`--reset-password` : le nouveau mot de passe est demandé sans affichage et toutes
les sessions du compte sont révoquées. Le compte doit déjà exister. Transmettre
le nouveau mot de passe par un canal convenu séparément ; il n'existe pas de
réinitialisation autonome par email.

## Accorder des unités d’entraînement

Depuis SSH, cette commande ajoute 50 unités au quota d’Alice pour le jour
en cours, selon le fuseau enregistré dans la base web.

```bash
sudo -u dinorl /opt/dinorl/.venv/bin/python -m dinorl_engine.standalone.training_budget --database /var/lib/dinorl/web.sqlite3 --username alice --units 50
```

Le compte doit déjà exister. Chaque invocation réussie ajoute un nouveau
bonus et affiche le quota total du jour. Les bonus expirent à minuit dans le
fuseau du budget. Les réservations, unités consommées et checkpoints existants
sont conservés. Le nouveau quota est pris en compte dès l’actualisation de
la page et lors de la prochaine soumission.

Planifier hors du processus web les tâches suivantes, après sauvegarde et essai
sur copie. La première met en échec les demandes de match synchrone restées
ouvertes plus de dix minutes ; les matchs privés en file durable sont exclus et
repris par le worker. La seconde ne supprime que les replays expirés, par lot :

```sh
python -m dinorl_engine.standalone.jobs --database /chemin/absolu/beta.sqlite3 --minutes 10
python -m dinorl_engine.standalone.retention --database /chemin/absolu/beta.sqlite3 --dry-run --batch-size 100
```

Pour une ouverture plus large, tester la restauration SQLite, la limite des
requêtes, les expirations, les redémarrages et la charge avec la topologie réelle.
Le limiteur de connexion utilise l'adresse vue par WSGI : si
un proxy masque les adresses clientes, configurer et tester un limiteur au proxy ;
ne pas faire confiance aux en-têtes transférés d'un client arbitraire. Prévoir
une revue de sécurité et des essais navigateur sous HTTPS. Les mécanismes de
réinitialisation autonome de mot de passe et d'administration web ne sont pas disponibles.

## Vérifications complémentaires sur le futur serveur

Dans un répertoire de test distinct, au même code et avec Python 3.12, installer
les dépendances de développement et lancer :

```sh
python -m pytest tests/integration/test_standalone_beta.py tests/integration/test_standalone_jobs.py tests/integration/test_standalone_retention.py tests/integration/test_standalone_backup.py -q
python -m pytest tests/integration/test_player_periodic_evaluation.py tests/integration/test_player_publication_candidate.py tests/integration/test_player_publication_queue.py tests/integration/test_player_publication_snapshot.py tests/integration/test_player_publication_web.py tests/integration/test_player_published_private_match.py tests/integration/test_player_official_pvbot.py -q
python -m pytest tests/contracts/test_golden_replay.py -q
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy --strict src/dinorl_engine/core
```

Ces tests utilisent des bases temporaires. Sous HTTPS réel, vérifier ensuite la
connexion, un combat, la lecture de l'historique et la déconnexion ; vérifier
avec deux comptes que chacun ne voit pas les combats de l'autre. Confirmer les
attributs `Secure`, `HttpOnly`, `SameSite=Lax` du cookie et le rejet d'un POST
sans jeton CSRF. Vérifier que le limiteur du proxy ne bloque pas tous les joueurs
derrière une même adresse. La mesure de charge et la validation du TLS exigent
le serveur et sa configuration réels ; les tests locaux ne les remplacent pas.

Pour sauvegarder une base SQLite active, utiliser l'API SQLite `backup` vers un
fichier **nouveau**, dans un emplacement privé et chiffré par l'infrastructure.
Tester la restauration dans un chemin séparé, jamais par-dessus la base active :

```sh
python -c 'import pathlib,sqlite3,sys; s=sqlite3.connect(pathlib.Path(sys.argv[1]).resolve().as_uri()+"?mode=ro",uri=True); open(sys.argv[2],"xb").close(); d=sqlite3.connect(sys.argv[2]); s.backup(d); print(d.execute("pragma integrity_check").fetchone()[0]); d.close(); s.close()' /chemin/absolu/beta.sqlite3 /chemin/test/restauration.sqlite3
```

Vérifier au préalable que le fichier destination n'existe pas. Tester ensuite
une connexion et la lecture d'un replay sur cette copie avec un service isolé ;
ne jamais exposer publiquement la copie. Définir et tester une politique de
rotation, chiffrement, droits et restauration avant de collecter des données.

### Cohérence des sauvegardes joueur

La seule base web ne suffit pas à restaurer les agents : les réservations et états
des jobs sont aussi dans `DINORL_TRAINING_SCHEDULER`, et les modèles, états PPO,
reprises et registres de facturation se trouvent sous `DINORL_TRAINING_ROOT`.
Les snapshots publiés et leur registre sont également conservés dans le
sous-répertoire `snapshots` de cette racine ; inclure les demandes et rapports de
publication de la base web dans la même sauvegarde coordonnée.
La configuration figée et les poids starter vérifiés doivent également être
conservés. Une copie indépendante pendant que ces éléments changent peut associer
un checkpoint à un mauvais état de job ou de budget.

Les nouvelles demandes joueur utilisent une empreinte de configuration portable :
les chemins de stockage peuvent changer, mais les paramètres et les empreintes des
poids et du pool doivent rester identiques. Les anciens runs dont l'empreinte
incluait les chemins absolus continuent d'exiger ces chemins ; aucune migration
silencieuse de leur identité n'est effectuée. Prévoir un examen et une migration
versionnée si ces chemins ne peuvent pas être reproduits sur le serveur cible.
Le code, Python et les dépendances d'une reprise doivent aussi correspondre à la
provenance figée ; déplacer les fichiers ne contourne pas cette vérification.

Avant une sauvegarde cohérente, fermer l'accès et arrêter proprement WSGI et le
worker, puis sauvegarder les deux bases avec SQLite `backup` et copier le répertoire
des runs complet vers un emplacement nouveau et privé. Archiver ensemble la version
du code, les empreintes de configuration et du starter, ainsi que la date de l'arrêt ;
ne pas inclure les secrets dans le rapport. Redémarrer les services seulement après
la fin de la copie. Tester régulièrement la restauration de cet ensemble dans un
environnement isolé : contrôler l'intégrité des deux bases et des checkpoints,
supprimer toutes les sessions restaurées avant de rouvrir l'accès, puis vérifier
propriété, budget, reprise et replay. Le chiffrement, la rotation, l'atomicité de
stockage et les délais de restauration doivent être validés sur le futur serveur.

Une fois la base web restaurée en place et avant le redémarrage de WSGI, révoquer
ses sessions avec le chemin de cette base restaurée :

```sh
python -m dinorl_engine.standalone.restore_sessions --database /chemin/absolu/base-web-restauree.sqlite3
```

La commande affiche le nombre de sessions révoquées, conserve les comptes et
refuse de créer une base absente. Elle est idempotente : une seconde exécution
affiche zéro si aucune nouvelle session n'a été créée. En test isolé, viser la
copie restaurée et garder l'accès fermé pendant cette opération ; tous les
joueurs devront se reconnecter sur la base visée.
