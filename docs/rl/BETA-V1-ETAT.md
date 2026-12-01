# État de la première bêta standalone

Inventaire initial du 27 novembre 2026, à maintenir pendant l'objectif. Les
statuts décrivent les preuves disponibles, pas une décision d'ouverture.
Les règles du combat et le plan moteur restent prioritaires ; les décisions
RL-S5 et RL-S6 postérieures corrigent leurs passages historiques explicitement.

| Exigence | État | Évidence et travail restant |
| --- | --- | --- |
| Moteur, bots, replay | Réalisé mais à vérifier | `core`, `match`, fixtures et lecteur standalone ; ancien gate lecteur accepté. Le lecteur et les réglages ont été vérifiés à une largeur de navigateur mobile sur une base isolée ; vérifier également sur un appareil mobile et le serveur réel. |
| Comptes, agents et confidentialité | Réalisé mais à vérifier | `standalone/accounts.py`, création et renommage des agents, protection des routes et tests bêta. Vérifier les parcours et la sécurité sur le serveur et derrière son proxy. |
| Starter et architecture | Réalisé mais à vérifier | `starter-zero-v1`, `mlp-compact-v2` et vérification de hash dans `player_ppo.py`. Les poids ne sont pas versionnés ; leur installation serveur reste à contrôler. |
| Configuration joueur | Réalisé mais à vérifier | Paramètres PPO et Reward DSL validés, figés et transmis au worker ; tests avec doubles et soumission navigateur sur base isolée. Une exécution réelle configurée reste à faire par l'utilisateur, une fois les autres gates implémentés. |
| Éditeurs de récompense | Réalisé mais à vérifier | Le compilateur et la VM `rl/rewards` servent l'éditeur textuel et la composition guidée ; la génération et la soumission ont été contrôlées dans un navigateur isolé. Une aide explique le rôle des récompenses et des diagnostics ; vérifier sa compréhension avec les bêta-testeurs. |
| Exécution et budget | Réalisé mais à vérifier | `training_requests.py`, `player_worker.py`, `player_ppo.py` et tests de réconciliation. Le solde quotidien est visible, et l'annulation avant prise en charge libère la réservation ; tests d'interruption et de concurrence sans PPO, puis contrôle navigateur sur base isolée. Une unité réelle a été reprise sur copie ; vérifier les paramètres, la rotation et les frontières sur serveur. |
| Branche et reprise | Réalisé mais à vérifier | La continuation identique et les transferts lors d'un changement de récompense, gamma ou autre hyperparamètre sont raccordés et vérifiés avec des doubles ; une exécution réelle configurée reste à effectuer par l'utilisateur. |
| Checkpoints et évaluations périodiques | Réalisé mais à vérifier | Le starter et les unités visibles sont listés avec les métriques disponibles ; les diagnostics au départ, toutes les cinq unités et à la fin sont planifiés, avec trois essais techniques, état explicite et conservation des unités facturées. Épinglage et sélection du meilleur checkpoint sont privés et persistants ; tous les checkpoints complets sont actuellement conservés. Validation locale par tests simulés ; les évaluations réelles restent à exécuter. |
| Match privé et replay | Réalisé mais à vérifier | `private_matches.py` et tests ; un checkpoint réel, un match et son replay ont été vérifiés localement avant cet objectif. Le test privé d'un snapshot publié est désormais raccordé et vérifié avec un moteur de match simulé ; le rechargement réel du snapshot a été testé. Le match unique est diagnostique, pas une confrontation officielle. |
| Publication et snapshot joueur | Réalisé mais à vérifier | Le gate individuel §14.2, la vérification des deux diagnostics et checkpoints, la file stochastique, la demande explicite et l'export `safetensors` sont raccordés. Les nouvelles demandes figent la provenance du moteur et du runtime ; elle est incluse et vérifiée dans le rapport joueur v3. Les anciennes filiations de provenance inconnue ne peuvent pas obtenir une nouvelle publication ; leurs checkpoints restent accessibles en privé. Les tests utilisent des évaluations simulées et vérifient le rechargement et la reprise de l'export après interruption ; aucune évaluation réelle de publication n'a été exécutée. Le protocole RL-S6 V3 et ses résultats restent inchangés. |
| PvBot officiel | Réalisé mais à vérifier | L'utilisateur a confirmé que l'ancien PvE exclu du MVP désignait l'imitation obsolète du frontend DinoWars, et a autorisé PvBot en aller-retour. Les deux manches, le score et les replays sont raccordés ; tests avec moteur simulé. Aucune confrontation réelle ni validation serveur n'a été effectuée. PvP et arène restent hors périmètre. |
| File et progression | Réalisé mais à vérifier | File SQLite, priorité PvBot puis matchs privés, verrou du worker, statut et dernière activité d'entraînement exposés. Le heartbeat est émis au démarrage de l'unité puis au plus toutes les 30 secondes ; tests avec doubles, sans PPO. L'ETA n'est pas inventée lorsqu'aucune durée fiable n'est disponible ; vérifier rotation, latence et absence de famine sur le serveur. |
| Sauvegarde, restauration, sessions | Réalisé mais à vérifier | `deploy/STANDALONE-BETA.md`, checkpoint serveur et essais sur copies locales ; automatisation et preuve sur stockage cible restent à établir. |
| Serveur, HTTPS, charge et exploitation | À vérifier sur le futur serveur | Aucun serveur choisi ; voir `deploy/CHECKPOINT-SERVEUR-BETA.md`. Ne pas extrapoler les temps locaux. |
| Intégration MyBlog | Hors périmètre V1 standalone | Le dépôt voisin `../MyBlog` est présent ; la recherche de fichiers DinoRL/raptor/plan n'a révélé aucun plan d'interface DinoRL distinct. L'intégration reste une étape ultérieure. |
| Spécialistes RL-S5c | Hors périmètre V1 | `RL-S5-retrospective.md` : `NO_ELIGIBLE_VARIANT`, pas de starter spécialisé ; ne pas rouvrir cette recherche. |

## Ordre de travail initial

1. Consolider les contrats existants de configuration joueur (RL-L0/RL-L4),
   puis relier une configuration figée et sa provenance à la soumission et au worker.
2. Implémenter les règles de branche et de reprise avec les paramètres réellement
   retenus ; ne pas réduire une branche modifiée à une continuation identique.
3. Raccorder les échéances d'évaluation, les snapshots, les gates et les usages
   joueurs selon leurs protocoles versionnés, puis compléter l'interface.
4. Vérifier l'exploitation et mettre à jour le checkpoint serveur. Les campagnes
   réelles et les essais de capacité sont réservés à l'utilisateur et au serveur.

## Questions à résoudre à partir des sources

- La V3 documentée à la fin de RL-L8 vise la décision de campagne RL-S6, dérivée
  des artefacts V2 ; les primitives de snapshot utilisent encore V1. Ne pas
  appliquer silencieusement une décision de cinq seeds à un checkpoint joueur
  individuel, ni supprimer un critère avant d'avoir établi le contrat applicable.
  Le gate individuel §14.2 demeure distinct et sa décision est recalculée lors de
  l'export à partir des diagnostics complets et du résultat stochastique ; les
  preuves de checkpoint sont vérifiées par le worker avant et après l'évaluation.
- Le plan moteur exclut l'activation PvP et arène de son MVP ; la spécification RL
  décrit leurs protocoles futurs. La clarification utilisateur autorise uniquement
  PvBot en aller-retour pour la bêta standalone, sans réactiver l'ancien PvE.

## Frontière pour une intégration MyBlog ultérieure

Le standalone reste autonome. MyBlog ne doit ni lire directement les bases SQLite,
ni charger les archives PPO ou choisir une architecture. Les services standalone
restent autorités des agents, réservations, évaluations, snapshots et replays.

Les routes actuelles constituent des points de raccordement internes, pas une API
publique figée : `/api/agents`, `/api/training`, les checkpoints et leurs
évaluations, `/api/private-matches`, `/api/snapshots`,
`/api/published-private-matches` et `/api/matches`. Les modifications requièrent
une session et un jeton CSRF en mode bêta ; les confrontations PvBot officielles
sont accessibles à `/api/official-confrontations` et conservent deux replays.
Les demandes durables utilisent une
clé d'idempotence, et les résultats sont filtrés par propriétaire. Les replays
peuvent être purgés après expiration. Les snapshots restent sur le stockage de
confiance du moteur et sont chargés par architecture fermée et hash vérifié.

Avant toute intégration réelle, définir et versionner le contrat HTTP, l'association
des identités entre les deux applications, la délégation d'accès, le transport
entre services et l'origine autorisée. Les cookies locaux, chemins de fichiers et
identifiants d'implémentation ne sont pas un protocole d'authentification MyBlog.
Valider ces choix et la confidentialité avec les deux dépôts avant de brancher un
client ; aucun couplage à MyBlog n'est nécessaire pour la bêta standalone.

## Compte rendu — provenance des entraînements joueurs

**Extension ultérieure :** la provenance runtime v2 couvre également les fichiers
de pilotage du worker, de reprise, d'évaluation et de facturation ; elle produit
un rapport joueur v3 et un schéma distinct, sans modifier les anciens schémas ou
rapports. Un ancien runtime v1 est toujours lisible et vérifiable selon son
périmètre d'origine, mais une nouvelle branche issue de celui-ci n'acquiert pas
une filiation entièrement vérifiée. Le rapport joueur v3 est indépendant de la
décision de campagne RL-S6 V3. Les tests dédiés couvrent la lecture des deux
versions, la filiation et le changement d'un fichier du worker.

- **Fichiers de l'extension :** `rl/training/provenance.py`,
  `standalone/training_requests.py`, `standalone/publication.py`,
  `rl/artifacts/snapshots.py`, le nouveau schéma
  `schemas/rl/player-publication-evaluation-v3.schema.json` et les tests
  de provenance et de publication concernés.
- **Test rouge :** les fichiers de pilotage et de facturation manquaient dans
  l'empreinte runtime ; le test a échoué avant l'ajout du nouveau périmètre.
- **Validation :** 58 tests ciblés réussis ; suite élargie avec le filtre exact
  `not test_every_ordered_bot_pair_terminates_on_the_100_seed_corpus` :
  867 réussites, 3 ignorés et 1 désélectionné ; noyau à 99 % de couverture.
  Ruff, contrôle de formatage et mypy strict du noyau réussissent. PPO réel,
  benchmarks et corpus de matchs ont été exclus de cette nouvelle exécution.
- **Risque constaté à cette étape :** la provenance était conservée dans la base
  de demandes et le rapport de publication, mais pas dans les états de reprise.
  Le ticket suivant ajoute ce rattachement pour les nouvelles unités.

- **Ticket :** figer et vérifier la provenance du runtime des nouveaux runs et
  de leurs preuves de publication, sans altérer les anciens artefacts.
- **Fichiers modifiés :** `rl/training/provenance.py`, `runner.py`,
  `rl/orchestration/player_ppo.py`, `worker.py`, `database.py`,
  `standalone/training_requests.py`, `checkpoint_evaluations.py`,
  `publication.py`, l'interface d'état, `rl/artifacts/snapshots.py`, le schéma
  `player-publication-evaluation-v2.schema.json`, leurs tests et les documents
  de déploiement.
- **Tests rouges observés :** modification de runtime pendant une unité acceptée ;
  filiation altérée acceptée ; unité enregistrée mais pas encore réconciliée
  abandonnée en cas de changement du runtime. Ces cas ont été corrigés.
- **Commandes et résultats :** `ruff check src tests`, `ruff format --check src
  tests` et `mypy --strict src/dinorl_engine/core` réussis ; `python -m pytest
  --ignore=tests/performance --ignore=tests/rl/integration/test_ppo_unit.py
  --ignore=tests/rl/integration/test_atomic_ppo_runner.py -k 'not 900'
  --cov=dinorl_engine.core --cov-report=term -q` : 864 réussites, 3 ignorés.
  **Erreur d'exécution :** le filtre `not 900` n'excluait pas le test nommé
  `test_every_ordered_bot_pair_terminates_on_the_100_seed_corpus` ; ce corpus a
  été exécuté contrairement à la demande. Aucun PPO réel ni benchmark n'a été
  lancé. Le filtre exact figure dans `deploy/VERIFICATION-LOCALE-BETA.md`.
  Après ajout de l'explication en interface pour une provenance inconnue,
  23 tests ciblés supplémentaires et les trois contrôles Ruff/mypy ont réussi.
- **Couverture :** noyau à 99 % selon la sortie de couverture de cette suite.
- **Décisions :** les nouveaux runs enregistrent les empreintes des sources,
  dépendances et version Python ; l'export joueur exige une filiation vérifiée
  et un rapport v2 lié à ces empreintes. Les rapports v1 et les snapshots déjà
  publiés restent lisibles. Une origine ancienne inconnue ne devient pas vérifiée
  par simple continuation ; les usages privés restent possibles.
- **Risques et travail restant :** tester sur le serveur les changements de
  version, interruptions, restauration et publication réelle. Les empreintes
  sont dans la base de demandes et le rapport, pas intégrées dans les anciens
  états de reprise ; il faut sauvegarder ces éléments ensemble. Le contrôle
  mobile physique et les preuves de charge et de sécurité serveur restent ouverts.

## Compte rendu — budget et annulation avant prise en charge

- **Ticket :** parcours joueur local, réservation et annulation avant dispatch.
- **Fichiers modifiés :** `src/dinorl_engine/standalone/training_requests.py`,
  `src/dinorl_engine/standalone/__init__.py`, `templates/index.html`,
  `static/replay.js`, et les tests `test_player_training_requests.py` et
  `test_standalone_agents.py` ; ce document et le checkpoint serveur sont actualisés.
- **Tests rouges observés :** budget absent de l'interface, annulation avant
  dispatch refusée et nouvelle soumission idempotente indiquant à tort « en attente ».
- **Commandes exécutées :** `python -m pytest` sur les tests d'entraînement,
  agents, évaluations périodiques et publication ; `ruff check src tests`,
  `ruff format --check src tests`, `mypy --strict src/dinorl_engine/core` ; suite
  élargie avec les tests PPO réels, benchmarks et corpus de 900 combats exclus.
- **Résultats :** 47 tests ciblés réussis ; suite élargie de 848 réussites,
  3 ignorés et 1 désélectionné ; contrôles Ruff et mypy du noyau réussis.
  Une base isolée dans le navigateur a confirmé la restitution du budget de
  95 à 100 après annulation, sans worker. Les tests ajoutés après cette suite
  doivent être relancés séparément.
- **Couverture concernée :** non mesurée pendant ce ticket.
- **Décisions ou hypothèses :** une réservation est affichée intégralement jusqu'à
  son règlement ; seuls les jours du fuseau figé du registre sont agrégés.
  L'annulation et le dispatch se sérialisent sur la base web, et un job créé
  avant une interruption est également annulé avant restitution.
- **Risques ou travail restant :** exécuter les scénarios sur le stockage du
  futur serveur, notamment arrêt brutal et concurrence entre processus. Le
  contrôle responsive initial n'avait pas pu imposer la largeur mobile ; il a été
  réalisé depuis, comme décrit ci-dessous. Vérifier aussi sur appareil réel. Les campagnes, benchmarks et PPO réels
  restent à la charge de l'utilisateur.

## Compte rendu — PvBot officiel et suivi du worker

- **Ticket :** confrontation PvBot officielle et activité du worker.
- **Fichiers modifiés :** `standalone/official_matches.py`, `private_matches.py`,
  `training_worker.py`, `jobs.py`, `standalone/__init__.py`, `static/replay.js`,
  `templates/index.html`, `rl/orchestration/worker.py`, leurs tests ciblés, le
  présent état, le README et les documents de déploiement.
- **Tests rouges observés :** absence du mode PvBot, absence de retour d'activité,
  confrontation bloquée si le snapshot disparaît et absence de contrôle des seeds
  entre les manches. Chaque cas a reçu un test avant sa correction.
- **Commandes exécutées :** `python -m pytest` sur PvBot, publication, rétention,
  orchestration et comptes ; `ruff check src tests`, `ruff format --check src
  tests`, `mypy --strict src/dinorl_engine/core` ; suite élargie avec PPO réel,
  benchmarks et corpus de 900 matchs exclus.
- **Résultats :** 37 tests ciblés réussis avec parties simulées ; deux replays de
  fixture lus dans le navigateur avec un serveur isolé. La suite élargie a fourni
  848 réussites, 3 ignorés et 1 désélectionné avant les derniers changements,
  qui nécessitent leurs propres contrôles ciblés.
- **Couverture concernée :** non mesurée pour ce ticket.
- **Décisions ou hypothèses :** l'utilisateur autorise PvBot en aller-retour et
  précise que le PvE historique exclu était l'imitation de l'ancien frontend.
  Un test ou une confrontation compte comme une demande dans le quota ; les deux
  manches officielles partagent carte et seed et inversent l'initiative.
- **Risques ou travail restant :** vérifier sur serveur une véritable confrontation,
  le stockage, la charge, l'arrêt brutal et la restauration ; le test navigateur
  présent utilisait des réponses simulées. Aucun PPO, benchmark ou match réel n'a
  été lancé pour valider ces changements.

## Compte rendu — contrôle du parcours à largeur mobile

- **Ticket :** vérification navigateur du parcours local sur affichage étroit.
- **Fichiers modifiés :** ce document et `deploy/CHECKPOINT-SERVEUR-BETA.md`.
  Aucun code produit n'a été changé.
- **Test rouge :** sans objet, vérification visuelle et fonctionnelle sans
  modification d'implémentation.
- **Commandes et résultats :** serveur de développement local isolé avec base
  temporaire et sans worker ; navigateur réglé à 390 × 844, largeur effective
  rapportée par la page 402 px. Création d'agent, ouverture des paramètres
  avancés, génération de récompense, soumission puis annulation : budget passé
  de 100 à 95 puis revenu à 100 unités. Une fixture de replay existante a été
  insérée dans cette base de test : lecture, action suivante, début et fin ont
  affiché les états attendus. La grille avait neuf colonnes et neuf lignes de
  taille fixe, sans débordement horizontal de la page à cette largeur.
- **Couverture :** non mesurée ; aucun entraînement ou match n'a été exécuté.
- **Décisions et risques :** la fixture est un replay de contrat, pas une preuve
  d'un nouveau match ni un test tactile sur appareil physique. Vérifier le
  parcours sur le futur serveur et sur un appareil mobile réel.

## Compte rendu — provenance dans les états de reprise

- **Ticket :** enregistrer la provenance du runtime dans les unités PPO
  nouvellement validées, et comparer les états qui la contiennent à leur
  demande figée lors des lectures et des continuations.
- **Fichiers modifiés :** `rl/training/runner.py`,
  `rl/orchestration/player_ppo.py`, `standalone/training_requests.py`,
  `checkpoint_evaluations.py`, `training_worker.py`, `private_matches.py`,
  `publication.py`, `standalone/__init__.py` et leurs tests ciblés.
- **Tests rouges observés :** le runner ne permettait pas d'enregistrer la
  provenance dans l'état ; le service ne permettait pas de la comparer à la
  demande. Les deux tests ont précédé l'implémentation.
- **Validation :** 80 tests ciblés réussis, avec des doubles PPO et matchs ;
  suite élargie hors PPO réel, benchmarks et corpus : 870 réussites, 3 ignorés,
  1 désélectionné ; Ruff, formatage et mypy strict du noyau réussissent.
  Aucune nouvelle unité PPO réelle ni campagne de matchs n'a été exécutée.
- **Décisions :** les anciennes unités sans champ restent lisibles ; lorsqu'un
  champ est présent, une divergence avec la demande est refusée. Une base de
  branche conserve sa référence au parent sans prétendre qu'elle constitue une
  nouvelle unité ; les unités suivantes portent la provenance de leur propre run.
- **Couverture et risques :** couverture du noyau affichée à 99 % ; les
  unités historiques ne peuvent pas acquérir rétroactivement une provenance
  complète. Toujours sauvegarder ensemble bases, runs, configuration et poids,
  et vérifier reprise et restauration sur le futur serveur.

## Compte rendu — configuration joueur dans les états de reprise

- **Ticket :** enregistrer avec les nouvelles unités le programme de récompense
  et tous les paramètres PPO résolus, en plus de leurs empreintes déjà présentes.
- **Fichiers modifiés :** `rl/training/runner.py`,
  `rl/orchestration/player_ppo.py`, `standalone/training_requests.py` et leurs
  tests de provenance et de reprise.
- **Tests rouges observés :** le runner ne conservait pas les paramètres dans
  l'état ; une configuration modifiée dans l'état n'était pas détectée.
- **Validation :** 61 tests ciblés réussis, avec doubles ; suite élargie hors
  PPO réel, benchmarks et corpus : 871 réussites, 3 ignorés, 1 désélectionné ;
  Ruff, formatage et mypy strict du noyau réussissent. Aucune unité PPO ni
  campagne de matchs réelle pour ce ticket.
- **Décisions :** les valeurs sont comparées à la demande figée ; la branche
  conserve son parent et utilise ses propres valeurs pour ses nouvelles unités.
  Les anciens états sans ce champ ne sont pas modifiés et restent lisibles.
- **Couverture et risques :** couverture du noyau affichée à 99 % ; les
  anciens états continuent de dépendre de leur base de demandes pour retrouver
  leur configuration. Sauvegarder cette base avec les checkpoints et tester
  la restauration sur le futur serveur.

## Compte rendu — filiation du checkpoint dans le snapshot

- **Ticket :** conserver dans le manifeste d'un snapshot joueur l'identifiant et
  le hash du checkpoint parent lorsque le run publié provient d'une branche.
- **Fichiers modifiés :** `rl/artifacts/snapshots.py`,
  `standalone/publication.py`, `schemas/rl/snapshot-manifest-v2.schema.json`,
  les tests de manifeste et de publication, et les documents de suivi.
- **Tests rouges observés :** le constructeur de manifeste ne pouvait pas
  enregistrer de filiation ; la lecture de la filiation de la demande n'existait
  pas. Les tests ont été ajoutés avant l'implémentation.
- **Validation :** 26 tests ciblés ont réussi avec des évaluations et matchs
  simulés, y compris chargement et restauration d'un snapshot `safetensors` ;
  Ruff, contrôle de formatage et mypy strict du noyau réussissent. Suite élargie
  hors PPO réel, benchmarks et corpus : 873 réussites, 3 ignorés, 1 désélectionné.
- **Décisions :** les nouveaux snapshots joueurs utilisent le schéma de
  manifeste v2, et les anciens manifestes v1 et snapshots RL-S6 restent
  inchangés et lisibles. Un parent et son hash doivent être présents ensemble.
  Une publication v1 interrompue peut terminer sans réécriture du manifeste.
- **Couverture et risques :** noyau à 99 % ; aucune campagne ni aucun entraînement PPO réel.
  Vérifier la publication et la restauration d'une branche sur le futur serveur.

## Compte rendu — protection du formulaire d'entraînement

- **Ticket :** désactiver le bon bouton pendant l'envoi d'une demande joueur.
- **Fichiers modifiés :** `standalone/templates/index.html`,
  `standalone/static/replay.js` et `test_player_publication_web.py`.
- **Test rouge :** aucun bouton de soumission distinct et explicite n'était
  exposé par le formulaire avant correction.
- **Validation :** 20 tests ciblés réussis ; Ruff, formatage et mypy strict du
  noyau réussissent. Dans un navigateur sur une base isolée et avec une réponse
  retardée, le bouton d'entraînement était désactivé pendant l'envoi puis
  réactivé ; le bouton de génération de récompense restait disponible. Une
  demande a été créée, puis annulée, et le budget est revenu à 100 unités.
- **Couverture :** non mesurée pour cette modification d'interface.
- **Décisions et risques :** aucun worker, entraînement ni match lancé ; le
  contrôle du serveur réel et du parcours à deux comptes reste à faire.

## Compte rendu — explication des erreurs de continuation

- **Ticket :** rendre compréhensibles les refus de continuation causés par une
  version différente ou une provenance invalide, et afficher les erreurs de
  récompense détaillées lors d'une branche.
- **Fichiers modifiés :** `standalone/__init__.py`, `static/replay.js` et
  `tests/integration/test_standalone_agents.py`.
- **Tests rouges observés :** ces deux conflits renvoyaient un message générique
  sans indiquer la provenance du checkpoint.
- **Validation :** 22 tests ciblés réussis ; Ruff, formatage et mypy strict du
  noyau réussissent. Les conflits ont été simulés sans entraînement ni match.
- **Couverture :** non mesurée pour cette modification d'interface.
- **Décisions et risques :** les détails internes de l'erreur ne sont pas
  exposés ; vérifier les messages sur le serveur avec des comptes de test.

## Compte rendu — révocation après restauration

- **Ticket :** fournir une commande explicite pour révoquer les sessions d'une
  base bêta restaurée avant sa remise en service.
- **Fichiers modifiés :** `standalone/restore_sessions.py`,
  `tests/integration/test_standalone_backup.py` et les documents de déploiement.
- **Tests rouges observés :** le module et la fonction de révocation n'existaient
  pas ; les tests sur une base manquante et une copie ont d'abord échoué.
- **Validation :** 4 tests réussis, 1 désélectionné ; ils vérifient deux sessions
  copiées, l'absence d'effet sur la source, une seconde exécution, un chemin
  absent, une base étrangère et la commande réelle sur une copie. Ruff, contrôle
  de formatage et mypy strict du noyau réussissent. Aucun entraînement ou match.
- **Couverture :** non mesurée pour ce ticket.
- **Décisions et risques :** la commande agit uniquement sur la base indiquée,
  utilise une transaction et ne crée pas de base absente. Arrêter WSGI avant de
  l'exécuter sur une restauration ; les tests sur le stockage et les services du
  futur serveur restent nécessaires.

## Compte rendu — aide aux nouveaux joueurs

- **Ticket :** expliquer les règles de base et le fonctionnement d'un
  entraînement depuis l'interface standalone.
- **Fichiers modifiés :** `standalone/templates/index.html`,
  `tests/integration/test_standalone.py` et les documents de suivi.
- **Test rouge observé :** la page ne présentait ni règles rapides, ni
  explication des unités et du lien entre diagnostic et publication.
- **Validation :** 5 tests ciblés réussis ; Ruff, formatage et mypy strict du
  noyau réussissent. Les deux aides ont été ouvertes dans un navigateur à une
  largeur proche du mobile, sur une base isolée, sans worker ni partie lancée.
- **Couverture :** non mesurée pour cette modification d'interface.
- **Décisions et risques :** les textes résument les règles officielles sans les
  remplacer ; leur compréhension et le rendu sur appareil réel restent à vérifier
  avec les bêta-testeurs et sur le futur serveur.

## Compte rendu — identité portable de la configuration joueur

- **Ticket :** permettre aux nouvelles demandes joueur d'être reconnues après
  déplacement des fichiers, sans modifier l'identité historique de RL-S6.
- **Fichiers modifiés :** `rl/orchestration/player_ppo.py`, les services
  `standalone` d'entraînement, d'évaluation, de matchs et de publication, leurs
  tests et les documents de déploiement.
- **Test rouge observé :** l'identité de configuration joueur variait lorsque
  seuls les chemins absolus changeaient ; aucune identité portable n'existait.
- **Validation :** sur une copie isolée des bases et du répertoire des runs,
  avec starter recopié et configuration à un autre emplacement, la reprise a
  validé une deuxième unité simulée sans modifier la source. L'interface a
  renvoyé le hash attendu du checkpoint de cette deuxième unité. Les évaluations et
  l'exécuteur PPO de ce test sont simulés ; aucune partie ou unité PPO réelle.
  Les anciens identifiants restent acceptés aux chemins d'origine.
- **Commandes et résultats :** `ruff check src tests`, `ruff format --check src
  tests` et `mypy --strict src/dinorl_engine/core` réussis. La suite `pytest`
  documentée dans `deploy/VERIFICATION-LOCALE-BETA.md`, avec mesure de couverture,
  a obtenu 892 réussites, 3 ignorés et 1 désélectionné. Les deux tests ciblés de
  portabilité ont été relancés après l'ajout de la vérification du hash.
- **Décisions et risques :** l'identité portable est versionnée séparément et
  conserve les paramètres et hashes des entrées ; `S6Config.sha256` et les
  décisions RL-S6 ne sont pas modifiés. Les anciens runs liés aux chemins ne
  deviennent pas portables automatiquement. La provenance du runtime reste
  vérifiée : code et dépendances doivent correspondre. Vérifier la migration,
  les poids, la restauration et les différences de matériel sur le serveur réel.
- **Couverture :** noyau à 99 % selon la suite élargie.

## Compte rendu — erreurs techniques et réconciliation

- **Ticket :** reconnaître les verrous SQLite transitoires, supprimer les
  détails d'erreur système des événements et réconcilier une unité écrite
  avant une erreur d'entrée-sortie.
- **Fichiers modifiés :** `rl/orchestration/worker.py`, `player_worker.py`,
  `database.py`, `standalone/static/replay.js` et les tests RL-L9 concernés.
- **Tests rouges observés :** le worker s'arrêtait sur un verrou SQLite, écrivait
  le texte brut d'une erreur système dans le journal et libérait la réservation
  d'une unité déjà enregistrée à la dernière tentative, même si sa réconciliation
  était possible. Un échec technique final ne possédait pas de code d'état clair.
- **Validation :** 61 tests ciblés réussis ; Ruff, formatage et mypy strict du
  noyau réussissent. Les tests simulent les pannes sans PPO ou matchs réels.
- **Couverture :** suite élargie hors PPO réel, benchmarks et corpus :
  886 réussites, 3 ignorés, 1 désélectionné ; noyau affiché à 99 %.
- **Anomalie reproduite puis corrigée :** une panne persistante du registre au
  troisième essai libérait le budget d'un checkpoint écrit mais non réconcilié.
  Une réservation reste maintenant en attente jusqu'à vérification du checkpoint
  et réconciliation du registre. Après trois échecs techniques, la réconciliation
  comptable peut être retentée sans relancer PPO ; quand elle aboutit, l'unité
  validée est débitée puis le reste du budget est restitué. Une annulation et
  une reprise après arrêt brutal attendent également cette vérification.
- **Validation complémentaire :** 93 tests ciblés réussis, dont pannes répétées,
  état de commit inconnu, redémarrage et annulation. Un test supplémentaire
  vérifie l'état de régularisation dans l'interface et la réservation du budget.
  Un autre couvre le parcours complet sur une base web, un ordonnanceur et un
  registre de facturation réels, avec checkpoint et exécuteur simulés : trois
  pannes, annulation différée, un seul débit puis restitution du solde. Une
  migration d'une copie du schéma v2 vers v3 conserve aussi les réservations.
  Les 39 tests ciblés de cette dernière vérification ont réussi ; ils utilisent
  des doubles pour PPO et ne constituent pas une mesure serveur.
  Vérifier ces cas sur le stockage et les processus du serveur définitif.
