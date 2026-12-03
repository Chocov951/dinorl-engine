# Checkpoint futur serveur — bêta standalone

Au 1er décembre 2026, le déploiement pour le groupe invité reste à faire.
Ce document complète `STANDALONE-BETA.md`.

## Avant d'inviter le premier groupe

1. Choisir l'hébergement. Démarrer l'application web sous HTTPS et le worker
   séparé sur la même installation, avec des chemins persistants et le starter
   `starter-zero-v1` vérifié. Une base neuve suffit si les essais locaux n'ont
   pas à être transférés.
2. Créer deux comptes de test et faire un essai depuis l'adresse partagée.
   Avec le premier compte, créer un agent, demander un petit entraînement
   réel, ouvrir le checkpoint produit, lancer un match privé et lire le replay.
   Avec le second, vérifier la connexion et que l'agent du premier reste privé.
3. Créer les comptes des personnes invitées et leur remettre l'adresse et
   leurs accès. Si les données du groupe doivent être conservées, préparer une
   copie manuelle coordonnée des deux bases et du dossier des runs.

La publication et le PvBot officiel sont disponibles dans l'application. Leur
validation réelle peut suivre le premier essai si le groupe commence par
l'entraînement et les matchs privés. Les contrôles détaillés ci-dessous servent
à une ouverture plus large.

La bêta doit permettre à chaque joueur d'entraîner et tester son propre agent.
À leur création, les agents sont des enregistrements privés pointant vers le
starter ; un modèle et un optimiseur sont construits à la demande par le worker.
La configuration PPO et la récompense joueur, les évaluations périodiques et la
publication individuelle sont raccordées ; elles restent à vérifier par une
exécution réelle sur la configuration retenue.
Un entraînement local réel d'une unité a été lancé par le propriétaire ; son
checkpoint a ensuite été utilisé pour un match privé et un replay vérifiés dans le
navigateur. Une continuation réelle d'une unité a ensuite réussi sur une copie
restaurée ; avant ouverture, il faut la vérifier ainsi que la séparation des comptes
sur le futur serveur.
Ne pas présenter la création
d'agent seule comme un entraînement. Le serveur devra également disposer des
poids `starter-zero-v1` dont le hash est vérifié ; ils ne sont pas versionnés.

Le worker RL-L9 prend désormais un verrou système lié à sa base avant toute
reprise et remet en attente les jobs d'entraînement interrompus. Les tests
couvrent le refus d'un second processus, la libération après terminaison et
l'annulation avant ou après sauvegarde d'une unité. Le raccordement interne au
runner PPO, aux recoveries vérifiés et au registre de facturation est implémenté
et testé avec un runner simulé, sans campagne réelle. La soumission, le suivi,
l'annulation et la liste de checkpoints vérifiés sont disponibles derrière une
configuration explicite ; un worker séparé peut traiter la file. Un diagnostic
déterministe final est raccordé ; il ne valide pas la publication et sa validation
locale utilise des doubles sans campagne réelle. La continuation depuis un checkpoint
visible est raccordée au worker et à l'interface, avec un test simulé de bout en bout :
seules les nouvelles unités sont facturées. Elle reste à vérifier avec un véritable
checkpoint PPO sur le serveur. Les matchs privés sont raccordés à une file durable,
au quota et au lecteur de replay ; ils ont aussi été vérifiés localement avec un
checkpoint réel. Une
partie privée est diagnostique, avec l'agent en A et premier joueur : elle ne remplace
pas un aller-retour officiel. Le parcours réel reste à vérifier sur le serveur avant la bêta. Tester la libération du
verrou après arrêt brutal sur le système de fichiers du futur serveur ; les
verrous consultatifs ne sont pas considérés comme distribués ou fiables sur un
stockage réseau sans validation explicite.

La réservation d'une exécution RL et la création de son job sont désormais
atomiques : un conflit de clé d'idempotence ne laisse plus d'exécution orpheline.
Un registre de demandes durable relie désormais les deux bases par une reprise
idempotente ; la réservation du quota provisoire et la propriété de l'agent y
sont vérifiées. Une fonction interne relie les demandes au worker PPO, et un
test utilise un recovery simulé sans lancer d'entraînement. Le hash de configuration
est désormais figé à la soumission et vérifié par le worker ; la restitution du
budget non consommé d'un run terminal est idempotente et contrôlée à chaque cycle
du worker. Avant activation, vérifier l'évaluation de publication, les
matchs privés, la continuation réelle et le parcours complet de bout en bout. La base
standalone et la base RL contiennent chacune une table `jobs` différente : elles
ne doivent pas être confondues.

## Réalisé localement

- Publication individuelle : tests des diagnostics consécutifs, de la provenance,
  des refus et de l'extension stochastique avec des rapports simulés ; export et
  rechargement effectifs d'un `safetensors` synthétique, y compris reprise après
  interruption. Parcours de publication et test privé d'un snapshot vérifiés dans
  un navigateur avec un service simulé. Aucun nouveau PPO ni match réel n'a été
  lancé pour ces vérifications ; le protocole RL-S6 V3 reste inchangé.
- PvBot officiel : l'utilisateur a autorisé l'aller-retour sur snapshot publié.
  Les deux replays et le score sur deux points sont enregistrés atomiquement, sous
  le quota et avec contrôle du propriétaire ; les tests locaux simulent les deux
  manches, l'interruption, les erreurs techniques et leur purge. Dans un navigateur
  isolé, le lancement, le score et les boutons des deux replays ont été vérifiés
  avec des réponses simulées. Vérifier une confrontation réelle sur le serveur et
  les deux initiatives avant ouverture, ainsi que la restauration des replays.
- Budget et annulation avant prise en charge : le solde et les unités réservées
  sont affichés, et la demande annulée ne peut plus être dispatchée. Les tests
  couvrent une interruption entre registres, une annulation concurrente et
  l'isolation entre comptes. Le navigateur a confirmé la restitution de 5 unités
  sur une base de test isolée sans worker ; reproduire les cas sur le serveur.
- Suite locale large du 30 novembre 2026 : **848 tests réussis, 3 ignorés, un
  corpus de 900 combats exclu**. Les tests exécutant du PPO et les benchmarks ont
  aussi été exclus conformément à la consigne ; cette suite n'est donc pas la suite
  complète et ne mesure ni la performance ni la capacité du futur serveur.
- Restauration coordonnée sur copie du 19 novembre 2026 : bases web et planificateur,
  répertoire des runs et registres copiés pendant un verrouillage local ; intégrité
  SQLite, checkpoint parent et accès au replay vérifiés sur la restauration. Une
  unité PPO réelle a été reprise depuis le checkpoint unité 1 dans cette copie :
  checkpoint unité 2 validé et une seule nouvelle unité facturée. L'évaluation
  finale n'a pas été exécutée ; le run de test reste à l'état `evaluating` dans la
  copie isolée. Les données originales et le hash du parent ont été conservés.
  Le mode local ne possède pas de sessions.
- Restauration en mode bêta vérifiée sur une autre copie isolée : deux comptes et
  deux sessions de test ont été créés, puis les deux bases et les runs ont été
  restaurés. Après suppression des sessions dans la copie restaurée, les deux
  anciens cookies sont refusés et les deux comptes peuvent se reconnecter. Le
  checkpoint et le replay du propriétaire restent lisibles, tandis que l'autre
  compte y est refusé ; les sessions de la copie source restent valides. Les deux
  bases restaurées passent `integrity_check`. Aucun entraînement ni match n'a été
  lancé pour cet essai. La même procédure reste à vérifier sur le serveur réel.
- Quotas : le fuseau du registre d'entraînement est désormais figé dans la base
  web et une différence entre web et worker est refusée. Un test local contrôle
  également qu'un match franchissant minuit est imputé à sa date de fin dans le
  fuseau configuré, puis que le quota se libère le lendemain. Le test utilise un
  décalage fixe ; les transitions d'heure réelle restent à vérifier sur serveur.
- Vérifications ciblées du 19 novembre 2026 : **39 tests réussis** couvrant la
  copie et la révocation de sessions, les quotas et la migration du fuseau, la
  propriété des checkpoints et matchs privés, la reprise et l'exclusivité des
  workers et la configuration WSGI. Les tests de match et de PPO de cette sélection
  utilisent des doubles ; aucune nouvelle campagne n'a été lancée. Ruff et mypy
  strict sur le noyau passent. Ce résultat ne remplace pas une suite complète.
- Parcours de test sur localhost : connexion, simulation, historique, replay,
  déconnexion. Ce contrôle n'établit pas le bon fonctionnement du TLS.
- Tests isolés : séparation des comptes, CSRF, désactivation de compte,
  révocation d'une copie de session, quota, reprise d'une demande abandonnée,
  purge, et sauvegarde/restauration SQLite avec contrôle d'intégrité.
- Revue de code ciblée, non assimilable à un audit de sécurité indépendant.
  Un jeton CSRF non ASCII provoquait une réponse 500 ; il est maintenant rejeté.
- La procédure de copie SQLite exige désormais une destination inexistante.
- Suite complète locale après correction RL-L9 : **715 tests réussis, 3 ignorés**.
  L'échec intermittent `database is locked` lors de l'activation concurrente de
  WAL a été reproduit puis corrigé par une nouvelle tentative bornée ; la
  migration du schéma reste transactionnelle. Le test concurrent a réussi 30
  exécutions isolées consécutives. Les contrôles Ruff, formatage et mypy strict
  du noyau et de l'orchestration passent également. Ces résultats ne remplacent
  pas les vérifications sur le serveur définitif.

## Vérifications complémentaires pour une ouverture plus large

Dernier contrôle local : Ruff, formatage et mypy strict du noyau réussis ;
864 tests réussis, 3 ignorés, couverture du noyau affichée à 99 %. Le filtre
utilisé a laissé passer par erreur le corpus de 100 seeds par paire de bots,
malgré la consigne de ne pas lancer de campagne ; aucun entraînement PPO réel
ni benchmark n'a été exécuté. Ce résultat ne démontre aucune capacité serveur.
Sur base isolée, un navigateur d'environ 402 px de large a confirmé la création
d'agent, les réglages, la réservation puis la restitution du budget et la
navigation dans une fixture de replay. Aucun worker n'était lancé. Le parcours
tactile sur appareil mobile et le parcours sous HTTPS restent à vérifier.
Le bouton de soumission d'entraînement a également été vérifié avec une réponse
retardée : désactivé pendant l'envoi, réactivé ensuite ; l'annulation a rendu la
réservation. Il reste à vérifier ce parcours à deux comptes sur le serveur.
Les erreurs de version ou de provenance lors d'une continuation possèdent
désormais des messages distincts ; les vérifier sur le déploiement cible.
Les aides intégrées sur les règles et l'entraînement ont été contrôlées dans un
navigateur de largeur mobile ; vérifier leur lisibilité sur appareil réel et la
compréhension du parcours auprès des bêta-testeurs.
Après extension de la provenance, la suite avec exclusion explicite du corpus
de matchs et des tests PPO réels a obtenu 867 réussites, 3 ignorés et
1 désélectionné, avec une couverture du noyau affichée à 99 %.
Après son rattachement aux nouveaux états de reprise : 870 réussites,
3 ignorés, 1 désélectionné, couverture du noyau affichée à 99 %.
Après l'ajout de la configuration joueur dans les nouveaux états :
871 réussites, 3 ignorés, 1 désélectionné, couverture du noyau affichée à 99 %.
Après l'ajout de la filiation au manifeste joueur : 873 réussites, 3 ignorés,
1 désélectionné, couverture du noyau affichée à 99 %.
Après la correction de la réconciliation : 886 réussites, 3 ignorés,
1 désélectionné, couverture du noyau affichée à 99 % ; un test supplémentaire
de statut et de budget en attente a réussi séparément.
Après l'ajout de l'identité portable, la suite élargie a obtenu 892 réussites,
3 ignorés et 1 désélectionné, avec une couverture du noyau affichée à 99 %.
Deux tests ciblés ont ensuite confirmé l'identité après déplacement et la
lecture de l'unité produite sur une copie par un exécuteur simulé.

Pour chaque point, conserver dans un rapport daté la version du code, la
configuration pertinente sans secrets, la commande, le résultat et le verdict.

1. **Capacité et isolation** : inventorier système, Python 3.12, CPU, mémoire,
   disque et budget ; compte de service distinct, fichiers SQLite et secrets
   hors du webroot, droits minimum ; processus WSGI et moteur non exposés
   directement. Vérifier que les dépendances et fuseaux horaires sont présents.
   Installer et vérifier `starter-zero-v1`, le fichier de configuration RL-S6 et
   leurs empreintes. Configurer les chemins absolus distincts de la base web, de
   la base de planification et des runs pour WSGI et le worker ; tester un refus
   de démarrage lorsque l'une des trois variables d'entraînement manque.
2. **HTTPS et proxy** : certificat valide et renouvellement, redirection HTTP,
   accès direct au port applicatif interdit, en-têtes transmis uniquement par
   un proxy fiable. Vérifier cookies Secure/HttpOnly/SameSite et en-têtes CSP,
   absence de secrets dans journaux, réponses et URL.
3. **Accès et sécurité** : créer deux comptes de test ; vérifier authentification,
   déconnexion et rejet d'un ancien cookie, désactivation, isolation des
   historiques et refus CSRF. Tester le limiteur avec plusieurs adresses et
   utilisateurs derrière le proxy : le code actuel compte aussi les connexions
   réussies et utilise l'adresse vue par WSGI, ce qui peut bloquer des utilisateurs
   partageant une adresse. Ne pas accepter aveuglément `X-Forwarded-For`.
   Faire une revue de sécurité indépendante avant ouverture.
4. **Quotas et reprise** : vérifier 20 succès par jour dans le fuseau configuré,
   21e refus, une seule demande en cours par compte, échec non comptabilisé,
   récupération après dix minutes et rejet d'une finalisation tardive. Vérifier
   à la fois la frontière de minuit et les changements d'heure réels. Confirmer
   que les processus web et worker utilisent le même `DINORL_TIMEZONE`, ainsi que
   le refus d'un fuseau différent après initialisation. Pour une base antérieure
   à ce verrouillage, retrouver et confirmer son fuseau historique avant le premier
   démarrage ; ne pas changer les dates de quota sans migration explicite. Vérifier
   la reprise des matchs privés en attente et celle des unités PPO interrompues,
   les réservations et la restitution du budget avec le stockage du serveur.
   En cas de registre indisponible après écriture, le budget reste réservé jusqu'à
   réconciliation ou preuve qu'aucune unité n'a été validée ; tester la panne
   persistante, l'annulation et le redémarrage sur le stockage réel. Les nouvelles
   bases de planification utilisent le schéma SQLite version 3 : sauvegarder la
   base avant mise à niveau et vérifier le retour arrière avec la version retenue.
   En local, le scénario web jusqu'au registre utilise des checkpoints simulés ;
   une migration d'une base v2 de test a conservé ses réservations et son intégrité.
5. **Sauvegardes et restauration** : planifier sauvegardes SQLite cohérentes,
   chiffrées et hors machine, vérifier permissions et rotation ; restaurer dans
   un environnement isolé, exécuter `PRAGMA integrity_check`, reconnecter un
   compte et relire un replay. Restaurer ensemble les deux bases, les runs, les
   registres de facturation, la configuration et les poids starter, puis vérifier
   une continuation depuis un checkpoint restauré. Tester les délais de restauration et la perte
   de données acceptable ; une restauration ancienne peut réintroduire des
   sessions révoquées : invalider toutes les sessions après restauration avec
   `python -m dinorl_engine.standalone.restore_sessions --database <base-web-restauree>`
   avant de redémarrer le service. Tester d'abord sur une copie isolée.
6. **Rétention et maintenance** : tester d'abord en simulation sur copie,
   puis vérifier lots de sept jours, résumé/hash/taille conservés, reprise
   idempotente, planification et journalisation sans données sensibles.
7. **Charge et disponibilité** : définir le nombre de bêta-testeurs attendu,
   mesurer latences, erreurs, concurrence, saturation et reprise après arrêt
   WSGI/serveur. Ne pas extrapoler les mesures locales. Archiver les résultats
   et ajuster quotas et capacité avant ouverture.
8. **Parcours navigateur et exploitation** : sous HTTPS, tester deux comptes,
   génération, replay, historique, déconnexion et erreurs sur ordinateur et
   mobile ; tester sauvegarde, surveillance, alertes et retour arrière. Vérifier
   la procédure de création/désactivation des comptes et définir une procédure
   de changement de mot de passe et la révocation des sessions avant l'invitation
   des joueurs. Un remplacement administrateur existe en ligne de commande ; il
   reste à vérifier sur le serveur.

9. **Diagnostic et publication** : les diagnostics déterministes, l'évaluation
   stochastique individuelle et la publication explicite sont raccordés. Les
   tests locaux utilisent des évaluations simulées ; aucun gate joueur réel n'a
   été validé. Sur le serveur, vérifier deux diagnostics successifs, l'évaluation
   stochastique et son extension éventuelle, puis la publication, le rechargement
   et la restauration d'un snapshot avec leurs hashes. Un diagnostic seul ne
   constitue jamais une autorisation de publier. Les snapshots et leur registre
   sont sous le répertoire des runs et doivent être sauvegardés avec celui-ci.
   Pour une branche, vérifier également la présence de l'identifiant et du hash
   de son checkpoint parent dans le manifeste joueur v2 et après restauration.

10. **Provenance et mises à jour** : conserver avec chaque sauvegarde la version
    exacte du code et les versions Python et des dépendances des entraînements en
    cours. Les nouvelles demandes figent leurs empreintes ; une modification du
    runtime interrompt les nouveaux calculs et peut empêcher leur publication.
    Une unité déjà enregistrée doit être réconciliée avant l'arrêt. Tester sur
    le serveur une interruption et une mise à jour sur des données de test ; ne
    pas convertir une provenance historique inconnue en provenance vérifiée.
    Les anciens checkpoints restent accessibles pour les usages privés, mais
    ne peuvent pas obtenir une nouvelle publication sans filiation vérifiée.
    La provenance runtime v2 inclut également les fichiers du worker, de
    facturation et d'évaluation ; les rapports joueur v3 ont leur propre schéma.
    Ne pas confondre ce numéro avec la décision de campagne RL-S6 V3.
    Les nouvelles unités contiennent une copie de la provenance vérifiée lors
    des lectures ; les anciennes unités sans cette copie restent lisibles.
    Les nouvelles demandes possèdent une identité indépendante des chemins ; les
    demandes historiques liées aux chemins absolus exigent leur reproduction ou
    une migration explicitement conçue et vérifiée. Le déplacement ne garantit
    pas une reprise exacte entre systèmes ou versions de dépendances différents.

11. **Bots d’entraînement**. Avant la première mise à jour, terminer les demandes
    en cours et capturer la provenance de l’ancienne installation. Sur une copie
    Ubuntu, vérifier le chargement d’un ancien checkpoint avec un optimiseur neuf,
    la reprise d’un run à pool figé et le retour arrière coordonné. Suivre la
    [recette de déploiement des bots](BOTS-ENTRAINEMENT-DEPLOIEMENT.md).

Le lancement du premier groupe suit les trois étapes en tête de ce document.
