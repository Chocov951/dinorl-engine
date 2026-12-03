# Tickets d’implémentation temporaires — retours de la bêta v1.0.0

Source des demandes : [notes de retours utilisateurs](BETA-V1-RETOURS-UTILISATEURS.md). Le lot porte sur l’application standalone sur ordinateur. Les règles du moteur, les seuils en vigueur et la séparation qui permettra une intégration à MyBlog restent les références. Le PvP, l’arène et l’optimisation mobile sont hors de ce lot.

## Ordre et mode d’exécution

- [x] **BETA-01** — Navigation latérale et largeur sur ordinateur · retours 2 et 4
- [x] **BETA-02** — Identité des participants dans les matchs et les replays · retour 5
- [x] **BETA-03** — Lecteur de replay dans une vue dédiée · retour 3
- [x] **BETA-04** — Conditions et suivi de l’évaluation de publication · retour 6
- [x] **BETA-05** — Retrait des actions Épingler et Publier · retour 6
- [x] **BETA-06** — Écran des checkpoints et suivi des matchs privés · retour 1
- [x] **BETA-07** — Recette locale et fermeture du lot · retours 1 à 6

Traiter un seul ticket à la fois, dans cet ordre. Chaque ticket dépend de la validation des précédents. À chaque prise en charge, lire `AGENTS.md`, les notes et les comptes rendus déjà inscrits dans ce fichier. Préserver les modifications présentes dans le dépôt. Respecter les périmètres indiqués, la boucle TDD et les consignes sur les branches, commits et dépendances. Les vérifications locales utilisent des bases isolées, des fixtures de replay et des résultats de worker simulés. Le lot ne requiert ni entraînement PPO, ni campagne de matchs, ni déploiement.

À la fin de chaque ticket, consigner le compte rendu de la section 30.3 du [plan moteur](../duel-de-raptors-plan-implementation.md#303-compte-rendu-obligatoire), puis cocher le ticket uniquement si ses critères sont validés. Si un critère reste bloqué, inscrire la cause et la vérification à reprendre dans le compte rendu, puis laisser le ticket ouvert. Reprendre au premier ticket ouvert. Le lot se termine à la validation de BETA-07.

## BETA-01 — Navigation latérale et largeur sur ordinateur

**Périmètre** · `standalone/templates/index.html`, `standalone/static/style.css`, la navigation dans `standalone/static/replay.js` et les tests standalone concernés.

- Dans la barre latérale, afficher « Duel de raptors » en haut, puis la liste verticale « Mes agents », « Publications », « Matchs privés », « Combats récents » dans cet ordre. Afficher le nom de l’utilisateur connecté et « Déconnexion » en bas.
- Donner à chaque onglet sa propre vue. L’onglet actif est identifiable et la navigation fonctionne au clavier. Garder les règles et l’aide accessibles ainsi que le parcours de démo entre bots. Rattacher les confrontations officielles à « Publications » et le lancement entre bots à « Combats récents ».
- Utiliser la largeur à droite de la barre latérale pour les formulaires, les listes et les détails sur ordinateur. Préserver le fonctionnement de la connexion et de la déconnexion existantes.

**Validation** · Avec un navigateur sur ordinateur, ouvrir les quatre vues et vérifier que seul le contenu actif est visible. À 1 440 px de largeur, la zone principale exploite l’espace disponible sans défilement horizontal. Le compte bêta et le mode local sans compte restent utilisables. Tester la navigation et la déconnexion avec les contrôles existants.

## BETA-02 — Identité des participants dans les matchs et les replays

**Périmètre** · Les données et routes standalone de matchs privés, de confrontations officielles et de lecture des replays, leur rendu JS et leurs tests d’intégration. Les schémas de replay moteur restent compatibles.

- Afficher dans « Matchs privés » un intitulé du type « Agent 1 · unité 1 · VS · aggressive-v1 », avec le statut et l’accès au replay. Rattacher le checkpoint ou le snapshot au bon agent, même si plusieurs agents ont une unité portant le même numéro.
- Dans chaque carte, sous « Raptor A » ou « Raptor B », afficher le participant réellement affecté à ce côté. Pour un bot, afficher son nom. Pour un agent joueur, afficher le nom du joueur, celui de l’agent et l’unité lorsqu’elle est connue. Le format doit pouvoir représenter deux participants joueurs si un replay de ce type devient disponible.
- Charger les identités dont la provenance est connue pour les anciens matchs et afficher un libellé de repli quand une donnée manque. Conserver les permissions d’accès actuelles pour les matchs et leurs identités.

**Validation** · Couvrir un match privé depuis un checkpoint, un match depuis un snapshot, les deux manches officielles avec initiative inversée, un combat entre bots et un ancien replay sans identité complète. Vérifier avec deux comptes que les détails privés ne traversent pas la séparation des comptes. Couvrir les deux noms de joueurs avec une fixture d’affichage si nécessaire.

## BETA-03 — Lecteur de replay dans une vue dédiée

**Périmètre** · Le lecteur et ses points d’entrée standalone, leurs templates, styles, scripts et tests de parcours.

- Ouvrir le replay dans une fenêtre modale ou sur une page dédiée depuis les listes et les boutons de lecture existants. Une action visible permet de revenir à la vue d’origine. Pour une modale, prévoir Échap et rendre le focus au bouton qui l’a ouverte.
- Préserver les cartes de participants de BETA-02, la grille fixe, le détail des actions, la numérotation manche/action et les commandes de lecture. Un replay absent ou purgé doit produire un message compréhensible.

**Validation** · Ouvrir un replay doré depuis la liste, essayer début, précédent, lecture/pause, suivant, fin et vitesse, fermer ou revenir, puis ouvrir un autre replay. Vérifier la stabilité de la grille, des cartes et du journal, ainsi que l’arrêt de la lecture à la fermeture.

## BETA-04 — Conditions et suivi de l’évaluation de publication

**Périmètre** · Le service et les routes standalone de publication, la zone d’état du checkpoint, le texte des règles et les tests de publication concernés.

- Faire exposer par le serveur si la demande peut être faite et, si elle est indisponible, la raison que le joueur peut comprendre. Réutiliser les contrôles actuels du service, dont la provenance et les deux diagnostics déterministes consécutifs qui satisfont le gate. Garder le contrôle de tous les critères à la soumission.
- Afficher « Demander l’évaluation » uniquement si la demande est possible. En particulier, masquer le bouton en dessous de 90 % contre `random-legal-v1`. Afficher la progression ou l’état de file et le résultat près du checkpoint. Rendre visibles les erreurs de demande, l’inéligibilité et les échecs techniques. Conserver la possibilité de tester le checkpoint en privé.
- Ajouter dans les règles une explication : publier un agent signifie le rendre admissible à jouer contre d’autres joueurs. Un de ses checkpoints doit atteindre au moins 90 % contre `random-legal-v1` et remplir les autres critères. Expliquer le rôle du contrôle stochastique et préciser que les matchs entre joueurs ne sont pas ouverts dans cette bêta.

**Validation** · Tester un score inférieur à 90 %, le seuil exact avec les autres critères satisfaits, un premier diagnostic seul, deux diagnostics consécutifs réussis, une provenance incompatible, puis les états en attente, réussi, inéligible et échoué. Vérifier que le serveur refuse une demande directe pour un checkpoint inéligible même si le client est contourné.

## BETA-05 — Retrait des actions Épingler et Publier

**Périmètre** · Les commandes de checkpoint, les routes et le worker de publication standalone, le rendu des publications et les tests associés.

- Retirer l’action « Épingler » de la bêta et supprimer la possibilité d’ajouter ou de retirer une épingle via l’interface et son parcours de commande. Conserver la lecture des anciennes bases sans effacer des données. Garder le marqueur manuel « Définir comme meilleur » et expliquer son effet si nécessaire.
- Supprimer l’action manuelle « Publier ce checkpoint ». **Choix retenu pour ce lot** : après réussite d’une nouvelle évaluation explicitement demandée, enchaîner avec l’export via la file existante. Cela conserve « Publications » et les confrontations officielles contre les bots. L’export conserve les contrôles de provenance, reste propre au compte et n’ouvre aucun accès à un autre compte. Conserver les publications déjà terminées. Aucun export de masse des anciens checkpoints.
- Afficher le suivi de l’export dans « Publications » et à côté du checkpoint. Une évaluation échouée ou inéligible ne déclenche aucun export. La reprise d’une demande déjà entamée doit éviter les doublons.

**Validation** · Vérifier l’absence des deux actions et la conservation du marqueur « meilleur ». Avec un worker simulé, couvrir l’enchaînement évaluation réussie → export → snapshot affiché, l’échec ou l’inéligibilité, ainsi qu’une interruption et une nouvelle prise en charge sans double snapshot. Vérifier que les publications existantes et le parcours PvBot officiel restent accessibles à leur propriétaire.

## BETA-06 — Écran des checkpoints et suivi des matchs privés

**Périmètre** · La présentation des entraînements et checkpoints, l’état des matchs privés, leurs scripts et styles standalone et les tests de parcours.

- Séparer les résultats, le test privé, l’éligibilité au jeu et la continuation. Placer les hashes, identifiants longs et métriques techniques dans une zone dépliable. Afficher des statuts compréhensibles en français.
- Présenter les victoires, nuls et défaites du point de vue de « ton agent » et expliquer le calcul du score. Donner un libellé visible au champ « Graine du match » et conserver sa valeur par défaut.
- Dès le clic sur « Tester ce checkpoint », donner un retour à côté du bouton. Suivre la demande par son identifiant jusqu’au résultat, afficher une erreur utile et proposer « Voir le replay » au même endroit dès que le match est terminé. La demande reste visible dans « Matchs privés » avec l’intitulé de BETA-02. Ouvrir le lecteur de BETA-03.
- Garder accessibles la continuation depuis le checkpoint et la création d’une branche avec les paramètres du formulaire. Respecter les messages de provenance et la gestion du budget existants.

**Validation** · Simuler un envoi lent, une demande acceptée, un match terminé et un refus. Vérifier que l’état visible correspond au bon checkpoint même avec plusieurs demandes, que le replay est accessible dès la fin et qu’un changement de vue permet de retrouver la demande. Vérifier la lecture des scores ainsi que les actions de continuation et de branche.

## BETA-07 — Recette locale et fermeture du lot

**Périmètre** · Les vérifications et ce fichier de suivi. Toute correction fonctionnelle repasse par son ticket et ses critères.

1. Rejouer dans le navigateur, sur ordinateur avec deux comptes de test isolés, le parcours depuis « Mes agents » jusqu’au match privé et au replay, puis vérifier les onglets, les identités, le retour au bon écran et la déconnexion. Utiliser des replays enregistrés et des résultats de worker simulés pour les cas d’évaluation et d’export.
2. Vérifier les cas d’échec et l’impossibilité pour le deuxième compte d’accéder aux matchs privés du premier. Rejouer le replay doré et vérifier l’accès aux publications et aux confrontations officielles existantes.
3. Exécuter `ruff check src tests`, `ruff format --check src tests`, `mypy --strict src/dinorl_engine/core` et la suite `pytest` prévue par le dépôt. Consigner les résultats, la couverture concernée et les éventuels contrôles restant pour le déploiement.
4. Vérifier que chaque retour des notes apparaît dans un ticket validé et que les comptes rendus BETA-01 à BETA-06 sont renseignés. Cocher BETA-07 et terminer la tâche lorsque les sept tickets sont validés. La validation locale constitue la fin de ce lot.

## Comptes rendus des agents

Ajouter sous ce titre un compte rendu par ticket, avec les fichiers modifiés, le test rouge, les commandes, les résultats, la couverture, les décisions et les risques ou travaux restants.

### BETA-01

- **Fichiers modifiés** · Template principal, feuille de style, script standalone et test d’intégration standalone.
- **Test rouge observé** · La page initiale ne contenait ni navigation principale, ni vues séparées.
- **Commandes et résultats** · 18 tests standalone et bêta réussis. Syntaxe JS valide avec `node --check`. Dans le navigateur, les quatre liens ont répondu à Entrée avec une seule vue visible. Au viewport demandé de 1 440 px, le navigateur a mesuré 1 484 px CSS avec une zone principale de 1 229 px et sans débordement horizontal. Les tests bêta couvrent la déconnexion.
- **Couverture concernée** · Navigation, rendu initial et authentification. Aucun nouveau calcul de couverture à ce stade.
- **Décisions et risques** · La navigation utilise les fragments d’URL. Les confrontations officielles sont dans « Publications » et le formulaire de combat entre bots dans « Combats récents ». Le parcours authentifié en navigateur sera rejoué à la recette finale.

### BETA-02

- **Fichiers modifiés** · Routes standalone, `match_participants.py`, script et style de replay, quatre fichiers de tests de matchs.
- **Test rouge observé** · Le match entre bots ne renvoyait aucune identité dédiée.
- **Commandes et résultats** · 21 tests ciblés réussis, puis test de repli sur ancien replay réussi. Syntaxe JS valide. Les tests de match privé et PvBot contrôlent les permissions avec deux comptes.
- **Couverture concernée** · Match direct, checkpoint, snapshot, deux manches officielles et ancien replay.
- **Décisions et risques** · Les identités sont ajoutées à la réponse web, hors contrat moteur. La mécanique existante conserve le joueur côté A et inverse l’initiative. Les anciens enregistrements incomplets ont un libellé de repli.

### BETA-03

- **Fichiers modifiés** · Template principal, script et style du lecteur, test standalone.
- **Test rouge observé** · Le lecteur ne disposait pas d’une modale et d’une action de fermeture.
- **Commandes et résultats** · 14 tests standalone et rétention réussis. Syntaxe JS valide. Le navigateur a lu le replay doré de 60 événements, dont le hash a été vérifié, avec les commandes de lecture et la vitesse. Les 81 cellules et les dimensions des deux cartes sont restées stables. Échap a fermé le lecteur et rendu le focus au bouton. Un replay purgé a affiché son résumé.
- **Couverture concernée** · Parcours de lecture et rétention, sans mesure de couverture séparée.
- **Décisions et risques** · Modale native avec commandes au-dessus de la grille. La recette finale vérifiera aussi l’ouverture depuis un checkpoint.

### BETA-04

- **Fichiers modifiés** · Route d’évaluation de publication, panneau JS, règles rapides et tests web et de candidature.
- **Test rouge observé** · Le serveur n’exposait ni l’autorisation de demander l’évaluation, ni la cause d’un refus.
- **Commandes et résultats** · 5 tests de publication ciblés réussis et syntaxe JS valide. Les tests écartent un diagnostic isolé, un score inférieur à 90 % et une provenance invalide. Ils acceptent 90 % avec deux diagnostics suffisants.
- **Couverture concernée** · Vérification serveur, autorisation et états de l’évaluation.
- **Décisions et risques** · Le panneau charge l’état à l’ouverture et le rafraîchit pendant l’attente. Aucun changement de seuil ni lancement d’évaluation réelle.

### BETA-05

- **Fichiers modifiés** · Routes standalone, initialisation des demandes, service de publication, interface et tests de publication et de match privé.
- **Test rouge observé** · Une évaluation éligible laissait la file des exports vide.
- **Commandes et résultats** · 20 tests ciblés réussis et syntaxe JS valide. L’export du snapshot a été exécuté avec des scores synthétiques. Le test a repris le même export après interruption et rechargé les poids. Une preuve altérée a été rejetée avant de charger la politique.
- **Couverture concernée** · File, export, reprise, confidentialité, marqueur du meilleur checkpoint et PvBot.
- **Décisions et risques** · Le résultat éligible et la demande d’export sont enregistrés dans la même transaction. L’ancienne table d’épingles reste intacte dans les bases existantes. Les évaluations historiques terminées ne sont pas exportées en masse.

### BETA-06

- **Fichiers modifiés** · Route de liste des entraînements, script et style standalone, test d’intégration de visibilité des entraînements.
- **Test rouge observé** · La liste des entraînements ne donnait pas le nom de l’agent. Le navigateur a ensuite vérifié les états en direct avec un worker simulé.
- **Commandes et résultats** · 28 tests ciblés réussis et syntaxe JS valide. Sur une base isolée, le navigateur a affiché l’envoi retardé, le replay sur le checkpoint exact dès la fin, puis un échec sur un second checkpoint. Le bon intitulé reste accessible dans « Matchs privés ». Les résultats, le libellé de la graine et les deux actions de reprise sont visibles.
- **Couverture concernée** · Match privé, résultats des diagnostics, reprise, budget et confidentialité.
- **Décisions et risques** · Le suivi interroge le serveur par identifiant. Le navigateur local a utilisé des résultats simulés pour les matchs et l’entraînement.

### BETA-07

- **Fichiers modifiés** · Cette fiche de suivi.
- **Test rouge observé** · Sans objet pour le ticket de recette. Les tests rouges des changements figurent dans les comptes rendus précédents.
- **Commandes et résultats** · `ruff check src tests`, `ruff format --check src tests`, `mypy --strict src/dinorl_engine/core` et `node --check src/dinorl_engine/standalone/static/replay.js` réussis. La suite locale du guide `VERIFICATION-LOCALE-BETA.md`, avec `--cov=dinorl_engine.core --cov-report=term`, donne 895 tests réussis, 3 ignorés et 1 désélectionné.
- **Recette navigateur** · Sur deux comptes isolés, Alice a lancé un match privé depuis un checkpoint, ouvert le replay depuis le checkpoint et retrouvé le match identifié dans la liste. Une demande simulée en échec a affiché son état. Une continuation et une branche ont été soumises. L’évaluation réussie a déclenché l’export, puis les deux replays de la confrontation officielle étaient lisibles. Bob n’a vu ni le match ni la publication d’Alice. La déconnexion et les contrôles du replay doré ont été vérifiés.
- **Couverture concernée** · 99 % pour le noyau. Les retours 1 à 6 et les comptes rendus BETA-01 à BETA-06 sont tous renseignés.
- **Décisions et risques** · La recette a utilisé des résultats simulés pour l’entraînement, les matchs privés et le PvBot. Les tests PPO réels, la campagne et le déploiement restent hors de ce lot. L’instance de test à `http://127.0.0.1:5000/` utilise une base locale séparée et un worker prêt à traiter les demandes du joueur.
