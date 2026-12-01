# Retours utilisateurs de la bêta V1

## 1. Clarifier l’écran des checkpoints d’entraînement

**Priorité haute · À traiter**

La section des checkpoints est difficile à comprendre. Les identifiants longs, les résultats et les boutons de test, de publication et de reprise se côtoient sans hiérarchie. Dans les évaluations, le point de vue des victoires et des défaites est ambigu. Le nombre `20` près de l’adversaire n’a pas de libellé visible et le clic sur « Tester ce checkpoint » semble ne rien faire.

- Séparer les résultats, le test privé, l’éligibilité au jeu contre d’autres joueurs et la reprise de l’entraînement. Placer les identifiants et les détails techniques dans une zone dépliable.
- Préciser que le score et les victoires, nuls et défaites sont ceux de l’agent du joueur. Donner un libellé visible à la graine du match.
- Afficher dès le clic, à côté du bouton, l’état du test privé ou l’erreur. Donner accès au replay depuis le checkpoint dès que le match est terminé.

## 2. Répartir l’interface dans une barre latérale

**Priorité haute · À traiter**

- Afficher le titre « Duel de raptors » en haut de la barre latérale.
- Au milieu, afficher une liste verticale de quatre onglets, dans cet ordre : « Mes agents », « Publications », « Matchs privés », « Combats récents ».
- En bas de la barre, afficher le nom de l’utilisateur connecté et le bouton « Déconnexion ».
- Donner à chaque onglet sa propre vue. La zone principale affiche uniquement le contenu de l’onglet sélectionné, et la barre latérale reste disponible pour passer d’une vue à l’autre.

## 3. Ouvrir les replays dans une vue dédiée

**Priorité haute · À traiter**

- À partir de « Voir le replay », ouvrir le lecteur dans une fenêtre modale ou sur une page dédiée. Les deux options conviennent.
- Prévoir une action claire pour fermer le lecteur ou revenir à la liste d’où le replay a été ouvert.

## 4. Utiliser davantage la largeur de l’écran sur ordinateur

**Priorité haute · À traiter**

- Élargir la zone principale, aujourd’hui concentrée sur environ le tiers central de l’écran. Avec la barre latérale, utiliser la largeur restante pour les listes, les formulaires et les détails.
- Concevoir cette évolution en priorité pour les écrans d’ordinateur. L’adaptation aux autres tailles d’écran est secondaire pour cette bêta. L’optimisation mobile peut attendre.

## 5. Identifier les agents et leurs joueurs dans les matchs et les replays

**Priorité haute · À traiter**

- Dans la liste des matchs privés, afficher le nom de l’agent auquel appartient le checkpoint, puis son unité et son adversaire. Exemple d’intitulé **Agent 1 · unité 1 · VS · aggressive-v1**. Le statut et le bouton « Voir le replay » viennent ensuite.
- Dans le replay, afficher sous « Raptor A » et « Raptor B » le nom du participant qui occupe réellement ce côté. Pour un checkpoint, afficher par exemple **Agent 1 · unité 1**. Pour un bot, afficher son nom, par exemple **aggressive-v1**.
- Lorsqu’un participant est l’agent d’un joueur, inclure le nom du joueur dans la carte du raptor correspondant. Pour un match entre deux joueurs, chaque carte identifie ainsi son joueur, son agent et l’unité utilisée si elle est disponible.

## 6. Simplifier les actions et expliquer l’accès au jeu contre d’autres joueurs

**Priorité haute · À traiter**

- Supprimer complètement l’action « Épingler » et l’action manuelle « Publier ce checkpoint ».
- Afficher « Demander l’évaluation » uniquement lorsque les conditions de demande sont remplies. En particulier, masquer le bouton tant que le checkpoint obtient moins de 90 % contre `random-legal-v1`.
- Dans les règles, expliquer que publier un agent signifie pouvoir l’utiliser contre d’autres joueurs. Pour y accéder, il faut qu’un de ses checkpoints atteigne le seuil de 90 % contre `random-legal-v1` et remplisse les autres critères d’éligibilité.
