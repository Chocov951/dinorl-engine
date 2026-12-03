# Duel de raptors — Règles du jeu

Version actuelle des règles **1.1.0**. Cette version fixe le coût de **Se nourrir** à 1 point d’endurance. Les parties enregistrées sous les règles 1.0.0 conservent leur coût historique de 2.

## 1. Principe du jeu

Deux raptors s'affrontent dans une arène quadrillée. Chaque joueur contrôle un seul raptor.

Un joueur remporte immédiatement la partie dès qu'il remplit l'une des deux conditions suivantes :

- mettre le raptor adverse K.-O. en réduisant ses points de vie à 0 ;
- obtenir 3 points de carcasse.

Les points de carcasse ne renforcent pas le raptor. Ils constituent uniquement une seconde condition de victoire.

Si aucun joueur ne gagne avant la fin de la trentième manche, la partie se termine par un match nul.

## 2. L'arène

L'arène est une grille composée de cases. Les raptors se déplacent uniquement entre deux cases orthogonalement adjacentes : vers le nord, le sud, l'est ou l'ouest. Les déplacements en diagonale sont interdits.

Chaque arène officielle respecte les principes suivants :

- les deux positions de départ sont symétriques ;
- les deux carcasses latérales sont disposées symétriquement et à la même distance de déplacement des deux positions de départ ;
- la carcasse permanente est placée au centre et à la même distance de déplacement des deux positions de départ ;
- aucun joueur ne bénéficie d'un accès initial plus court à une carcasse ou à une position déterminante.

### 2.1 Cases libres

Une case libre peut être traversée ou occupée normalement.

Les deux raptors ne peuvent jamais occuper la même case. Un raptor ne peut ni traverser la case occupée par son adversaire, ni s'y déplacer.

### 2.2 Murs et obstacles

Les murs et obstacles sont infranchissables. Il est impossible de les traverser ou de terminer un déplacement sur leur case.

Les limites extérieures de l'arène sont considérées comme des murs pour la résolution d'une bousculade.

### 2.3 Boue

Entrer sur une case de boue coûte normalement 1 point de déplacement. En sortir coûte 2 points de déplacement.

Un raptor qui ne possède plus que 1 point de déplacement ne peut donc pas quitter une case de boue pendant ce tour.

Lorsqu'un raptor poussé atteint une case de boue, sa poussée s'arrête immédiatement sur cette case, même s'il devait encore être repoussé d'une case.

Si la cible se trouve déjà dans la boue au début d'une bousculade, elle peut en être poussée normalement : le surcoût de sortie de la boue ne s'applique qu'aux déplacements volontaires.

### 2.4 Carcasses

L'arène contient exactement trois carcasses :

- deux carcasses latérales consommables ;
- une carcasse centrale permanente.

Une carcasse n'empêche ni le déplacement ni la bousculade. Un raptor peut occuper sa case, mais il doit employer l'action **Se nourrir** pour tenter d'obtenir son point.

## 3. Caractéristiques des raptors

Au début d'une partie, chaque raptor possède :

| Caractéristique | Valeur |
| --- | ---: |
| Points de vie | 6 |
| Endurance actuelle | 5 |
| Endurance maximale | 5 |
| Points de déplacement par tour | 3 |
| Points de carcasse | 0 |

### 3.1 Points de vie

Les points de vie diminuent lorsqu'un raptor subit une morsure ou une collision contre un mur à la suite d'une bousculade.

Les points de vie ne peuvent pas dépasser 6 et ne sont jamais récupérés pendant une partie.

Dès que les points de vie d'un raptor atteignent 0, ce raptor est K.-O. et son adversaire remporte immédiatement la partie. Aucune consommation en attente n'est alors résolue.

### 3.2 Endurance

L'endurance sert à payer les actions principales. Elle n'est pas dépensée par les déplacements ordinaires.

Une action est interdite si le raptor ne possède pas suffisamment d'endurance pour en payer le coût. L'endurance ne peut jamais devenir négative et n'est pas automatiquement récupérée entre les tours.

Seule l'action **Se reposer** permet de récupérer de l'endurance.

### 3.3 Points de déplacement

Au début de chacun de ses tours, le raptor reçoit 3 points de déplacement, quels que soient les points non utilisés au tour précédent. Les points non dépensés sont perdus à la fin du tour et ne peuvent pas être conservés.

Les points de déplacement servent à se déplacer, à mordre et à bousculer. Ils sont indépendants de l'endurance.

## 4. Déroulement d'une partie

### 4.1 Détermination du premier joueur

Au début de la partie, le premier joueur est tiré au sort. Les joueurs conservent ensuite le même ordre pendant toute la partie et jouent alternativement.

Pour une confrontation officielle disputée en plusieurs parties, les positions de départ et l'initiative sont inversées entre les parties afin que chaque concurrent joue dans les deux configurations.

### 4.2 Tour et manche

Un **tour** correspond à l'ensemble des actions effectuées par un seul joueur avant que la main passe à son adversaire.

Une **manche** comprend exactement :

1. le tour du premier joueur ;
2. le tour du second joueur.

Une partie est limitée à 30 manches, soit au maximum 60 tours individuels.

### 4.3 Début du tour

Au début du tour du joueur actif, les événements sont résolus dans cet ordre :

1. résolution de son éventuelle consommation en attente ;
2. attribution éventuelle d'un point de carcasse ;
3. vérification immédiate de la victoire à 3 points de carcasse ;
4. résolution de son éventuel repos en attente et restauration de son endurance ;
5. réactivation éventuelle de la carcasse centrale ;
6. remise de ses points de déplacement à 3 ;
7. ouverture de son tour d'action.

Si une victoire est constatée pendant cette séquence, la partie prend fin avant toute nouvelle action.

### 4.4 Pendant le tour

Le joueur actif choisit ses actions une par une et observe leur résultat après chacune d'elles.

Il peut librement alterner ses déplacements et son unique action principale, sous réserve de leurs conditions respectives. Il peut notamment :

- se déplacer, mordre, puis utiliser ses points de déplacement restants ;
- bousculer, puis se repositionner ;
- se déplacer plusieurs fois avant d'effectuer son action principale ;
- ne réaliser aucune action principale ;
- terminer volontairement son tour à tout moment.

### 4.5 Action principale

Les actions suivantes sont des actions principales :

- **Mordre** ;
- **Bousculer** ;
- **Se nourrir** ;
- **Se reposer**.

Chaque raptor ne peut effectuer qu'une seule action principale pendant son tour. Une fois celle-ci utilisée, toutes les autres actions principales deviennent indisponibles jusqu'à son prochain tour.

Les déplacements ordinaires et l'action **Fin du tour** ne sont pas des actions principales.

### 4.6 Fin du tour

Le tour prend fin dans l'une des situations suivantes :

- le joueur choisit **Fin du tour** ;
- le joueur choisit **Se nourrir** ;
- le joueur choisit **Se reposer** ;
- le joueur ne possède plus de point de déplacement et ne peut ou ne souhaite plus agir ;
- la partie se termine par une victoire.

**Mordre** et **Bousculer** ne terminent pas automatiquement le tour. Le joueur peut encore employer ses points de déplacement restants, mais il ne peut plus effectuer d'autre action principale.

## 5. Actions disponibles

### 5.1 Se déplacer

Un déplacement normal vers une case orthogonalement adjacente coûte 1 point de déplacement.

Le déplacement est interdit si :

- la destination est un mur ou un obstacle ;
- la destination est occupée par l'autre raptor ;
- le raptor ne possède pas assez de points de déplacement ;
- le raptor tente de sortir d'une case de boue sans disposer des 2 points nécessaires.

Un déplacement n'utilise pas l'action principale du tour et ne coûte aucune endurance.

### 5.2 Mordre

**Coût :** 1 point de déplacement et 2 points d'endurance.

**Condition :** l'adversaire doit se trouver sur une case orthogonalement adjacente.

La morsure inflige immédiatement 2 dégâts à la cible. Si ses points de vie atteignent 0, elle est K.-O. et la partie se termine immédiatement.

Une morsure réussie interrompt toute consommation que la cible avait commencée à son tour précédent.

Mordre utilise l'unique action principale du tour, mais ne termine pas le tour.

### 5.3 Bousculer

**Coût :** 1 point de déplacement et 1 point d'endurance.

**Condition :** l'adversaire doit se trouver sur une case orthogonalement adjacente.

La cible est repoussée de deux cases en ligne droite, dans la direction allant de l'attaquant vers la cible. La bousculade n'inflige normalement aucun dégât.

La poussée est résolue case par case :

1. si la prochaine case est libre, la cible y est déplacée ;
2. si la cible atteint une case de boue, la poussée prend fin sur cette case ;
3. sinon, la deuxième case de poussée est résolue de la même manière ;
4. si un mur, un obstacle ou la limite de l'arène bloque une étape, la cible s'arrête sur la dernière case valide et subit 1 dégât de collision.

Une même bousculade ne peut jamais infliger plus de 1 dégât de collision, quel que soit le nombre de cases de poussée empêchées.

Si la première case de poussée est bloquée, la cible reste sur place et subit 1 dégât. Si seule la seconde case est bloquée, elle est repoussée d'une case puis subit 1 dégât.

Une bousculade interrompt toujours une consommation en attente, y compris lorsque la cible ne peut pas être déplacée parce qu'elle est bloquée contre un mur.

Si le dégât de collision réduit la cible à 0 point de vie, elle est K.-O. et la partie prend fin immédiatement.

Bousculer utilise l'unique action principale du tour, mais ne termine pas le tour.

### 5.4 Se nourrir

**Coût :** 1 point d'endurance et 0 PM.

**Condition :** le raptor doit se trouver sur une carcasse latérale encore disponible ou sur la carcasse centrale active.

Se nourrir utilise l'unique action principale et termine immédiatement le tour. Tous les points de déplacement restants sont perdus.

Le point de carcasse n'est pas obtenu immédiatement. La consommation reste en attente pendant le tour complet de l'adversaire suivant.

Pendant cette fenêtre, l'adversaire peut l'interrompre de deux manières :

- en mordant le raptor qui se nourrit ;
- en le bousculant.

Si la consommation est interrompue :

- aucun point de carcasse n'est attribué ;
- le point d'endurance dépensé reste perdu ;
- la carcasse latérale reste disponible ou la carcasse centrale redevient immédiatement active.

Si la consommation n'est pas interrompue, elle réussit au début du prochain tour du raptor :

- il reçoit 1 point de carcasse ;
- une carcasse latérale est retirée définitivement de l'arène ;
- la carcasse centrale entre en recharge.

Le raptor n'a pas besoin de rester sur la case de la carcasse jusqu'à la résolution : l'adversaire ne peut le déplacer que par une bousculade, laquelle interrompt déjà automatiquement la consommation.

### 5.5 Se reposer

**Coût :** aucun point de déplacement et aucune endurance.

**Condition :** le raptor ne doit avoir effectué aucun déplacement volontaire pendant son tour et doit encore disposer de son action principale.

Se reposer utilise l'unique action principale et termine immédiatement le tour. Le repos ne restaure pas l'endurance immédiatement : au début du prochain tour du raptor, son endurance est remise à son maximum de 5.

Le repos n'est pas interrompu par une morsure, une bousculade ou un déplacement forcé subi pendant le tour adverse. Sa contrepartie est l'abandon complet du tour au cours duquel il est déclaré.

### 5.6 Fin du tour

Le joueur peut mettre fin volontairement à son tour à tout moment, même s'il possède encore des points de déplacement ou n'a pas utilisé son action principale.

Finir volontairement son tour ne coûte aucune ressource.

## 6. Règles des carcasses

### 6.1 Carcasses latérales

Chaque carcasse latérale ne peut rapporter qu'un seul point pendant toute la partie.

Elle reste présente pendant une tentative de consommation et ne disparaît qu'au moment où le point est attribué. Une tentative interrompue ne la dégrade pas et ne la réserve pas pour un joueur.

Une fois consommée avec succès, elle est retirée définitivement de l'arène.

### 6.2 Carcasse centrale

La carcasse centrale peut rapporter plusieurs points au cours d'une même partie, mais elle doit se recharger après chaque consommation réussie.

Elle possède trois états :

- **active** : un raptor présent sur sa case peut choisir **Se nourrir** ;
- **consommation en attente** : un raptor tente d'en obtenir le point et l'adversaire dispose de son tour d'interruption ;
- **en recharge** : aucune nouvelle consommation ne peut être commencée.

Lorsqu'une consommation centrale réussit :

1. le point est attribué au début du tour du consommateur ;
2. la carcasse demeure inactive pendant ce tour ;
3. elle demeure inactive pendant le tour adverse suivant ;
4. elle se réactive au début du prochain tour du joueur qui l'avait consommée.

La recharge dure ainsi une manche complète. Les raptors peuvent continuer à traverser ou occuper la case centrale pendant la recharge, mais ils ne peuvent pas s'y nourrir.

Si la tentative est interrompue, la carcasse centrale ne commence pas sa recharge et redevient immédiatement active.

### 6.3 Exemple de consommation centrale

1. A termine son tour en choisissant **Se nourrir** sur la carcasse centrale.
2. B joue et ne parvient pas à mordre ou bousculer A.
3. Au début du tour suivant de A, A reçoit 1 point et la carcasse entre en recharge.
4. A joue pendant que la carcasse est inactive.
5. B joue pendant que la carcasse est toujours inactive.
6. Au début du tour suivant de A, la carcasse centrale redevient active.

## 7. Victoire et fin de partie

### 7.1 Victoire par K.-O.

Un joueur gagne immédiatement lorsque les points de vie du raptor adverse atteignent 0 à la suite :

- d'une morsure ;
- d'une collision provoquée par une bousculade.

La partie s'arrête dès le K.-O. Aucun événement différé, point de carcasse ou repos en attente n'est ensuite résolu.

### 7.2 Victoire par carcasses

Un joueur gagne immédiatement lorsque son troisième point de carcasse lui est attribué au début de son tour.

La vérification a lieu avant la récupération du repos, la remise des points de déplacement et toute nouvelle action.

### 7.3 Limite de durée et match nul

La partie prend fin après 30 manches complètes si aucun joueur n'a gagné par K.-O. ou par obtention de 3 points de carcasse.

Les consommations ou repos encore en attente à la fin de la trentième manche ne sont pas résolus. La partie est déclarée nulle, indépendamment :

- des points de vie restants ;
- de l'endurance restante ;
- du nombre de points de carcasse déjà obtenus ;
- de la position des raptors.

Il n'existe aucun départage aux points de vie ou aux points de carcasse.

## 8. Récapitulatif des actions

| Action | Coût en PM | Coût en endurance | Conditions principales | Effet | Termine le tour |
| --- | ---: | ---: | --- | --- | ---: |
| Déplacement | 1 | 0 | Case adjacente libre | Avance d'une case | Non |
| Sortie de boue | 2 | 0 | Case adjacente libre | Quitte la boue | Non |
| Mordre | 1 | 2 | Adversaire adjacent, action principale disponible | 2 dégâts et interruption d'une consommation | Non |
| Bousculer | 1 | 1 | Adversaire adjacent, action principale disponible | Repousse de 2 cases ; collision éventuelle de 1 dégât | Non |
| Se nourrir | 0 | 1 | Sur une carcasse disponible, action principale disponible | Prépare l'obtention différée de 1 point | Oui |
| Se reposer | 0 | 0 | Aucun déplacement volontaire pendant le tour, action principale disponible | Endurance maximale au début du prochain tour | Oui |
| Fin du tour | 0 | 0 | Toujours disponible | Passe la main | Oui |

## 9. Principes essentiels

- Les tours sont séquentiels : un seul raptor agit à la fois.
- Chaque raptor reçoit 3 points de déplacement par tour.
- Chaque raptor ne peut utiliser qu'une action principale par tour.
- Mordre inflige 2 dégâts pour 1 point de déplacement et 2 points d'endurance.
- Bousculer contrôle la position sans infliger normalement de dégâts.
- Se nourrir expose le raptor à un tour complet d'interruption.
- Les carcasses donnent des points de victoire, jamais des bonus de caractéristiques.
- Une partie se gagne par K.-O. ou avec 3 points de carcasse.
- Une partie qui atteint 30 manches sans vainqueur est nulle.
