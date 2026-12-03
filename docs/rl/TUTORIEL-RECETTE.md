# Recette du tutoriel de Duel de raptors

## Contrôles communs

```powershell
node --check src/dinorl_engine/standalone/static/login.js
node --check src/dinorl_engine/standalone/static/replay.js
node --check src/dinorl_engine/standalone/static/tutorial.js
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
.\.venv\Scripts\mypy.exe --strict src/dinorl_engine/core
.\.venv\Scripts\python.exe -m pytest -q --cov=dinorl_engine.core --cov-report=term
```

Les contrôles ont réussi. La suite compte 973 tests réussis et 3 ignorés.
La couverture en branches de `core` est de 98 %. Les contrôles du parcours
JavaScript ci-dessous ont été réalisés dans le navigateur, sur des bases bêta
isolées, sans lancer de match ni d’entraînement.

## TUTO-01 — Invitation et onglet

- **Fichiers modifiés** · `index.html`, `login.js`, `replay.js`,
  `tutorial.js`, `test_standalone_tutorial.py`.
- **Test rouge observé** · Le test d’intégration échouait sur l’absence de l’onglet.
- **Commandes exécutées** · `pytest -q tests/integration/test_standalone_tutorial.py`
  et contrôles communs.
- **Résultats** · Deux tests d’intégration réussis. Dans le navigateur, le compte
  vide voit l’invitation après connexion. Passer, actualiser et se reconnecter
  respecte la règle prévue. Aucune invitation avec un agent ou lors d’une
  erreur de chargement de la liste.
- **Couverture concernée** · Entrée du tutoriel et disponibilité du parcours.
- **Décisions ou hypothèses** · Le marqueur de connexion est consommé par la page.
- **Risques ou travail restant** · Déploiement sur le serveur bêta.

## TUTO-02 — Voile, bulle et contrôles

- **Fichiers modifiés** · `index.html`, `tutorial.js`, `style.css`.
- **Test rouge observé** · Le test d’intégration du lot couvrait l’absence du
  composant. Le comportement interactif a été contrôlé en recette.
- **Commandes exécutées** · Contrôles communs et recette navigateur.
- **Résultats** · Zone ciblée et bulle contrôlées dans la page et dans l’éditeur.
  Tab reste dans les contrôles autorisés. Échap ferme la visite et sa fenêtre
  éventuelle. Les contrôles habituels redeviennent utilisables.
- **Couverture concernée** · Ciblage, interactions et focus.
- **Décisions ou hypothèses** · La recette visuelle vise le navigateur de bureau.
- **Risques ou travail restant** · Affichage mobile hors recette.

## TUTO-03 — Création et réglages par défaut

- **Fichiers modifiés** · `index.html`, `replay.js`, `tutorial.js`.
- **Test rouge observé** · Validation de ce comportement en recette navigateur.
- **Commandes exécutées** · Contrôles communs et recette navigateur.
- **Résultats** · Un nom invalide est signalé sans avancer. Le nom corrigé crée
  l’agent et les neuf explications s’enchaînent. Une relance avec un agent
  existant crée et sélectionne un autre agent. Une réponse HTTP 503 au
  chargement des checkpoints se corrige via « Réessayer » sans créer de doublon.
- **Couverture concernée** · Création, sélection et présentation des réglages.
- **Décisions ou hypothèses** · Le starter et le pool officiel viennent du
  formulaire d’entraînement existant.
- **Risques ou travail restant** · Aucun spécifique au ticket.

## TUTO-04 — Récompense et suivi

- **Fichiers modifiés** · `index.html`, `replay.js`, `tutorial.js`, `style.css`.
- **Test rouge observé** · Validation de ce comportement en recette navigateur.
- **Commandes exécutées** · Contrôles communs et recette navigateur avec une
  réponse HTTP 503 injectée à la génération, puis à l’application.
- **Résultats** · Les valeurs proposées restent verrouillées. Après chaque panne,
  le joueur peut réessayer et poursuivre. L’application du programme réussit.
  Les paramètres avancés restent repliés et le lancement est verrouillé.
- **Couverture concernée** · Fenêtres de récompense, erreurs et suivi.
- **Décisions ou hypothèses** · Les requêtes de génération et de validation
  empruntent les mêmes routes que l’interface habituelle.
- **Risques ou travail restant** · Aucun spécifique au ticket.

## TUTO-05 — Navigation et fin

- **Fichiers modifiés** · `tutorial.js`, `replay.js`.
- **Test rouge observé** · Validation de ce comportement en recette navigateur.
- **Commandes exécutées** · Contrôles communs et recette navigateur.
- **Résultats** · Le lien Bots d’entraînement ouvre la vue. Les onglets restants
  sont expliqués successivement. Terminer sélectionne Mes agents avec le nouvel
  agent, le starter, le pool officiel et le programme appliqué.
- **Couverture concernée** · Navigation guidée et restitution du formulaire.
- **Décisions ou hypothèses** · Une sortie anticipée conserve l’agent déjà créé.
- **Risques ou travail restant** · Aucun spécifique au ticket.

## TUTO-06 — Recette complète

- **Fichiers modifiés** · `TUTORIEL-RECETTE.md`.
- **Test rouge observé** · Voir TUTO-01 pour le test d’intégration initial.
- **Commandes exécutées** · Contrôles communs et recette sur plusieurs comptes de test.
- **Résultats** · Parcours complet vérifié. Passage, relance, reprise après erreur,
  sortie par Échap et retour à l’édition de récompense ordinaire vérifiés.
- **Couverture concernée** · Parcours de bout en bout et non-régression locale.
- **Décisions ou hypothèses** · Comptes et bases de test isolés.
- **Risques ou travail restant** · Vérification sur le serveur après déploiement.
