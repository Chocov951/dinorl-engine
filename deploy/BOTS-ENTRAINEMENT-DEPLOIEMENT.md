# Déployer les bots d’entraînement

Applique en complément la procédure de [mise à jour Ubuntu](INSTALLATION-UBUNTU-BETA.md).
Prépare une copie isolée de la bêta avant de modifier le serveur ouvert aux joueurs.

## Préparer la migration sur l’ancien serveur

Annonce une pause des soumissions et laisse le worker tourner jusqu’à la fin des
entraînements, évaluations et publications en cours. Vérifie que le budget n’est
plus réservé et que les unités déjà enregistrées sont réconciliées. Attends que
la commande affiche zéro pour chaque ligne avant la coupure.

```bash
sudo -u dinorl /opt/dinorl/.venv/bin/python - <<'PY'
import sqlite3
with sqlite3.connect("file:/var/lib/dinorl/web.sqlite3?mode=ro", uri=True) as db:
    checks = [
        ("Entraînements actifs", "player_training_requests", "settled_units IS NULL"),
        ("Matchs en attente", "jobs", "status='pending'"),
        ("Évaluations de publication", "player_publication_evaluations", "status='pending'"),
        ("Exports en attente", "player_snapshot_requests", "status='pending'"),
    ]
    counts = []
    for label, table, condition in checks:
        count = db.execute(f"SELECT COUNT(*) FROM {table} WHERE {condition}").fetchone()[0]
        counts.append(count)
        print(f"{label} : {count}")
    if any(counts):
        raise SystemExit(1)
PY
```

Capture les deux formats de provenance depuis l’ancienne installation, avant de
la déplacer. Le fichier est une référence de confiance administrée par root.
Il doit rester lisible par `dinorl`.

```bash
(
  set -e
  set -o pipefail
  cd /opt/dinorl
  sudo -u dinorl /opt/dinorl/.venv/bin/python - <<'PY' | sudo tee /etc/dinorl/previous-player-runtime.json >/dev/null
import json
from dinorl_engine.rl.training.provenance import capture_runtime_provenance

print(json.dumps([capture_runtime_provenance(legacy_v1=True), capture_runtime_provenance()]))
PY
  sudo chmod 0644 /etc/dinorl/previous-player-runtime.json
  sudo chown root:root /etc/dinorl/previous-player-runtime.json
  sudo /opt/dinorl/.venv/bin/python -m json.tool /etc/dinorl/previous-player-runtime.json >/dev/null
)
```

Arrête les services et effectue la sauvegarde coordonnée de la procédure
Ubuntu. Conserve les bases, les runs, la référence de provenance, le code et
l’environnement précédents. Sur la **copie isolée**, utilise les mêmes versions
de Python et des paquets qui ont produit les checkpoints. Avant le démarrage du
nouveau code, ajoute cette ligne une seule fois à son fichier d’environnement
commun au web et au worker.

```dotenv
DINORL_PREVIOUS_RUNTIME=/etc/dinorl/previous-player-runtime.json
```

Garde la référence avec les sauvegardes. Une ancienne unité doit avoir un
checkpoint complet et son empreinte, une provenance enregistrée et une copie de
cette provenance dans son état. Un écart de contenu dans le noyau, la politique, la carte,
Python ou les paquets bloque la reprise depuis cette ancienne installation.
Les checkpoints dont la provenance a disparu restent consultables.

## Recette sur la copie

1. Redémarre le web sur les copies des bases, sans exposition publique. Vérifie
   `PRAGMA integrity_check` sur les deux bases avant et après le premier
   démarrage. Contrôle les agents, les quotas et un replay issu de la sauvegarde.
2. Crée un bot et lance un essai depuis le premier compte. Vérifie la version
   dans le replay, le compteur de replis et l’isolation depuis un second compte.
3. Crée un pool mixte. Soumets deux unités sur un agent de test, puis modifie le
   bot avant d’activer le worker. Vérifie dans les paramètres que les deux
   unités utilisent la version figée à la soumission.
4. Après le premier checkpoint validé, arrête puis relance le worker. Vérifie la
   deuxième unité, les compteurs d’adversaires et de replis, et la facturation
   d’une seule unité par checkpoint produit.
5. Soumets une branche de test depuis un vrai checkpoint antérieur à la mise à
   jour. Vérifie le chargement des poids et le démarrage d’une nouvelle partie,
   avec un optimiseur neuf. Si la provenance manque ou ne correspond pas à la
   référence, vérifie le refus explicite. Contrôle aussi une reprise récente
   avec un pool identique et une autre avec un pool modifié.
6. Teste le retour arrière sur la même copie. Arrête les deux services et
   restaure ensemble le code, l’environnement précédent, les deux bases et le
   dossier des runs de la sauvegarde. Révoque les sessions restaurées avec
   `python -m dinorl_engine.standalone.restore_sessions` sur la base de la
   copie. Vérifie la reconnexion, l’ancien replay et les soldes.

Passe au serveur des joueurs après validation de cette recette. En cas de retour
arrière, restaure l’ensemble de la sauvegarde coordonnée pour revenir au même
état du registre, des comptes et des checkpoints.
