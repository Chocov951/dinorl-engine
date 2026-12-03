"""Grant additional training units from the server shell."""

import argparse
import sqlite3
from pathlib import Path

from dinorl_engine.standalone.training_requests import RequestConflict, TrainingRequests


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Accorder des unités d’entraînement pour aujourd’hui"
    )
    parser.add_argument("--database", type=Path, required=True, help="Base web existante")
    parser.add_argument("--username", required=True, help="Identifiant du joueur")
    parser.add_argument("--units", required=True, type=int, help="Nombre d’unités à ajouter")
    args = parser.parse_args()
    if args.units <= 0:
        parser.error("--units doit être strictement positif.")

    try:
        with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
            initialized = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='player_training_settings'"
            ).fetchone()
            if initialized is None:
                raise RequestConflict("Le registre d’entraînement n’est pas initialisé.")
            row = db.execute(
                "SELECT value FROM player_training_settings WHERE key='timezone'"
            ).fetchone()
        if row is None:
            raise RequestConflict("Le fuseau du budget n’est pas configuré.")
        requests = TrainingRequests(args.database, timezone=row[0])
        day, limit = requests.grant_units(owner=args.username, units=args.units)
    except (OSError, sqlite3.Error, ValueError, RequestConflict) as error:
        parser.exit(1, f"Bonus indisponible : {error}\n")
    print(f"{args.username} · {day} ({requests.timezone}) · +{args.units} unités · quota {limit}")


if __name__ == "__main__":
    main()
