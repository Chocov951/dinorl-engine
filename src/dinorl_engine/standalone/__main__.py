import argparse
from pathlib import Path

from dinorl_engine.standalone import create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local DinoRL standalone application")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--timezone", default="UTC")
    parser.add_argument("--training-config", type=Path)
    parser.add_argument("--training-scheduler", type=Path)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    create_app(
        database=args.database,
        timezone=args.timezone,
        training_config=args.training_config,
        training_scheduler=args.training_scheduler,
        training_root=args.training_root,
    ).run(host="127.0.0.1", port=args.port, debug=False)
