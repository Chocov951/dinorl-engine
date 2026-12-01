"""The player settings API has a closed, versioned JSON contract."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator


def test_player_settings_schema_and_fixture() -> None:
    root = Path(__file__).parents[3]
    schema = json.loads((root / "schemas/rl/player-training-settings-v1.schema.json").read_text())
    fixture = json.loads(
        (root / "fixtures/rl/contracts/player-training-settings-v1.valid.json").read_text()
    )
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert validator.is_valid(fixture)
    assert not validator.is_valid({**fixture, "device": "cuda"})
    assert not validator.is_valid({**fixture, "ppo": {**fixture["ppo"], "gamma": 1.1}})
