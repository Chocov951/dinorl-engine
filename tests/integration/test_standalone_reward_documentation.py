import re
from html import unescape
from pathlib import Path

from dinorl_engine.rl.rewards.dsl import _BUILTINS, _CONSTANT_TYPES, _FIELDS
from dinorl_engine.rl.rewards.reference import REFERENCE_REWARD_SOURCE
from dinorl_engine.rl.rewards.runtime import compile_reward
from dinorl_engine.standalone import create_app


def test_documentation_includes_complete_game_rules(tmp_path: Path) -> None:
    client = create_app(database=tmp_path / "web.sqlite3").test_client()
    _, documentation = client.get("/").text.split('id="view-documentation"', 1)
    rules = documentation.split("<summary>Langage de récompense</summary>", 1)[0]
    assert '<details id="regles-du-jeu"' in rules
    for topic in (
        "Coût en PM",
        "Se nourrir et interrompre une consommation",
        "Recharge de la carcasse centrale",
        "Se reposer",
        "30 manches",
        "0 PM",
    ):
        assert topic in rules


def test_documentation_includes_the_public_reward_catalog(tmp_path: Path) -> None:
    page = (
        create_app(database=tmp_path / "web.sqlite3").test_client().get("/").get_data(as_text=True)
    )
    assert 'href="#documentation"' in page
    _, documentation = page.split('id="view-documentation"', 1)
    documentation = documentation.split("</section>", 1)[0]
    assert "<summary>Langage de récompense</summary>" in documentation
    for builtin in _BUILTINS:
        assert f"<code>{builtin}(" in documentation
    for constant in _CONSTANT_TYPES:
        assert f"<code>{constant}</code>" in documentation
    for path in _FIELDS:
        display = ".".join(path[1:] if path[0] in {"before", "after"} else path)
        assert f"<code>{display}</code>" in documentation
    examples = re.findall(r"<pre><code data-reward-example>(.*?)</code></pre>", documentation, re.S)
    assert len(examples) >= 2
    for example in examples:
        compile_reward(unescape(example))


def test_reward_editor_validates_syntax_and_types_before_apply(tmp_path: Path) -> None:
    client = create_app(
        database=tmp_path / "web.sqlite3",
        training_config=Path("configs/rl/s6.yaml"),
        training_scheduler=tmp_path / "scheduler.sqlite3",
    ).test_client()
    page = client.get("/").text
    assert 'id="verify-reward-code"' in page
    assert "Vérifier un programme dans l’éditeur" in page
    valid = client.post("/api/reward/validate", json={"source": REFERENCE_REWARD_SOURCE})
    assert valid.status_code == 200
    assert valid.json == {"warnings": []}
    for source, code, detail in (
        (
            "fn reward(t: Transition) -> Number {\nreturn 1\n}",
            "REWARD_PARSE_SYNTAX",
            "expected ';'",
        ),
        (
            "fn reward(t: Transition) -> Number {\nreturn BITE;\n}",
            "REWARD_TYPE_RETURN",
            "return type does not match",
        ),
    ):
        invalid = client.post("/api/reward/validate", json={"source": source})
        assert invalid.status_code == 400
        assert invalid.json["code"] == code
        assert invalid.json["line"] > 1
        assert invalid.json["column"] >= 1
        location = f"{invalid.json['line']}:{invalid.json['column']}"
        assert invalid.json["error"] == f"{code} at {location}: {detail}"
        if code == "REWARD_PARSE_SYNTAX":
            assert invalid.json["error"] in unescape(page)
