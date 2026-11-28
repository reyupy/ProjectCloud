import json

import pytest

from cloudru_monitor import cli


def test_route_needs_no_environment_or_source(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENSEARCH_URL", raising=False)
    monkeypatch.setattr(cli, "source_config", lambda: pytest.fail("route must not configure OpenSearch"))
    assert cli.main(["route", "Покажи ошибки Nova за час", "--now", "2026-11-22T12:00:00+03:00"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["intent"] == "errors.overview"
    assert not (tmp_path / ".local").exists()


@pytest.mark.parametrize("text,status", [
    ("Почему Nova упала?", "unsupported"), ("Покажи ошибки", "needs_clarification"),
])
def test_ask_nonready_never_opens_env_network_or_sqlite(text, status, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_env", lambda *_: pytest.fail("non-ready plan must not load credentials"))
    assert cli.main(["ask", text]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert not (tmp_path / ".local").exists()


def test_ready_ask_uses_executor_and_saves_json(tmp_path, monkeypatch):
    from cloudru_monitor import source
    from datetime import datetime, timezone

    class FreshSource:
        source_key = "cli-request-test"

        def __init__(self, config):
            pass

        def latest_timestamp(self, window=None, *, before=None):
            return datetime.now(timezone.utc)

    monkeypatch.setenv("OPENSEARCH_URL", "http://example.invalid")
    monkeypatch.setattr(source, "OpenSearchSource", FreshSource)
    output = tmp_path / "result.json"
    state = tmp_path / "state.sqlite3"
    assert cli.main(["ask", "Проверь свежесть логов", "--state", str(state),
                     "--output", str(output), "--env-file", str(tmp_path / "none")]) == 0
    value = json.loads(output.read_text(encoding="utf-8"))
    assert value["status"] == "completed"
    assert value["llm_status"] == "not_requested"


def test_naive_reference_and_output_state_conflict_fail(tmp_path, capsys):
    assert cli.main(["route", "Проверь свежесть логов", "--now", "2026-11-22T12:00:00"]) == 1
    assert "timezone" in capsys.readouterr().err
    path = str(tmp_path / "state.sqlite3")
    assert cli.main(["ask", "Проверь свежесть логов", "--state", path, "--output", path]) == 1


def test_public_plan_cannot_bypass_required_parameters():
    from cloudru_monitor.query import QueryService
    from cloudru_monitor.requests import route
    from cloudru_monitor.storage import StateStore

    class NoSource:
        @property
        def source_key(self):
            pytest.fail("invalid ready plan must not access source")

    plan = route("Проверь свежесть логов")
    plan.parameters.service = "nova"
    with StateStore(":memory:") as store:
        with pytest.raises(ValueError, match="entire source"):
            QueryService(NoSource(), store).execute(plan)
