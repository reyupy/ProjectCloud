import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from cloudru_monitor.requests import MOSCOW, route

NOW = datetime.fromisoformat("2026-11-22T12:00:00+03:00")


def cases():
    # Markdown is the durable corpus, not a generated mirror of Python regexes.
    path = Path(__file__).parents[1] / "docs" / "requests" / "phrases.md"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| Q"):
            continue
        identity, split, text, status, intent, params = [cell.strip() for cell in line.strip("|").split("|")]
        yield identity, text, status, intent, json.loads(params.strip("`"))


def expected_window(name):
    intervals = {"hour": 3600, "2hours": 7200, "24hours": 86400, "30min": 1800, "2days": 172800}
    if name in intervals:
        return NOW - timedelta(seconds=intervals[name]), NOW
    if name == "today":
        return NOW.replace(hour=0), NOW
    if name == "yesterday":
        return NOW.replace(hour=0) - timedelta(days=1), NOW.replace(hour=0)
    return datetime(2026, 11, 15, tzinfo=MOSCOW), datetime(2026, 11, 16, tzinfo=MOSCOW)


@pytest.mark.parametrize("identity,text,status,intent,params", list(cases()), ids=lambda value: str(value))
def test_markdown_corpus(identity, text, status, intent, params):
    plan = route(text, now=NOW)
    assert plan.status == status, (identity, plan.model_dump())
    if intent != "-":
        assert plan.intent == intent, (identity, plan.model_dump())
    if status == "ready":
        assert not plan.questions and not plan.reasons
    elif status == "needs_clarification":
        assert plan.questions
    else:
        assert plan.reasons
    for key, value in params.items():
        if key == "window":
            assert (plan.parameters.window.start, plan.parameters.window.end) == expected_window(value)
        else:
            assert getattr(plan.parameters, key) == value


def test_absolute_period_and_date_timezone_boundaries():
    result = route("Покажи ошибки с 2026-11-15T09:00:00+03:00 до 2026-11-15T10:00:00+03:00", now=NOW)
    assert result.status == "ready"
    assert result.parameters.window.start.hour == 9
    near_midnight = datetime.fromisoformat("2026-11-21T22:00:00Z")
    yesterday = route("Покажи ошибки за вчера", now=near_midnight)
    assert yesterday.parameters.window.start == datetime(2026, 11, 21, tzinfo=MOSCOW)
    assert yesterday.parameters.window.end == datetime(2026, 11, 22, tzinfo=MOSCOW)


@pytest.mark.parametrize("period", [
    "с 2026-11-15T10:00:00+03:00 до 2026-11-15T09:00:00+03:00",
    "за 2026-02-30", "за 2026-11-23",
    "с 2026-10-01T00:00:00+03:00 до 2026-11-15T00:00:00+03:00",
])
def test_invalid_periods_never_execute(period):
    plan = route("Покажи ошибки " + period, now=NOW)
    assert plan.status == "needs_clarification"


def test_no_parameter_or_condition_is_silently_dropped():
    for suffix in ["кроме Keystone", "на node-2", "с кодом 404", "и количество ошибок", "без timeout"]:
        assert route("Покажи ошибки Nova за час " + suffix, now=NOW).status != "ready"
    assert route("Собери цепочку global_request_id=CaseSensitive за час", now=NOW).parameters.request_id == "CaseSensitive"


def test_empty_huge_naive_and_unqualified_time():
    assert route("", now=NOW).status == "unsupported"
    assert route("x" * 2001, now=NOW).status == "unsupported"
    assert route("Покажи ошибки с 9:00 до 10:00", now=NOW).status != "ready"
    with pytest.raises(ValueError, match="timezone"):
        route("Проверь свежесть логов", now=datetime(2026, 11, 22))
