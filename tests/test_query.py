from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from cloudru_monitor.models import FetchResult
from cloudru_monitor.query import QueryService
from cloudru_monitor.requests import route
from cloudru_monitor.source import OpenSearchSource, SourceConfig
from cloudru_monitor.storage import StateStore

NOW = datetime(2026, 11, 22, 9, tzinfo=timezone.utc)
RID = "req-11111111-1111-4111-8111-111111111111"


def hit(identity="err", level="ERROR", service="openstack.nova", seconds=-20, **extra):
    return {"_index": "flog-test", "_id": identity, "_source": {
        "@timestamp": (NOW + timedelta(seconds=seconds)).isoformat(), "log_level": level,
        "Logger": service, "Payload": "Operation failed with HTTP 500", "request_id": RID, **extra,
    }}


class Source:
    source_key = "query-test"
    config = SimpleNamespace(timestamp_field="@timestamp")

    def __init__(self):
        self.calls = []
        self.errors = FetchResult(hits=[hit(), hit("two"), hit("other", service="openstack.keystone")], total=3)
        self.chain = FetchResult(hits=[hit(), hit("info", level="INFO", seconds=-40)], total=2)
        self.event = hit()

    def latest_timestamp(self, window=None, *, before=None):
        self.calls.append("latest")
        return NOW - timedelta(seconds=1)

    def fetch_errors(self, window):
        self.calls.append("errors")
        return self.errors

    def fetch_chain(self, request_id, window, service=None):
        self.calls.append(("chain", request_id, service))
        return self.chain

    def fetch_event(self, identity):
        self.calls.append(("event", identity))
        return self.event


def execute(text, source=None, store=None):
    return QueryService(source or Source(), store or StateStore(":memory:")).execute(route(text, now=NOW), now=NOW)


def test_overview_filters_service_and_count_avoids_chain_calls():
    source = Source()
    with StateStore(":memory:") as store:
        result = execute("Покажи ошибки Nova за час", source, store)
        assert result.status == "completed"
        assert result.data["error_event_count"] == 2
        assert result.data["groups"][0]["count"] == 2
        assert store.connection.execute("SELECT count(*) FROM processed").fetchone()[0] == 0
        assert store.get_checkpoint(source.source_key) is None
        assert store.connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
        count = execute("Сколько ошибок за час", source, store)
        assert count.data["error_event_count"] == 3
        assert "groups" not in count.data
        assert not any(isinstance(call, tuple) and call[0] == "chain" for call in source.calls)


def test_new_errors_only_reads_acknowledgements():
    source = Source()
    with StateStore(":memory:") as store:
        store.connection.execute("INSERT INTO processed VALUES (?,?)", (source.source_key, "flog-test/err"))
        store.connection.commit()
        for _ in range(2):
            result = execute("Покажи новые ошибки Nova за час", source, store)
            assert result.data["error_event_count"] == 1
            assert result.data["skipped_acknowledged_events"] == 1
        assert store.connection.execute("SELECT count(*) FROM processed").fetchone()[0] == 1


def test_unsupported_or_incomplete_queries_do_not_call_source():
    source = Source()
    assert execute("Почему Nova упала?", source).status == "unsupported"
    assert execute("Покажи ошибки Nova", source).status == "needs_clarification"
    assert source.calls == []


def test_source_cap_and_invalid_candidates_are_partial():
    source = Source()
    source.errors.truncated = True
    result = execute("Покажи топ 1 ошибок Nova за час", source)
    assert result.status == "partial"
    assert result.data["returned_groups"] == 1
    assert result.warnings
    source.errors.truncated = False
    source.errors.hits.append({"_source": {}})
    assert execute("Сколько ошибок за час", source).status == "partial"


def test_chain_namespace_service_time_and_exact_id():
    source = Source()
    source.chain.hits += [hit("wrong-service", service="openstack.keystone"),
                          hit("wrong-id", request_id=RID + "tail"), hit("future", seconds=10)]
    result = execute("Собери цепочку request_id=" + RID + " Nova за час", source)
    assert result.status == "completed"
    assert [e["evidence_id"] for e in result.data["chain"]["events"]] == ["flog-test/info", "flog-test/err"]
    source.chain.hits = [hit(global_request_id="different-global")]
    result = execute("Собери цепочку global_request_id=" + RID + " за час", source)
    assert result.status == "not_found"


def test_details_and_before_use_actual_error_and_handle_ties():
    source = Source()
    source.chain.hits += [hit("tie"), hit("after", level="WARNING", seconds=-10)]
    result = execute("Что было перед ошибкой flog-test/err", source)
    assert result.status == "completed"
    assert [e["evidence_id"] for e in result.data["preceding_events"]] == ["flog-test/info"]
    assert [e["evidence_id"] for e in result.data["same_timestamp_events"]] == ["flog-test/tie"]
    assert result.data["llm_context"]
    assert result.llm_status == "not_requested"


def test_missing_id_or_record_and_non_error_are_explicit():
    source = Source()
    source.event["_source"].pop("request_id")
    result = execute("Разбери ошибку flog-test/err", source)
    assert result.status == "partial"
    assert result.data["chain"]["status"] == "missing_request_id"
    source.event = None
    assert execute("Разбери ошибку flog-test/err", source).status == "not_found"
    source.event = hit(level="INFO")
    assert execute("Разбери ошибку flog-test/err", source).status == "unsupported"


def test_stale_empty_coverage_never_asserts_health():
    source = Source()
    source.latest_timestamp = lambda *a, **kw: None
    result = execute("Проверь свежесть логов", source)
    assert result.data["freshness"] == "empty"
    assert result.data["health_conclusion"] == "not_established"
    assert result.warnings


def test_document_lookup_is_exact_and_scoped():
    source = OpenSearchSource(SourceConfig(url="http://example.invalid"))
    calls = []
    source._request = lambda method, path, body, **kw: calls.append((method, path, body)) or {"hits": {"hits": [hit()]}}
    assert source.fetch_event("flog-test/err")["_id"] == "err"
    assert calls[0][1] == "/flog-*/_search"
    assert calls[0][2]["query"] == {"bool": {"filter": [
        {"term": {"_index": "flog-test"}}, {"ids": {"values": ["err"]}},
    ]}}
    for unsafe in ["other-index/err", "flog-*/err", "../err", "flog-test/../secret"]:
        with pytest.raises(ValueError):
            source.fetch_event(unsafe)
    assert len(calls) == 1
