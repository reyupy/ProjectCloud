from datetime import datetime, timedelta, timezone

from cloudru_monitor.models import AnalysisReport, ChainReport, ErrorGroup, GroupReport, LogEvent, TimeWindow
from cloudru_monitor.storage import StateStore


def test_full_report_persists_system_service_events_groups_incidents_and_metrics():
    now = datetime.now(timezone.utc)
    event = LogEvent(evidence_id="flog-1/doc-1", timestamp=now, level="ERROR",
                     message="database timeout", service="api")
    group = ErrorGroup(fingerprint="fp-1", service="api", template="database timeout", count=1,
                       first_seen=now, last_seen=now, representative=event,
                       sample_evidence_ids=[event.evidence_id])
    chain = ChainReport(request_id=None, status="missing_request_id", events=[event], total=1)
    report = AnalysisReport(run_id="run-1", generated_at=now, source="source-1",
                            window=TimeWindow(start=now - timedelta(minutes=5), end=now),
                            fetched_errors=1, new_errors=1, total_groups=1,
                            groups=[GroupReport(group=group, chain=chain)])

    with StateStore(":memory:", system_name="ProjectCloud") as store:
        store.register_source("source-1", endpoint="https://opensearch.example", index_pattern="flog-*")
        store.commit_run("source-1", report, [event.evidence_id], report.window.end, events=[event])
        counts = {table: store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("systems", "data_sources", "services", "monitoring_runs", "error_events",
                                "error_groups", "incidents", "chain_events", "metrics", "audit_history")}

    assert counts == {"systems": 1, "data_sources": 1, "services": 1, "monitoring_runs": 1,
                      "error_events": 1, "error_groups": 1, "incidents": 1,
                      "chain_events": 1, "metrics": 7, "audit_history": 1}
