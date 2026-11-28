"""SQLite persistence for monitoring state, reports, events, incidents and summaries."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import AnalysisReport, LogEvent


def _dt(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class StateStore:
    """One SQLite database shared by the monitor and the read-only Telegram bot."""

    def __init__(self, path: str | Path, *, system_name: str = "ProjectCloud", environment: str = "unknown"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.system_name = system_name
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=30000")
        if self.path != ":memory:":
            self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS processed (
                source TEXT NOT NULL, evidence_id TEXT NOT NULL,
                PRIMARY KEY(source, evidence_id));
            CREATE TABLE IF NOT EXISTS checkpoints (
                source TEXT PRIMARY KEY, timestamp TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pending_scans (
                source TEXT PRIMARY KEY, start TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, source TEXT NOT NULL,
                generated_at TEXT NOT NULL, metadata TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cache (
                cache_key TEXT PRIMARY KEY, created_at REAL NOT NULL, report TEXT NOT NULL);

            CREATE TABLE IF NOT EXISTS systems (
                system_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                environment TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS data_sources (
                source_key TEXT PRIMARY KEY, system_id TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'opensearch', endpoint TEXT,
                index_pattern TEXT, last_status TEXT, last_checked_at TEXT,
                last_error TEXT, FOREIGN KEY(system_id) REFERENCES systems(system_id));
            CREATE TABLE IF NOT EXISTS services (
                system_id TEXT NOT NULL, service_name TEXT NOT NULL,
                first_seen TEXT, last_seen TEXT, total_errors INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(system_id, service_name),
                FOREIGN KEY(system_id) REFERENCES systems(system_id));
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                run_id TEXT PRIMARY KEY, system_id TEXT NOT NULL, source_key TEXT NOT NULL,
                started_at TEXT NOT NULL, window_start TEXT NOT NULL, window_end TEXT NOT NULL,
                status TEXT NOT NULL, freshness TEXT NOT NULL, window_coverage TEXT NOT NULL,
                fetched_candidates INTEGER NOT NULL, fetched_errors INTEGER NOT NULL,
                new_errors INTEGER NOT NULL, skipped_errors INTEGER NOT NULL,
                invalid_errors INTEGER NOT NULL, group_count INTEGER NOT NULL,
                warning_count INTEGER NOT NULL, truncated INTEGER NOT NULL,
                report_json TEXT NOT NULL,
                FOREIGN KEY(system_id) REFERENCES systems(system_id));
            CREATE TABLE IF NOT EXISTS error_events (
                source_key TEXT NOT NULL, evidence_id TEXT NOT NULL, system_id TEXT NOT NULL,
                service_name TEXT NOT NULL, occurred_at TEXT NOT NULL, level TEXT NOT NULL,
                message TEXT NOT NULL, request_id TEXT, event_json TEXT NOT NULL,
                first_run_id TEXT NOT NULL,
                PRIMARY KEY(source_key, evidence_id));
            CREATE INDEX IF NOT EXISTS idx_error_events_time ON error_events(occurred_at);
            CREATE INDEX IF NOT EXISTS idx_error_events_service ON error_events(service_name, occurred_at);
            CREATE TABLE IF NOT EXISTS error_groups (
                group_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                source_key TEXT NOT NULL, system_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                service_name TEXT NOT NULL, template TEXT NOT NULL, error_count INTEGER NOT NULL,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
                representative_json TEXT NOT NULL, chain_status TEXT NOT NULL,
                chain_total INTEGER NOT NULL, group_json TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES monitoring_runs(run_id));
            CREATE INDEX IF NOT EXISTS idx_error_groups_time ON error_groups(last_seen);
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY, system_id TEXT NOT NULL, source_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL, service_name TEXT NOT NULL, title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open', severity TEXT NOT NULL DEFAULT 'unknown',
                occurrences INTEGER NOT NULL DEFAULT 0, first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL, updated_at TEXT NOT NULL,
                UNIQUE(source_key, fingerprint, service_name));
            CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status, last_seen);
            CREATE TABLE IF NOT EXISTS incident_groups (
                incident_id TEXT NOT NULL, group_id INTEGER NOT NULL,
                PRIMARY KEY(incident_id, group_id),
                FOREIGN KEY(incident_id) REFERENCES incidents(incident_id),
                FOREIGN KEY(group_id) REFERENCES error_groups(group_id));
            CREATE TABLE IF NOT EXISTS chain_events (
                group_id INTEGER NOT NULL, evidence_id TEXT NOT NULL, occurred_at TEXT NOT NULL,
                service_name TEXT NOT NULL, event_json TEXT NOT NULL,
                PRIMARY KEY(group_id, evidence_id),
                FOREIGN KEY(group_id) REFERENCES error_groups(group_id));
            CREATE INDEX IF NOT EXISTS idx_chain_events_time ON chain_events(occurred_at);
            CREATE TABLE IF NOT EXISTS metrics (
                run_id TEXT NOT NULL, metric_name TEXT NOT NULL, metric_value REAL NOT NULL,
                recorded_at TEXT NOT NULL, PRIMARY KEY(run_id, metric_name),
                FOREIGN KEY(run_id) REFERENCES monitoring_runs(run_id));
            CREATE TABLE IF NOT EXISTS notifications (
                notification_id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT,
                channel TEXT NOT NULL, recipient TEXT, message TEXT NOT NULL,
                status TEXT NOT NULL, sent_at TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS audit_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT, system_id TEXT NOT NULL,
                entity_type TEXT NOT NULL, entity_id TEXT NOT NULL, action TEXT NOT NULL,
                details_json TEXT NOT NULL, created_at TEXT NOT NULL);
        """)
        now = datetime.now(timezone.utc).isoformat()
        self.connection.execute(
            "INSERT OR IGNORE INTO systems(system_id,name,environment,created_at,updated_at) VALUES(?,?,?,?,?)",
            ("default", system_name, environment, now, now))
        self.connection.commit()

    @contextmanager
    def serialize_run(self):
        """Hold the writer reservation from the seen check through delivery/commit."""
        if self.connection.in_transaction:
            yield
        else:
            with self.connection:
                self.connection.execute("BEGIN IMMEDIATE")
                yield

    def _write_transaction(self):
        return nullcontext() if self.connection.in_transaction else self.connection

    def register_source(self, source_key: str, *, endpoint: str | None = None,
                        index_pattern: str | None = None, kind: str = "opensearch") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._write_transaction():
            self.connection.execute("""INSERT INTO data_sources
                (source_key,system_id,kind,endpoint,index_pattern,last_status,last_checked_at)
                VALUES(?,?,?,?,?,'configured',?)
                ON CONFLICT(source_key) DO UPDATE SET endpoint=excluded.endpoint,
                index_pattern=excluded.index_pattern, kind=excluded.kind""",
                (source_key, "default", kind, endpoint, index_pattern, now))

    def seen(self, source: str, ids: list[str], *, watch: bool = False) -> set[str]:
        if watch:
            source = "watch:" + source
        result = set()
        for offset in range(0, len(ids), 400):
            chunk = ids[offset:offset + 400]
            if not chunk:
                continue
            marks = ",".join("?" for _ in chunk)
            result.update(row[0] for row in self.connection.execute(
                f"SELECT evidence_id FROM processed WHERE source=? AND evidence_id IN ({marks})",
                [source, *chunk]))
        return result

    def get_checkpoint(self, source: str) -> datetime | None:
        row = self.connection.execute("SELECT timestamp FROM checkpoints WHERE source=?", (source,)).fetchone()
        return datetime.fromisoformat(row[0]) if row else None

    def reserve_start(self, source: str, start: datetime) -> datetime:
        if start.tzinfo is None or start.utcoffset() is None:
            raise ValueError("pending scan start must include timezone")
        with self._write_transaction():
            self.connection.execute("INSERT OR IGNORE INTO pending_scans VALUES (?,?)", (source, start.isoformat()))
            row = self.connection.execute("SELECT start FROM pending_scans WHERE source=?", (source,)).fetchone()
        return datetime.fromisoformat(row[0])

    def _save_event(self, source: str, run_id: str, event: LogEvent) -> None:
        cursor = self.connection.execute("""INSERT OR IGNORE INTO error_events
            (source_key,evidence_id,system_id,service_name,occurred_at,level,message,request_id,event_json,first_run_id)
            VALUES(?,?,?,?,?,?,?,?,?,?)""", (
            source, event.evidence_id, "default", event.service, event.timestamp.isoformat(),
            event.level, event.message, event.request_id, event.model_dump_json(), run_id))
        if cursor.rowcount:
            now = event.timestamp.isoformat()
            self.connection.execute("""INSERT INTO services(system_id,service_name,first_seen,last_seen,total_errors)
                VALUES('default',?,?,?,1) ON CONFLICT(system_id,service_name) DO UPDATE SET
                first_seen=MIN(COALESCE(first_seen,excluded.first_seen),excluded.first_seen),
                last_seen=MAX(COALESCE(last_seen,excluded.last_seen),excluded.last_seen),
                total_errors=total_errors+1""", (event.service, now, now))

    def commit_run(self, source: str, report: AnalysisReport, evidence_ids: list[str], checkpoint: datetime | None, events: list[LogEvent] | None = None, update_incidents: bool = True) -> None:
        if checkpoint is not None and (checkpoint.tzinfo is None or checkpoint.utcoffset() is None):
            raise ValueError("checkpoint must include timezone")
        metadata = report.model_dump(mode="json", exclude={"groups"})
        metadata["group_count"] = len(report.groups)
        status = "complete" if report.complete else ("paused" if report.watch_paused else "partial")
        generated = report.generated_at.isoformat()
        with self._write_transaction():
            # Keep original run table contract; duplicate run IDs fail and roll back all writes.
            self.connection.execute("INSERT INTO runs VALUES (?,?,?,?)", (
                report.run_id, source, generated, json.dumps(metadata)))
            self.connection.execute("""INSERT INTO monitoring_runs VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                report.run_id, "default", source, generated, report.window.start.isoformat(),
                report.window.end.isoformat(), status, report.freshness, report.window_coverage,
                report.fetched_candidates, report.fetched_errors, report.new_errors,
                report.skipped_errors, report.invalid_errors, len(report.groups), len(report.warnings),
                int(report.truncated), report.model_dump_json()))
            self.connection.execute("UPDATE data_sources SET last_status=?,last_checked_at=?,last_error=? WHERE source_key=?",
                                    (status, generated, " | ".join(report.warnings)[:2000] if status != "complete" else None, source))

            # Persist every distinct normalized ERROR candidate, not just group representatives.
            for event in (events or []):
                self._save_event(source, report.run_id, event)

            for entry in report.groups:
                group = entry.group
                self._save_event(source, report.run_id, group.representative)
                cursor = self.connection.execute("""INSERT INTO error_groups
                    (run_id,source_key,system_id,fingerprint,service_name,template,error_count,first_seen,last_seen,
                     representative_json,chain_status,chain_total,group_json)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    report.run_id, source, "default", group.fingerprint, group.service, group.template,
                    group.count, group.first_seen.isoformat(), group.last_seen.isoformat(),
                    group.representative.model_dump_json(), entry.chain.status, entry.chain.total,
                    entry.model_dump_json()))
                group_id = cursor.lastrowid
                incident_id = __import__("hashlib").sha256(
                    f"{source}|{group.fingerprint}|{group.service}".encode()).hexdigest()
                title = (group.template or group.representative.message)[:300]
                occurrence_update = "incidents.occurrences+excluded.occurrences" if update_incidents else "incidents.occurrences"
                self.connection.execute(f"""INSERT INTO incidents
                    (incident_id,system_id,source_key,fingerprint,service_name,title,status,severity,occurrences,
                     first_seen,last_seen,updated_at)
                    VALUES(?,?,?,?,?,?,'open','unknown',?,?,?,?)
                    ON CONFLICT(source_key,fingerprint,service_name) DO UPDATE SET
                    occurrences={occurrence_update},
                    first_seen=MIN(incidents.first_seen,excluded.first_seen),
                    last_seen=MAX(incidents.last_seen,excluded.last_seen),updated_at=excluded.updated_at""", (
                    incident_id, "default", source, group.fingerprint, group.service, title,
                    group.count, group.first_seen.isoformat(), group.last_seen.isoformat(), generated))
                self.connection.execute("INSERT OR IGNORE INTO incident_groups VALUES(?,?)", (incident_id, group_id))
                for event in entry.chain.events:
                    self.connection.execute("INSERT OR IGNORE INTO chain_events VALUES(?,?,?,?,?)", (
                        group_id, event.evidence_id, event.timestamp.isoformat(), event.service, event.model_dump_json()))
                    if event.level == "ERROR":
                        self._save_event(source, report.run_id, event)
                self.connection.execute("INSERT INTO audit_history(system_id,entity_type,entity_id,action,details_json,created_at) VALUES(?,?,?,?,?,?)",
                    ("default", "incident", incident_id, "observed", json.dumps({"run_id": report.run_id,
                     "group_id": group_id, "error_count": group.count}, ensure_ascii=False), generated))

            metrics = {
                "fetched_candidates": report.fetched_candidates,
                "fetched_errors": report.fetched_errors,
                "new_errors": report.new_errors,
                "skipped_errors": report.skipped_errors,
                "invalid_errors": report.invalid_errors,
                "error_groups": len(report.groups),
                "warnings": len(report.warnings),
            }
            self.connection.executemany("INSERT INTO metrics VALUES(?,?,?,?)",
                ((report.run_id, name, float(value), generated) for name, value in metrics.items()))

            if report.complete or (checkpoint is not None and report.watch_partial_chains):
                if report.watch_partial_chains:
                    scopes = ("watch:" + source,)
                else:
                    scopes = (source, "watch:" + source) if checkpoint is not None else (source,)
                self.connection.executemany("INSERT OR IGNORE INTO processed VALUES (?,?)",
                    ((scope, item) for scope in scopes for item in evidence_ids))
                previous = self.get_checkpoint(source)
                if checkpoint is not None and (previous is None or checkpoint > previous):
                    self.connection.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?)",
                                            (source, checkpoint.isoformat()))
                    self.connection.execute("DELETE FROM pending_scans WHERE source=?", (source,))

    def cached_report(self, cache_key: str, ttl_seconds: int) -> AnalysisReport | None:
        if ttl_seconds <= 0:
            return None
        row = self.connection.execute("SELECT created_at,report FROM cache WHERE cache_key=?", (cache_key,)).fetchone()
        now = datetime.now(timezone.utc).timestamp()
        if not row or not 0 <= now - row[0] < ttl_seconds:
            return None
        return AnalysisReport.model_validate_json(row[1])

    def cache_report(self, cache_key: str, report: AnalysisReport) -> None:
        with self._write_transaction():
            self.connection.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (
                cache_key, datetime.now(timezone.utc).timestamp(), report.model_dump_json()))
            self.connection.execute("DELETE FROM cache WHERE created_at < ?",
                                    (datetime.now(timezone.utc).timestamp() - 86400,))

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
