
import sqlite3
import json

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager


class MonitoringRepository:
    def __init__(self, database_path):
        self.database_path = str(database_path)

        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(
                parents=True,
                exist_ok=True
            )

        self.connection = sqlite3.connect(
            self.database_path,
            timeout=30
        )

        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA busy_timeout = 30000")

        self.create_tables()

    def create_tables(self):
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                status TEXT NOT NULL DEFAULT 'new',

                title TEXT NOT NULL,
                service TEXT,

                total_errors INTEGER NOT NULL DEFAULT 0,

                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,

                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS error_groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                incident_id INTEGER NOT NULL,

                fingerprint TEXT NOT NULL,
                service TEXT NOT NULL,
                template TEXT NOT NULL,

                error_count INTEGER NOT NULL DEFAULT 0,

                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,

                evidence_ids TEXT NOT NULL DEFAULT '[]',

                FOREIGN KEY (incident_id)
                    REFERENCES incidents(id)
                    ON DELETE CASCADE,

                UNIQUE (incident_id, fingerprint)
            );

            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                incident_id INTEGER NOT NULL,

                result TEXT NOT NULL,
                model TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY (incident_id)
                    REFERENCES incidents(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS incident_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                incident_id INTEGER NOT NULL,

                old_status TEXT,
                new_status TEXT NOT NULL,

                comment TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY (incident_id)
                    REFERENCES incidents(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_incidents_status
                ON incidents(status);

            CREATE INDEX IF NOT EXISTS idx_incidents_last_seen
                ON incidents(last_seen);

            CREATE INDEX IF NOT EXISTS idx_groups_fingerprint
                ON error_groups(fingerprint);

            CREATE INDEX IF NOT EXISTS idx_history_incident
                ON incident_history(incident_id);
        """)

        self.connection.commit()

    @contextmanager
    def transaction(self):
        try:
            with self.connection:
                yield self.connection
        except Exception:
            raise

    
    def save_incident(
        self,
        incident_key,
        title,
        service,
        groups
    ):
        if not incident_key:
            raise ValueError("incident_key is required")

        if not groups:
            raise ValueError("Incident must contain groups")

        now = datetime.now(timezone.utc).isoformat()

        first_seen = min(
            g.first_seen for g in groups
        ).isoformat()

        last_seen = max(
            g.last_seen for g in groups
        ).isoformat()

        total_errors = sum(g.count for g in groups)

        with self.transaction() as db:

            existing = db.execute("""
                SELECT id
                FROM incidents
                WHERE incident_key = ?
            """, (incident_key,)).fetchone()

            if existing:
                incident_id = existing["id"]

                db.execute("""
                    UPDATE incidents
                    SET title = ?,
                        service = ?,
                        total_errors = ?,
                        first_seen = MIN(first_seen, ?),
                        last_seen = MAX(last_seen, ?),
                        updated_at = ?
                    WHERE id = ?
                """, (
                    title, service, total_errors,
                    first_seen, last_seen,
                    now, incident_id
                ))

            else:
                cursor = db.execute("""
                    INSERT INTO incidents (
                        incident_key,
                        title,
                        service,
                        total_errors,
                        first_seen,
                        last_seen,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    incident_key,
                    title,
                    service,
                    total_errors,
                    first_seen,
                    last_seen,
                    now,
                    now
                ))

                incident_id = cursor.lastrowid

                db.execute("""
                    INSERT INTO incident_history (
                        incident_id,
                        old_status,
                        new_status,
                        comment,
                        created_at
                    )
                    VALUES (?, NULL, 'new',
                            'Incident created', ?)
                """, (incident_id, now))

            for group in groups:
                db.execute("""
                    INSERT INTO error_groups (
                        incident_id,
                        fingerprint,
                        service,
                        template,
                        error_count,
                        first_seen,
                        last_seen,
                        evidence_ids
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)

                    ON CONFLICT(incident_id, fingerprint)
                    DO UPDATE SET
                        error_count = excluded.error_count,
                        first_seen = MIN(
                            error_groups.first_seen,
                            excluded.first_seen
                        ),
                        last_seen = MAX(
                            error_groups.last_seen,
                            excluded.last_seen
                        ),
                        evidence_ids = excluded.evidence_ids
                """, (
                    incident_id,
                    group.fingerprint,
                    group.service,
                    group.template,
                    group.count,
                    group.first_seen.isoformat(),
                    group.last_seen.isoformat(),
                    json.dumps(
                        group.sample_evidence_ids,
                        ensure_ascii=False
                    )
                ))

        return incident_id


    def get_incident(self, incident_id):
        row = self.connection.execute("""
            SELECT *
            FROM incidents
            WHERE id = ?
        """, (incident_id,)).fetchone()

        if row is None:
            return None

        incident = dict(row)

        incident["groups"] = [
            dict(group)
            for group in self.connection.execute("""
                SELECT *
                FROM error_groups
                WHERE incident_id = ?
                ORDER BY last_seen DESC
            """, (incident_id,))
        ]

        incident["analyses"] = [
            dict(analysis)
            for analysis in self.connection.execute("""
                SELECT *
                FROM analyses
                WHERE incident_id = ?
                ORDER BY created_at DESC
            """, (incident_id,))
        ]

        incident["history"] = [
            dict(entry)
            for entry in self.connection.execute("""
                SELECT *
                FROM incident_history
                WHERE incident_id = ?
                ORDER BY created_at DESC
            """, (incident_id,))
        ]

        return incident

    def list_incidents(
        self,
        status=None,
        service=None,
        limit=50,
        offset=0
    ):
        query = """
            SELECT *
            FROM incidents
            WHERE 1=1
        """

        params = []

        if status:
            query += " AND status = ?"
            params.append(status)

        if service:
            query += " AND service = ?"
            params.append(service)

        query += """
            ORDER BY last_seen DESC
            LIMIT ? OFFSET ?
        """

        params.extend([limit, offset])

        rows = self.connection.execute(
            query, params
        ).fetchall()

        return [dict(row) for row in rows]

    def change_status(
        self,
        incident_id,
        new_status,
        comment=None
    ):
        allowed = {
            "new",
            "acknowledged",
            "in_progress",
            "resolved",
            "ignored"
        }

        if new_status not in allowed:
            raise ValueError("Unknown incident status")

        now = datetime.now(timezone.utc).isoformat()

        with self.transaction() as db:

            row = db.execute("""
                SELECT status
                FROM incidents
                WHERE id = ?
            """, (incident_id,)).fetchone()

            if row is None:
                raise ValueError("Incident not found")

            old_status = row["status"]

            if old_status == new_status:
                return

            db.execute("""
                UPDATE incidents
                SET status = ?,
                    updated_at = ?
                WHERE id = ?
            """, (new_status, now, incident_id))

            db.execute("""
                INSERT INTO incident_history (
                    incident_id,
                    old_status,
                    new_status,
                    comment,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                incident_id,
                old_status,
                new_status,
                comment,
                now
            ))

    def save_analysis(
        self,
        incident_id,
        result,
        model=None
    ):
        now = datetime.now(timezone.utc).isoformat()

        if isinstance(result, dict):
            result = json.dumps(
                result,
                ensure_ascii=False
            )

        with self.transaction() as db:
            cursor = db.execute("""
                INSERT INTO analyses (
                    incident_id,
                    result,
                    model,
                    created_at
                )
                SELECT id, ?, ?, ?
                FROM incidents
                WHERE id = ?
            """, (
                result,
                model,
                now,
                incident_id
            ))

            if cursor.rowcount == 0:
                raise ValueError("Incident not found")

            return cursor.lastrowid

    def get_statistics(self):
        total = self.connection.execute("""
            SELECT COUNT(*) FROM incidents
        """).fetchone()[0]

        by_status = self.connection.execute("""
            SELECT status, COUNT(*) AS count
            FROM incidents
            GROUP BY status
        """).fetchall()

        by_service = self.connection.execute("""
            SELECT service, SUM(total_errors) AS count
            FROM incidents
            GROUP BY service
            ORDER BY count DESC
        """).fetchall()

        return {
            "total_incidents": total,
            "by_status": {
                row["status"]: row["count"]
                for row in by_status
            },
            "by_service": [
                dict(row) for row in by_service
            ]
        }

    def close(self):
        self.connection.close()
