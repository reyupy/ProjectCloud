
from datetime import datetime, timezone

from cloudru_monitor.database import MonitoringRepository


def test_database_creation(tmp_path):
    path = tmp_path / "test.sqlite3"

    db = MonitoringRepository(path)

    tables = db.connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
    """).fetchall()

    names = {row["name"] for row in tables}

    assert "incidents" in names
    assert "error_groups" in names
    assert "analyses" in names
    assert "incident_history" in names

    db.close()


def test_status_validation():
    db = MonitoringRepository(":memory:")

    try:
        db.change_status(1, "unknown")
        assert False
    except ValueError:
        pass

    db.close()


def test_foreign_keys():
    db = MonitoringRepository(":memory:")

    try:
        db.save_analysis(
            incident_id=999,
            result={"summary": "test"}
        )
        assert False
    except ValueError:
        pass

    db.close()
