from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from cloudru_monitor.models import TimeWindow
from cloudru_monitor.source import OpenSearchSource, SourceConfig


@pytest.mark.parametrize("cutoff,upper", [
    ("2026-01-01T12:00:00+00:00", "lte"),
    ("2026-01-02T00:00:00+00:00", "lt"),
    ("2026-01-03T00:00:00+00:00", "lt"),
])
def test_coverage_with_observation_cutoff_uses_one_strictest_upper_bound(cutoff, upper):
    window = TimeWindow(start=datetime(2026, 1, 1, tzinfo=timezone.utc),
                        end=datetime(2026, 1, 2, tzinfo=timezone.utc))
    source = OpenSearchSource(SourceConfig("http://localhost"))
    source._request = Mock(return_value={"aggregations": {"latest": {"value": None}}})
    before = datetime.fromisoformat(cutoff)
    assert source.latest_timestamp(window=window, before=before) is None
    bounds = source._request.call_args.args[2]["query"]["range"]["@timestamp"]
    assert bounds == {"gte": window.start.isoformat(), upper: (before if upper == "lte" else window.end).isoformat()}
