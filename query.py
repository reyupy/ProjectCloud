"""Read-only execution of validated request plans over existing log operations."""

from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from .models import ChainReport, TimeWindow
from .pipeline import Monitor, _matches_request
from .processing import group_errors
from .requests import Intent, QueryPlan, SERVICE_ALIASES, service_matches


class QueryResult(BaseModel):
    schema_version: str = "1.0"
    generated_at: datetime
    plan: QueryPlan
    status: Literal["completed", "partial", "needs_clarification", "unsupported", "not_found"]
    source: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    llm_status: Literal["not_requested"] = "not_requested"


class QueryService:
    """Queries never acknowledge errors, advance watch or populate its cache."""

    def __init__(self, source, store):
        self.source = source
        self.store = store
        self.monitor = Monitor(source, store)

    def execute(self, plan: QueryPlan, *, now: datetime | None = None) -> QueryResult:
        now = now or datetime.now(timezone.utc)
        TimeWindow.aware(now)
        result = QueryResult(generated_at=now, plan=plan, status="completed")
        if plan.status != "ready":
            result.status = plan.status
            return result
        self._validate(plan)
        result.source = self.source.source_key
        params = plan.parameters
        if plan.intent == Intent.FRESHNESS:
            latest = self.source.latest_timestamp(before=now)
            lag = (now - latest).total_seconds() if latest else None
            result.data = {
                "latest_timestamp": latest.isoformat() if latest else None,
                "lag_seconds": lag, "threshold_seconds": 900,
                "freshness": "empty" if lag is None else "stale" if lag > 900 else "fresh",
                "scope": "entire_source", "health_conclusion": "not_established",
            }
            if latest is None or lag > 900:
                result.warnings.append("Нет подтверждения свежего потока; это не заключение об исправности стенда.")
            return result
        if plan.intent in {Intent.OVERVIEW, Intent.TOP, Intent.COUNT, Intent.NEW}:
            fetched = self.source.fetch_errors(params.window)
            errors = []
            invalid = 0
            for raw in fetched.hits:
                try:
                    event = self.monitor.normalize_event(raw)
                except (ValueError, TypeError, KeyError):
                    invalid += 1
                    continue
                if (event.level == "ERROR" and params.window.start <= event.timestamp < params.window.end
                        and service_matches(event.service, params.service)):
                    errors.append(event)
            errors = list({event.evidence_id: event for event in errors}.values())
            seen = set()
            if plan.intent == Intent.NEW:
                # Same acknowledgement scope as manual analyze, without acknowledging here.
                seen = self.store.seen(self.source.source_key, [event.evidence_id for event in errors])
                errors = [event for event in errors if event.evidence_id not in seen]
            groups = group_errors(errors)
            result.data = {
                "window": params.window.model_dump(mode="json"), "service": params.service,
                "error_event_count": len(errors), "group_count": len(groups),
                "fetched_candidates": len(fetched.hits), "total_candidates": fetched.total,
                "invalid_candidates": invalid, "skipped_acknowledged_events": len(seen),
                "count_semantics": "ERROR messages, not independent incidents",
                "state_modified": False,
            }
            if plan.intent != Intent.COUNT:
                result.data["groups"] = [group.model_dump(mode="json") for group in groups[:params.limit]]
                result.data["returned_groups"] = min(len(groups), params.limit)
                result.data["remaining_groups"] = max(0, len(groups) - params.limit)
            if plan.intent == Intent.NEW:
                result.data["newness_scope"] = "unacknowledged by manual analyze; not newly discovered root causes"
            result.warnings.extend(fetched.warnings)
            if fetched.truncated or invalid:
                result.status = "partial"
                result.warnings.append("Выборка неполна: количество и рейтинг относятся только к прочитанным записям.")
            self._coverage(result, params.window, now)
            return result
        if plan.intent == Intent.CHAIN:
            fetched = self.source.fetch_chain(
                params.request_id, params.window,
                service=None if params.request_id_kind == "global" else params.service,
            )
            events = {}
            invalid = 0
            for raw in fetched.hits:
                try:
                    event = self.monitor.normalize_event(raw)
                except (ValueError, TypeError, KeyError):
                    invalid += 1
                    continue
                if (params.window.start <= event.timestamp < params.window.end
                        and _matches_request(event, params.request_id, params.request_id_kind)
                        and service_matches(event.service, params.service)):
                    events[event.evidence_id] = event
            ordered = sorted(events.values(), key=lambda e: (e.timestamp, e.evidence_id))
            chain = ChainReport(
                request_id=params.request_id,
                status="truncated" if fetched.truncated or invalid else "retrieved" if ordered else "empty",
                events=ordered, total=len(ordered), fetched_candidates=len(fetched.hits), total_candidates=fetched.total,
                warnings=["Совпадение ID ограничено окном и фильтром сервиса; полнота трассы не доказана.", *fetched.warnings],
            )
            result.data = {"chain": chain.model_dump(mode="json"), "invalid_candidates": invalid}
            if params.request_id_kind == "local":
                result.warnings.append("Local ID не подтверждает единую операцию или межсервисную трассу.")
            if fetched.truncated or invalid:
                result.status = "partial"
            elif not ordered:
                result.status = "not_found"
            self._coverage(result, params.window, now)
            return result

        raw = self.source.fetch_event(params.evidence_id)
        if raw is None:
            result.status = "not_found"
            result.warnings.append("Исходная запись не найдена.")
            return result
        event = self.monitor.normalize_event(raw)
        if event.level != "ERROR":
            result.status = "unsupported"
            result.warnings.append("Выбранная запись не имеет уровня ERROR.")
            return result
        if not service_matches(event.service, params.service) or (
            params.window is not None and not params.window.start <= event.timestamp < params.window.end
        ):
            result.status = "not_found"
            result.warnings.append("Исходная запись не соответствует указанному сервису или периоду.")
            return result
        group = group_errors([event])[0]
        chain = self.monitor.chain_for_error(event, window=params.window)
        from .processing import build_llm_context
        result.data = {
            "error": event.model_dump(mode="json"), "chain": chain.model_dump(mode="json"),
            "llm_context": build_llm_context(group, chain), "state_modified": False,
        }
        if plan.intent == Intent.BEFORE:
            result.data["preceding_events"] = [
                item.model_dump(mode="json") for item in chain.events if item.timestamp < event.timestamp
            ]
            result.data["same_timestamp_events"] = [
                item.model_dump(mode="json") for item in chain.events
                if item.timestamp == event.timestamp and item.evidence_id != event.evidence_id
            ]
            result.warnings.append("Порядок записей с одинаковым timestamp не установлен; они не считаются предшествующими.")
        if chain.status != "retrieved":
            result.status = "partial"
        result.warnings.extend(chain.warnings)
        self._coverage(result, params.window or TimeWindow(
            start=event.timestamp - timedelta(minutes=5), end=event.timestamp + timedelta(minutes=5, microseconds=1)
        ), now)
        return result

    @staticmethod
    def _validate(plan):
        """Validate public typed plans too, not just text produced by the router."""
        p = plan.parameters
        if plan.intent is None:
            raise ValueError("ready plan requires an intent")
        if p.service is not None and p.service not in SERVICE_ALIASES:
            raise ValueError("unknown canonical service")
        if p.window is not None and (p.window.end > plan.reference_time or p.window.end - p.window.start > timedelta(days=31)):
            raise ValueError("invalid request window")
        if p.request_id and p.evidence_id:
            raise ValueError("only one selector may be supplied")
        if plan.intent == Intent.FRESHNESS and (p.window or p.service or p.request_id or p.evidence_id):
            raise ValueError("freshness covers the entire source without filters")
        if plan.intent in {Intent.OVERVIEW, Intent.TOP, Intent.COUNT, Intent.NEW} and (p.request_id or p.evidence_id):
            raise ValueError("error scan does not support an ID selector")
        if plan.intent in {Intent.OVERVIEW, Intent.TOP, Intent.COUNT, Intent.NEW, Intent.CHAIN} and p.window is None:
            raise ValueError("intent requires a time window")
        if plan.intent == Intent.CHAIN and (
            not p.request_id or not p.request_id_kind or p.request_id_kind == "local" and not p.service or p.evidence_id
        ):
            raise ValueError("chain requires typed request ID and a service for local ID")
        if plan.intent in {Intent.DETAILS, Intent.BEFORE} and (not p.evidence_id or p.request_id):
            raise ValueError("intent requires an evidence ID")

    def _coverage(self, result, window, now):
        latest = self.source.latest_timestamp(before=now)
        result.data["latest_source_timestamp"] = latest.isoformat() if latest else None
        coverage = self.source.latest_timestamp(window=window, before=now)
        result.data["window_coverage"] = "present" if coverage else "empty"
        if latest is None or (now - latest).total_seconds() > 900:
            result.warnings.append("Источник не подтверждает свежий поток логов.")
        if coverage is None:
            result.warnings.append("В запрошенном окне нет подтверждённого покрытия логами; ноль ERROR не означает исправность.")
