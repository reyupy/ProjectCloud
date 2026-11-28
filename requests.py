"""Russian command grammar with optional intent suggestions after a rule miss."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .models import TimeWindow

ROUTER_VERSION = "1"
MOSCOW = timezone(timedelta(hours=3), "Europe/Moscow")


class Intent(StrEnum):
    OVERVIEW = "errors.overview"
    TOP = "errors.top"
    COUNT = "errors.count"
    NEW = "errors.new"
    FRESHNESS = "source.freshness"
    CHAIN = "request.chain"
    DETAILS = "error.details"
    BEFORE = "error.before"


DOCUMENT_INTENTS = (Intent.DETAILS, Intent.BEFORE)


@dataclass(frozen=True)
class SemanticQuery:
    phrase: str
    intents: tuple[Intent, ...] = tuple(Intent)


class Parameters(BaseModel):
    window: TimeWindow | None = None
    service: str | None = None
    request_id: str | None = None
    request_id_kind: Literal["global", "local"] | None = None
    evidence_id: str | None = None
    limit: int = Field(default=10, ge=1, le=50)


class RankedIntent(BaseModel):
    label: Intent | Literal["unsupported"]
    score: float = Field(ge=-1, le=1)


class SemanticMatch(RankedIntent):
    model: str
    margin: float = Field(ge=0, le=2)
    accepted: bool
    alternatives: list[RankedIntent] = Field(default_factory=list)
    suggested_query: str | None = None


class SuggestedPath(BaseModel):
    intent: Intent
    title: str
    query_template: str


class QueryPlan(BaseModel):
    router_version: str = ROUTER_VERSION
    text: str
    reference_time: datetime
    timezone: str = "Europe/Moscow"
    status: Literal["ready", "needs_clarification", "unsupported"]
    intent: Intent | None = None
    parameters: Parameters = Field(default_factory=Parameters)
    questions: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    semantic: SemanticMatch | None = None
    suggested_paths: list[SuggestedPath] = Field(default_factory=list)
    rephrase_hint: str | None = None

    @field_validator("reference_time")
    @classmethod
    def aware_reference(cls, value):
        return TimeWindow.aware(value)


SERVICE_ALIASES = {
    "nova": ("nova", "новы", "нова", "нове"),
    "neutron": ("neutron", "нейтрон", "нейтрона"),
    "keystone": ("keystone", "кейстоун", "кейстоуна"),
    "glance": ("glance", "гланс", "гланса"),
    "placement": ("placement", "плейсмент"),
    "libvirt": ("libvirt", "либвирт"),
    "cinder": ("cinder", "синдер"),
    "heat": ("heat",),
    "horizon": ("horizon",),
}

# The entities are removed first. An entire remaining phrase must match a rule:
# extra predicates or a second action cannot silently become an all-errors query.
GRAMMAR = {
    Intent.OVERVIEW: r"(?:(?:покажи|выведи|найди|получи) )?(?:ошибки|все ошибки|группы ошибок|сводку ошибок|сводка ошибок|список ошибок|список групп ошибок)",
    Intent.TOP: r"(?:(?:покажи|выведи|найди) )?(?:топ(?: ошибок)?|самые частые ошибки|частые ошибки|наиболее частые ошибки|какие ошибки повторяются чаще всего|какие ошибки самые частые|ранжируй ошибки по частоте|повторяющиеся ошибки)",
    Intent.COUNT: r"(?:(?:покажи|выведи|посчитай) )?(?:сколько ошибок|количество ошибок|число ошибок|сосчитай ошибки|посчитай ошибки|сколько сообщений error|сколько сообщений уровня error|число сообщений error)",
    Intent.NEW: r"(?:(?:покажи|выведи|найди|проверь) )?(?:новые ошибки|необработанные ошибки|ещ[её] не обработанные ошибки|какие ошибки новые|есть ли новые ошибки|появились ли новые ошибки|ошибки с прошлого запуска)",
    Intent.FRESHNESS: r"(?:(?:проверь|покажи|выведи) )?(?:свежесть логов|последний timestamp|время последнего лога|последнюю запись|состояние поступления логов|поступают ли логи|логи вообще поступают|есть ли свежие логи|насколько свежие логи|когда был последний лог)",
    Intent.CHAIN: r"(?:(?:покажи|собери|получи|найди|восстанови|выведи) )?(?:цепочку|цепочка|логи запроса|все логи запроса|цепочку логов|цепочку запроса|события запроса|хронологию запроса)",
    Intent.DETAILS: r"(?:(?:покажи|получи|выведи) )?(?:разбери ошибку|разбери запись|анализ ошибки|детали ошибки|детали записи|разбор ошибки|разбор записи|контекст ошибки|контекст записи)",
    Intent.BEFORE: r"(?:(?:покажи|выведи|найди) )?(?:события перед ошибкой|события до ошибки|логи перед ошибкой|логи до ошибки|что происходило перед ошибкой|что было перед ошибкой|что предшествовало ошибке|предшествующие события)",
}


# Recognize concrete unsupported operators in the remaining request instead of
# allowing a close vector to silently replace them with an existing action.
SEMANTIC_LIMITS = (
    (
        r"\b(?:кроме|за исключением|исключая|без\s+(?:request\s*id|идентификатора\s+запроса))\b"
        r"|\bне\s+(?:показывай|показывать|выводи|считай|включай)\b",
        "Исключения и отрицательные фильтры в этом каталоге не поддерживаются.",
    ),
    (
        r"\b(?:http\s*[:=]?\s*[1-5]\d\d|(?:с|со)\s+(?:кодом\s+(?:http\s+)?)?[1-5]\d\d"
        r"|(?:на|для)\s+(?:хост(?:е|а)?|узл(?:е|а)|гипервизор\w*)|namespace|под\s+учетк\w*"
        r"|назначенн\w*\s+владельц\w*)\b",
        "Каталог не поддерживает фильтры по HTTP-коду, машине, учётной записи или владельцу.",
    ),
    (
        r"\b(?:содержащ\w*|подстрок\w*|в\s+которых\s+есть|по\s+регулярному\s+выражению|"
        r"(?:лишь|только)\s+текст\w*\s+с|длина\s+сообщени\w*|пропусти)\b",
        "Поиск по содержимому сообщения не входит в каталог действий.",
    ),
    (
        r"\b(?:сравни(?:те|ть)?|(?:по|у)\s+кажд(?:ому|ого)\s+(?:хост\w*|узл\w*|сервис\w*|пользовател\w*)|"
        r"по\s+(?:длительности|доле|p95)|наиболее\s+стар\w*|больше\s+всего\s+простоя|"
        r"(?:до\s+и\s+)?после\s+(?:деплоя|выката|релиза|ротации)|"
        r"(?:изменени\w*\s+конфигураци\w*|версия\s+была\s+развернута)|"
        r"по\s+(?:числу|количеству)\s+затронутых\s+пользователей|"
        r"(?:с\s+разбивкой|сгруппируй|разбей)\b[^.!?]*\bпо\s+(?:хост\w*|узл\w*|сервис\w*|пользовател\w*|проект\w*))\b",
        "Сравнение выборок, разбивка по инфраструктуре и рейтинг по другим метрикам пока не поддерживаются.",
    ),
    (
        r"\b(?:инцидент\w*|(?:сколько|число|количество)\s+(?:уникальн\w*|различн\w*)|(?:неуспешных\s+)?api-вызов\w*|"
        r"процент\w*\s+ошибок|сколько\s+образов|логов\s+в\s+секунду|скоростью\s+индексируются)\b",
        "Каталог считает сообщения ERROR и группы. Для инцидентов, вызовов и метрик нужна другая операция.",
    ),
    (
        r"\b(?:впервые|ни\s+разу\s+не\s+было|уже\s+(?:разобрал\w*|обработал\w*|подтвердил\w*|известн\w*)"
        r"|в\s+трекере|заявк\w*\s+пользователя)\b",
        "Неподтверждённые ошибки определяются по состоянию обработки. История появления шаблонов и статус задач в трекере недоступны.",
    ),
    (
        r"\b(?:warn(?:ing)?|critical|fatal|debug|trace|info)\b",
        "Фильтр по этому уровню логов не поддерживается. Цепочка по ID включает все уровни.",
    ),
    (
        r"\b(?:первопричин\w*|почему|из-за\s+чего|переста(?:л|ла|ли)\s+отвечать|"
        r"жив\s+ли\s+api|отвечает\s+ли\s+api|как\s+чинить|виноват\w*\s+сервис|"
        r"с\s+какой\s+вероятностью|runbook|воркер\s+задерживает)\b",
        "Поиск первопричины и проверка доступности сервиса не входят в каталог чтения логов.",
    ),
    (
        r"\b(?:каждый\s+(?:час|день)|каждые\s+\d+\s+(?:минут\w*|час\w*)|"
        r"(?:пришли|вышли|перешли)\b[^.!?]*\b(?:в|на)\s+(?:почту|телеграм|email)|"
        r"расскажи\s+владельцу|в\s+csv|переведи)\b",
        "Расписание и отправка результатов не выполняются через текстовый запрос.",
    ),
    (
        r"\b(?:события\s+после\s+(?:ошибки|сбоя)|что\s+(?:было|произошло)\s+после\s+(?:ошибки|сбоя)|"
        r"позже\s+записи|ход\s+устранения)\b",
        "Отдельный сценарий событий после ошибки пока не поддерживается.",
    ),
    (
        r"\b(?:trace_id|span_id|тайминг\w*\s+span|только\s+запись|только\s+критическ\w*|tenant-\w+)\b",
        "Цепочка по OpenStack request ID не поддерживает span ID, идентификатор проекта или такой фильтр событий.",
    ),
    (
        r"\b(?:loki|tempo|cloudwatch|prometheus|kibana)\b",
        "Доступный каталог использует журналы OpenSearch. Запрос к указанному источнику не поддерживается.",
    ),
)


SEMANTIC_CUES = {
    Intent.TOP: r"\b(?:топ|чаще\s+(?:всего|других|остальных)|сам(?:ые|ая)\s+(?:част\w*|ходов\w*)|"
                r"наиболее\s+част\w*|по\s+(?:числу|количеству)\s+повтор\w*|по\s+повторам|"
                r"больше\s+всего\s+повтор\w*)\b",
    Intent.COUNT: r"\b(?:общее\s+число|счетчик\w*|(?:число|количество)\s+(?:сообщени\w*|запис\w*|ошибок|error)|"
                  r"посчитай\s+(?:все\s+)?строки|"
                  r"сколько\s+(?:в\s+сумме\s+)?(?:раз\s+сыпались\s+ошибки|запис\w*|сообщени\w*|ошибок|error))\b",
    Intent.NEW: r"\b(?:неподтвержден\w*|необработан\w*|не\s+(?:разобран\w*|обработан\w*|подтвердил\w*)|"
                r"ждут\s+(?:подтверждения|отметки)|не\s+взяли\s+в\s+обработку|не\s+отметили\s+разобранным)\b",
    Intent.FRESHNESS: r"\b(?:лог\w*(?:-то)?\s+(?:еще\s+)?приезжа\w*|"
                      r"когда\b[^.!?]*\bпоследний\s+раз\s+приехал\w*\s+запис\w*)\b",
}
OVERVIEW_CUE = r"\b(?:перечень\s+(?:типов|видов|групп)|сводк\w*\s+по\s+error|общую\s+картину\s+ошибок)\b"
BEFORE_CUE = (
    r"\b(?:предыстори\w*|предшеств\w*|предыдущие\s+события|до\s+момента\s+(?:падения|ошибки|сбоя)|"
    r"перед\s+(?:(?:этой|данной)\s+)?(?:записью|ошибкой|сбоем|падением)|отмотай\b[^.!?]*\bназад)\b"
)
LOG_CONTEXT = r"\b(?:лог\w*|журнал\w*|ошиб\w*|сбо\w*|error|opensearch|коллектор\w*)\b"


def service_matches(actual: str, requested: str | None) -> bool:
    if requested is None:
        return True
    value = actual.casefold()
    return value in {requested, "openstack." + requested} or value.startswith(requested + "-")


def route(text: str, *, now: datetime | None = None,
          rank_intent: Callable[[SemanticQuery], SemanticMatch] | None = None) -> QueryPlan:
    now = now or datetime.now(timezone.utc)
    TimeWindow.aware(now)
    params = Parameters()
    questions: list[str] = []
    reasons: list[str] = []
    remaining = text.strip()
    semantic = None
    suggested_paths: list[SuggestedPath] = []
    rephrase_hint = None

    def plan(status, intent=None):
        return QueryPlan(text=text, reference_time=now, status=status, intent=intent,
                         parameters=params, questions=questions, reasons=reasons, semantic=semantic,
                         suggested_paths=suggested_paths, rephrase_hint=rephrase_hint)

    if not remaining or len(remaining) > 2000:
        reasons.append("Нужен непустой запрос длиной до 2000 символов.")
        return plan("unsupported")
    if re.search(r"\b(?:удали|удалить|перезапусти|почини|исправь|отправь|загрузи|выполни|запусти|отключи|включи)\b", remaining, re.I):
        reasons.append("Доступны только операции чтения логов; действия над стендом и отправка данных не поддерживаются.")
        return plan("unsupported")

    evidence = list(re.finditer(r"(?<![\w/])([a-z0-9][a-z0-9_.-]*/[A-Za-z0-9_-]{1,256})(?![\w/])", remaining))
    if len(evidence) > 1:
        questions.append("Укажите одну исходную запись index/document_id.")
        return plan("needs_clarification")
    if evidence:
        match = evidence[0]
        params.evidence_id = match[1]
        remaining = remaining[:match.start()] + " " + remaining[match.end():]

    id_pattern = r"(?<![\w-])(?P<label>global_request_id|global-request-id|request_id|request-id)\s*[=:]\s*(?P<quote>[\"']?)(?P<id>[A-Za-z0-9][A-Za-z0-9_.:-]{0,255})(?![\w.:-])(?P=quote)"
    ids = list(re.finditer(id_pattern, remaining, re.I))
    if len(ids) > 1:
        questions.append("Укажите один request ID и его тип для выбранной цепочки.")
        return plan("needs_clarification")
    if ids:
        match = ids[0]
        params.request_id = match["id"]
        params.request_id_kind = "global" if match["label"].lower().startswith("global") else "local"
        remaining = remaining[:match.start()] + " " + remaining[match.end():]
    else:
        bare = re.search(r"(?<![\w-])req-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![\w-])", remaining, re.I)
        if bare:
            params.request_id = bare[0]
            remaining = remaining[:bare.start()] + " " + remaining[bare.end():]

    windows = []
    # ISO endpoints must include explicit offsets. Date-only windows are Moscow days.
    iso = r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[Zz]|[+-]\d{2}:\d{2})?"
    def interval(match):
        try:
            start = datetime.fromisoformat(match[1].upper().replace("Z", "+00:00"))
            end = datetime.fromisoformat(match[2].upper().replace("Z", "+00:00"))
            windows.append(TimeWindow(start=start, end=end))
        except ValueError:
            questions.append("Укажите корректный период ISO с часовым поясом и началом раньше конца.")
        return " "
    remaining = re.sub(rf"\bс\s+({iso})\s+(?:до|по)\s+({iso})", interval, remaining, flags=re.I)

    def duration(match):
        amount = int(match[1]) if match[1] else 1
        unit = match[2].casefold()
        seconds = amount * (60 if unit.startswith("мин") else 3600 if unit.startswith("час") else 86400)
        if not 0 < seconds <= 31 * 86400:
            questions.append("Задайте период от 1 минуты до 31 дня.")
        else:
            windows.append(TimeWindow(start=now - timedelta(seconds=seconds), end=now))
        return " "
    remaining = re.sub(r"\bза\s+(?:(?:последни[ейх]|последнюю|последний|последние)\s+)?(?:(\d+)\s+)?(минут[ауы]?|минут|час(?:а|ов)?|день|дня|дней)\b", duration, remaining, flags=re.I)

    def day(match):
        token = match[1].lower()
        if token.startswith("вчерашн"):
            token = "вчера"
        elif token.startswith("сегодняшн"):
            token = "сегодня"
        try:
            date = now.astimezone(MOSCOW).date() if token in {"сегодня", "вчера"} else datetime.strptime(token, "%Y-%m-%d").date()
            if token == "вчера":
                date -= timedelta(days=1)
            start = datetime.combine(date, datetime.min.time(), MOSCOW)
            end = min(start + timedelta(days=1), now) if token == "сегодня" else start + timedelta(days=1)
            windows.append(TimeWindow(start=start, end=end))
        except ValueError:
            questions.append("Укажите корректную дату; окно должно иметь положительную длину.")
        return " "
    remaining = re.sub(r"\b(?:за\s+)?(сегодня|вчера|(?:вчерашн|сегодняшн)\w+|\d{4}-\d{2}-\d{2})\b",
                       day, remaining, flags=re.I)
    if len(windows) > 1:
        questions.append("Укажите один период; несколько периодов и сравнение пока не поддерживаются.")
    elif windows:
        params.window = windows[0]
        if params.window.end - params.window.start > timedelta(days=31):
            questions.append("Ограничьте один запрос периодом до 31 дня.")
        if params.window.end > now:
            questions.append("Конец периода находится в будущем. Уточните прошедший период.")

    found_services = set()
    for canonical, aliases in SERVICE_ALIASES.items():
        pattern = r"(?<![\w.-])(?:openstack\.)?(?:" + "|".join(map(re.escape, aliases)) + r")(?![\w.-])"
        if re.search(pattern, remaining, re.I):
            found_services.add(canonical)
            remaining = re.sub(pattern, " ", remaining, flags=re.I)
    if len(found_services) > 1:
        questions.append("Выберите один сервис; сравнение сервисов пока не поддерживается.")
    elif found_services:
        params.service = found_services.pop()
        remaining = re.sub(r"\b(?:сервиса|сервисе|сервис|для|по|в)\b(?=\s*(?:$|за\b))", " ", remaining, flags=re.I)

    limit = re.search(r"\b(?:топ[\s-]+(?P<number>\d+)|(?P<five>пят[её]рк[ауи])\s+самых\s+частых)\b", remaining, re.I)
    if limit:
        number = int(limit["number"]) if limit["number"] else 5
        if not 1 <= number <= 50:
            questions.append("Размер топа должен быть от 1 до 50.")
        else:
            params.limit = number
        remaining = remaining[:limit.start()] + "топ " + remaining[limit.end():]

    if params.request_id or params.evidence_id:
        remaining = re.sub(r"\b(?:по|для)\s*$", " ", remaining, flags=re.I)

    remaining = re.sub(r"\s+", " ", remaining).strip(" \t\n?!.,;:").casefold().replace("ё", "е")
    matches = [intent for intent, pattern in GRAMMAR.items() if re.fullmatch(pattern, remaining)]
    if not matches:
        if questions:
            return plan("needs_clarification")
        if params.evidence_id and params.request_id:
            questions.append("Выберите исходную запись или request ID, а не оба селектора сразу.")
            return plan("needs_clarification")
        for pattern, reason in SEMANTIC_LIMITS:
            if re.search(pattern, remaining):
                reasons.append(reason)
                return plan("unsupported")
        if params.request_id and re.search(r"\b(?:только|лишь)\s+(?:ошибки|error)\b", remaining):
            reasons.append("Для прямого поиска цепочки доступно чтение всех уровней без фильтра «только ошибки».")
            return plan("unsupported")
        if rank_intent is not None and remaining:
            eligible = DOCUMENT_INTENTS if params.evidence_id else (Intent.CHAIN,) if params.request_id else tuple(Intent)
            if params.evidence_id and re.search(BEFORE_CUE, remaining):
                eligible = (Intent.BEFORE,)
            if not (params.evidence_id or params.request_id):
                cues = tuple(intent for intent, pattern in SEMANTIC_CUES.items() if re.search(pattern, remaining))
                if len(cues) > 1:
                    reasons.append("Запрос совмещает несколько операций, которые каталог выполняет по отдельности.")
                    return plan("unsupported")
                if cues:
                    eligible = cues
                elif re.search(OVERVIEW_CUE, remaining):
                    eligible = (Intent.OVERVIEW,)
            semantic = rank_intent(SemanticQuery(remaining, eligible))
            if semantic.label not in eligible:
                semantic = semantic.model_copy(update={"accepted": False})
            elif not semantic.accepted and (params.service or params.evidence_id or params.request_id
                                             or re.search(LOG_CONTEXT, remaining)):
                suggested_paths = _suggest_paths(semantic, eligible, params, explicit_limit=limit is not None)
                if suggested_paths:
                    questions.append("Не удалось уверенно выбрать сценарий. Какое действие вы хотите выполнить?")
                    rephrase_hint = "Если ни один вариант не подходит, переформулируйте запрос своими словами."
                    return plan("needs_clarification")
        if semantic is None or not semantic.accepted or semantic.label == "unsupported":
            reasons.append("Формулировка или дополнительные условия не входят в текущую грамматику. Условия не будут проигнорированы.")
            if semantic is not None:
                reasons.append("Эмбеддинги не выделили достаточно уверенный поддерживаемый сценарий.")
            return plan("unsupported")
    intent = matches[0] if matches else Intent(semantic.label)
    if params.evidence_id and params.request_id:
        questions.append("Выберите исходную запись или request ID, а не оба селектора сразу.")
    if intent in {Intent.OVERVIEW, Intent.TOP, Intent.COUNT, Intent.NEW}:
        if params.window is None:
            questions.append("За какой период искать ошибки?")
        if params.evidence_id or params.request_id:
            questions.append("Для конкретного ID используйте сценарий цепочки или разбора записи.")
    elif intent == Intent.FRESHNESS:
        if params.service or params.window or params.request_id or params.evidence_id:
            questions.append("Проверка свежести сейчас относится ко всему источнику без фильтра сервиса, периода или ID.")
    elif intent == Intent.CHAIN:
        if params.request_id is None:
            questions.append("Укажите global_request_id=... или request_id=....")
        elif params.request_id_kind is None:
            questions.append("Это global или local ID? Укажите global_request_id=... либо request_id=....")
        if params.request_id_kind == "local" and params.service is None:
            questions.append("Для локального request ID укажите сервис.")
        if params.window is None:
            questions.append("Укажите период поиска цепочки.")
        if params.evidence_id:
            questions.append("Для цепочки используйте request ID; для записи — разбор ошибки.")
    else:
        if params.evidence_id is None:
            questions.append("Укажите исходную ошибку как index/document_id.")
        if params.request_id:
            questions.append("Этот сценарий требует ID исходной записи, а не request ID.")
    if limit and intent != Intent.TOP:
        questions.append("Размер топа применим только к сценарию частых ошибок.")
    if not matches:
        if not questions:
            candidate = _canonical_query(intent, params)
            parsed = route(candidate, now=now)
            if parsed.status == "ready" and parsed.intent == intent and parsed.parameters == params:
                semantic = semantic.model_copy(update={"suggested_query": candidate})
        questions.append("Подтвердите намерение новым запросом. Проверьте, что предлагаемая формулировка сохраняет нужные условия.")
        return plan("needs_clarification", intent)
    return plan("needs_clarification" if questions else "ready", intent)


PATH_TITLES = {
    Intent.OVERVIEW: "Обзор групп ошибок",
    Intent.TOP: "Самые частые ошибки",
    Intent.COUNT: "Количество записей ERROR",
    Intent.NEW: "Ошибки без отметки об обработке",
    Intent.FRESHNESS: "Свежесть всего потока логов",
    Intent.CHAIN: "Цепочка по request ID",
    Intent.DETAILS: "Детали записи об ошибке",
    Intent.BEFORE: "События перед ошибкой",
}


def _suggest_paths(match: SemanticMatch, eligible: tuple[Intent, ...], params: Parameters,
                   *, explicit_limit: bool) -> list[SuggestedPath]:
    paths = []
    seen = set()
    for candidate in (match, *match.alternatives):
        intent = candidate.label
        if intent not in eligible or intent in seen:
            continue
        if explicit_limit and intent != Intent.TOP:
            continue
        if intent == Intent.FRESHNESS and (params.window or params.service or params.request_id or params.evidence_id):
            continue
        seen.add(intent)
        paths.append(SuggestedPath(intent=intent, title=PATH_TITLES[intent],
                                   query_template=_canonical_query(intent, params, template=True)))
        if len(paths) == 3:
            break
    return paths


def _canonical_query(intent: Intent, params: Parameters, *, template: bool = False) -> str:
    words = [{
        Intent.OVERVIEW: "Покажи ошибки",
        Intent.TOP: f"Покажи топ {params.limit} ошибок",
        Intent.COUNT: "Сколько ошибок",
        Intent.NEW: "Покажи новые ошибки",
        Intent.FRESHNESS: "Проверь свежесть логов",
        Intent.CHAIN: "Собери цепочку",
        Intent.DETAILS: "Разбери ошибку",
        Intent.BEFORE: "Что было перед ошибкой",
    }[intent]]
    if params.request_id:
        label = "global_request_id" if params.request_id_kind == "global" else "request_id"
        if template and params.request_id_kind is None:
            label = "<global_request_id или request_id>"
        words.append(f"{label}={params.request_id}")
    elif template and intent == Intent.CHAIN:
        words.append("global_request_id=<ID_запроса>")
    if params.evidence_id:
        words.append(params.evidence_id)
    elif template and intent in DOCUMENT_INTENTS:
        words.append("<индекс>/<ID_записи>")
    if params.service:
        words.append(params.service)
    elif template and intent == Intent.CHAIN and params.request_id is not None and params.request_id_kind != "global":
        words.append("<сервис для local ID>")
    if params.window:
        words.append(f"с {params.window.start.isoformat()} до {params.window.end.isoformat()}")
    elif template and intent not in (*DOCUMENT_INTENTS, Intent.FRESHNESS):
        words.append("за <период>")
    return " ".join(words)
