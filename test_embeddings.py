import json
from datetime import datetime

import pytest

from cloudru_monitor.cli import main
from cloudru_monitor.embeddings import CATALOG, DIMENSIONS, DOCUMENT_INSTRUCTION, MODEL_ID, SemanticRouter, read_examples
from cloudru_monitor.requests import DOCUMENT_INTENTS, Intent, SemanticMatch, SemanticQuery, route

NOW = datetime.fromisoformat("2026-11-22T12:00:00+03:00")


def count_match(query):
    assert "nova" not in query.phrase and "за час" not in query.phrase
    return SemanticMatch(model=MODEL_ID, label=Intent.COUNT, score=0.8, margin=0.2, accepted=True)


def test_rules_skip_encoder_and_semantic_suggestion_requires_confirmation():
    def unexpected(phrase):
        pytest.fail(f"Unexpected semantic call for {phrase!r}")

    for text, status in [
        ("Покажи ошибки Nova за час", "ready"),
        ("Покажи ошибки Nova", "needs_clarification"),
        ("Выведи ошибки Nova за 0 часов", "needs_clarification"),
        ("Перезапусти Nova", "unsupported"),
        ("Найди ошибки кроме Nova за час", "unsupported"),
        ("Покажи ошибки с HTTP 503 за час", "unsupported"),
        ("Какие WARN были за час?", "unsupported"),
        ("Найди ошибки на хосте node17 за час", "unsupported"),
    ]:
        assert route(text, now=NOW, rank_intent=unexpected).status == status

    suggestion = route("Назови суммарное количество сообщений об ошибках Nova за час",
                       now=NOW, rank_intent=count_match)
    assert suggestion.status == "needs_clarification"
    assert suggestion.intent == Intent.COUNT
    confirmed = route(suggestion.semantic.suggested_query, now=NOW, rank_intent=unexpected)
    assert confirmed.status == "ready"
    assert confirmed.parameters == suggestion.parameters


def test_missing_parameters_cannot_be_guessed():
    plan = route("Назови суммарное количество сообщений об ошибках Nova", now=NOW, rank_intent=count_match)
    assert plan.status == "needs_clarification"
    assert plan.parameters.window is None
    assert plan.semantic.suggested_query is None


def test_similarity_cannot_override_explicit_document_selector():
    plan = route("Назови подробности сбоя flog-test/record", now=NOW, rank_intent=count_match)
    assert plan.status == "unsupported"
    assert not plan.semantic.accepted
    assert plan.semantic.suggested_query is None


def test_semantic_ask_cannot_open_opensearch_without_confirmation(monkeypatch, capsys):
    from cloudru_monitor import cli, embeddings

    monkeypatch.setattr(embeddings, "SemanticRouter", lambda catalog: count_match)
    monkeypatch.setattr(cli, "load_env", lambda *args: pytest.fail("Semantic suggestions must not execute"))
    assert main(["ask", "Назови количество записей с ошибками Nova за час", "--semantic"]) == 2
    assert "needs_clarification" in capsys.readouterr().out


def unit_vector(index):
    result = [0.0] * DIMENSIONS
    result[index] = 1.0
    return result


def test_intents_rank_by_distinct_labels_and_reuse_catalog_vectors(tmp_path):
    references = dict((phrase, label) for label, phrase in read_examples(CATALOG, "reference"))
    labels = {label: index for index, label in enumerate(sorted(set(references.values())))}
    cache = tmp_path / "vectors.json"

    class Encoder:
        calls = []

        def encode(self, phrases):
            self.calls.append(phrases[0].startswith("Instruct:"))
            return [unit_vector(labels[phrase.split("\nQuery: ")[1] if phrase.startswith("Instruct:")
                                       else references[phrase]]) for phrase in phrases]

    encoder = Encoder()
    first = SemanticRouter(encoder=encoder, cache=cache)
    match = first(SemanticQuery("errors.count"))
    assert (match.label, match.score, match.margin, match.accepted) == (Intent.COUNT, 1.0, 1.0, True)
    assert len({item.label for item in match.alternatives}) == 4
    second = SemanticRouter(encoder=encoder, cache=cache)
    assert not second(SemanticQuery("unsupported")).accepted
    assert encoder.calls == [False, True, True]


def test_tie_is_not_an_accepted_suggestion():
    class Encoder:
        def encode(self, phrases):
            return [unit_vector(0) for _ in phrases]

    match = SemanticRouter(encoder=Encoder(), cache=None)(SemanticQuery("Что-то про ошибки"))
    assert match.margin == 0
    assert not match.accepted


@pytest.mark.parametrize("score,accepted", [(0.54, False), (0.55, True)])
def test_absolute_score_gate_applies_even_with_a_clear_winner(score, accepted):
    references = {phrase: label for label, phrase in read_examples(CATALOG, "reference")}

    class Encoder:
        def encode(self, phrases):
            vectors = []
            for phrase in phrases:
                vector = unit_vector(0 if phrase.startswith("Instruct:") else 1)
                if not phrase.startswith("Instruct:") and references[phrase] == Intent.COUNT:
                    vector[0], vector[1] = score, (1 - score * score) ** 0.5
                vectors.append(vector)
            return vectors

    match = SemanticRouter(encoder=Encoder(), cache=None)(SemanticQuery("Сколько сообщений об ошибках"))
    assert match.label == Intent.COUNT and match.accepted is accepted


@pytest.mark.parametrize("negative_score,expected", [(0.3, Intent.BEFORE), (0.9, "unsupported")])
def test_document_prompt_and_rank_keep_only_compatible_intents_and_rejection(negative_score, expected):
    references = {phrase: label for label, phrase in read_examples(CATALOG, "reference")}

    class Encoder:
        def encode(self, phrases):
            vectors = []
            for phrase in phrases:
                if phrase.startswith("Instruct:"):
                    assert phrase.startswith(f"Instruct: {DOCUMENT_INSTRUCTION}\nQuery: ")
                    assert "flog-test/record" not in phrase
                    vectors.append(unit_vector(0))
                    continue
                score = {"errors.count": 1, "error.before": 0.8, "unsupported": negative_score}.get(references[phrase], 0)
                vector = [0.0] * DIMENSIONS
                vector[0], vector[1] = score, (1 - score * score) ** 0.5
                vectors.append(vector)
            return vectors

    ranker = SemanticRouter(encoder=Encoder(), cache=None)
    plan = route("Восстанови историю событий перед сбоем flog-test/record", now=NOW, rank_intent=ranker)
    assert plan.semantic.label == expected
    assert all(item.label in {*DOCUMENT_INTENTS, "unsupported"} for item in plan.semantic.alternatives)
    if expected == "unsupported":
        assert plan.status == "unsupported"
    else:
        assert plan.status == "needs_clarification"
        assert route(plan.semantic.suggested_query, now=NOW).intent == Intent.BEFORE


def test_embedding_eval_writes_json(monkeypatch, tmp_path):
    from cloudru_monitor import embeddings

    monkeypatch.setattr(embeddings, "evaluate_catalog", lambda catalog, split: {"correct": 8, "total": 13})
    output = tmp_path / "evaluation.json"
    assert main(["embedding-eval", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {"correct": 8, "total": 13}


def test_benchmark_reads_phrase_table_and_ignores_results_table():
    for split in ("evaluation", "challenge", "contrast", "engineering-dev", "engineering-review", "engineering-audit"):
        examples = read_examples(CATALOG, split)
        assert {label for label, _ in examples} == {intent.value for intent in Intent} | {"unsupported"}


@pytest.mark.parametrize("text,reason", [
    ("Сколько ошибок Nova с кодом 504 за час?", "HTTP-коду"),
    ("Покажи ошибки за час, содержащие timeout", "содержимому"),
    ("Сколько ошибок Nova без request ID за час?", "отрицательные фильтры"),
    ("Сколько ошибок Nova за час по каждому хосту?", "разбивка"),
    ("Ранжируй ошибки Nova по числу затронутых пользователей за вчера", "рейтинг"),
    ("Найди хронологию global_request_id=test-123 за час, оставь только ошибки", "всех уровней"),
    ("Назови первопричину сбоя flog-test/record", "первопричины"),
    ("Что было после сбоя flog-test/record?", "событий после"),
])
def test_semantic_similarity_cannot_discard_unsupported_operation(text, reason):
    def tempting_match(query):
        pytest.fail(f"Unsupported operation reached semantic ranking: {query!r}")

    plan = route(text, now=NOW, rank_intent=tempting_match)
    assert plan.status == "unsupported" and plan.intent is None and plan.semantic is None
    assert any(reason in message for message in plan.reasons)


@pytest.mark.parametrize("text,expected,limit", [
    ("Нужна пятёрка самых частых сбоев за 2 часа", Intent.TOP, 5),
    ("Дай итоговое число ошибок Nova за вчера", Intent.COUNT, 10),
    ("Вчерашние ошибки Keystone, которые ждут подтверждения", Intent.NEW, 10),
    ("Что шло перед этой записью flog-test/record?", Intent.BEFORE, 10),
])
def test_explicit_operation_narrows_the_candidates_and_roundtrips_parameters(text, expected, limit):
    def scoped(query):
        assert query.intents == (expected,)
        return SemanticMatch(model=MODEL_ID, label=expected, score=0.8, margin=0.2, accepted=True)

    suggestion = route(text, now=NOW, rank_intent=scoped)
    assert suggestion.status == "needs_clarification"
    confirmed = route(suggestion.semantic.suggested_query, now=NOW)
    assert confirmed.status == "ready" and confirmed.intent == expected
    assert confirmed.parameters == suggestion.parameters
    assert confirmed.parameters.limit == limit
    if expected == Intent.NEW:
        assert confirmed.parameters.window.start.day == 21 and confirmed.parameters.window.end.hour == 0


@pytest.mark.parametrize("text", [
    "Каково число уникальных request ID с ошибками Nova за час?",
    "Сколько уникальных запросов стояло за всеми ERROR Nova за час?",
    "Топ ошибок Keystone по доле неуспешных запросов за час",
    "За час какие ошибки Nova уже разобрали и подтвердили?",
    "Нужны переходы вызова global_request_id=test-123 за час только с таймингами span",
    "Сколько дней назад перестали писать в Loki?",
])
def test_nearby_engineering_actions_are_not_substituted_for_available_ones(text):
    plan = route(text, now=NOW, rank_intent=lambda _: pytest.fail("Unsupported request reached Qwen"))
    assert plan.status == "unsupported" and plan.intent is None


@pytest.mark.parametrize("score,margin", [(0.42, 0.1), (0.7, 0.01)])
def test_uncertain_semantic_match_offers_three_ranked_paths_without_execution(score, margin, monkeypatch, capsys):
    from cloudru_monitor import cli, embeddings

    def rank(query):
        return SemanticMatch(model=MODEL_ID, label=Intent.OVERVIEW, score=score, margin=margin, accepted=False,
                             alternatives=[
                                 {"label": "unsupported", "score": score - margin},
                                 {"label": Intent.COUNT, "score": score - 0.11},
                                 {"label": Intent.FRESHNESS, "score": score - 0.12},
                                 {"label": Intent.TOP, "score": score - 0.13},
                             ])

    monkeypatch.setattr(embeddings, "SemanticRouter", lambda catalog: rank)
    monkeypatch.setattr(cli, "load_env", lambda *_: pytest.fail("Offering choices must not connect to OpenSearch"))
    assert cli.main(["ask", "Какая картина с ошибками Nova за час?", "--semantic",
                     "--now", NOW.isoformat()]) == 2
    result = json.loads(capsys.readouterr().out)
    plan = result["plan"]
    assert result["status"] == "needs_clarification" and result["source"] is None
    assert plan["intent"] is None and plan["semantic"]["suggested_query"] is None
    assert [item["intent"] for item in plan["suggested_paths"]] == [Intent.OVERVIEW, Intent.COUNT, Intent.TOP]
    assert list(plan)[-1] == "rephrase_hint" and "переформулируйте" in plan["rephrase_hint"]
    for option in plan["suggested_paths"]:
        selected = route(option["query_template"], now=NOW)
        assert selected.status == "ready" and selected.intent == option["intent"]
        assert selected.parameters.service == "nova" and selected.parameters.window.end == NOW


def test_uncertain_document_match_only_offers_paths_that_keep_its_selector():
    def rank(query):
        assert query.intents == DOCUMENT_INTENTS
        return SemanticMatch(model=MODEL_ID, label=Intent.DETAILS, score=0.66, margin=0.01, accepted=False,
                             alternatives=[{"label": Intent.BEFORE, "score": 0.65}])

    plan = route("Как там было с этим сбоем flog-test/record?", now=NOW, rank_intent=rank)
    assert plan.status == "needs_clarification" and len(plan.suggested_paths) == 2
    assert all(path.query_template.endswith("flog-test/record") for path in plan.suggested_paths)


def test_unsupported_winner_does_not_offer_paths():
    def rank(query):
        return SemanticMatch(model=MODEL_ID, label="unsupported", score=0.64, margin=0.01, accepted=False,
                             alternatives=[{"label": Intent.COUNT, "score": 0.63}])

    plan = route("Сколько классических фильмов выпустили за час?", now=NOW, rank_intent=rank)
    assert plan.status == "unsupported"
    assert not plan.suggested_paths and plan.rephrase_hint is None


def test_bare_time_window_does_not_make_an_unrelated_request_a_log_query():
    def rank(query):
        return SemanticMatch(model=MODEL_ID, label=Intent.OVERVIEW, score=0.446, margin=0.012, accepted=False)

    plan = route("Какие настолки можно купить на двоих за час?", now=NOW, rank_intent=rank)
    assert plan.status == "unsupported" and not plan.suggested_paths
