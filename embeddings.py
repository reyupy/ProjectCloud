"""Local Qwen embeddings and cosine retrieval over the Markdown intent catalog."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .requests import DOCUMENT_INTENTS, Intent, SemanticMatch, SemanticQuery, route

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DIMENSIONS = 1024
MODEL_CACHE = Path(".local/embeddings/huggingface")
VECTOR_CACHE = Path(".local/embeddings/catalog-vectors.json")
CATALOG = Path("docs/requests/embedding-examples.md")
QUERY_INSTRUCTION = "Retrieve the matching action for a user's request to investigate OpenStack logs."
DOCUMENT_INSTRUCTION = (
    "For a request about a specific OpenStack error record, retrieve the same intent, "
    "distinguishing its details from the chronological events leading up to the failure."
)
MIN_SCORE = 0.55
MIN_MARGIN = 0.04


class EmbeddingError(RuntimeError):
    """The semantic stage is unavailable or misconfigured."""


def download_model() -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise EmbeddingError("Install the project with the embeddings extra first.") from exc
    return Path(snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, token=False,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
    ))


class QwenEncoder:
    def __init__(self):
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModel, AutoTokenizer

            directory = snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE,
                                          local_files_only=True)
            if not (Path(directory) / "model.safetensors").is_file():
                raise OSError("model weights are missing")
            self.tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left", local_files_only=True,
                                                          trust_remote_code=False)
            self.model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                                   use_safetensors=True, dtype=torch.float32).eval()
        except ImportError as exc:
            raise EmbeddingError("Install the project with the embeddings extra first.") from exc
        except (OSError, ValueError, RuntimeError) as exc:
            raise EmbeddingError("Cannot load local Qwen weights. Run embedding-setup and check the runtime.") from exc
        self.torch = torch

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        # Small batches cap memory on CPU. Left padding leaves the last token valid.
        try:
            with self.torch.inference_mode():
                for offset in range(0, len(texts), 8):
                    inputs = self.tokenizer(texts[offset:offset + 8], padding=True, return_tensors="pt",
                                            truncation=True, max_length=1024)
                    hidden = self.model(**inputs, use_cache=False).last_hidden_state[:, -1]
                    vectors.extend(self.torch.nn.functional.normalize(hidden, dim=-1).tolist())
        except (RuntimeError, ValueError) as exc:
            raise EmbeddingError("Local Qwen failed to encode the request.") from exc
        return vectors


def read_examples(path: Path, split: str) -> list[tuple[str, str]]:
    try:
        rows = path.read_text(encoding="utf-8").splitlines()
        header = rows.index("| Набор | Intent | Фраза |")
        examples = []
        for row in rows[header + 1:]:
            if not row.startswith("|"):
                break
            if not row.startswith(f"| {split} |"):
                continue
            _, label, phrase = (cell.strip() for cell in row.strip("|").split("|", 2))
            if label != "unsupported":
                Intent(label)
            if not phrase:
                raise ValueError("empty phrase")
            examples.append((label, phrase))
    except (OSError, ValueError) as exc:
        raise EmbeddingError("Cannot read embedding examples from the Markdown catalog.") from exc
    if not examples:
        raise EmbeddingError(f"The Markdown catalog has no {split} examples.")
    return examples


def _validated_vectors(vectors, count: int) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("unexpected embedding count")
    for vector in vectors:
        if (not isinstance(vector, list) or len(vector) != DIMENSIONS
                or any(type(value) not in (float, int) or not math.isfinite(value) for value in vector)
                or not math.isclose(math.hypot(*vector), 1.0, abs_tol=0.0001)):
            raise ValueError("invalid Qwen embedding")
    return vectors


class SemanticRouter:
    def __init__(self, catalog: Path = CATALOG, *, encoder=None, cache: Path | None = VECTOR_CACHE):
        self.catalog = catalog
        self.cache = cache
        self.encoder = encoder
        self.examples = []
        self.vectors = []

    def _prepare(self):
        if self.vectors:
            return
        self.examples = read_examples(self.catalog, "reference")
        labels = {label for label, _ in self.examples}
        if labels != {intent.value for intent in Intent} | {"unsupported"}:
            raise EmbeddingError("The embedding catalog must cover all intents and unsupported requests.")
        if self.encoder is None:
            self.encoder = QwenEncoder()
        key = hashlib.sha256(json.dumps([MODEL_ID, MODEL_REVISION, self.examples], ensure_ascii=False).encode()).hexdigest()
        if self.cache is not None:
            try:
                saved = json.loads(self.cache.read_text(encoding="utf-8"))
                if saved["key"] == key:
                    self.vectors = _validated_vectors(saved["vectors"], len(self.examples))
                    return
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                pass
        self.vectors = _validated_vectors(self.encoder.encode([phrase for _, phrase in self.examples]), len(self.examples))
        if self.cache is not None:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.cache.parent, delete=False) as file:
                    temporary = Path(file.name)
                    json.dump({"key": key, "vectors": self.vectors}, file)
                os.replace(temporary, self.cache)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def rank(self, requests: list[SemanticQuery]) -> list[SemanticMatch]:
        if not requests:
            return []
        self._prepare()
        texts = [
            f"Instruct: {DOCUMENT_INSTRUCTION if set(request.intents).issubset(DOCUMENT_INTENTS) else QUERY_INSTRUCTION}"
            f"\nQuery: {request.phrase}"
            for request in requests
        ]
        queries = _validated_vectors(self.encoder.encode(texts), len(requests))
        results = []
        for request, query in zip(requests, queries, strict=True):
            scores: dict[str, float] = {}
            for (label, _), vector in zip(self.examples, self.vectors, strict=True):
                if label != "unsupported" and label not in request.intents:
                    continue
                cosine = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(query, vector, strict=True))))
                scores[label] = max(cosine, scores.get(label, -1.0))
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
            label, score = ranked[0]
            margin = score - ranked[1][1] if len(ranked) > 1 else 0
            results.append(SemanticMatch(
                model=MODEL_ID, label=label, score=score, margin=margin,
                accepted=label != "unsupported" and score >= MIN_SCORE and margin >= MIN_MARGIN,
                alternatives=[{"label": name, "score": value} for name, value in ranked[1:5]],
            ))
        return results

    def __call__(self, request: SemanticQuery) -> SemanticMatch:
        return self.rank([request])[0]


def evaluate_catalog(catalog: Path, split: str = "evaluation") -> dict:
    """Measure suggestions through the real parser, without calling OpenSearch."""
    examples = read_examples(catalog, split)
    router = SemanticRouter(catalog)
    # Fixed reference time for the archived evaluation examples and relative days.
    now = datetime(2026, 11, 22, 9, tzinfo=timezone.utc)
    remaining = {}
    for _, phrase in examples:
        def capture(request):
            remaining[phrase] = request
            return SemanticMatch(model=MODEL_ID, label="unsupported", score=0, margin=0, accepted=False)

        route(phrase, now=now, rank_intent=capture)
    queries = list(dict.fromkeys(remaining.values()))
    scores = dict(zip(queries, router.rank(queries), strict=True))
    results = []
    counts = dict(correct_action=0, correctly_withheld=0, abstained=0, wrong_intent=0, false_positive=0)
    for expected, phrase in examples:
        plan = route(phrase, now=now, rank_intent=scores.__getitem__)
        proposed = plan.semantic is not None and plan.semantic.suggested_query is not None
        predicted = plan.intent.value if plan.intent is not None and (proposed or plan.status == "ready") else "unsupported"
        if expected == "unsupported":
            outcome = "correctly_withheld" if predicted == expected else "false_positive"
        elif predicted == "unsupported":
            outcome = "abstained"
        else:
            outcome = "correct_action" if predicted == expected else "wrong_intent"
        counts[outcome] += 1
        results.append({"phrase": phrase, "expected": expected, "predicted": predicted,
                        "status": plan.status, "proposed": proposed, "outcome": outcome,
                        "parameters": plan.parameters.model_dump(mode="json"),
                        "reasons": plan.reasons, "questions": plan.questions,
                        "suggested_paths": [path.model_dump(mode="json") for path in plan.suggested_paths],
                        "rephrase_hint": plan.rephrase_hint,
                        "match": plan.semantic.model_dump(mode="json") if plan.semantic else None})
    return {"model": MODEL_ID, "model_revision": MODEL_REVISION, "split": split, "min_score": MIN_SCORE,
            "min_margin": MIN_MARGIN, "correct": counts["correct_action"] + counts["correctly_withheld"], "outcomes": counts,
            "total": len(results), "rows": results}
