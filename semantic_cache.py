"""Production-ready Semantic Cache using the official `google-genai` SDK.

Architecture:
    1. Composite Cache Key: Scopes every lookup by `tenant_or_user_id`,
       `model_version`, `system_prompt_hash`, `tool_state_hash`, and normalized
       prompt/embedding vector—never the embedding alone.
    2. Exact-Match Fast Path: Hash lookup on the composite key skips the
       embedding API call on identical scoped queries.
    3. Semantic Lookup: Embeds the query with `gemini-embedding-2` (768 dims) and
       computes vectorized cosine similarity strictly within the matching scope
       and non-expired entries (`now <= created_at + ttl_seconds`).
    4. Cache Miss Fallback: Invokes `gemini-3.8-flash` with the scoped system
       instruction, persists composite key, float32 embedding vector, response
       text, `created_at`, and `ttl_seconds` in SQLite.
    5. TTL & Eviction: Rejects expired hits (`now > created_at + ttl_seconds`),
       prunes expired rows, and enforces LRU capacity (`max_entries`).
    6. Observability: Returns a typed `CacheResult` dataclass with `answer`,
       `cache_status`, `matched_query`, `similarity_score`, `latency_ms`,
       `scope_key`, and `composite_key`.

Dependencies:
    pip install google-genai numpy

Environment:
    export GEMINI_API_KEY="your-api-key"
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_GENERATION_MODEL = "gemini-3.8-flash"
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_SIMILARITY_THRESHOLD = 0.90
DEFAULT_TTL_SECONDS = 3600.0
DEFAULT_MAX_ENTRIES = 1000
DEFAULT_TENANT_ID = "user-default"
DEFAULT_CONFIG_PATH = "cache_config.json"


def load_cache_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load calibrated cache settings (including similarityThreshold) from JSON config."""
    path = Path(config_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        logger.warning("Could not parse %s; falling back to defaults.", config_path)
        return {}

CacheStatus = Literal["EXACT_HIT", "SEMANTIC_HIT", "MISS"]


class SemanticCacheError(RuntimeError):
    """Raised for unrecoverable cache configuration or upstream API failures."""


@dataclass(frozen=True, slots=True)
class CacheResult:
    """Structured observability payload returned for every cache lookup."""

    answer: str
    cache_status: CacheStatus
    matched_query: str | None
    similarity_score: float | None
    latency_ms: float
    scope_key: str
    composite_key: str
    ttl_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_prompt(prompt: str) -> str:
    """Normalize prompt text for exact-match hashing and embedding consistency."""
    return " ".join(prompt.strip().lower().split())


def _sha256_prefix(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _canonicalize_tool_state(tool_state: Any) -> str:
    if tool_state is None:
        return ""
    if isinstance(tool_state, str):
        stripped = tool_state.strip()
        if not stripped:
            return ""
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return stripped
    return json.dumps(tool_state, sort_keys=True, separators=(",", ":"), default=str)


def build_scope_key(
    *,
    tenant_or_user_id: str,
    model_version: str,
    system_prompt: str | None,
    tool_state: Any = None,
) -> tuple[str, str, str]:
    """Return `(scope_key, system_prompt_hash, tool_state_hash)`."""
    tenant = tenant_or_user_id.strip() or DEFAULT_TENANT_ID
    sys_hash = _sha256_prefix((system_prompt or "").strip())
    tool_hash = _sha256_prefix(_canonicalize_tool_state(tool_state))
    scope_key = f"{tenant}|{model_version}|sys:{sys_hash}|tool:{tool_hash}"
    return scope_key, sys_hash, tool_hash


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and a 2D entry matrix.

    Safely returns 0.0 for zero-norm query vectors or zero-norm stored rows.
    """
    if query_vec.ndim != 1 or matrix.ndim != 2 or matrix.shape[0] == 0:
        return np.empty(0, dtype=np.float32)

    q_norm = float(np.linalg.norm(query_vec))
    if not np.isfinite(q_norm) or q_norm == 0.0:
        logger.warning("Encountered zero-norm or non-finite query embedding.")
        return np.zeros(matrix.shape[0], dtype=np.float32)

    row_norms = np.linalg.norm(matrix, axis=1)
    safe_mask = np.isfinite(row_norms) & (row_norms > 0.0)
    scores = np.zeros(matrix.shape[0], dtype=np.float32)

    if np.any(safe_mask):
        dots = matrix[safe_mask] @ query_vec
        raw = dots / (row_norms[safe_mask] * q_norm)
        scores[safe_mask] = np.clip(raw, -1.0, 1.0)

    return scores


class SQLiteVectorStore:
    """Thread-safe SQLite store keyed by composite scope + normalized query."""

    def __init__(self, db_path: str = "semantic_cache.db") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    composite_key     TEXT PRIMARY KEY,
                    scope_key         TEXT NOT NULL,
                    tenant_or_user_id TEXT NOT NULL,
                    model_version     TEXT NOT NULL,
                    system_prompt_hash TEXT NOT NULL,
                    tool_state_hash   TEXT NOT NULL,
                    normalized_query  TEXT NOT NULL,
                    original_query    TEXT NOT NULL,
                    response_text     TEXT NOT NULL,
                    embedding         BLOB NOT NULL,
                    embedding_dim     INTEGER NOT NULL,
                    created_at        REAL NOT NULL,
                    ttl_seconds       REAL NOT NULL,
                    last_accessed_at  REAL NOT NULL,
                    hit_count         INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_scope_created ON cache_entries(scope_key, created_at)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_last_accessed ON cache_entries(last_accessed_at)"
            )
            self._conn.commit()

    def prune_expired(self, now: float) -> int:
        """Delete all entries where `now > created_at + ttl_seconds`."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM cache_entries WHERE ? > (created_at + ttl_seconds)",
                (now,),
            )
            self._conn.commit()
            return cur.rowcount

    def evict_lru(self, max_entries: int) -> int:
        with self._lock:
            count_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM cache_entries"
            ).fetchone()
            total = int(count_row["cnt"]) if count_row else 0
            overflow = total - max_entries
            if overflow <= 0:
                return 0
            cur = self._conn.execute(
                """
                DELETE FROM cache_entries
                WHERE composite_key IN (
                    SELECT composite_key
                    FROM cache_entries
                    ORDER BY last_accessed_at ASC, created_at ASC
                    LIMIT ?
                )
                """,
                (overflow,),
            )
            self._conn.commit()
            return cur.rowcount

    def get_exact(self, composite_key: str, now: float) -> tuple[str, str, float] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT normalized_query, response_text, ttl_seconds
                FROM cache_entries
                WHERE composite_key = ? AND ? <= (created_at + ttl_seconds)
                """,
                (composite_key, now),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                """
                UPDATE cache_entries
                SET last_accessed_at = ?, hit_count = hit_count + 1
                WHERE composite_key = ?
                """,
                (now, composite_key),
            )
            self._conn.commit()
            return str(row["normalized_query"]), str(row["response_text"]), float(row["ttl_seconds"])

    def load_active_vectors(
        self, scope_key: str, now: float, expected_dim: int
    ) -> tuple[list[str], list[str], list[str], list[float], np.ndarray]:
        composite_keys: list[str] = []
        queries: list[str] = []
        answers: list[str] = []
        ttls: list[float] = []
        vectors: list[np.ndarray] = []

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT composite_key, normalized_query, response_text, embedding, embedding_dim, ttl_seconds
                FROM cache_entries
                WHERE scope_key = ? AND ? <= (created_at + ttl_seconds)
                """,
                (scope_key, now),
            ).fetchall()

        for row in rows:
            dim = int(row["embedding_dim"])
            if dim != expected_dim:
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] != expected_dim or not np.all(np.isfinite(vec)):
                continue
            composite_keys.append(str(row["composite_key"]))
            queries.append(str(row["normalized_query"]))
            answers.append(str(row["response_text"]))
            ttls.append(float(row["ttl_seconds"]))
            vectors.append(vec)

        if not vectors:
            return [], [], [], [], np.empty((0, expected_dim), dtype=np.float32)

        return composite_keys, queries, answers, ttls, np.vstack(vectors)

    def record_hit(self, composite_key: str, now: float) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE cache_entries
                SET last_accessed_at = ?, hit_count = hit_count + 1
                WHERE composite_key = ?
                """,
                (now, composite_key),
            )
            self._conn.commit()

    def upsert(
        self,
        *,
        composite_key: str,
        scope_key: str,
        tenant_or_user_id: str,
        model_version: str,
        system_prompt_hash: str,
        tool_state_hash: str,
        normalized_query: str,
        original_query: str,
        response_text: str,
        embedding: np.ndarray,
        now: float,
        ttl_seconds: float,
        max_entries: int,
    ) -> None:
        blob = np.ascontiguousarray(embedding, dtype=np.float32).tobytes()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cache_entries (
                    composite_key, scope_key, tenant_or_user_id, model_version,
                    system_prompt_hash, tool_state_hash, normalized_query,
                    original_query, response_text, embedding, embedding_dim,
                    created_at, ttl_seconds, last_accessed_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(composite_key) DO UPDATE SET
                    original_query   = excluded.original_query,
                    response_text    = excluded.response_text,
                    embedding        = excluded.embedding,
                    embedding_dim    = excluded.embedding_dim,
                    created_at       = excluded.created_at,
                    ttl_seconds      = excluded.ttl_seconds,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    composite_key,
                    scope_key,
                    tenant_or_user_id,
                    model_version,
                    system_prompt_hash,
                    tool_state_hash,
                    normalized_query,
                    original_query,
                    response_text,
                    blob,
                    int(embedding.shape[0]),
                    now,
                    ttl_seconds,
                    now,
                ),
            )
            self._conn.commit()
            self.evict_lru(max_entries)

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM cache_entries")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class GeminiSemanticCache:
    """Two-tier semantic cache scoped by tenant/user, model, system prompt, and tool state."""

    def __init__(
        self,
        *,
        db_path: str = "semantic_cache.db",
        config_path: str = DEFAULT_CONFIG_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        generation_model: str = DEFAULT_GENERATION_MODEL,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        similarity_threshold: float | None = None,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        system_instruction: str | None = None,
        client: genai.Client | None = None,
    ) -> None:
        file_cfg = load_cache_config(config_path)
        if similarity_threshold is None:
            raw_thresh = file_cfg.get("similarityThreshold", DEFAULT_SIMILARITY_THRESHOLD)
            similarity_threshold = float(raw_thresh)

        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0.0, 1.0].")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than 0.")
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than 0.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than 0.")

        api_key = os.environ.get("GEMINI_API_KEY")
        if client is None and not api_key:
            raise SemanticCacheError(
                "GEMINI_API_KEY environment variable is required to initialize google-genai."
            )

        self.client = client or genai.Client(api_key=api_key)
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        self.embedding_dim = embedding_dim
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.system_instruction = system_instruction

        self._lock = threading.RLock()
        self._store = SQLiteVectorStore(db_path)
        # In-memory exact-match fast path: composite_key -> (answer, normalized_query, created_at, ttl_seconds)
        self._exact_map: dict[str, tuple[str, str, float, float]] = {}

    def query(
        self,
        prompt: str,
        *,
        tenant_or_user_id: str = DEFAULT_TENANT_ID,
        system_prompt: str | None = None,
        tool_state: Any = None,
        ttl_seconds: float | None = None,
        bypass_cache: bool = False,
    ) -> CacheResult:
        """Resolve a scoped prompt via exact match, semantic similarity, or Gemini fallback."""
        started = time.perf_counter()

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        effective_ttl = float(ttl_seconds if ttl_seconds is not None else self.ttl_seconds)
        if effective_ttl <= 0:
            raise ValueError("ttl_seconds must be greater than 0.")

        effective_system_prompt = (
            system_prompt if system_prompt is not None else self.system_instruction
        )
        scope_key, sys_hash, tool_hash = build_scope_key(
            tenant_or_user_id=tenant_or_user_id,
            model_version=self.generation_model,
            system_prompt=effective_system_prompt,
            tool_state=tool_state,
        )

        raw_prompt = prompt.strip()
        normalized = normalize_prompt(raw_prompt)
        composite_key = f"{scope_key}::{normalized}"
        now = time.time()

        # Remove expired entries where now > created_at + ttl_seconds
        self._prune_expired(now)

        # Tier 1: Exact-match fast path scoped by composite_key
        if not bypass_cache:
            with self._lock:
                cached = self._exact_map.get(composite_key)
                if cached is not None:
                    answer, cached_query, created_at, entry_ttl = cached
                    if now <= created_at + entry_ttl:
                        self._store.record_hit(composite_key, now)
                        latency_ms = (time.perf_counter() - started) * 1000.0
                        return CacheResult(
                            answer=answer,
                            cache_status="EXACT_HIT",
                            matched_query=cached_query,
                            similarity_score=1.0,
                            latency_ms=round(latency_ms, 2),
                            scope_key=scope_key,
                            composite_key=composite_key,
                            ttl_seconds=entry_ttl,
                        )
                    self._exact_map.pop(composite_key, None)

            persisted = self._store.get_exact(composite_key, now)
            if persisted is not None:
                cached_query, persisted_answer, entry_ttl = persisted
                with self._lock:
                    self._exact_map[composite_key] = (persisted_answer, cached_query, now, entry_ttl)
                latency_ms = (time.perf_counter() - started) * 1000.0
                return CacheResult(
                    answer=persisted_answer,
                    cache_status="EXACT_HIT",
                    matched_query=cached_query,
                    similarity_score=1.0,
                    latency_ms=round(latency_ms, 2),
                    scope_key=scope_key,
                    composite_key=composite_key,
                    ttl_seconds=entry_ttl,
                )

        # Tier 2: Semantic lookup strictly inside matching scope_key and non-expired TTL
        query_embedding = self._embed_text(normalized)
        q_norm = float(np.linalg.norm(query_embedding))

        if not bypass_cache and q_norm > 0.0 and np.isfinite(q_norm):
            lookup_now = time.time()
            comp_keys, queries, answers, ttls, matrix = self._store.load_active_vectors(
                scope_key=scope_key,
                now=lookup_now,
                expected_dim=self.embedding_dim,
            )
            if len(queries) > 0:
                scores = cosine_similarity(query_embedding, matrix)
                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])

                if best_score >= self.similarity_threshold:
                    matched_key = comp_keys[best_idx]
                    matched_query = queries[best_idx]
                    matched_answer = answers[best_idx]
                    matched_ttl = ttls[best_idx]
                    self._store.record_hit(matched_key, lookup_now)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    return CacheResult(
                        answer=matched_answer,
                        cache_status="SEMANTIC_HIT",
                        matched_query=matched_query,
                        similarity_score=round(best_score, 6),
                        latency_ms=round(latency_ms, 2),
                        scope_key=scope_key,
                        composite_key=matched_key,
                        ttl_seconds=matched_ttl,
                    )
        elif not bypass_cache:
            logger.warning("Skipping semantic match due to zero-norm embedding for %r", normalized)

        # Tier 3: Cache miss fallback — generate answer with scoped system instruction
        answer = self._generate_answer(raw_prompt, effective_system_prompt)
        stored_at = time.time()

        if q_norm > 0.0 and np.isfinite(q_norm):
            self._store.upsert(
                composite_key=composite_key,
                scope_key=scope_key,
                tenant_or_user_id=tenant_or_user_id.strip() or DEFAULT_TENANT_ID,
                model_version=self.generation_model,
                system_prompt_hash=sys_hash,
                tool_state_hash=tool_hash,
                normalized_query=normalized,
                original_query=raw_prompt,
                response_text=answer,
                embedding=query_embedding,
                now=stored_at,
                ttl_seconds=effective_ttl,
                max_entries=self.max_entries,
            )

        with self._lock:
            self._exact_map[composite_key] = (answer, normalized, stored_at, effective_ttl)
            self._enforce_exact_map_cap()

        latency_ms = (time.perf_counter() - started) * 1000.0
        return CacheResult(
            answer=answer,
            cache_status="MISS",
            matched_query=None,
            similarity_score=None,
            latency_ms=round(latency_ms, 2),
            scope_key=scope_key,
            composite_key=composite_key,
            ttl_seconds=effective_ttl,
        )

    def _embed_text(self, text: str) -> np.ndarray:
        """Generate a 768-dimensional float32 embedding via `gemini-embedding-2`."""
        try:
            response = self.client.models.embed_content(
                model=self.embedding_model,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.embedding_dim
                ),
            )
        except genai_errors.APIError as exc:
            logger.exception("Gemini embedding API error: %s", exc)
            raise SemanticCacheError(f"Embedding API failed: {exc}") from exc
        except Exception as exc:
            logger.exception("Unexpected embedding error: %s", exc)
            raise SemanticCacheError(f"Embedding request failed: {exc}") from exc

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or not embeddings[0].values:
            raise SemanticCacheError("Embedding API returned an empty vector.")

        vec = np.asarray(embeddings[0].values, dtype=np.float32)
        if vec.shape[0] != self.embedding_dim:
            raise SemanticCacheError(
                f"Expected {self.embedding_dim}-dim embedding, got {vec.shape[0]}."
            )
        if not np.all(np.isfinite(vec)):
            logger.warning("Embedding contains NaN or Inf values; returning zero vector.")
            return np.zeros(self.embedding_dim, dtype=np.float32)
        return vec

    def _generate_answer(self, prompt: str, system_instruction: str | None) -> str:
        """Invoke the fallback generation model (`gemini-3.8-flash`)."""
        config = (
            types.GenerateContentConfig(system_instruction=system_instruction)
            if system_instruction
            else None
        )
        try:
            response = self.client.models.generate_content(
                model=self.generation_model,
                contents=prompt,
                config=config,
            )
        except genai_errors.APIError as exc:
            logger.exception("Gemini generation API error: %s", exc)
            raise SemanticCacheError(f"Generation API failed: {exc}") from exc
        except Exception as exc:
            logger.exception("Unexpected generation error: %s", exc)
            raise SemanticCacheError(f"Generation request failed: {exc}") from exc

        text = (response.text or "").strip()
        if not text:
            raise SemanticCacheError("Generation API returned an empty response.")
        return text

    def _prune_expired(self, now: float) -> None:
        with self._lock:
            expired_keys = [
                k for k, (_, _, created_at, entry_ttl) in self._exact_map.items()
                if now > created_at + entry_ttl
            ]
            for key in expired_keys:
                self._exact_map.pop(key, None)
        self._store.prune_expired(now)

    def _enforce_exact_map_cap(self) -> None:
        while len(self._exact_map) > self.max_entries:
            oldest_key = min(self._exact_map, key=lambda k: self._exact_map[k][2])
            self._exact_map.pop(oldest_key, None)

    def clear(self) -> None:
        with self._lock:
            self._exact_map.clear()
        self._store.clear()

    def close(self) -> None:
        self._store.close()


def _print_case(label: str, prompt: str, result: CacheResult) -> None:
    score_display = (
        f"{result.similarity_score:.4f}" if result.similarity_score is not None else "N/A"
    )
    print(f"\n[{label}]")
    print(f"  Prompt          : {prompt!r}")
    print(f"  Scope Key       : {result.scope_key}")
    print(f"  Cache Status    : {result.cache_status}")
    print(f"  Matched Query   : {result.matched_query!r}")
    print(f"  Similarity Score: {score_display}")
    print(f"  Latency         : {result.latency_ms:.2f} ms")
    print(f"  Answer          : {result.answer[:140]}{'...' if len(result.answer) > 140 else ''}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    cache = GeminiSemanticCache(
        db_path=":memory:",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        generation_model=DEFAULT_GENERATION_MODEL,
        embedding_dim=768,
        similarity_threshold=0.90,
        ttl_seconds=3600,
        max_entries=1000,
        system_instruction="Respond concisely in 1-2 factual sentences.",
    )

    try:
        # 1. Initial miss
        q1 = "How do I reset my password?"
        r1 = cache.query(q1, tenant_or_user_id="user-alice")
        _print_case("1. Initial MISS (user-alice)", q1, r1)

        # 2. Exact hit (same scope)
        q2 = "   how do i reset my password?  "
        r2 = cache.query(q2, tenant_or_user_id="user-alice")
        _print_case("2. Exact HIT (user-alice)", q2, r2)

        # 3. Paraphrased semantic hit (same scope)
        q3 = "I forgot my login password, how can I change it?"
        r3 = cache.query(q3, tenant_or_user_id="user-alice")
        _print_case("3. Semantic HIT (user-alice)", q3, r3)

        # 4. Distant query miss
        q4 = "What is the boiling point of liquid nitrogen in Celsius?"
        r4 = cache.query(q4, tenant_or_user_id="user-alice")
        _print_case("4. Distant Query MISS", q4, r4)

        # 5. Subtle-difference query (threshold sensitivity note)
        # Raise similarity_threshold to 0.93-0.96 for high-precision domains
        # (auth, billing, compliance) if this matches the general login answer.
        q5 = "How do I reset my billing password?"
        r5 = cache.query(q5, tenant_or_user_id="user-alice")
        _print_case("5. Subtle-Difference Check", q5, r5)

        # 6. Composite key isolation — same prompt, different user ID -> MISS
        r6 = cache.query(q1, tenant_or_user_id="user-bob")
        _print_case("6. Different User Scope MISS (user-bob)", q1, r6)

        # 7. Composite key isolation — same user, different system prompt -> MISS
        r7 = cache.query(
            q1,
            tenant_or_user_id="user-alice",
            system_prompt="Answer as a security auditor listing risks first.",
        )
        _print_case("7. Different System Prompt Scope MISS", q1, r7)
    finally:
        cache.close()
