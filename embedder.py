"""
embedder.py — the ONLY module in ArogyaDisha that talks to an AI model.

Model: bharatgenai/Param2-Embedding-1.4B (BharatGen Param 2 Embedding)

Hackathon compliance
--------------------
* Every HTTP request to the Param 2 Embedding API happens inside exactly ONE
  function: ``Param2Embedder._post_embeddings``. Nothing else in the project
  imports ``requests`` or opens a network connection.
* No other model of any kind is used. After embedding, everything is plain
  deterministic numpy math: L2 normalisation, Matryoshka truncation, cosine
  similarity, thresholds and rule-based filtering.
* ``CharNgramFallback`` below is NOT a model: it is a fixed, hand-written
  hashing function (character n-grams -> md5 bucket -> count), with no
  learned weights. It only runs when the Param 2 API is unreachable AND the
  query is not in the pre-computed cache, and the UI says so clearly.

Offline resilience (API key expires 17 Dec 2026, 18:00 IST)
-----------------------------------------------------------
Query embedding resolution order:
  1. ``data/sample_queries_cache.json`` (Param 2 vectors pre-computed by
     ``build_index.py`` for every 1-click sample and all 50 benchmark queries)
  2. Live Param 2 API (if a key is configured and it has not expired)
  3. Deterministic character n-gram fallback (clearly labelled in the UI)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

try:  # python-dotenv is optional at import time; requirements.txt installs it
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # pragma: no cover
    pass

log = logging.getLogger("arogyadisha.embedder")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_PATH = DATA_DIR / "sample_queries_cache.json"

DEFAULT_MODEL = "bharatgenai/Param2-Embedding-1.4B"
NATIVE_DIM = 2048
MATRYOSHKA_DIMS = (2048, 1024, 512, 256)

IST = timezone(timedelta(hours=5, minutes=30))
API_KEY_EXPIRY = datetime(2026, 12, 17, 18, 0, 0, tzinfo=IST)

# Query-side instructions (documents are embedded WITHOUT an instruction)
INSTRUCTIONS: Dict[str, str] = {
    "redflag": (
        "Given a patient symptom description in any Indian language, "
        "match against acute medical emergency warning signs"
    ),
    "triage": (
        "Given a patient symptom description in any Indian language, retrieve the matching "
        "hospital OPD department and doctor-verified Indian clinical guidance"
    ),
    "lab": (
        "Given a clinical lab test or diagnosis term, retrieve its verified "
        "patient-friendly explanation and specialist referral"
    ),
}

SOURCE_LIVE = "live"
SOURCE_CACHE = "cache"
SOURCE_NGRAM = "ngram"


# ---------------------------------------------------------------------------
# Pure math helpers (no model)
# ---------------------------------------------------------------------------

def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation: v / ||v||. Works for 1-D and 2-D arrays."""
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def matryoshka_slice(v: np.ndarray, dim: int) -> np.ndarray:
    """Keep the first ``dim`` Matryoshka dimensions and re-normalise."""
    v = np.asarray(v, dtype=np.float32)
    if dim is None or dim >= v.shape[-1]:
        return l2_normalize(v)
    return l2_normalize(v[..., :dim])


def normalize_text(text: str) -> str:
    """Canonical form used as the cache key (NFC, trimmed, single spaces)."""
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def api_key_expired(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now(tz=IST)
    return now >= API_KEY_EXPIRY


# ---------------------------------------------------------------------------
# Deterministic, model-free fallback
# ---------------------------------------------------------------------------

class CharNgramFallback:
    """Hashed character 2-4 gram bag-of-features. Fixed rules, no learning.

    Used only when Param 2 vectors are unavailable for a query. Its vectors
    live in their own space and are only ever compared with n-gram vectors
    of the knowledge-base documents (built on the fly from the same function).
    """

    def __init__(self, dim: int = NATIVE_DIM, ngram_range=(2, 4)):
        self.dim = dim
        self.ngram_range = ngram_range

    def _features(self, text: str) -> Iterable[str]:
        text = normalize_text(text).lower()
        for token in re.findall(r"\w+", text):
            padded = f" {token} "
            yield "w:" + token
            for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
                for i in range(max(1, len(padded) - n + 1)):
                    yield padded[i:i + n]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = hashlib.md5(feat.encode("utf-8")).digest()
                bucket = int.from_bytes(h[:4], "little") % self.dim
                sign = 1.0 if h[4] & 1 else -1.0
                out[row, bucket] += sign
            # sublinear term weighting keeps long texts from dominating
            out[row] = np.sign(out[row]) * np.log1p(np.abs(out[row]))
        return l2_normalize(out)


# ---------------------------------------------------------------------------
# Pre-computed query cache
# ---------------------------------------------------------------------------

class QueryCache:
    """Param 2 query vectors keyed by (task, normalised text)."""

    def __init__(self, path: Path = CACHE_PATH):
        self.path = Path(path)
        self.meta: dict = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self.load()

    @staticmethod
    def key(task: str, text: str) -> str:
        return f"{task}::{normalize_text(text)}"

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not read %s: %s", self.path, exc)
            return
        self.meta = {k: v for k, v in payload.items() if k != "entries"}
        for e in payload.get("entries", []):
            self._vectors[self.key(e["task"], e["text"])] = l2_normalize(np.asarray(e["vector"], dtype=np.float32))

    def get(self, task: str, text: str) -> Optional[np.ndarray]:
        return self._vectors.get(self.key(task, text))

    def put(self, task: str, text: str, vector: np.ndarray) -> None:
        self._vectors[self.key(task, text)] = l2_normalize(vector)

    def __len__(self) -> int:
        return len(self._vectors)

    def save(self, model: str, extra_meta: Optional[dict] = None) -> None:
        entries = []
        for k, v in self._vectors.items():
            task, text = k.split("::", 1)
            entries.append({"task": task, "text": text, "vector": [round(float(x), 6) for x in v]})
        payload = {
            "model": model,
            "dim": int(next(iter(self._vectors.values())).shape[0]) if self._vectors else 0,
            "instructions": INSTRUCTIONS,
            "created_at": datetime.now(tz=IST).isoformat(),
            **(extra_meta or {}),
            "entries": entries,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# The Param 2 client
# ---------------------------------------------------------------------------

class Param2APIError(RuntimeError):
    def __init__(self, message: str, retryable: bool = False, status: Optional[int] = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass
class QueryEmbedding:
    vector: np.ndarray
    source: str          # "cache" | "live" | "ngram"
    notice: str = ""


class Param2Embedder:
    """Client for bharatgenai/Param2-Embedding-1.4B via an OpenAI-compatible API.

    Environment (.env):
        BHARATGEN_API_BASE  e.g. https://<host>/v1   (``/embeddings`` is appended)
        BHARATGEN_API_KEY   event API key (expires 17 Dec 2026, 18:00 IST)
        BHARATGEN_MODEL     bharatgenai/Param2-Embedding-1.4B
    Optional:
        AROGYADISHA_OFFLINE=1        never call the API (judging / demo mode)
        AROGYADISHA_IGNORE_EXPIRY=1  try the API even after the expiry time
    """

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_path: Path = CACHE_PATH,
        timeout: float = 30.0,
        max_retries: int = 4,
        backoff_base: float = 1.0,
    ):
        self.api_base = (api_base or os.getenv("BHARATGEN_API_BASE", "")).strip().rstrip("/")
        self.api_key = (api_key or os.getenv("BHARATGEN_API_KEY", "")).strip()
        self.model = (model or os.getenv("BHARATGEN_MODEL", "") or DEFAULT_MODEL).strip()
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.cache = QueryCache(cache_path)
        self.fallback = CharNgramFallback()
        self._live_disabled_reason: Optional[str] = None
        self.call_log: List[dict] = []   # in-memory audit trail of API calls this process made

    # -- status -------------------------------------------------------------
    @property
    def endpoint(self) -> str:
        if not self.api_base:
            return ""
        return self.api_base if self.api_base.endswith("/embeddings") else f"{self.api_base}/embeddings"

    def live_status(self) -> tuple[bool, str]:
        if os.getenv("AROGYADISHA_OFFLINE", "").strip() == "1":
            return False, "Offline mode forced (AROGYADISHA_OFFLINE=1)."
        if not self.api_base or not self.api_key:
            return False, "No BHARATGEN_API_BASE / BHARATGEN_API_KEY configured."
        if api_key_expired() and os.getenv("AROGYADISHA_IGNORE_EXPIRY", "").strip() != "1":
            return False, "Event API key expired (17 Dec 2026, 18:00 IST)."
        if self._live_disabled_reason:
            return False, self._live_disabled_reason
        return True, "Live Param 2 API configured."

    @property
    def live_available(self) -> bool:
        return self.live_status()[0]

    # -- THE ONLY NETWORK CALL IN THE PROJECT --------------------------------
    def _post_embeddings(
        self,
        texts: Sequence[str],
        instruction: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> np.ndarray:
        """POST {BHARATGEN_API_BASE}/embeddings — the single Param 2 call site.

        Payload (OpenAI-compatible): model, input, optional instruction,
        optional dimensions. Retries with exponential backoff on network
        errors, HTTP 429 and 5xx. Returns an L2-normalised float32 matrix.
        """
        import requests  # imported here so no other code path can reach the network

        payload: dict = {"model": self.model, "input": list(texts)}
        if instruction:
            payload["instruction"] = instruction
        if dimensions:
            payload["dimensions"] = int(dimensions)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            started = time.time()
            try:
                resp = requests.post(self.endpoint, json=payload, headers=headers, timeout=self.timeout)
                self.call_log.append({
                    "endpoint": self.endpoint, "n_inputs": len(texts), "instruction": bool(instruction),
                    "dimensions": dimensions, "status": resp.status_code,
                    "latency_ms": int((time.time() - started) * 1000),
                })
                if resp.status_code == 200:
                    body = resp.json()
                    data = sorted(body["data"], key=lambda d: d.get("index", 0))
                    if len(data) != len(texts):
                        raise Param2APIError(f"Expected {len(texts)} embeddings, got {len(data)}")
                    return l2_normalize(np.asarray([d["embedding"] for d in data], dtype=np.float32))
                retryable = resp.status_code == 429 or resp.status_code >= 500
                raise Param2APIError(
                    f"Param 2 API HTTP {resp.status_code}: {resp.text[:200]}",
                    retryable=retryable, status=resp.status_code,
                )
            except requests.RequestException as exc:  # timeouts, DNS, connection resets
                last_err = Param2APIError(f"Network error: {exc}", retryable=True)
            except Param2APIError as exc:
                last_err = exc
            except (ValueError, KeyError, TypeError) as exc:  # malformed JSON
                last_err = Param2APIError(f"Malformed API response: {exc}", retryable=False)

            if not getattr(last_err, "retryable", False) or attempt == self.max_retries:
                break
            time.sleep(self.backoff_base * (2 ** attempt))

        if isinstance(last_err, Param2APIError) and last_err.status in (401, 403):
            self._live_disabled_reason = "API key rejected (401/403) — likely expired; using offline cache."
        raise last_err  # type: ignore[misc]

    # -- public API -----------------------------------------------------------
    def embed_documents(self, texts: Sequence[str], batch_size: int = 16,
                        dimensions: Optional[int] = None) -> np.ndarray:
        """Embed knowledge-base documents WITHOUT an instruction (asymmetric retrieval)."""
        ok, why = self.live_status()
        if not ok:
            raise Param2APIError(f"Cannot embed documents: {why}")
        chunks = [self._post_embeddings(texts[i:i + batch_size], None, dimensions)
                  for i in range(0, len(texts), batch_size)]
        return np.vstack(chunks)

    def embed_queries_live(self, texts: Sequence[str], task: str, batch_size: int = 16,
                           dimensions: Optional[int] = None) -> np.ndarray:
        """Embed queries WITH the task instruction (used by build_index.py to fill the cache)."""
        ok, why = self.live_status()
        if not ok:
            raise Param2APIError(f"Cannot embed queries: {why}")
        instr = INSTRUCTIONS[task]
        chunks = [self._post_embeddings(texts[i:i + batch_size], instr, dimensions)
                  for i in range(0, len(texts), batch_size)]
        return np.vstack(chunks)

    def embed_query(self, text: str, task: str) -> QueryEmbedding:
        """Resolve one query vector: cache -> live API -> n-gram fallback."""
        if task not in INSTRUCTIONS:
            raise ValueError(f"Unknown task {task!r}")
        cached = self.cache.get(task, text)
        if cached is not None:
            return QueryEmbedding(cached, SOURCE_CACHE, "Pre-computed Param 2 vector (offline cache).")

        ok, why = self.live_status()
        if ok:
            try:
                vec = self._post_embeddings([normalize_text(text)], INSTRUCTIONS[task])[0]
                self.cache.put(task, text, vec)
                return QueryEmbedding(vec, SOURCE_LIVE, "Live Param 2 Embedding API.")
            except Param2APIError as exc:
                why = str(exc)
                log.warning("Live embedding failed, falling back: %s", exc)

        vec = self.fallback.embed([text])[0]
        return QueryEmbedding(
            vec, SOURCE_NGRAM,
            f"Param 2 API unavailable ({why}). Using deterministic character n-gram "
            "matching (no AI model). Try a 1-click sample for full Param 2 results.",
        )
