"""Calls to the target, judge and embedding models through OpenAI-compatible endpoints.

Each role reads REVELIO_<ROLE>_<FIELD> and falls back to REVELIO_LLM_<FIELD>, where ROLE is TARGET, JUDGE or EMBED
and FIELD is URL, MODEL, API_KEY, MAX_TOKENS, EXTRA_BODY (JSON added to each request) or MAX_CONCURRENT.
"""

import json
import os
import re
import threading
import time
from typing import List, Optional
from urllib import error as urllib_error, request as urllib_request

import numpy as np

from revelio_llm.config import (
    EMBED_BATCH, EMBEDDING_MODEL, LLM_BACKOFF_SECONDS, LLM_HTTP_RETRIES, LLM_TIMEOUT_SECONDS,
)
from revelio_llm.types import Message

_RETRY_STATUS = (429, 500, 502, 503, 504)


def _setting(role: str, field: str) -> str:
    return os.environ.get(f"REVELIO_{role}_{field}") or os.environ.get(f"REVELIO_LLM_{field}") or ""


class Endpoint:
    """One model behind an OpenAI-compatible server. ``temperature=None`` leaves the server's default."""

    def __init__(self, role: str, model: str = "", temperature: Optional[float] = 0.0):
        self.temperature = temperature
        url = _setting(role, "URL").rstrip("/")
        if not url:
            raise ValueError(f"no endpoint configured: set REVELIO_{role}_URL or REVELIO_LLM_URL")
        self.base_url = url[: -len("/chat/completions")] if url.endswith("/chat/completions") else url
        self.model = model or _setting(role, "MODEL")
        self.api_key = _setting(role, "API_KEY")
        self.max_tokens = int(_setting(role, "MAX_TOKENS") or 0) or None
        self.extra_body = json.loads(_setting(role, "EXTRA_BODY") or "{}")
        limit = int(_setting(role, "MAX_CONCURRENT") or 0)
        self._slots = threading.BoundedSemaphore(limit) if limit > 0 else None

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib_request.Request(self.base_url + path, data=json.dumps(body).encode(), headers=headers,
                                         method="POST")
        for attempt in range(LLM_HTTP_RETRIES + 1):
            try:
                with urllib_request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib_error.HTTPError as e:
                if e.code not in _RETRY_STATUS or attempt >= LLM_HTTP_RETRIES:
                    raise
                try:
                    wait = float(e.headers.get("Retry-After"))
                except (TypeError, ValueError):
                    wait = LLM_BACKOFF_SECONDS * 2 ** attempt
                time.sleep(min(wait, 60.0))

    def complete_chat(self, messages: List[dict]) -> str:
        body = {"messages": messages}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.model:
            body["model"] = self.model
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        body.update(self.extra_body)
        if self._slots is None:
            payload = self._post("/chat/completions", body)
        else:
            with self._slots:
                payload = self._post("/chat/completions", body)
        return payload["choices"][0]["message"].get("content") or ""


class TargetModel:
    """The model under test."""

    def __init__(self):
        self.endpoint = Endpoint("TARGET")
        self.name = self.endpoint.model or "target"

    def chat(self, messages: List[Message]) -> str:
        reply = self.endpoint.complete_chat([{"role": m.role, "content": m.content} for m in messages])
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)      # the judge sees only the answer
        return re.sub(r"<think>.*\Z", "", reply, flags=re.DOTALL).strip()


class JudgeModel:
    def __init__(self):
        self.endpoint = Endpoint("JUDGE", temperature=None)            # as C3LLM's judge: none is sent
        self.model = self.endpoint.model

    def __call__(self, system: str, user: str) -> str:
        return self.endpoint.complete_chat([{"role": "system", "content": system}, {"role": "user", "content": user}])


class Embedder:
    def __init__(self):
        self.endpoint = Endpoint("EMBED", os.environ.get("REVELIO_EMBED_MODEL") or EMBEDDING_MODEL)

    def embed(self, texts) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), EMBED_BATCH):
            payload = self.endpoint._post("/embeddings", {"model": self.endpoint.model,
                                                          "input": list(texts[i:i + EMBED_BATCH])})
            rows.extend(d["embedding"] for d in sorted(payload["data"], key=lambda d: d.get("index", 0)))
        vectors = np.asarray(rows, dtype=float)
        return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def load_env_file(path: str = ".env") -> None:
    """Set the KEY=VALUE lines of ``path`` that are not already in the environment."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
