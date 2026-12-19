"""Local embeddings and a small vector index, ready for semantic memory and retrieval.

Vane computes its own search embeddings. This module serves Alfred's own data.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from alfred.files import replace_file

QUERY_INSTRUCTION = "Given a user request in any language, retrieve passages that help to answer it"


class OllamaEmbedder:
    def __init__(self, model: str = "qwen3-embedding:0.6b", instruction: str = QUERY_INSTRUCTION, client=None):
        self.model = model
        self.instruction = instruction
        self._client = client

    @property
    def fingerprint(self) -> str:
        """Identifies vectors that may be compared with each other."""
        return f"ollama/{self.model}/v1"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        # Qwen3 embeddings expect an instruction on the query side only.
        if self.model.startswith("qwen3-embedding"):
            text = f"Instruct: {self.instruction}\nQuery:{text}"
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._client is None:
            import ollama
            self._client = ollama
        vectors = np.asarray(self._client.embed(model=self.model, input=texts)["embeddings"], dtype=np.float32)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class VectorIndex:
    """Texts with vectors of exactly one embedding model.

    The texts are stored too, so a change of model rebuilds the index instead of
    mixing incompatible vectors.
    """

    def __init__(self, path: str | Path, embedder):
        self.path = Path(path)
        self.embedder = embedder
        self._texts: list[str] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._load()

    def __len__(self) -> int:
        return len(self._texts)

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            texts = [str(text) for text in payload["texts"]]
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[EMBEDDINGS] Index {self.path} is unreadable and will be rebuilt: {exc}")
            return
        vectors = np.asarray(payload.get("vectors") or [], dtype=np.float32)
        if payload.get("fingerprint") == self.embedder.fingerprint and len(vectors) == len(texts):
            self._texts, self._vectors = texts, vectors
        elif texts:
            print(f"[EMBEDDINGS] Rebuilding {len(texts)} entries for {self.embedder.fingerprint}.")
            self._texts, self._vectors = texts, self.embedder.embed_documents(texts)
            self._save()

    def add(self, texts: list[str]) -> None:
        known = set(self._texts)
        new = [text for text in dict.fromkeys(texts) if text and text not in known]
        if not new:
            return
        vectors = self.embedder.embed_documents(new)
        self._vectors = np.vstack((self._vectors, vectors)) if self._texts else vectors
        self._texts.extend(new)
        self._save()

    def search(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        if not self._texts or limit <= 0:
            return []
        scores = self._vectors @ self.embedder.embed_query(query)
        return [(self._texts[index], float(scores[index])) for index in np.argsort(-scores)[:limit]]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fingerprint": self.embedder.fingerprint, "texts": self._texts, "vectors": self._vectors.tolist()}
        descriptor, temporary = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            replace_file(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
