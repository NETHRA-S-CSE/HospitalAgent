"""Local-only encoder adapters. Importing this module loads no ML dependencies."""

import math
import re
from hashlib import sha256
from numbers import Real
from typing import Protocol

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIM = 384


class Encoder(Protocol):
    identity: str

    def tokens(self, text: str) -> int: ...
    def encode(self, texts: list[str]) -> list[list[float]]: ...


def validate(rows, count):
    if not isinstance(rows, list) or not count or len(rows) != count:
        raise ValueError("Invalid embedding count.")
    for row in rows:
        if (not isinstance(row, list) or len(row) != DIM
                or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in row)
                or not math.isclose(math.hypot(*row), 1, abs_tol=1e-5)):
            raise ValueError("Expected a finite normalized 384-vector.")
    return rows


def token_count(encoder, text):
    try:
        return encoder.tokens(text)
    except RuntimeError as exc:
        raise OSError("Local tokenizer unavailable.") from exc


def embed(encoder, texts):
    if not texts or any(not t.strip() or token_count(encoder, t) > 200 for t in texts):
        raise ValueError("Invalid token budget.")
    try:
        rows = encoder.encode(texts)
    except RuntimeError as exc:
        raise OSError("Local embedding inference unavailable.") from exc
    return validate(rows, len(texts))


class Fixture:
    """Deterministic token counts for offline tests only."""

    identity = "test-token-count-v1"

    def tokens(self, text):
        return len(text.split()) + 2

    def encode(self, texts):
        rows = []
        for text in texts:
            row = [0.0] * DIM
            for token in re.findall(r"\w+", text.lower()) or [text]:
                row[int(sha256(token.encode()).hexdigest(), 16) % DIM] += 1
            norm = math.hypot(*row)
            rows.append([v / norm for v in row])
        return rows


class MiniLM:
    identity = MODEL + "@" + REVISION

    def __init__(self):
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from huggingface_hub import snapshot_download
            from sentence_transformers import SentenceTransformer

            path = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
            model = SentenceTransformer(path, device="cpu", trust_remote_code=False,
                                        local_files_only=True, model_kwargs={"use_safetensors": True})
            if model.max_seq_length < 200:
                raise ValueError("Incompatible tokenizer limit.")
            self._model = model
        return self._model

    def tokens(self, text):
        return len(self.model.tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                 convert_to_numpy=True).tolist()
