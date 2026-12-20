"""Dedicated single-host Chroma directory. Publish only fully verified generations."""

import math
import os
import re
from pathlib import Path
from uuid import uuid4

from agents.rag.corpus import FORMAT
from agents.rag.embeddings import DIM, embed, validate


class Unavailable(RuntimeError):
    pass


def metadata(manifest):
    return dict(corpus=manifest.digest, encoder=manifest.encoder, dimension=DIM, metric="cosine",
                normalized=True, chunking=FORMAT, index_version=1, chunks=len(manifest.chunks))


def fields(chunk):
    return dict(chunk.meta.model_dump(exclude_none=True), source=chunk.source, section=chunk.section,
                start=chunk.start, content_hash=chunk.content_hash)


def verify(chunk, text, data):
    expected = fields(chunk)
    if text != chunk.text or data != expected or any(type(data[k]) is not type(v) for k, v in expected.items()):
        raise ValueError("Untrusted policy row.")


def check_vector(row, source):
    validate([row], 1)
    if math.dist(row, source) > 1e-4:
        raise ValueError("Embedding differs from local source.")


class Index:
    def __init__(self, path):
        if not path:
            raise ValueError("Specify a dedicated Chroma directory.")
        self.path = Path(path).resolve()
        self.pointer = self.path / "policy.current"
        self._client = None

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def client(self):
        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            self._client = chromadb.PersistentClient(path=str(self.path),
                                                     settings=Settings(anonymized_telemetry=False))
        return self._client

    def current(self, manifest):
        if not self.pointer.is_file() or not (self.path / "chroma.sqlite3").is_file():
            raise Unavailable("Missing policy index.")
        name = self.pointer.read_text(encoding="ascii")
        if not re.fullmatch("policies-[a-f0-9]{32}", name):
            raise ValueError("Invalid generation.")
        from chromadb.errors import ChromaError

        try:
            collection = self.client().get_collection(name, embedding_function=None)
            self.verify_collection(collection, manifest)
        except ChromaError as exc:
            raise Unavailable("Policy collection unavailable.") from exc
        return collection

    @staticmethod
    def verify_collection(collection, manifest):
        expected_meta = metadata(manifest)
        actual_meta = collection.metadata
        if (actual_meta != expected_meta
                or any(type(actual_meta[k]) is not type(value) for k, value in expected_meta.items())
                or collection.count() != len(manifest.chunks)):
            raise ValueError("Incompatible policy index.")
        rows = collection.get(include=["documents", "metadatas"])
        expected = {c.chunk_id: c for c in manifest.chunks}
        if len(rows["ids"]) != len(expected) or set(rows["ids"]) != set(expected):
            raise ValueError("Unexpected chunk inventory.")
        for key, text, data in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True):
            verify(expected[key], text, data)

    def build(self, manifest, encoder):
        if manifest.encoder != encoder.identity:
            raise ValueError("Incompatible embedding model.")
        if self.pointer.exists():
            try:
                prior = self.current(manifest)
                self.verify_vectors(prior, manifest, encoder)
            except (Unavailable, ValueError):
                # Leave any previous collection untouched until verified publication.
                pass
            else:
                return prior.name
        name = "policies-" + uuid4().hex
        collection = self.client().create_collection(name, embedding_function=None,
                                                     configuration={"hnsw": {"space": "cosine"}},
                                                     metadata=metadata(manifest))
        for offset in range(0, len(manifest.chunks), 32):
            batch = manifest.chunks[offset:offset+32]
            documents = [c.text for c in batch]
            collection.add(ids=[c.chunk_id for c in batch], documents=documents,
                           embeddings=embed(encoder, documents), metadatas=[fields(c) for c in batch])
        self.verify_collection(collection, manifest)
        self.verify_vectors(collection, manifest, encoder)
        tmp = self.path / (name + ".tmp")
        with tmp.open("x", encoding="ascii") as stream:
            stream.write(name)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, self.pointer)
        return name

    @staticmethod
    def verify_vectors(collection, manifest, encoder):
        for offset in range(0, len(manifest.chunks), 32):
            batch = manifest.chunks[offset:offset+32]
            ids = [c.chunk_id for c in batch]
            from chromadb.errors import ChromaError

            try:
                rows = collection.get(ids=ids, include=["embeddings"])
            except ChromaError as exc:
                raise Unavailable("Could not verify stored vectors.") from exc
            if rows.get("embeddings") is None:
                raise ValueError("Missing stored vectors.")
            expected = dict(zip(ids, embed(encoder, [c.text for c in batch]), strict=True))
            if set(rows["ids"]) != set(ids):
                raise ValueError("Missing policy vector.")
            for key, vector in zip(rows["ids"], rows["embeddings"], strict=True):
                check_vector(vector.tolist() if hasattr(vector, 'tolist') else vector, expected[key])

    def query(self, manifest, vector, ids):
        from chromadb.errors import ChromaError

        collection = self.current(manifest)
        try:
            return collection.query(query_embeddings=[vector], ids=ids, n_results=len(ids),
                                    include=["metadatas", "documents", "distances", "embeddings"])
        except ChromaError as exc:
            raise Unavailable("Policy query unavailable.") from exc


def verified_hits(response, allowed, vector, encoder):
    """Recompute distances and bind every returned field to a configured source."""
    keys = ("ids", "documents", "metadatas", "distances", "embeddings")
    if not isinstance(response, dict) or any(not isinstance(response.get(k), list)
                                             or len(response[k]) != 1 for k in keys):
        raise ValueError("Malformed policy response.")
    rows = [response[k][0] for k in keys]
    if not all(isinstance(group, list) for group in rows[:-1]) or len(rows[0]) > len(allowed) * 2:
        raise ValueError("Malformed response batch.")
    found = {}
    vectors = {}
    sources = dict(zip(allowed, embed(encoder, [c.text for c in allowed.values()]), strict=True))
    for key, text, data, distance, embedding in zip(*rows, strict=True):
        if not isinstance(key, str) or key not in allowed:
            raise ValueError("Unknown policy chunk.")
        verify(allowed[key], text, data)
        row = embedding.tolist() if hasattr(embedding, "tolist") else embedding
        check_vector(row, sources[key])
        actual = 1 - math.fsum(x*y for x, y in zip(vector, row, strict=True))
        if (type(distance) not in (int, float) or not 0 <= distance <= 2
                or not math.isclose(distance, actual, abs_tol=1e-5)
                or (key in found and (found[key] != distance or vectors[key] != row))):
            raise ValueError("Invalid cosine distance.")
        vectors[key] = row
        found[key] = distance
    if set(found) != set(allowed):
        raise ValueError("Missing evidence.")
    return sorted(found.items(), key=lambda pair: (pair[1], pair[0]))
