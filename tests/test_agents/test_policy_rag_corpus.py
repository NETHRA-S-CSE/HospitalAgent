"""Local policy input and embedding boundaries."""

import json
from pathlib import Path

import pytest

from agents.rag.corpus import FILES, ROOT, load
from agents.rag.embeddings import DIM, Fixture, MiniLM, embed, validate
from agents.rag.models import Metadata


def test_manifest():
    manifest = load(Fixture())
    assert len(manifest.documents) == len(manifest.chunks) == 9
    assert manifest == load(Fixture(), files=reversed(FILES))
    for chunk in manifest.chunks:
        source = (ROOT / chunk.source).read_bytes().decode()
        assert source[chunk.start:chunk.start + len(chunk.text)] == chunk.text


@pytest.mark.parametrize("update", [
    {"version": "latest"}, {"domain": "surgery"}, {"active": 1}, {"department": "UNKNOWN"},
    {"title": ""}, {"provenance": "backend"}, {"unexpected": True}, {"policy_id": "../bad"},
])
def test_metadata(update):
    data = json.loads((ROOT / "bed.md").read_text().splitlines()[0])
    with pytest.raises(ValueError):
        Metadata.model_validate(dict(data, **update))
    data.pop("active")
    with pytest.raises(ValueError):
        Metadata.model_validate(data)


@pytest.mark.parametrize("names", [(), ("bed.md", "bed.md"), ("../bed.md",), (".env",),
                                    ("a/b.md",), ("C:\\other.md",), ("unknown.md",)])
def test_sources(names):
    with pytest.raises((ValueError, FileNotFoundError)):
        load(Fixture(), files=names)


@pytest.mark.parametrize("body", ["", " " * 16001, "## Empty\n  ", "missing disclaimer"])
def test_bad_documents(tmp_path, body):
    source = (ROOT / "bed.md").read_text()
    (tmp_path / "bad.md").write_text(source.split("##")[0] + body)
    with pytest.raises(ValueError):
        load(Fixture(), tmp_path, ["bad.md"])


def test_link_refused(monkeypatch):
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "bed.md")
    with pytest.raises(ValueError):
        load(Fixture(), files=["bed.md"])


def test_repeated_unicode_sections(tmp_path):
    source = (ROOT / "bed.md").read_text()
    (tmp_path / "long.md").write_text(source + ("\n## Again\n" + "\u03b1 " * 800) * 2, encoding="utf8")
    rows = load(Fixture(), tmp_path, ["long.md"]).chunks
    assert len(rows) > 4 and len(set(c.chunk_id for c in rows)) == len(rows)
    assert all(Fixture().tokens(c.text) <= 200 for c in rows)


@pytest.mark.parametrize("rows", [[], [[0.0] * DIM], [[1.0]], [[True] + [0] * 383],
                                   [[float("nan")] * DIM], [[float("inf")] * DIM],
                                   [[1.0] * DIM], [[1.0] + [0] * 383] * 2])
def test_invalid_vectors(rows):
    with pytest.raises(ValueError):
        validate(rows, 1)


def test_lazy_model():
    assert MiniLM()._model is None
    assert len(embed(Fixture(), ["synthetic"])[0]) == DIM
    with pytest.raises(ValueError):
        embed(Fixture(), [" "])


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_exact_source_offsets(tmp_path, newline):
    text = (ROOT / "staff.md").read_text(encoding="utf8") + "\n## Again\n" + "\u03b1\u03b2 " * 600
    text = text.replace("\n", newline)
    (tmp_path / "staff.md").write_bytes(text.encode())
    first = load(Fixture(), tmp_path, ["staff.md"])
    assert first == load(Fixture(), tmp_path, ["staff.md"])
    for c in first.chunks:
        assert text[c.start:c.start + len(c.text)] == c.text
