"""Real Chroma persistence and independent response validation."""

import subprocess
import sys
from unittest.mock import patch

import pytest

from agents.rag.corpus import ROOT
from agents.rag.embeddings import Fixture, embed
from agents.rag.models import Request
from agents.rag.service import PolicyService


@pytest.fixture
def service(tmp_path):
    with PolicyService(tmp_path / "index", encoder=Fixture()) as service:
        service.build()
        yield service


def test_restart(service):
    expected = service.build()
    path = service.index.path
    service.index.close()
    code = """
from agents.rag.service import PolicyService
from agents.rag.embeddings import Fixture
import sys
with PolicyService(sys.argv[1], encoder=Fixture()) as service:
    assert service.retrieve({"domain":"bed"}).outcome=="retrieved"
    assert service.build()==sys.argv[2]
"""
    subprocess.run([sys.executable, "-c", code, str(path), expected], check=True, timeout=120)


@pytest.mark.parametrize("change", ["text", "id", "bad_version", "inactive", "unknown", "hash", "source",
                                    "domain", "negative", "nan", "large", "missing", "vector", "provenance"])
def test_tampered_response(service, change):
    query = service.index.query

    def corrupt(*args):
        data = query(*args)
        meta = data["metadatas"][0][0]
        if change == "text":
            data["documents"][0][0] += " altered"
        elif change == "id":
            data["ids"][0][0] = "unknown"
        elif change in ("negative", "nan", "large"):
            data["distances"][0][0] = {"negative": -0.01, "nan": float("nan"), "large": 3}[change]
        elif change == "missing":
            del data["metadatas"]
        elif change == "vector":
            data["embeddings"] = [[[0.0] * 384]]
        else:
            key = {"bad_version": "version", "inactive": "active", "hash": "content_hash"}.get(change, change)
            meta[key] = False if change == "inactive" else "wrong"
        return data

    with patch.object(service.index, "query", corrupt):
        result = service.retrieve({"domain": "bed"})
    assert result.outcome == "invalid_evidence" and not result.evidence


def test_duplicate_rows(service):
    query = service.index.query

    def duplicate(*args):
        data = query(*args)
        for key in ("ids", "documents", "distances", "embeddings", "metadatas"):
            data[key] = [list(data[key][0]) * 2]
        return data

    with patch.object(service.index, "query", duplicate):
        assert len(service.retrieve({"domain": "bed"}).evidence) == 1


@pytest.mark.parametrize("k", [0, True, 6, "2"])
def test_bounded_request(k):
    with pytest.raises(ValueError):
        Request(domain="bed", k=k)


def test_missing(tmp_path):
    with PolicyService(tmp_path / "absent", encoder=Fixture()) as service:
        assert service.retrieve({"domain": "staff"}).outcome == "unavailable"
        assert not service.index.path.exists()


def test_invalid_collection_metadata(service):
    collection = service.index.current(service.manifest())
    collection.modify(metadata={"metric": "bad"})
    assert service.retrieve({"domain": "privacy"}).outcome == "invalid_evidence"


def test_changed_generation_and_failure(tmp_path):
    path = tmp_path / "bed.md"
    text = (ROOT / "bed.md").read_text()
    path.write_text(text)
    with PolicyService(tmp_path / "idx", root=tmp_path, files=["bed.md"], encoder=Fixture()) as svc:
        before = svc.build()
        original = svc.retrieve({"domain": "bed"}).evidence[0]
        path.write_text(text.replace("1.0", "2.0"))
        assert svc.retrieve({"domain": "bed"}).outcome == "invalid_evidence"
        with patch.object(svc.encoder, "encode", side_effect=TimeoutError), pytest.raises(TimeoutError):
            svc.build()
        assert svc.index.pointer.read_text() == before
        path.write_text(text)
        assert svc.build() == before
        path.write_text(text.replace("1.0", "2.0"))
        after = svc.build()
        assert after != before and svc.build() == after
        current = svc.retrieve({"domain": "bed"}).evidence
        assert len(current) == 1 and current[0].chunk.meta.version == "2.0"
        assert original.chunk.chunk_id != current[0].chunk.chunk_id


def test_department_and_ties(tmp_path):
    path = tmp_path / "bed.md"
    text = (ROOT / "bed.md").read_text().replace('"department":null', '"department":"ICU"')
    path.write_text(text + "\n## Second\n" + text.split("## ")[1].split("\n", 1)[1])
    with PolicyService(tmp_path / "idx", root=tmp_path, files=["bed.md"], encoder=Fixture()) as svc:
        svc.build()
        assert svc.retrieve({"domain": "bed", "department": "ER"}).outcome == "no_relevant_policy"
        result = svc.retrieve({"domain": "bed", "department": "ICU", "k": 2})
        ids = [e.chunk.chunk_id for e in result.evidence]
        assert len(ids) == 2 and ids == sorted(ids)


def test_identity(service):
    service.encoder.identity = "incompatible"
    assert service.retrieve({"domain": "staff"}).outcome == "invalid_evidence"


def test_real_model(tmp_path):
    with PolicyService(tmp_path / "real") as svc:
        svc.build()
        assert len(embed(svc.encoder, ["staff scheduling"])[0]) == 384
        assert svc.retrieve({"domain": "staff"}).outcome == "retrieved"


def test_dangling_generation(service):
    service.index.pointer.write_text("policies-" + "a" * 32)
    assert service.retrieve({"domain": "bed"}).outcome in ("invalid_evidence", "unavailable")


def test_forged_embedding(service):
    # A valid unit vector and matching score alone cannot establish source relevance.
    query = service.index.query

    def replace(*args):
        data = query(*args)
        data["embeddings"] = [[args[1]]]
        data["distances"] = [[0.0]]
        return data

    with patch.object(service.index, "query", replace):
        assert service.retrieve({"domain": "bed"}).outcome == "invalid_evidence"


def test_collection_isolation(tmp_path):
    with PolicyService(tmp_path, encoder=Fixture(), files=["bed.md"]) as svc:
        initial = svc.build()
        first = svc.index.current(svc.manifest())
        svc.files = ("staff.md",)
        assert svc.build() != initial
        assert first.count() == 1
        assert svc.retrieve({"domain": "bed"}).outcome == "no_relevant_policy"
        assert svc.retrieve({"domain": "staff"}).evidence[0].chunk.source == "staff.md"


def test_missing_model(tmp_path):
    from huggingface_hub.errors import LocalEntryNotFoundError

    with patch("huggingface_hub.snapshot_download", side_effect=LocalEntryNotFoundError("missing")):
        with PolicyService(tmp_path) as svc:
            assert svc.retrieve({"domain": "staff"}).outcome == "unavailable"


def test_rebuild_damaged_generation(service):
    name = service.build()
    first = service.manifest().chunks[0]
    collection = service.index.current(service.manifest())
    collection.delete(ids=[first.chunk_id])
    assert service.retrieve({"domain": "bed"}).outcome == "invalid_evidence"
    assert service.build() != name
    assert service.retrieve({"domain": "bed"}).outcome == "retrieved"


@pytest.mark.parametrize("field", ["documents", "metadatas", "distances", "embeddings"])
def test_inconsistent_duplicate(service, field):
    query = service.index.query

    def duplicate(*args):
        from copy import deepcopy

        data = query(*args)
        for key in ("ids", "documents", "distances", "embeddings", "metadatas"):
            first = data[key][0][0]
            data[key] = [[first, deepcopy(first)]]
        if field == "documents":
            data[field][0][1] += "!"
        elif field == "metadatas":
            data[field][0][1]["version"] = "3.0"
        elif field == "distances":
            data[field][0][1] += 0.000001
        else:
            data[field][0][1][0] += 0.000001
        return data

    with patch.object(service.index, "query", duplicate):
        assert service.retrieve({"domain": "bed"}).outcome == "invalid_evidence"


def test_collection_metadata_types(service):
    collection = service.index.current(service.manifest())
    collection.modify(metadata=dict(collection.metadata, index_version=True))
    assert service.retrieve({"domain": "staff"}).outcome == "invalid_evidence"


def test_incomplete_response(tmp_path):
    text = (ROOT / "bed.md").read_text()
    (tmp_path / "bed.md").write_text(text + "\n## More\n" + text.split("## ")[1].split("\n", 1)[1])
    with PolicyService(tmp_path / "idx", root=tmp_path, files=["bed.md"], encoder=Fixture()) as svc:
        svc.build()
        query = svc.index.query

        def omit(*args):
            data = query(*args)
            for key in ("ids", "documents", "metadatas", "distances", "embeddings"):
                assert len(data[key][0]) == 2
                data[key] = [data[key][0][:1]]
            return data

        with patch.object(svc.index, "query", omit):
            assert svc.retrieve({"domain": "bed", "k": 1}).outcome == "invalid_evidence"


def test_real_offline_restart(tmp_path):
    import os
    from hashlib import sha256
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from agents.rag.embeddings import MODEL, REVISION

    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    assert snapshot.name == REVISION
    assert sha256((snapshot / "model.safetensors").read_bytes()).hexdigest() == (
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
    )
    with PolicyService(tmp_path) as service:
        generation = service.build()
        manifest = service.manifest()
        assert service.encoder.model.device.type == "cpu"
        assert len(embed(service.encoder, ["equipment transfer"])[0]) == 384
    code = """
import sys

def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise AssertionError("Unexpected network access")

sys.addaudithook(offline)
from agents.rag.service import PolicyService, QUERIES
from agents.rag.corpus import ROOT
with PolicyService(sys.argv[1]) as reopened:
    assert reopened.index.pointer.read_text() == sys.argv[2]
    assert reopened.manifest().digest == sys.argv[3]
    for domain in QUERIES:
        result = reopened.retrieve({"domain": domain})
        assert result.outcome == "retrieved" and result.digest == sys.argv[3]
        evidence, = result.evidence
        chunk = evidence.chunk
        assert chunk.meta.domain == domain and chunk.citation == evidence.citation
        source = (ROOT / chunk.source).read_bytes().decode("utf8")
        assert source[chunk.start:chunk.start + len(chunk.text)] == chunk.text
    assert reopened.build() == sys.argv[2]
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path), generation, manifest.digest],
                   env=dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"),
                   check=True, timeout=600)


def test_real_runtime(tmp_path):
    import json

    from agents.demo_policy_rag import analyze
    from agents.rag.service import QUERIES

    with PolicyService(tmp_path / "index") as service:
        service.build()
        for domain in QUERIES:
            result = service.retrieve({"domain": domain})
            assert result.outcome == "retrieved" and result.evidence[0].chunk.meta.policy_id == domain
        for domain in ("bed", "staff", "emergency", "inventory", "equipment", "patient_flow", "multi"):
            explanation = service.explain(analyze(domain))
            expected = {"bed", "staff"} if domain == "multi" else {domain}
            if domain == "emergency":
                expected.update(("bed", "staff", "equipment"))
            assert {r.request.domain for r in explanation.results} == expected
            assert all(r.outcome == "retrieved" for r in explanation.results)
        with pytest.raises(ValueError):
            service.retrieve({"domain": "unknown"})
        header, body = (ROOT / "bed.md").read_text().split("\n", 1)
        doc = tmp_path / "bed.md"
        doc.write_text(json.dumps(dict(json.loads(header), department="ICU")) + "\n" + body
                       + "\n## Additional\n" + body.split("## ")[1].split("\n", 1)[1], encoding="utf8")
        service.root, service.files = tmp_path, ("bed.md",)
        service.build()
        request = {"domain": "bed", "department": "ICU", "k": 2}
        assert len(service.retrieve(request).evidence) == 2
        assert service.retrieve(dict(request, department="ER")).outcome == "no_relevant_policy"
        assert service.retrieve({"domain": "staff"}).outcome == "no_relevant_policy"
        other = tmp_path / "other.md"
        other.write_text(json.dumps(dict(json.loads(header), version="2.0")) + "\n" + body)
        service.files += ("other.md",)
        service.build()
        assert service.retrieve(request).outcome == "ambiguous_policy"
        other.write_text(json.dumps(dict(json.loads(header), active=False)) + "\n" + body)
        service.files = ("other.md",)
        service.build()
        assert service.retrieve(request).outcome == "no_relevant_policy"
