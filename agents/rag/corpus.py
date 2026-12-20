"""Read only configured UTF-8 Markdown basenames under a dedicated policy directory."""

import json
import re
from hashlib import sha256
from pathlib import Path

from agents.rag.embeddings import token_count
from agents.rag.models import Chunk, Document, Manifest, Metadata

ROOT = Path(__file__).parent / "policies"
FILES = ["bed.md","staff.md","emergency.md","inventory.md","equipment.md","patient_flow.md","approval.md","replanning.md","privacy.md"]
NOTICE = "Synthetic demonstration policy. Not an actual hospital policy. Not clinically validated. Not an authorization to execute actions."
FORMAT = "section-v1-640chars-200tokens-overlap48chars"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def unique_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate metadata key.")
    return result


def read_document(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}\.md", name):
        raise ValueError("Expected a Markdown basename.")
    path = Path(root).absolute() / name
    if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
        raise ValueError("Linked policies are unsupported.")
    if not path.is_file():
        raise FileNotFoundError(name)
    with path.open("rb") as stream:
        raw = stream.read(16001)
    if len(raw) > 16000:
        raise ValueError("Document too large.")
    text = raw.decode("utf8")
    header, _, _ = text.partition("\n")
    meta = Metadata.model_validate(json.loads(header, object_pairs_hook=unique_pairs))
    return Document(source=name, meta=meta, text=text, content_hash=sha256(raw).hexdigest())


def split(doc, encoder):
    headings = list(re.finditer(r"^## ([^\r\n]+)\r?$", doc.text, re.M))
    if not headings or doc.text[:headings[0].start()].split("\n", 1)[1].strip() != NOTICE:
        raise ValueError("Missing disclaimer or sections.")
    for i, heading in enumerate(headings):
        end = headings[i+1].start() if i+1 < len(headings) else len(doc.text)
        start = heading.end()
        section = heading[1]
        if not doc.text[start:end].strip():
            raise ValueError("Empty policy section.")
        while start < end:
            stop = min(start + 640, end)
            while token_count(encoder, doc.text[start:stop]) > 200:
                stop = start + (stop - start) // 2
                if stop <= start:
                    raise ValueError("Token limit too small.")
            body = doc.text[start:stop]
            if body.strip():
                yield Chunk(meta=doc.meta, content_hash=doc.content_hash, section=section,
                            source=doc.source, text=body, start=start,
                            chunk_id=digest([doc.source, doc.content_hash, doc.meta.model_dump(), section, start, body]))
            if stop == end:
                break
            start = stop - min(48, (stop - start) // 4)


def load(encoder, root=ROOT, files=FILES):
    names = tuple(files)
    if not 1 <= len(names) <= 64:
        raise ValueError("Expected one to 64 configured policy files.")
    docs = tuple(read_document(root, name) for name in sorted(names))
    if len({(d.meta.policy_id, d.meta.version) for d in docs}) != len(docs):
        raise ValueError("Duplicate policy identity.")
    chunks = tuple(c for doc in docs for c in split(doc, encoder))
    if len(chunks) > 2048 or len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("Oversized corpus or duplicate chunks.")
    return Manifest(documents=docs, chunks=chunks, encoder=encoder.identity,
                    digest=digest([FORMAT, encoder.identity, [c.chunk_id for c in chunks]]))
