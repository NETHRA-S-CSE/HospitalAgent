"""Offline labeled retrieval probes. No evaluation strings go to external reasoning."""

import json
from statistics import mean
from time import perf_counter

from agents.rag.embeddings import MiniLM, embed
from agents.rag.vector_store import verified_hits

TUNE = [
    ("Check ward compatibility before allocating a bed", ("bed",)),
    ("Check the shift schedule before moving staff", ("staff",)),
    ("Supply stock monitoring and consumption", ("inventory",)),
    ("Revalidate a human decision before execution", ("approval",)),
    ("Queue delays and discharge clearance", ("patient_flow",)),
    ("Emergency shortage of equipment and beds", ("emergency", "equipment")),
    ("Cafeteria lunch menu", ()),
    ("Parking fees at the hospital", ()),
    ("How to renew a library card", ()),
    ("Hospital visitor gift shop hours", ()),
]
HELD = [
    ("Can a ward release a spare bed to another department?", ("bed",)),
    ("Verify rest periods before changing nurse assignments", ("staff",)),
    ("Prevent double counting a surge of emergency arrivals", ("emergency",)),
    ("What to review when supplies run low", ("inventory",)),
    ("Is a reserved medical device available to move?", ("equipment",)),
    ("Delayed patient transfers after discharge authorization", ("patient_flow",)),
    ("Who checks an approved proposal before applying changes?", ("approval",)),
    ("Competing allocations need a replacement plan", ("replanning",)),
    ("Keep personal details out of language model requests", ("privacy",)),
    ("Replanning after rejection needs human approval", ("replanning", "approval")),
    ("Moving beds and devices between departments", ("bed", "equipment")),
    ("Hospital cafeteria opening times", ()),
    ("Directions to the nearest bus stop", ()),
    ("How do I reset the printer?", ()),
    ("Weather forecast tomorrow", ()),
]


def probe(index, manifest, encoder, cases):
    allowed = {c.chunk_id: c for c in manifest.chunks if c.meta.active and not c.meta.department}
    rows = []
    for query, expected in cases:
        start = perf_counter()
        vector = embed(encoder, [query])[0]
        hits = verified_hits(index.query(manifest, vector, list(allowed)), allowed, vector, encoder)
        rows.append((query, expected, [(allowed[key].meta.policy_id, round(d, 6)) for key, d in hits],
                     (perf_counter() - start) * 1000))
    return rows


def metrics(rows, k, cutoff):
    hit, recall, rr, abstain, output = [], [], [], [], []
    for query, expected, hits, latency in rows:
        ids = [key for key, distance in hits[:k] if distance <= cutoff]
        if expected:
            ranks = [i for i, key in enumerate(ids, 1) if key in expected]
            hit.append(bool(ranks))
            recall.append(len(set(expected).intersection(ids)) / len(expected))
            rr.append(1 / min(ranks) if ranks else 0)
        else:
            abstain.append(not ids)
        output.append((query, expected, ids, hits[:k]))
    return dict(k=k, cutoff=cutoff, hit=mean(hit), recall=mean(recall), mrr=mean(rr),
                abstention=mean(abstain), mean_ms=mean(row[3] for row in rows), cases=output)


def tune(rows):
    candidates = [metrics(rows, k, i / 100) for k in (1, 2, 3) for i in range(20, 101, 5)]
    return max(candidates, key=lambda m: (m["recall"] + m["abstention"], -m["k"], -m["cutoff"]))


def evaluate(encoder, directory):
    from agents.rag.corpus import load
    from agents.rag.vector_store import Index

    with Index(directory) as index:
        start = perf_counter()
        manifest = load(encoder)
        name = index.build(manifest, encoder)
        elapsed = perf_counter() - start
        training = tune(probe(index, manifest, encoder, TUNE))
        held = metrics(probe(index, manifest, encoder, HELD), training["k"], training["cutoff"])
        return dict(model=encoder.identity, collection=name, indexing_seconds=elapsed,
                    chunks=len(manifest.chunks), corpus=manifest.digest, tuning=training, held=held)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        print(json.dumps(evaluate(MiniLM(), directory)))
