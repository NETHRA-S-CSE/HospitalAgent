"""Local synthetic journal. One short-lived SQLite connection per operation."""

import json
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from langgraph.checkpoint.base import empty_checkpoint

from agents.checkpoint_manager import JournalSaver


class Conflict(ValueError):
    """Invalid transition, conflicting identity or obsolete revision."""


class JsonOnly:
    def dumps_typed(self, obj):
        return "json", json.dumps(obj, allow_nan=False).encode()

    def loads_typed(self, pair):
        if pair[0] != "json":
            raise ValueError("Unsupported checkpoint encoding.")
        return json.loads(pair[1])


class WorkflowStore:
    """Dedicated local file. The limit is fixed at initialization, including across restarts."""

    def __init__(self, path, *, limit=3):
        if not path or str(path) == ":memory:" or type(limit) is not int or not 1 <= limit <= 3:
            raise ValueError("Specify a file and a limit from one to three.")
        self.path = Path(path).resolve()
        self.limit = limit
        with closing(sqlite3.connect(self.path, timeout=2)) as db:
            db.execute("BEGIN IMMEDIATE")
            names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not names:
                db.execute("CREATE TABLE settings(version INTEGER, attempts INTEGER)")
                db.execute("INSERT INTO settings VALUES(1,?)", (limit,))
                db.execute("CREATE TABLE history(root TEXT, rev INTEGER, payload TEXT NOT NULL, "
                           "checkpoint TEXT UNIQUE, PRIMARY KEY(root,rev))")
                db.execute("CREATE TABLE identities(id TEXT PRIMARY KEY, root TEXT, rev INTEGER)")
            elif 'settings' not in names:
                raise ValueError("Use a dedicated workflow database.")
            self._version(db)
            db.commit()
            JournalSaver(db, serde=JsonOnly()).setup()

    def _version(self, db):
        if db.execute("SELECT * FROM settings").fetchall() != [(1, self.limit)]:
            raise ValueError("Unsupported storage version or attempt limit.")

    @contextmanager
    def _transaction(self, write):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=2)) as db:
            saver = JournalSaver(db, serde=JsonOnly())
            # Schema creation belongs only to initialization. Never run executescript in a transaction.
            saver.is_setup = True
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                self._version(db)
                yield db, saver

    def _read(self, db, saver, root):
        from agents.replanning import Revision, new_keys, validate_step

        rows = []
        parent = None
        keys = set()
        for rev, raw, token in db.execute(
            "SELECT rev,payload,checkpoint FROM history WHERE root=? ORDER BY rev", (root,)
        ):
            record = Revision.model_validate_json(raw)
            if record.model_dump_json() != raw or record.root != root or record.revision != rev:
                raise ValueError("Altered journal entry.")
            validate_step(rows, record)
            if record.attempts > self.limit:
                raise Conflict("Stored attempt count exceeds the configured limit.")
            for key in new_keys(record, rows[-1] if rows else None):
                if (key, rev) in keys:
                    raise Conflict("Repeated revision identity.")
                keys.add((key, rev))
            config = {"configurable": {"thread_id": root, "checkpoint_ns": "", "checkpoint_id": token}}
            saved = saver.get_tuple(config)
            link = saved.parent_config if saved else None
            if (not saved or saved.checkpoint["id"] != token
                    or (link and link["configurable"]["checkpoint_id"]) != parent
                    or saved.checkpoint["channel_values"] != pointer(raw, rev)):
                raise ValueError("Checkpoint mismatch.")
            parent = token
            rows.append(record)
        if keys != set(db.execute("SELECT id,rev FROM identities WHERE root=?", (root,))):
            raise ValueError("Identity index mismatch.")
        if db.execute("SELECT count(*) FROM checkpoints WHERE thread_id=?", (root,)).fetchone()[0] != len(rows):
            raise ValueError("Incomplete checkpoint history.")
        return rows

    def history(self, root):
        with self._transaction(False) as (db, saver):
            rows = self._read(db, saver, root)
            if not rows:
                raise KeyError(root)
            return tuple(rows)

    def _append(self, item):
        from agents.replanning import Revision, new_keys, validate_step

        record = Revision.model_validate(item)
        root, rev = record.root, record.revision
        with self._transaction(True) as (db, saver):
            rows = self._read(db, saver, root)
            validate_step(rows, record)
            if record.attempts > self.limit:
                raise Conflict("Attempt limit reached.")
            config = {"thread_id": root, "checkpoint_ns": ""}
            if rows:
                config["checkpoint_id"] = db.execute(
                    "SELECT checkpoint FROM history WHERE root=? AND rev=?", (root, rev - 1)
                ).fetchone()[0]
            raw = record.model_dump_json()
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"] = pointer(raw, rev)
            checkpoint["channel_versions"] = {"revision": rev, "digest": rev}
            try:
                db.executemany("INSERT INTO identities VALUES(?,?,?)",
                               [(key, root, rev) for key in new_keys(record, rows[-1] if rows else None)])
                db.execute("INSERT INTO history VALUES(?,?,?,?)", (root, rev, raw, checkpoint["id"]))
            except sqlite3.IntegrityError as exc:
                raise Conflict("Reused workflow identity.") from exc
            saver.put({"configurable": config}, checkpoint, {"step": rev, "source": "update"},
                      checkpoint["channel_versions"])
            record.check_fresh()
        return record


def pointer(raw, rev):
    return {"revision": rev, "digest": sha256(raw.encode()).hexdigest()}
