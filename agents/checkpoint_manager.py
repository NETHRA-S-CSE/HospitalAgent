"""SQLite checkpoint management for HospitalAgent."""

from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

from langgraph.checkpoint.sqlite import SqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIRECTORY = (
    PROJECT_ROOT / "agents" / "checkpoints"
)

DEFAULT_CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY / "hospitalagent.sqlite"
)


@contextmanager
def open_checkpointer(
    database_path: str | Path = DEFAULT_CHECKPOINT_PATH,
) -> Iterator[SqliteSaver]:

    path = Path(database_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SqliteSaver.from_conn_string(
        str(path)
    ) as checkpointer:

        checkpointer.setup()

        yield checkpointer


class JournalSaver(SqliteSaver):
    """The owning workflow transaction controls commit and rollback after setup."""

    @contextmanager
    def cursor(self, transaction=True):
        if not self.is_setup or not self.conn.in_transaction:
            raise RuntimeError("Journal checkpoint requires an open transaction.")
        with self.lock:
            cursor = self.conn.cursor()
            try:
                yield cursor
            finally:
                cursor.close()
