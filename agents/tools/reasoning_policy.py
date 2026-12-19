"""Privacy policy shared by resource agents during emergency collection."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, get_args

SyntheticDepartment = Literal["ER", "MED", "ICU", "SURG", "PED"]
SYNTHETIC_DEPARTMENTS = frozenset(get_args(SyntheticDepartment))

# Scoped to this invocation. Never change providers on shared agent instances.
collecting_emergency_evidence = ContextVar("collecting_emergency_evidence", default=False)


@contextmanager
def local_evidence_collection() -> Iterator[None]:
    token = collecting_emergency_evidence.set(True)
    try:
        yield
    finally:
        collecting_emergency_evidence.reset(token)
