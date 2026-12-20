"""Offline candidate retrieval. A provider can only reference predeclared portfolios."""

from typing import Literal, Protocol

from pydantic import Field

from agents.core.models import utc_now
from agents.core.negotiation_models import Advisory, Checked, Count, Key, Time, safety, unique


class PlanQuery(Checked):
    run_id: Key
    request_id: Key
    context_digest: Key
    snapshot_id: Key
    scenario_id: Key
    round_index: Count
    excluded: tuple[Key, ...]
    requested_at: Time


class CandidateBatch(Advisory):
    query: PlanQuery
    generated_at: Time
    source: Literal["synthetic_mock"]
    status: Literal["options", "infeasible", "empty"]
    candidate_ids: tuple[Key, ...] = Field(max_length=16)

    def check(self, query, catalog, at):
        unique(self.candidate_ids)
        if (self.query != query or not query.requested_at <= self.generated_at <= at
                or bool(self.candidate_ids) != (self.status == "options")
                or set(self.candidate_ids) - catalog.keys()):
            raise ValueError("Invalid negotiation response.")


class PlanningProvider(Protocol):
    def retrieve(self, query: PlanQuery) -> CandidateBatch | dict: ...


class MockPlanningProvider:
    """Replay fixed references by round. None means a declared infeasible response."""

    def __init__(self, script):
        self.script = tuple(tuple(ids) if ids is not None else None for ids in script)

    def retrieve(self, query):
        ids = self.script[query.round_index] if query.round_index < len(self.script) else ()
        status = "infeasible" if ids is None else "options" if ids else "empty"
        return CandidateBatch(query=query, generated_at=utc_now(), source="synthetic_mock",
                              status=status, candidate_ids=ids or (), **safety())
