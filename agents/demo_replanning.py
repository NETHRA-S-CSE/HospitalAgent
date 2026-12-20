"""Offline scenarios with a dedicated temporary SQLite file per case."""

import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agents.core.approval_models import flags
from agents.core.models import new_id
from agents.demo_negotiation import planning_case
from agents.demo_orchestrator import build_scenario
from agents.demo_portfolio_review import decision_for, delayed, negotiation
from agents.replanning import AttemptLimit, Conflict, Trigger
from agents.workflow_store import WorkflowStore


class Inputs:
    def __init__(self, case="no_conflict"):
        self.case = case

    def request(self):
        if self.case == "timeout":
            raise TimeoutError()
        if self.case == "missing":
            return None
        return build_scenario("sufficient" if self.case == "sufficient" else "resource_check")[1]

    def plan(self, analysis):
        return planning_case(self.case, analysis)


def feedback(row, reason="resource_change"):
    return Trigger(root=row.root, parent=row.record_id, trigger_id=new_id(),
                   reason=reason, source="synthetic_mock")


def reopen(path, scenario="resource_check"):
    return build_scenario(scenario)[0].durable(WorkflowStore(path))


def start(path, sufficient=False):
    if sufficient:
        app, _ = build_scenario("resource_check")
        analysis = app.run(Inputs("sufficient").request())
        context, provider = planning_case("central", analysis)
        for item in context["requirements"] + context["resources"]:
            item["department"] = "MED"
        origin = app.negotiate(analysis, context, provider)
    else:
        app, origin = negotiation()
    workflow = app.durable(WorkflowStore(path))
    return workflow, workflow.prepare(origin)


def blocked(operation, error=Conflict):
    try:
        operation()
    except error:
        return
    raise AssertionError("Expected operation to fail.")


PLANS = {
    "missing": "insufficient_evidence", "infeasible": "infeasible",
    "central": "no_change", "duplicate_bed": "exhausted", "partial": "unresolved_conflict",
    "timeout": "provider_failure", "provider_failure": "provider_failure", "sufficient": "no_action",
}
SCENARIOS = (
    "persist", "restart", "approve", "reject", "terminal", "duplicate_prepare", "replay",
    "race", "stale", "wrong_workflow", "altered", "expired", "after_rejection", "after_expiry",
    "resource_change", "backend_failure", *PLANS, "limit", "counter", "rollback", "interrupted",
    "superseded", "prior_decision", "independent",
)


def exercise(path, name):
    first, pending = start(path, name == "sufficient")
    root = pending.root
    service = reopen(path, "sufficient" if name == "sufficient" else "resource_check")
    assert pending == service.recover(root)
    approve = decision_for(pending.review, "approved")
    reject = decision_for(pending.review, "rejected")
    expected = "pending"
    if name == "duplicate_prepare":
        blocked(lambda: service.prepare(pending.review.origin))
    elif name == "race":
        def submit(pair):
            try:
                return pair[0].decide(pending, pair[1])
            except Conflict:
                return None
        with ThreadPoolExecutor(2) as pool:
            winners = list(filter(None, pool.map(submit, [(first, approve), (service, reject)])))
        assert len(winners) == 1 and winners[0].outcome in ("approved", "rejected")
        expected = winners[0].outcome
    elif name == "independent":
        other, second = start(path)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda pair: pair[0].decide(pair[1], decision_for(pair[1].review, "rejected")),
                                    [(service, pending), (other, second)]))
        assert results[0].root != results[1].root and other.recover(second.root).outcome == "rejected"
        expected = "rejected"
    elif name == "stale":
        service.decide(pending)
        blocked(lambda: first.decide(pending, approve))
    elif name == "wrong_workflow":
        row = service.decide(pending, dict(approve, workflow_id="different"))
        assert row.review.error == "invalid_decision" and not row.review.handoff
    elif name == "altered":
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE history SET payload=replace(payload,?,?)", ("demo-A", "changed"))
        blocked(lambda: service.recover(root), ValueError)
        return "corruption_blocked", pending
    elif name in ("expired", "after_expiry"):
        with delayed() as future, patch("agents.replanning.utc_now", return_value=future):
            if name == "expired":
                row = service.decide(pending, approve)
                assert row.review.reason == "refresh_and_review" and not row.review.handoff
            else:
                row = service.replan(feedback(pending, "expired"), Inputs("missing"))
                assert row.outcome == "insufficient_evidence"
            assert service.recover(root) == row
            return row.outcome, row
    elif name == "rollback":
        with patch("agents.workflow_store.JournalSaver.put", side_effect=RuntimeError):
            blocked(lambda: service.decide(pending, approve), RuntimeError)
        assert service.recover(root) == pending
    elif name == "interrupted":
        with patch.object(Inputs, "plan", side_effect=RuntimeError):
            blocked(lambda: service.replan(feedback(pending), Inputs()), RuntimeError)
        reserved = reopen(path).recover(root)
        assert reserved.outcome == "recovery_required" and reserved.attempts == 1
        service.abandon(reserved)
        expected = "interrupted"
    elif name in ("limit", "counter"):
        row = pending
        for i in range(3):
            row = reopen(path).replan(feedback(row), Inputs("missing"))
            assert row.attempts == i + 1
        blocked(lambda: reopen(path).replan(feedback(row), Inputs()), AttemptLimit)
        assert service.recover(root) == row
        return "attempt_limit", row
    elif name in PLANS:
        expected = PLANS[name]
        service.replan(feedback(pending), Inputs(name))
    elif name in ("approve", "terminal", "replay", "reject"):
        expected = "rejected" if name == "reject" else "approved"
        terminal = service.decide(pending, reject if expected == "rejected" else approve)
        assert reopen(path).recover(root) == terminal
        if name == "replay":
            blocked(lambda: first.decide(pending, approve))
    elif name in ("resource_change", "after_rejection", "backend_failure", "superseded", "prior_decision"):
        parent = pending
        if name == "after_rejection":
            parent = service.decide(pending, reject)
        if name in ("backend_failure", "prior_decision"):
            parent = service.decide(pending, approve)
        reason = {"approved": "backend_failure", "rejected": "rejected"}.get(parent.outcome, "resource_change")
        row = service.replan(feedback(parent, reason), Inputs())
        assert row.attempts == 1 and row.review and not row.review.decision
        assert row.review.request.request_id != pending.review.request.request_id
        assert parent in service.history(root)
        blocked(lambda: first.decide(pending, reject))
        if name == "prior_decision":
            assert service.decide(row, approve).review.error == "invalid_decision"
    else:
        assert name in ("persist", "restart")
    current = service.recover(root)
    assert current.outcome == expected, (name, current.outcome)
    return expected, current


def run_scenario(name):
    with TemporaryDirectory() as directory:
        outcome, row = exercise(Path(directory) / "workflow.sqlite", name)
        for record in (row, row.review, row.review and row.review.handoff):
            if record:
                assert all(getattr(record, key) is value for key, value in flags().items())
        if row.outcome == "approved":
            assert row.review.status == "approved_pending_backend_validation"
            assert row.review.handoff.authenticated_authorization_required and row.review.handoff.atomic_execution_required
        return dict(scenario=name, outcome=outcome, attempts=row.attempts, **flags())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    selected = parser.parse_args().scenario
    for case in SCENARIOS if selected == "all" else (selected,):
        print(json.dumps(run_scenario(case)))
