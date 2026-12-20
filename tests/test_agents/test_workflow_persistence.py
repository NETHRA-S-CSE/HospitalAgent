"""Real file transactions, crash windows and durable review safeguards."""

import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from datetime import timedelta
from unittest.mock import patch

import pytest

from agents.core.exceptions import StaleResourceDataError
from agents.core.models import utc_now
from agents.demo_portfolio_review import decision_for, delayed, negotiation
from agents.demo_replanning import Inputs, feedback, reopen, start
from agents.replanning import Revision
from agents.workflow_store import Conflict, JournalSaver, WorkflowStore


@pytest.fixture
def path(tmp_path):
    return tmp_path / "journal.sqlite"


@pytest.mark.parametrize("limit", [0, 4, False, "1", 1.0])
def test_configuration(path, limit):
    with pytest.raises(ValueError):
        WorkflowStore(path, limit=limit)
    assert not path.exists()


def test_empty_store_and_lifecycle(path):
    app, _ = negotiation()
    assert not path.exists()
    store = WorkflowStore(path)
    with pytest.raises(KeyError):
        app.durable(store).recover("absent")
    path.rename(path.with_suffix(".closed"))


def test_separate_process_recovery(path):
    flow, row = start(path)
    code = """
import sys
from agents.demo_replanning import reopen, decision_for
service = reopen(sys.argv[1])
row = service.recover(sys.argv[2])
assert service.decide(row, decision_for(row.review, 'approved')).outcome == 'approved'
"""
    subprocess.run([sys.executable, "-c", code, str(path), row.root], check=True, timeout=45)
    assert flow.recover(row.root).outcome == "approved"
    with pytest.raises(Conflict):
        flow.decide(row, decision_for(row.review, "rejected"))


@pytest.mark.parametrize("sql", [
    "UPDATE history SET payload='{}'",
    "UPDATE history SET payload='broken'",
    "UPDATE history SET payload=replace(payload,'demo-A','demo-X')",
    "UPDATE history SET rev=9",
    "DELETE FROM identities",
    "UPDATE checkpoints SET type='unknown'",
    "UPDATE checkpoints SET checkpoint='{}'",
    "DELETE FROM history",
    "DELETE FROM checkpoints",
    "UPDATE settings SET version=9",
])
def test_detect_corruption(path, sql):
    flow, row = start(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(sql)
    with pytest.raises((ValueError, KeyError)):
        flow.recover(row.root)
    if "settings" in sql:
        with pytest.raises(ValueError):
            WorkflowStore(path)


def test_unrelated_file_refused(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE unrelated(x)")
        with pytest.raises(ValueError):
            WorkflowStore(path)
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == [("unrelated",)]


def test_lock_timeout(path):
    flow, row = start(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            flow.decide(row)
    assert flow.recover(row.root) == row


@pytest.mark.parametrize("boundary", ["prepare", "checkpoint", "decision", "reserve", "replacement"])
def test_rollback(path, boundary):
    app, origin = negotiation()
    flow = app.durable(WorkflowStore(path))
    root = origin.analysis.workflow_id
    if boundary not in ("prepare", "checkpoint"):
        pending = flow.prepare(origin)
    put = JournalSaver.put

    def crash(saver, config, checkpoint, metadata, versions):
        put(saver, config, checkpoint, metadata, versions)
        if metadata["step"] == 3 or boundary != "replacement":
            raise RuntimeError("after checkpoint")

    with patch.object(JournalSaver, "put", crash), pytest.raises(RuntimeError):
        if boundary == "prepare":
            with patch("agents.approval.make_request", side_effect=RuntimeError):
                flow.prepare(origin)
        elif boundary == "checkpoint":
            flow.prepare(origin)
        elif boundary == "decision":
            flow.decide(pending, decision_for(pending.review, "approved"))
        else:
            flow.replan(feedback(pending), Inputs())
    other = reopen(path)
    if boundary in ("prepare", "checkpoint"):
        with pytest.raises(KeyError):
            other.recover(root)
        assert other.prepare(origin).revision == 1
    elif boundary == "replacement":
        assert other.recover(root).outcome == "recovery_required"
        assert other.recover(root).attempts == 1
    else:
        assert other.recover(root) == pending


@pytest.mark.parametrize("replacement", [False, True])
def test_lost_return_after_commit(path, replacement):
    flow, row = start(path)
    transaction = flow.store._transaction

    @contextmanager
    def lose_response(write):
        with transaction(write) as pair:
            yield pair
        if write and (not replacement or len(flow.history(row.root)) == 3):
            raise RuntimeError("lost return")

    with patch.object(flow.store, "_transaction", lose_response), pytest.raises(RuntimeError):
        if replacement:
            flow.replan(feedback(row), Inputs())
        else:
            flow.decide(row, decision_for(row.review, "approved"))
    other = reopen(path)
    recovered = other.recover(row.root)
    assert recovered.outcome == ("pending" if replacement else "approved")
    assert recovered.revision == (3 if replacement else 2)
    with pytest.raises(Conflict):
        other.decide(row, decision_for(row.review, "rejected"))


def test_reused_decision_id(path):
    first, pending = start(path)
    second, other = start(path)
    record = decision_for(pending.review, "rejected")
    first.decide(pending, record)
    with pytest.raises(Conflict):
        second.decide(other, dict(decision_for(other.review, "approved"), decision_id=record["decision_id"]))
    assert second.recover(other.root) == other


def test_approval_expiry_at_commit_rolls_back(path):
    flow, row = start(path)
    future = utc_now() + timedelta(minutes=6)
    original = JournalSaver.put
    committed = []

    def advance(*args):
        original(*args)
        committed.append(True)

    with patch.object(JournalSaver, "put", advance), patch(
        "agents.replanning.utc_now", side_effect=lambda: future if committed else utc_now()
    ), pytest.raises(StaleResourceDataError):
        flow.decide(row, decision_for(row.review, "approved"))
    assert flow.recover(row.root) == row


def test_late_rejection_and_historical_approval(path):
    flow, row = start(path)
    approved = flow.decide(row, decision_for(row.review, "approved"))
    second, other = start(path)
    with delayed() as at, patch("agents.replanning.utc_now", return_value=at):
        assert reopen(path).recover(row.root) == approved
        with pytest.raises(Conflict):
            flow.decide(approved)
        assert second.decide(other, decision_for(other.review, "rejected")).outcome == "rejected"


def test_nested_revision_tamper(path):
    flow, row = start(path)
    altered = row.model_copy(deep=True)
    altered.review.request.portfolio.action.constraints.clear()
    for submitted in (altered, row.model_copy(update={"revision": 2}),
                      Revision.model_construct(**dict(row, executable=True))):
        with pytest.raises(ValueError):
            flow.decide(submitted, decision_for(row.review, "approved"))
    assert flow.recover(row.root) == row

# Stage 14G final gate


def rewrite_last(path, root, **updates):
    """Keep the checkpoint digest consistent to exercise semantic replay."""
    import json
    from agents.workflow_store import JsonOnly, pointer

    with closing(sqlite3.connect(path)) as db, db:
        rev, raw, token = db.execute(
            "SELECT rev,payload,checkpoint FROM history WHERE root=? ORDER BY rev DESC LIMIT 1", (root,)
        ).fetchone()
        payload = json.loads(raw)
        payload.update(updates)
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        db.execute("UPDATE history SET payload=? WHERE checkpoint=?", (raw, token))
        checkpoint = json.loads(db.execute("SELECT checkpoint FROM checkpoints WHERE checkpoint_id=?",
                                           (token,)).fetchone()[0])
        checkpoint["channel_values"] = pointer(raw, rev)
        db.execute("UPDATE checkpoints SET checkpoint=? WHERE checkpoint_id=?",
                   (JsonOnly().dumps_typed(checkpoint)[1], token))


@pytest.mark.parametrize("limit", [1, 3])
def test_configured_limit_on_read(path, limit):
    flow, row = start(path)
    for _ in range(3):
        row = flow.replan(feedback(row), Inputs("missing"))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE settings SET attempts=?", (limit,))
    store = WorkflowStore(path, limit=limit)
    if limit == 1:
        with pytest.raises(ValueError):
            store.history(row.root)
    else:
        assert store.history(row.root)[-1] == row


@pytest.mark.parametrize("outcome", ["no_change", "infeasible", "exhausted", "unresolved_conflict",
                                      "pending", "recovery_required", "no_action"])
def test_inconsistent_result_history(path, outcome):
    flow, row = start(path)
    flow.replan(feedback(row), Inputs("missing"))
    rewrite_last(path, row.root, outcome=outcome)
    with pytest.raises(ValueError):
        flow.recover(row.root)


@pytest.mark.parametrize("outcome", ["interrupted", "provider_failure", "no_change", "insufficient_evidence"])
def test_mislabeled_negotiation_history(path, outcome):
    flow, row = start(path)
    result = flow.replan(feedback(row), Inputs("infeasible"))
    assert result.negotiation and result.outcome == "infeasible"
    rewrite_last(path, row.root, outcome=outcome)
    with pytest.raises(ValueError):
        flow.recover(row.root)


@pytest.mark.parametrize("field", ["parent", "digest", "attempts", "mixed", "nested", "backend", "initial"])
def test_recovery_invariants(path, field):
    flow, row = start(path)
    if field in ("parent", "digest"):
        with closing(sqlite3.connect(path)) as db, db:
            if field == "parent":
                db.execute("UPDATE checkpoints SET parent_checkpoint_id='missing'")
            else:
                db.execute("UPDATE checkpoints SET checkpoint=json_set(checkpoint,'$.channel_values.digest','bad')")
    elif field == "attempts":
        rewrite_last(path, row.root, attempts=1)
    elif field == "mixed":
        rewrite_last(path, row.root, analysis=row.review.origin.analysis.model_dump(mode="json"))
    elif field == "initial":
        from agents.core.approval_result import finalize
        with delayed() as at, patch("agents.replanning.utc_now", return_value=at):
            review = row.review
            expired = finalize(review.origin, review.request, None, None, at, review.result_id, review.trace.trace_id)
            rewrite_last(path, row.root, review=expired.model_dump(mode="json"),
                         at=expired.model_dump(mode="json")["assessed_at"])
            with pytest.raises(ValueError):
                flow.recover(row.root)
            return
    else:
        raw = row.review.model_dump(mode="json")
        if field == "nested":
            raw["request"]["portfolio"]["action"]["requires_approval"] = False
        else:
            raw["origin"]["analysis"]["agent_results"][0]["snapshot"]["data_source"] = "backend"
        rewrite_last(path, row.root, review=raw)
    with pytest.raises(ValueError):
        flow.recover(row.root)


def test_duplicate_revision_identity_on_recovery(path):
    flow, row = start(path)
    rewrite_last(path, row.root, record_id=row.review.result_id)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM identities WHERE id=?", (row.record_id,))
    with pytest.raises(ValueError):
        flow.recover(row.root)


def test_expiry_at_recorded_revision_time(path):
    flow, row = start(path)
    flow.decide(row, decision_for(row.review, "approved"))
    with delayed() as at, patch("agents.replanning.utc_now", return_value=at):
        rewrite_last(path, row.root, at=at.isoformat().replace("+00:00", "Z"))
        with pytest.raises(ValueError):
            flow.recover(row.root)


@pytest.mark.parametrize("case", ["no_conflict", "sufficient"])
def test_expiry_after_replanning_checkpoint(path, case):
    _, row = start(path, case == "sufficient")
    service = reopen(path, "sufficient" if case == "sufficient" else "resource_check")
    clock = []
    original = JournalSaver.put

    def advance(saver, config, checkpoint, metadata, versions):
        original(saver, config, checkpoint, metadata, versions)
        if metadata["step"] == 3:
            clock.append(utc_now() + timedelta(minutes=6))

    with patch.object(JournalSaver, "put", advance), patch(
        "agents.replanning.utc_now", side_effect=lambda: clock[0] if clock else utc_now()
    ):
        stopped = service.replan(feedback(row), Inputs(case))
        assert stopped.outcome == "insufficient_evidence" and stopped.attempts == 1
        assert service.history(row.root)[2:] == (stopped,)


def test_expiry_before_replacement_save(path):
    from agents.approval import ApprovalWorkflow

    flow, row = start(path)
    original = ApprovalWorkflow.prepare
    clock = []

    def expire(session, origin):
        result = original(session, origin)
        clock.append(utc_now() + timedelta(minutes=6))
        return result

    with patch.object(ApprovalWorkflow, "prepare", expire), patch(
        "agents.replanning.utc_now", side_effect=lambda: clock[0] if clock else utc_now()
    ):
        stopped = flow.replan(feedback(row), Inputs())
        assert stopped.outcome == "insufficient_evidence" and not stopped.review


def test_refresh_cannot_be_initial_replacement(path):
    from agents.core.approval_result import finalize

    flow, row = start(path)
    replacement = flow.replan(feedback(row), Inputs())
    review = replacement.review
    with delayed() as at, patch("agents.replanning.utc_now", return_value=at):
        expired = finalize(review.origin, review.request, None, None, at, review.result_id, review.trace.trace_id)
        data = expired.model_dump(mode="json")
        rewrite_last(path, row.root, review=data, at=data["assessed_at"])
        with pytest.raises((ValueError, StaleResourceDataError)):
            flow.recover(row.root)
