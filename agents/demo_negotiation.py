"""Independent synthetic portfolios. No resource is drawn from a specialist fixture."""

import argparse
import json
from datetime import timedelta

from agents.core.models import utc_now
from agents.core.negotiation_models import fingerprint, safety
from agents.demo_orchestrator import build_scenario
from agents.tools.negotiation_provider import MockPlanningProvider


SCENARIOS = (
    "no_conflict", "duplicate_bed", "ventilator", "staff_overlap", "staff_adjacent",
    "inventory_conflict", "resolved", "infeasible", "unranked", "missing_candidates",
    "missing_transfer", "aggregate_only", "stale_candidate", "repeated", "limit",
    "provider_failure", "partial", "wrong_scenario", "emergency", "central",
    "zero", "internal", "inventory_exact", "no_new_information", "missing_policy",
)
ITEMS = {
    "bed": ("icu", "bed"), "equipment": ("ventilator", "asset"),
    "staff": ("nurse", "person"), "inventory": ("SUP-MSK-002", "boxes"),
}


class DemoProvider(MockPlanningProvider):
    def __init__(self, scenario, script):
        super().__init__(script)
        self.scenario = scenario

    def retrieve(self, query):
        if self.scenario == "provider_failure":
            raise TimeoutError()
        batch = super().retrieve(query)
        if self.scenario == "stale_candidate":
            return batch.model_copy(update={"generated_at": query.requested_at - timedelta(minutes=6)})
        if self.scenario == "wrong_scenario":
            return batch.model_copy(update={"query": query.model_copy(update={"scenario_id": "other"})})
        return batch


def build_case(name):
    if name not in SCENARIOS:
        raise ValueError("Unknown negotiation scenario.")
    kind, route = "bed", "resource_check"
    if name.startswith("inventory"):
        kind, route = "inventory", "inventory_alert"
    elif name.startswith("staff"):
        kind, route = "staff", "staff_shortage"
    elif name in ("ventilator", "emergency"):
        kind, route = "equipment", "emergency_included"
    app, request = build_scenario(route)
    analysis = app.run(request)
    context, provider = planning_case(name, analysis, kind, route)
    return app, analysis, context, provider


def planning_case(name, analysis, kind="bed", route="resource_check"):
    category, unit = ITEMS[kind]
    observed = utc_now()
    start = observed + timedelta(hours=1)
    common = dict(kind=kind, category=category, unit=unit, department="ICU")
    scope = "synthetic-" + analysis.workflow_id
    snapshot = "snapshot-" + analysis.workflow_id
    quantity = 3 if kind == "inventory" else 1
    demands = []
    for index in range(2):
        begin = start + timedelta(hours=index if name == "staff_adjacent" else 0)
        demands.append(dict(**common, requirement_id=f"need-{index}",
                            finding_id=analysis.findings[0].finding_id if route != "resource_check"
                            else next(f.finding_id for f in analysis.findings if f.agent_name == "bed_agent"),
                            quantity=0 if name == "zero" else quantity,
                            start=begin, end=begin + timedelta(hours=1)))
    assets = [dict(**common, resource_id=key, snapshot_id=snapshot, scenario_id=scope,
                   capacity=(6 if name == "inventory_exact" else 5) if kind == "inventory" else 1,
                   status="available", eligible_for=["need-0", "need-1"],
                   transfer_allowed=None, donor_protected=None,
                   start=start, end=start + timedelta(hours=2)) for key in ("demo-A", "demo-B", "demo-C")]
    if name == "central":
        staff = dict(kind="staff", category="nurse", unit="person")
        demands[1].update(**staff, finding_id=next(
            f.finding_id for f in analysis.findings if f.agent_name == "staff_agent"))
        assets[1].update(**staff, eligible_for=["need-1"])
        assets[0].update(eligible_for=["need-0"])
    if name == "missing_transfer":
        assets[0].update(department="MED", donor_protected=True)

    def option(key, resources):
        plans = []
        for i, resource in enumerate(resources):
            claim = dict(claim_id=f"{key}-claim-{i}", requirement_id=f"need-{i}",
                         resource_id="demo-" + resource, quantity=quantity, unit=demands[i]["unit"])
            if name == "internal" and plans:
                plans[0]["claims"].append(claim)
            else:
                plans.append(dict(plan_id=f"{key}-plan-{i}", claims=[claim]))
        return dict(candidate_id=key, snapshot_id=snapshot, scenario_id=scope, plans=plans,
                    fulfillment="partial" if len(resources) == 1 else "full",
                    staff_schedule_verified=True if kind == "staff" or name == "central" else None)

    # Each explicit row is a complete option, never a pool for set selection.
    options = {
        "no_conflict": ["AB"], "central": ["AB"], "emergency": ["AB"],
        "resolved": ["AA", "AB"], "infeasible": ["AA", "AB"],
        "unranked": ["AB", "AC"], "partial": ["A"], "repeated": ["AA", "AB"],
        "limit": ["AA", "BB", "CC"], "no_new_information": ["AA", "AB"],
        "zero": [], "aggregate_only": [], "missing_candidates": [],
    }.get(name, ["AA"])
    script = {
        "unranked": [("AC", "AB")], "infeasible": [("AA",), None],
        "repeated": [("AA",), ("AA",)], "no_new_information": [("AA",), ()],
    }.get(name, [(key,) for key in options])
    context = dict(
        request_id="demo-request", workflow_id=analysis.workflow_id, analysis_digest=fingerprint(analysis),
        evidence_refs=sorted(f.finding_id for f in analysis.findings), scenario_id=scope,
        snapshot_id=snapshot, observed_at=observed, synthetic_only=True,
        requirements=None if name == "aggregate_only" else demands,
        resources=assets if options else [], candidates=[option(key, key) for key in options],
        policy=None if name == "missing_policy" else dict(
            version="coordination-demo-v1", enabled=True, synthetic_only=True,
            mode="partial_review" if name == "partial" else "strict"),
    )
    return context, DemoProvider(name, script)


def run_scenario(name):
    app, analysis, context, provider = build_case(name)
    result = app.negotiate(analysis, context, provider)
    return dict(scenario=name, scope="independent_hypothetical_portfolio", scenario_id=result.context.scenario_id,
                snapshot_id=result.context.snapshot_id, evidence_refs=result.context.evidence_refs,
                originating_agents=analysis.completed_agents, round_count=len(result.rounds),
                rounds=[dict(error=r.error, candidates=[a.model_dump(mode="json") for a in r.assessments])
                        for r in result.rounds],
                **result.recommendation.model_dump(), **{k: getattr(result, k) for k in safety()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    selected = parser.parse_args().scenario
    for scenario in SCENARIOS if selected == "all" else [selected]:
        print(json.dumps(run_scenario(scenario), allow_nan=False))
