"""Check an explicit portfolio without searching for, ranking or repairing assignments."""

from itertools import combinations
from typing import Literal

from agents.core.negotiation_models import Candidate, Checked, Count, Key, NegotiationContext, Unit


class Conflict(Checked):
    code: Literal["unavailable", "outside_window", "missing_eligibility", "ineligible",
                  "transfer_denied", "donor_unprotected", "schedule_unverified",
                  "inventory_capacity", "bed_overlap", "staff_overlap", "equipment_overlap"]
    scope: Literal["internal", "cross_plan"]
    resource_id: Key
    claim_ids: tuple[Key, ...]
    plan_ids: tuple[Key, ...]


class Coverage(Checked):
    requirement_id: Key
    unit: Unit
    requested: Count
    covered: Count
    remaining: Count


class Assessment(Checked):
    candidate_id: Key
    plan_ids: tuple[Key, ...]
    conflicts: tuple[Conflict, ...]
    # Proposed amounts only. A conflicting portfolio supplies no usable allocation.
    proposed_coverage: tuple[Coverage, ...]
    disposition: Literal["compatible", "conflict", "partial_review", "partial_disallowed"]


def assess(context: NegotiationContext, candidate: Candidate) -> Assessment:
    demands = {r.requirement_id: r for r in context.requirements}
    assets = {r.resource_id: r for r in context.resources}
    proposed = dict.fromkeys(demands, 0)
    by_asset = {}
    errors = []

    def flag(code, rows):
        plans = sorted({p for p, _ in rows})
        errors.append(Conflict(code=code, scope="cross_plan" if len(plans) > 1 else "internal",
                               resource_id=rows[0][1].resource_id, plan_ids=plans,
                               claim_ids=sorted(c.claim_id for _, c in rows)))

    for plan in candidate.plans:
        for claim in plan.claims:
            req, asset = demands[claim.requirement_id], assets[claim.resource_id]
            proposed[req.requirement_id] += claim.quantity
            row = (plan.plan_id, claim)
            by_asset.setdefault(asset.resource_id, []).append(row)
            if asset.status != "available":
                flag("unavailable", [row])
            if not asset.start <= req.start < req.end <= asset.end:
                flag("outside_window", [row])
            if asset.eligible_for is None:
                flag("missing_eligibility", [row])
            elif req.requirement_id not in asset.eligible_for:
                flag("ineligible", [row])
            if asset.department != req.department:
                if asset.transfer_allowed is not True:
                    flag("missing_eligibility" if asset.transfer_allowed is None else "transfer_denied", [row])
                if asset.donor_protected is not True:
                    flag("donor_unprotected", [row])
            if asset.kind == "staff" and candidate.staff_schedule_verified is not True:
                flag("schedule_unverified", [row])

    for resource_id, rows in by_asset.items():
        asset = assets[resource_id]
        if asset.kind == "inventory":
            # Consumables do not replenish when the first window closes.
            if sum(c.quantity for _, c in rows) > asset.capacity:
                flag("inventory_capacity", rows)
            continue
        for a, b in combinations(rows, 2):
            left, right = (demands[c.requirement_id] for _, c in (a, b))
            if left.start < right.end and right.start < left.end:
                flag(asset.kind + "_overlap", [a, b])

    disposition = "compatible"
    if errors:
        disposition = "conflict"
    elif candidate.fulfillment == "partial":
        disposition = "partial_review" if context.policy.mode == "partial_review" else "partial_disallowed"
    return Assessment(
        candidate_id=candidate.candidate_id, plan_ids=sorted(p.plan_id for p in candidate.plans),
        conflicts=sorted(errors, key=lambda e: (e.resource_id, e.code, e.claim_ids)),
        proposed_coverage=[Coverage(requirement_id=k, unit=r.unit, requested=r.quantity,
                                    covered=proposed[k], remaining=r.quantity - proposed[k])
                           for k, r in sorted(demands.items())], disposition=disposition,
    )
