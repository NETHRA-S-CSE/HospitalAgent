'''Combined deterministic emergency capacity assessment.

Internal Member 1 component.
Synthetic operational decision support only.
No clinical decisions, resource allocation, or execution.
'''

from agents.core.emergency_models import EmergencyEvidence

from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)

from agents.core.exceptions import InvalidResourceDataError

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)

from agents.tools.emergency_bed_assessor import (
    EmergencyBedAssessor,
)

from agents.tools.emergency_staff_assessor import (
    EmergencyStaffAssessor,
)

from agents.tools.emergency_equipment_assessor import (
    EmergencyEquipmentAssessor,
)


class EmergencyCapacityAssessor:
    '''Combine validated emergency resource assessments.'''

    def __init__(self):
        self._validator = EmergencyDemandValidator()

    def assess(
        self,
        evidence: EmergencyEvidence,
    ) -> EmergencyCapacityAssessment:

        validated, readiness, resolved = (
            self._validator.validate(evidence)
        )

        agent_input = validated.agent_input
        event = agent_input.event
        context = agent_input.context
        requirements = context.resource_requirements

        department = event.department_code.strip().upper()

        if not readiness.ready or readiness.issues:
            raise InvalidResourceDataError(
                "Emergency evidence is not ready."
            )

        if readiness.evidence_id != validated.evidence_id:
            raise InvalidResourceDataError(
                "Readiness evidence reference mismatch."
            )

        if readiness.department_code != department:
            raise InvalidResourceDataError(
                "Readiness department mismatch."
            )

        evidence_refs = validated.collect_evidence_refs()

        if set(readiness.evidence_refs) != set(evidence_refs):
            raise InvalidResourceDataError(
                "Readiness evidence references mismatch."
            )

        if requirements is None or not requirements.is_complete:
            raise InvalidResourceDataError(
                "Complete emergency requirements are required."
            )

        if (
            resolved.context_id != context.context_id
            or resolved.requirements_id != requirements.requirements_id
            or resolved.source_reference != requirements.source_reference
            or resolved.demand_scope != context.demand_scope
        ):
            raise InvalidResourceDataError(
                "Resolved emergency demand provenance mismatch."
            )

        bed_result = validated.bed_result
        staff_result = validated.staff_result
        equipment_snapshot = validated.equipment_snapshot

        if (
            bed_result is None
            or bed_result.snapshot is None
            or bed_result.assessment is None
            or staff_result is None
            or staff_result.snapshot is None
            or staff_result.assessment is None
            or equipment_snapshot is None
        ):
            raise InvalidResourceDataError(
                "Complete resource evidence is required."
            )

        bed_assessment = EmergencyBedAssessor._calculate(
            validated,
            resolved,
        )

        staff_assessments = EmergencyStaffAssessor._calculate(
            validated,
            resolved,
        )

        equipment_assessments = (
            EmergencyEquipmentAssessor._calculate(
                validated,
                resolved,
            )
        )

        staff_baseline = staff_result.assessment

        assumptions = [
            *bed_result.assessment.assumptions,
            *staff_baseline.assumptions,
            "Synthetic operational decision support only.",
            "No unconfirmed future bed departures are counted.",
            "Assigned staff coverage is not spare capacity.",
            "Staff shortages are calculated separately by role.",
            "Equipment demand is explicit and independent of forecast inclusion.",
            "Only observed available equipment is counted.",
            "Equipment availability does not establish clinical suitability.",
            "An absent category in a complete equipment snapshot has zero observed availability.",
            "Hypothetical optimization results are not counted as current capacity.",
            "Independent resource assessments do not establish joint feasibility.",
            "Resource changes require human approval and backend revalidation.",
        ]

        assumptions = list(dict.fromkeys(assumptions))

        return EmergencyCapacityAssessment(
            evidence_id=validated.evidence_id,
            readiness_id=readiness.readiness_id,
            resolution_id=resolved.resolution_id,
            event_id=event.event_id,
            context_id=resolved.context_id,
            requirements_id=resolved.requirements_id,
            source_reference=resolved.source_reference,
            department_code=department,
            shift=agent_input.shift,
            forecast_hours=event.forecast_hours,
            demand_scope=resolved.demand_scope,
            bed_assessment=bed_assessment,
            staff_snapshot_id=staff_result.snapshot.snapshot_id,
            staff_forecast_id=staff_baseline.forecast_id,
            staff_baseline_assessment_id=staff_baseline.assessment_id,
            staff_assessments=staff_assessments,
            equipment_snapshot_id=equipment_snapshot.snapshot_id,
            equipment_assessments=equipment_assessments,
            evidence_refs=evidence_refs,
            assumptions=assumptions,
            coverage_policy=staff_baseline.coverage_policy,
        )
