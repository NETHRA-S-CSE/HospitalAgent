"""Emergency resource assessment agent.

Coordinates existing resource assessment components.

This agent is restricted to synthetic operational analysis.
It does not perform clinical decisions or resource execution.
"""

from __future__ import annotations

from copy import deepcopy

from langgraph.graph import (
    START,
    END,
    StateGraph,
)

from pydantic import ValidationError

from agents.core.models import (
    new_id,
    AgentFinding,
    AgentTrace,
    WorkflowError,
)

from agents.core.enums import (
    AgentName,
    DataSource,
    FindingSeverity,
)

from agents.core.exceptions import (
    AgentError,
    InvalidResourceDataError,
    ProviderUnavailableError,
    StaleResourceDataError,
)

from agents.core.bed_agent_models import (
    BedAgentResult,
)

from agents.core.staff_agent_models import (
    StaffAgentInput,
    StaffAgentResult,
)

from agents.core.equipment_models import (
    EquipmentCapacitySnapshot,
)

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyEvidence,
)

from agents.core.emergency_agent_models import (
    EmergencyAgentState,
)


from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)

from agents.tools.emergency_capacity_assessor import (
    EmergencyCapacityAssessor,
)

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceNotReadyError,
)

from agents.bed_agent import BedAgent
from agents.staff_agent import StaffAgent

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)

from agents.tools.emergency_reasoning_provider import (
    EmergencyReasoningPayload,
    EmergencyReasoningProvider,
    validate_response,
)
from agents.tools.reasoning_policy import (
    SYNTHETIC_DEPARTMENTS,
    local_evidence_collection,
)

from agents.core.emergency_agent_models import (
    EmergencyReasoning,
    OUTCOME_RECOMMENDATIONS,
    OUTCOME_FINDING_STATUS,
    EmergencyAgentResult,
)


class EmergencyAgent:
    """Coordinate emergency resource assessment dependencies.

    Dependencies are supplied externally so the agent can
    operate with synthetic providers during development
    and approved integration providers in later stages.
    """

    def __init__(
        self,
        *,
        bed_agent: BedAgent,
        staff_agent: StaffAgent,
        equipment_resources: EquipmentResourceAdapter,
        reasoning_provider: EmergencyReasoningProvider | None = None,
    ) -> None:

        if not isinstance(bed_agent, BedAgent):
            raise TypeError(
                "bed_agent must be a BedAgent instance."
            )

        if not isinstance(staff_agent, StaffAgent):
            raise TypeError(
                "staff_agent must be a StaffAgent instance."
            )

        if not isinstance(
            equipment_resources,
            EquipmentResourceAdapter,
        ):
            raise TypeError(
                "equipment_resources must be an "
                "EquipmentResourceAdapter instance."
            )

        self._bed_agent = bed_agent
        self._staff_agent = staff_agent
        self._equipment_resources = equipment_resources
        self._reasoning_provider = reasoning_provider

        self._capacity_assessor = EmergencyCapacityAssessor()

        self.graph = self.build_graph()


    @staticmethod
    def create_initial_state(
        agent_input: EmergencyAgentInput | dict,
    ) -> EmergencyAgentState:
        """Validate input and create an independent run state."""

        raw_input = (
            agent_input.model_dump(mode="python")
            if isinstance(agent_input, EmergencyAgentInput)
            else agent_input
        )

        validated = EmergencyAgentInput.model_validate(
            raw_input
        )

        normalized_input = validated.model_dump(
            mode="python"
        )

        normalized_input["event"]["department_code"] = (
            validated.event.department_code.strip().upper()
        )

        validated = EmergencyAgentInput.model_validate(
            normalized_input
        )

        return {
            "run_id": new_id(),
            "agent_input": validated.model_dump(
                mode="json"
            ),
            "bed_result": None,
            "staff_result": None,
            "equipment_snapshot": None,
            "evidence": None,
            "assessment": None,
            "errors": [],
            "traces": [],
        }

    @staticmethod
    def initialize_workflow(
        state: EmergencyAgentState,
    ) -> dict:
        """Validate the input at the graph entry boundary."""

        EmergencyAgentInput.model_validate(
            state["agent_input"]
        )

        if not state.get("run_id"):
            raise ValueError(
                "Emergency workflow requires a run ID."
            )

        return {}


    @staticmethod
    def add_trace(
        state: EmergencyAgentState,
        activity: str,
        message: str,
    ) -> list[dict]:
        """Append a structured emergency activity trace."""

        trace = AgentTrace(
            agent_name=AgentName.EMERGENCY,
            activity=activity,
            message=message,
        )

        return [
            *state.get("traces", []),
            trace.model_dump(mode="json"),
        ]

    @staticmethod
    def add_error(
        state: EmergencyAgentState,
        error_code: str,
        message: str,
        retryable: bool = False,
    ) -> list[dict]:
        """Append a non-sensitive workflow error."""

        error = WorkflowError(
            agent_name=AgentName.EMERGENCY,
            error_code=error_code,
            message=message,
            retryable=retryable,
        )

        return [
            *state.get("errors", []),
            error.model_dump(mode="json"),
        ]

    def collection_failure(
        self,
        state: EmergencyAgentState,
        *,
        resource: str,
        field: str,
        exception: AgentError | ValidationError,
    ) -> dict:
        """Record an expected collection failure."""

        retryable = False

        if isinstance(
            exception,
            ProviderUnavailableError,
        ):
            error_code = "provider_unavailable"
            message = (
                f"{resource} evidence provider is unavailable."
            )
            retryable = True

        elif isinstance(
            exception,
            StaleResourceDataError,
        ):
            error_code = "stale_resource_data"
            message = (
                f"{resource} evidence is stale."
            )
            retryable = True

        elif isinstance(
            exception,
            (InvalidResourceDataError, ValidationError),
        ):
            error_code = "invalid_resource_data"
            message = (
                f"Valid {resource} evidence is unavailable."
            )

        else:
            error_code = "emergency_resource_failure"
            message = (
                f"{resource} evidence collection failed."
            )

        return {
            field: None,
            "errors": self.add_error(
                state,
                error_code,
                message,
                retryable,
            ),
            "traces": self.add_trace(
                state,
                f"{resource}_collection_failed",
                message,
            ),
        }

    def collect_bed_evidence(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Collect and validate existing bed agent evidence."""

        agent_input = EmergencyAgentInput.model_validate(
            state["agent_input"]
        )

        try:
            with local_evidence_collection():
                raw = self._bed_agent.run(agent_input.event)

            if not isinstance(raw, BedAgentResult):
                raise InvalidResourceDataError(
                    "Invalid bed result type."
                )

            result = BedAgentResult.model_validate(
                raw.model_dump(mode="python")
            )

            EmergencyEvidence(
                agent_input=agent_input,
                bed_result=result,
            )

        except (AgentError, ValidationError) as exc:
            return self.collection_failure(
                state,
                resource="bed",
                field="bed_result",
                exception=exc,
            )

        update = {
            "bed_result": result.model_dump(mode="json"),
            "traces": self.add_trace(
                state,
                "bed_evidence_collected",
                f"Bed agent returned outcome: {result.outcome}.",
            ),
        }

        if result.outcome in (
            "failed",
            "insufficient_data",
        ):
            update["errors"] = self.add_error(
                state,
                "unusable_bed_result",
                "Bed agent returned unusable assessment evidence.",
                retryable=bool(result.errors) and all(
                    error.retryable
                    for error in result.errors
                ),
            )

        return update

    def collect_staff_evidence(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Collect shift-specific staff agent evidence."""

        agent_input = EmergencyAgentInput.model_validate(
            state["agent_input"]
        )

        try:
            with local_evidence_collection():
                raw = self._staff_agent.run(
                    StaffAgentInput(event=agent_input.event, shift=agent_input.shift)
                )

            if not isinstance(raw, StaffAgentResult):
                raise InvalidResourceDataError(
                    "Invalid staff result type."
                )

            result = StaffAgentResult.model_validate(
                raw.model_dump(mode="python")
            )

            EmergencyEvidence(
                agent_input=agent_input,
                staff_result=result,
            )

        except (AgentError, ValidationError) as exc:
            return self.collection_failure(
                state,
                resource="staff",
                field="staff_result",
                exception=exc,
            )

        update = {
            "staff_result": result.model_dump(mode="json"),
            "traces": self.add_trace(
                state,
                "staff_evidence_collected",
                f"Staff agent returned outcome: {result.outcome}.",
            ),
        }

        if result.outcome in (
            "failed",
            "insufficient_data",
        ):
            update["errors"] = self.add_error(
                state,
                "unusable_staff_result",
                "Staff agent returned unusable assessment evidence.",
                retryable=bool(result.errors) and all(
                    error.retryable
                    for error in result.errors
                ),
            )

        return update

    def collect_equipment_evidence(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Collect department-specific equipment evidence."""

        agent_input = EmergencyAgentInput.model_validate(
            state["agent_input"]
        )

        try:
            raw = (
                self._equipment_resources
                .get_equipment_snapshot(
                    agent_input.event.department_code
                )
            )

            if not isinstance(
                raw,
                EquipmentCapacitySnapshot,
            ):
                raise InvalidResourceDataError(
                    "Invalid equipment snapshot type."
                )

            snapshot = EquipmentCapacitySnapshot.model_validate(
                raw.model_dump(mode="python")
            )

            EmergencyEvidence(
                agent_input=agent_input,
                equipment_snapshot=snapshot,
            )

        except (AgentError, ValidationError) as exc:
            return self.collection_failure(
                state,
                resource="equipment",
                field="equipment_snapshot",
                exception=exc,
            )

        return {
            "equipment_snapshot": snapshot.model_dump(
                mode="json"
            ),
            "traces": self.add_trace(
                state,
                "equipment_evidence_collected",
                (
                    f"Retrieved {snapshot.total_equipment} "
                    "equipment records."
                ),
            ),
        }

    def assemble_evidence(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Combine available evidence without inventing data."""

        try:
            evidence = EmergencyEvidence.model_validate(
                {
                    "agent_input": state["agent_input"],
                    "bed_result": state.get("bed_result"),
                    "staff_result": state.get("staff_result"),
                    "equipment_snapshot": state.get(
                        "equipment_snapshot"
                    ),
                }
            )

        except (AgentError, ValidationError):
            message = (
                "Combined emergency evidence failed validation."
            )

            return {
                "evidence": None,
                "errors": self.add_error(
                    state,
                    "invalid_emergency_evidence",
                    message,
                ),
                "traces": self.add_trace(
                    state,
                    "evidence_assembly_failed",
                    message,
                ),
            }

        available_count = sum(
            item is not None
            for item in (
                evidence.bed_result,
                evidence.staff_result,
                evidence.equipment_snapshot,
            )
        )

        return {
            "evidence": evidence.model_dump(mode="json"),
            "traces": self.add_trace(
                state,
                "evidence_assembled",
                (
                    f"Assembled {available_count} of 3 "
                    "resource evidence components. "
                    "Readiness validation is pending."
                ),
            ),
        }

    def assessment_failure(
        self,
        state: EmergencyAgentState,
        *,
        outcome: str,
        error_code: str,
        message: str,
        retryable: bool = False,
    ) -> dict:
        """Record a blocked or failed capacity assessment."""

        return {
            "assessment": None,
            "outcome": outcome,
            "errors": self.add_error(
                state,
                error_code,
                message,
                retryable,
            ),
            "traces": self.add_trace(
                state,
                "capacity_assessment_blocked"
                if outcome == "insufficient_data"
                else "capacity_assessment_failed",
                message,
            ),
        }


    def assess_capacity(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Assess validated emergency resource capacity.

        Missing or unusable evidence never implies zero shortage.
        This node does not perform emergency optimization,
        clinical decisions, or resource execution.
        """

        raw_evidence = state.get("evidence")

        if raw_evidence is None:

            return self.assessment_failure(
                state,
                outcome="insufficient_data",
                error_code="missing_emergency_evidence",
                message=(
                    "Combined emergency evidence is unavailable."
                ),
            )

        try:

            evidence = EmergencyEvidence.model_validate(
                raw_evidence
            )

            expected_input = (
                EmergencyAgentInput.model_validate(
                    state["agent_input"]
                )
            )

            if evidence.agent_input != expected_input:

                raise InvalidResourceDataError(
                    "Emergency evidence context mismatch."
                )

        except (InvalidResourceDataError, ValidationError):

            return self.assessment_failure(
                state,
                outcome="insufficient_data",
                error_code="invalid_emergency_evidence",
                message=(
                    "Combined emergency evidence is invalid."
                ),
            )

        try:

            assessment = self._capacity_assessor.assess(
                evidence
            )

        except EmergencyEvidenceNotReadyError as exc:

            issue_codes = sorted({
                issue.code.value
                if hasattr(issue.code, "value")
                else str(issue.code)
                for issue in exc.readiness.issues
            })

            refreshable_issues = {
                "stale_resource_snapshot",
                "stale_forecast_evidence",
                "resource_observation_skew",
            }

            collection_dependent_issues = {
                "missing_bed_assessment",
                "missing_staff_assessment",
                "missing_equipment_snapshot",
                "unusable_bed_result",
                "unusable_staff_result",
            }

            previous_errors = state.get("errors", [])

            collection_retryable = bool(
                previous_errors
            ) and all(
                error.get("retryable") is True
                for error in previous_errors
            )

            retryable = bool(issue_codes) and all(
                (
                    code in refreshable_issues
                    or (
                        code in collection_dependent_issues
                        and collection_retryable
                    )
                )
                for code in issue_codes
            )

            # A known non-retryable collection failure
            # must not be overridden by stale evidence.

            if any(
                error.get("retryable") is not True
                for error in previous_errors
            ):
                retryable = False

            message = (
                "Emergency evidence is not ready for assessment."
            )

            if issue_codes:

                message += (
                    " Blocking issues: "
                    + ", ".join(issue_codes)
                    + "."
                )

            return self.assessment_failure(
                state,
                outcome="insufficient_data",
                error_code="emergency_evidence_not_ready",
                message=message,
                retryable=retryable,
            )

        except InvalidResourceDataError:

            return self.assessment_failure(
                state,
                outcome="insufficient_data",
                error_code="invalid_resource_data",
                message=(
                    "Emergency requirements or resource "
                    "evidence failed assessment validation."
                ),
            )

        except StaleResourceDataError:

            return self.assessment_failure(
                state,
                outcome="insufficient_data",
                error_code="stale_resource_data",
                message=(
                    "Emergency assessment evidence is stale."
                ),
                retryable=True,
            )

        except ProviderUnavailableError:

            return self.assessment_failure(
                state,
                outcome="failed",
                error_code="provider_unavailable",
                message=(
                    "Emergency capacity assessment "
                    "provider is unavailable."
                ),
                retryable=True,
            )

        except AgentError:

            return self.assessment_failure(
                state,
                outcome="failed",
                error_code="emergency_assessment_failure",
                message=(
                    "Emergency capacity assessment failed."
                ),
            )

        # An invalid assessor output is an internal contract
        # violation, not a confirmed resource shortage.

        try:

            if not isinstance(
                assessment,
                EmergencyCapacityAssessment,
            ):

                raise InvalidResourceDataError(
                    "Invalid capacity assessment result type."
                )

            assessment = assessment.validated_copy()

            requirements = (
                expected_input.context.resource_requirements
            )

            if requirements is None:

                raise InvalidResourceDataError(
                    "Capacity assessment has no source requirements."
                )

            if (
                assessment.evidence_id != evidence.evidence_id
                or assessment.event_id
                != expected_input.event.event_id
                or assessment.department_code
                != expected_input.event.department_code
                or assessment.shift != expected_input.shift
                or assessment.forecast_hours
                != expected_input.event.forecast_hours
                or assessment.context_id
                != expected_input.context.context_id
                or assessment.demand_scope
                != expected_input.context.demand_scope
                or assessment.requirements_id
                != requirements.requirements_id
                or assessment.source_reference
                != requirements.source_reference
                or assessment.evidence_refs
                != evidence.collect_evidence_refs()
            ):

                raise InvalidResourceDataError(
                    "Capacity assessment provenance mismatch."
                )

        except (InvalidResourceDataError, ValidationError):

            return self.assessment_failure(
                state,
                outcome="failed",
                error_code="invalid_emergency_assessment",
                message=(
                    "Emergency capacity assessment returned "
                    "an invalid result."
                ),
            )

        outcome = (
            "shortage_detected"
            if assessment.optimization_required
            else "no_shortage"
        )

        message = (
            "Emergency capacity assessment completed. "
            f"Projected bed shortage: "
            f"{assessment.adjusted_bed_shortage}; "
            f"staff shortage: "
            f"{assessment.total_adjusted_staff_shortage}; "
            f"equipment shortage: "
            f"{assessment.total_equipment_shortage}. "
            "No emergency optimization or execution performed."
        )

        return {
            "assessment": assessment.model_dump(
                mode="json"
            ),
            "outcome": outcome,
            "traces": self.add_trace(
                state,
                "capacity_assessed",
                message,
            ),
        }


    @staticmethod
    def is_reasoning_eligible(
        evidence: EmergencyEvidence,
        assessment: EmergencyCapacityAssessment,
    ) -> bool:
        """Require validated, complete mock evidence at every resource boundary."""
        agent_input = evidence.agent_input
        bed = evidence.bed_result
        staff = evidence.staff_result
        equipment = evidence.equipment_snapshot
        if (
            agent_input.event.department_code not in SYNTHETIC_DEPARTMENTS
            or not evidence.has_all_resource_evidence
            or bed is None or bed.snapshot is None or bed.assessment is None
            or staff is None or staff.snapshot is None or staff.assessment is None
            or equipment is None
            or bed.assessment.forecast_generated_at is None
            or staff.assessment.forecast_generated_at is None
            or bed.outcome in ("failed", "insufficient_data")
            or staff.outcome in ("failed", "insufficient_data")
        ):
            return False

        # Synthetic flags are Literal[True] on the validated input, evidence,
        # requirements and capacity models. They do not establish provenance.
        sources = [
            bed.snapshot.data_source,
            bed.assessment.resource_data_source,
            bed.assessment.forecast_data_source,
            staff.snapshot.data_source,
            staff.assessment.resource_data_source,
            staff.assessment.forecast_data_source,
            equipment.data_source,
        ]
        for plan in (bed.optimization, bed.simulation, staff.optimization):
            if plan is not None:
                sources.append(plan.data_source)
        if any(source is not DataSource.SYNTHETIC_MOCK for source in sources):
            return False

        EmergencyAgentResult.validate_capacity_evidence(evidence, assessment)
        return True

    @staticmethod
    def build_reasoning_payload(
        reasoning: EmergencyReasoning,
    ) -> tuple[dict, dict]:
        """Send only canonical synthetic aggregates and local aliases."""
        reference_map = {
            reference: f"EVIDENCE-{index:03d}"
            for index, reference in enumerate(reasoning.evidence_refs, start=1)
        }
        payload = EmergencyReasoningPayload(
            synthetic_only=True,
            department_code=reasoning.department_code,
            shift=reasoning.shift,
            outcome=reasoning.outcome,
            projected_bed_shortage=reasoning.projected_bed_shortage,
            projected_staff_shortage=reasoning.projected_staff_shortage,
            projected_equipment_shortage=reasoning.projected_equipment_shortage,
            shortage_dimensions=reasoning.shortage_dimensions,
            recommendation=reasoning.recommendation,
            evidence_refs=list(reference_map.values()),
        )
        return payload.model_dump(mode="json"), reference_map

    @staticmethod
    def validate_reasoning_response(
        response: EmergencyReasoning | dict,
        baseline: EmergencyReasoning,
    ) -> EmergencyReasoning:
        """Compare to an independent baseline, then restore internal identifiers."""
        expected, _ = EmergencyAgent.build_reasoning_payload(baseline)
        del expected["synthetic_only"]
        validate_response(response, expected)
        return baseline.model_copy(deep=True)

    def generate_reasoning(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Generate deterministic emergency operational reasoning.

        This node interprets existing assessment evidence.
        It does not forecast demand, optimize allocations,
        make clinical decisions, or execute resource changes.
        """

        agent_input = EmergencyAgentInput.model_validate(
            state["agent_input"]
        )

        outcome = state["outcome"]

        if outcome not in OUTCOME_RECOMMENDATIONS:
            raise InvalidResourceDataError(
                "Unsupported emergency reasoning outcome."
            )

        department = (
            agent_input.event.department_code.strip().upper()
        )

        context = agent_input.context

        requirements = context.resource_requirements

        references = [context.context_id]

        if requirements is not None:
            references.append(
                requirements.requirements_id
            )

        evidence = None

        raw_evidence = state.get("evidence")

        if raw_evidence is not None:

            evidence = (
                raw_evidence.validated_copy()
                if isinstance(raw_evidence, EmergencyEvidence)
                else EmergencyEvidence.model_validate(raw_evidence)
            )

            if evidence.agent_input != agent_input:
                raise InvalidResourceDataError(
                    "Reasoning evidence context mismatch."
                )

            references = [
                evidence.evidence_id,
                *evidence.collect_evidence_refs(),
            ]

        bed_shortage = None
        staff_shortage = None
        equipment_shortage = None

        dimensions = []

        raw_assessment = state.get("assessment")

        successful = outcome in (
            "no_shortage",
            "shortage_detected",
        )

        if successful:

            if raw_assessment is None or evidence is None:

                raise InvalidResourceDataError(
                    "Successful reasoning requires "
                    "assessment and evidence."
                )

            assessment = (
                raw_assessment.validated_copy()
                if isinstance(raw_assessment, EmergencyCapacityAssessment)
                else EmergencyCapacityAssessment.model_validate(raw_assessment)
            )

            if requirements is None or not requirements.is_complete:

                raise InvalidResourceDataError(
                    "Successful reasoning requires "
                    "complete emergency requirements."
                )

            expected_context = {
                "evidence_id": evidence.evidence_id,
                "event_id": agent_input.event.event_id,
                "context_id": context.context_id,
                "department_code": department,
                "shift": agent_input.shift,
                "forecast_hours": agent_input.event.forecast_hours,
                "demand_scope": context.demand_scope,
                "requirements_id": requirements.requirements_id,
                "source_reference": requirements.source_reference,
            }

            for field, expected in expected_context.items():

                if getattr(assessment, field) != expected:

                    raise InvalidResourceDataError(
                        "Reasoning assessment context mismatch."
                    )

            if (
                assessment.evidence_refs
                != evidence.collect_evidence_refs()
            ):

                raise InvalidResourceDataError(
                    "Reasoning assessment references mismatch."
                )

            expected_outcome = (
                "shortage_detected"
                if assessment.optimization_required
                else "no_shortage"
            )

            if outcome != expected_outcome:

                raise InvalidResourceDataError(
                    "Reasoning outcome contradicts assessment."
                )

            bed_shortage = (
                assessment.adjusted_bed_shortage
            )

            staff_shortage = (
                assessment.total_adjusted_staff_shortage
            )

            equipment_shortage = (
                assessment.total_equipment_shortage
            )

            dimensions = list(
                assessment.shortage_dimensions
            )

            references.extend([
                assessment.readiness_id,
                assessment.resolution_id,
                assessment.assessment_id,
            ])

        else:

            if raw_assessment is not None:

                raise InvalidResourceDataError(
                    "Unsuccessful reasoning cannot "
                    "claim a capacity assessment."
                )

            if not state.get("errors"):

                raise InvalidResourceDataError(
                    "Unsuccessful reasoning requires "
                    "structured errors."
                )

        reasoning = EmergencyReasoning(
            department_code=department,
            shift=agent_input.shift,
            outcome=outcome,
            projected_bed_shortage=bed_shortage,
            projected_staff_shortage=staff_shortage,
            projected_equipment_shortage=equipment_shortage,
            shortage_dimensions=dimensions,
            recommendation=OUTCOME_RECOMMENDATIONS[outcome],
            evidence_refs=references,
        )

        if (
            self._reasoning_provider is not None
            and successful
        ):
            if not self.is_reasoning_eligible(evidence, assessment):
                return {
                    "reasoning": reasoning.model_dump(mode="json"),
                    "reasoning_source": "deterministic_fallback",
                    "traces": self.add_trace(
                        state,
                        "external_reasoning_skipped",
                        "Evidence is ineligible for external reasoning.",
                    ),
                }

            try:
                payload, _ = self.build_reasoning_payload(
                    reasoning
                )

                response = self._reasoning_provider.reason(
                    payload
                )

                accepted = self.validate_reasoning_response(
                    response,
                    reasoning,
                )

            except (
                ProviderUnavailableError,
                TimeoutError,
                ConnectionError,
                InvalidResourceDataError,
            ):
                return {
                    "reasoning": reasoning.model_dump(
                        mode="json"
                    ),
                    "reasoning_source": "deterministic_fallback",
                    "errors": self.add_error(
                        state,
                        "llm_failure",
                        "Optional emergency reasoning provider is unavailable.",
                        retryable=True,
                    ),
                    "traces": self.add_trace(
                        state,
                        "reasoning_fallback",
                        "Emergency reasoning provider failed; "
                        "deterministic reasoning preserved.",
                    ),
                }

            except ValueError:
                return {
                    "reasoning": reasoning.model_dump(
                        mode="json"
                    ),
                    "reasoning_source": "deterministic_fallback",
                    "errors": self.add_error(
                        state,
                        "inconsistent_response",
                        "Emergency reasoning response was invalid "
                        "or inconsistent.",
                        retryable=False,
                    ),
                    "traces": self.add_trace(
                        state,
                        "reasoning_fallback",
                        "Inconsistent emergency reasoning rejected; "
                        "deterministic reasoning preserved.",
                    ),
                }

            return {
                "reasoning": accepted.model_dump(
                    mode="json"
                ),
                "reasoning_source": "groq",
                "traces": self.add_trace(
                    state,
                    "reasoning_generated",
                    "Structured Groq reasoning matched the "
                    "deterministic emergency baseline.",
                ),
            }

        return {
            "reasoning": reasoning.model_dump(
                mode="json"
            ),
            "reasoning_source": "deterministic_fallback",
            "traces": self.add_trace(
                state,
                "deterministic_reasoning_generated",
                (
                    "Deterministic emergency reasoning "
                    "generated from available evidence. "
                    "No emergency optimization or "
                    "execution performed."
                ),
            ),
        }

    def generate_finding(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Create a structured, non-executable finding from validated reasoning."""

        agent_input = EmergencyAgentInput.model_validate(
            state["agent_input"]
        )
        reasoning = EmergencyReasoning.model_validate(
            state["reasoning"]
        )
        outcome = state["outcome"]

        if reasoning.outcome != outcome:
            raise InvalidResourceDataError(
                "Finding reasoning outcome mismatch."
            )

        department = (
            agent_input.event.department_code.strip().upper()
        )

        if reasoning.department_code != department:
            raise InvalidResourceDataError(
                "Finding reasoning department mismatch."
            )

        if outcome == "no_shortage":
            summary = (
                f"{department}, {agent_input.shift} shift: no projected "
                "bed, staff, or equipment shortage under the validated "
                "synthetic assumptions."
            )
        elif outcome == "shortage_detected":
            summary = (
                f"{department}, {agent_input.shift} shift: projected "
                f"bed shortage {reasoning.projected_bed_shortage}, "
                f"staff shortage {reasoning.projected_staff_shortage}, "
                f"and equipment shortage "
                f"{reasoning.projected_equipment_shortage}. "
                "Request optimization remains a recommendation only."
            )
        elif outcome == "insufficient_data":
            summary = (
                f"{department}, {agent_input.shift} shift: "
                "insufficient emergency evidence. Projected shortages "
                "remain unknown."
            )
        else:
            summary = (
                f"{department}, {agent_input.shift} shift: "
                "emergency analysis failed. Projected shortages "
                "remain unknown."
            )

        severity = (
            FindingSeverity.INFO
            if outcome == "no_shortage"
            else FindingSeverity.WARNING
        )

        constraints = [
            "Synthetic operational analysis only.",
            "No clinical diagnosis or triage is performed.",
            "No verified resource allocation is available.",
            "Emergency optimization has not occurred.",
            "Resource changes require authorized human approval.",
            "Backend revalidation is required before any change.",
            "No resource execution or allocation is performed.",
        ]

        finding = AgentFinding(
            agent_name=AgentName.EMERGENCY,
            department_code=department,
            status=OUTCOME_FINDING_STATUS[outcome],
            severity=severity,
            summary=summary,
            evidence_refs=reasoning.evidence_refs,
            constraints=constraints,
        )

        return {
            "finding": finding.model_dump(mode="json"),
            "traces": self.add_trace(
                state,
                "finding_generated",
                "Structured emergency finding generated.",
            ),
        }

    def finalize_result(
        self,
        state: EmergencyAgentState,
    ) -> dict:
        """Validate and finalize the public EmergencyAgentResult payload."""

        agent_input = EmergencyAgentInput.model_validate(
            state["agent_input"]
        )
        outcome = state["outcome"]
        reasoning = EmergencyReasoning.model_validate(
            state["reasoning"]
        )
        finding = AgentFinding.model_validate(
            state["finding"]
        )

        evidence = None
        if state.get("evidence") is not None:
            evidence = EmergencyEvidence.model_validate(
                state["evidence"]
            )

        assessment = None
        if state.get("assessment") is not None:
            assessment = EmergencyCapacityAssessment.model_validate(
                state["assessment"]
            )

        traces = self.add_trace(
            state,
            "result_finalized",
            "Validated non-executable emergency result finalized.",
        )

        result = EmergencyAgentResult(
            run_id=state["run_id"],
            agent_name=AgentName.EMERGENCY,
            agent_input=agent_input,
            outcome=outcome,
            evidence=evidence,
            assessment=assessment,
            reasoning=reasoning,
            reasoning_source=state["reasoning_source"],
            finding=finding,
            errors=state.get("errors", []),
            traces=traces,
        )

        return {
            "finding": finding.model_dump(mode="json"),
            "traces": [
                trace.model_dump(mode="json")
                for trace in result.traces
            ],
            "result": result.model_dump(mode="json"),
        }

    def build_graph(self):
        """Compile the complete emergency assessment workflow."""

        graph = StateGraph(EmergencyAgentState)

        nodes = (
            ("initialize_workflow", self.initialize_workflow),
            ("collect_bed_evidence", self.collect_bed_evidence),
            ("collect_staff_evidence", self.collect_staff_evidence),
            (
                "collect_equipment_evidence",
                self.collect_equipment_evidence,
            ),
            ("assemble_evidence", self.assemble_evidence),
            ("assess_capacity", self.assess_capacity),
            ("generate_reasoning", self.generate_reasoning),
            ("generate_finding", self.generate_finding),
            ("finalize_result", self.finalize_result),
        )

        for name, handler in nodes:
            graph.add_node(name, handler)

        graph.add_edge(START, nodes[0][0])

        for current, following in zip(
            nodes,
            nodes[1:],
        ):
            graph.add_edge(
                current[0],
                following[0],
            )

        graph.add_edge(nodes[-1][0], END)

        return graph.compile()

    def run(
        self,
        agent_input: EmergencyAgentInput | dict,
    ) -> EmergencyAgentResult:
        """Run the complete Emergency Agent workflow and return a validated result."""

        if isinstance(agent_input, EmergencyAgentInput):
            raw_input = agent_input.model_dump(mode="python")
        else:
            raw_input = deepcopy(agent_input)

        validated = EmergencyAgentInput.model_validate(raw_input)

        normalized_department = (
            validated.event.department_code.strip().upper()
        )
        event_data = validated.event.model_dump(mode="python")
        event_data["department_code"] = normalized_department
        normalized_input = validated.model_dump(mode="python")
        normalized_input["event"] = event_data

        initial_state = self.create_initial_state(normalized_input)

        final_state = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 12},
        )

        if "result" not in final_state:
            raise InvalidResourceDataError(
                "Emergency workflow completed without a finalized result."
            )

        return EmergencyAgentResult.model_validate(
            final_state["result"]
        )
