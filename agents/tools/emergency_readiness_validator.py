"""Deterministic emergency evidence readiness validation.

Synthetic operational decision support only.

Readiness does not establish clinical suitability,
optimization feasibility, or authorization to execute.
"""

from datetime import datetime

from pydantic import ValidationError

from agents.core.models import utc_now

from agents.core.emergency_models import EmergencyEvidence

from agents.core.emergency_readiness_models import (
    EmergencyFreshnessPolicy,
    EmergencyReadinessIssue,
    EmergencyReadinessResult,
)


class EmergencyReadinessValidator:
    """Validate emergency evidence before capacity assessment."""

    def __init__(
        self,
        policy: EmergencyFreshnessPolicy | None = None,
    ):

        self.policy = (
            EmergencyFreshnessPolicy.model_validate(
                policy.model_dump(mode="python")
            )
            if policy is not None
            else EmergencyFreshnessPolicy()
        )

    @staticmethod
    def _add_issue(
        issues,
        code,
        resource,
        message,
        references=None,
    ):

        issues.append(
            EmergencyReadinessIssue(
                code=code,
                resource=resource,
                message=message,
                evidence_refs=list(references or []),
            )
        )

    def _check_timestamp(
        self,
        *,
        timestamp,
        evaluated_at,
        max_age_seconds,
        stale_code,
        resource,
        label,
        references,
        issues,
    ):

        if (
            not isinstance(timestamp, datetime)
            or timestamp.utcoffset() is None
        ):

            self._add_issue(
                issues,
                "missing_required_timestamp",
                resource,
                f"{label} timestamp is missing or invalid.",
                references,
            )

            return

        age_seconds = (
            evaluated_at - timestamp
        ).total_seconds()

        if age_seconds < 0:

            self._add_issue(
                issues,
                "future_timestamp",
                resource,
                f"{label} timestamp is in the future.",
                references,
            )

            return

        if (
            max_age_seconds is not None
            and age_seconds > max_age_seconds
        ):

            self._add_issue(
                issues,
                stale_code,
                resource,
                f"{label} exceeds the configured freshness limit.",
                references,
            )

    def _check_agent_result(
        self,
        *,
        result,
        resource,
        evaluated_at,
        policy,
        issues,
        observations,
    ):

        if result is None:

            self._add_issue(
                issues,
                f"missing_{resource}_assessment",
                resource,
                f"{resource.title()} agent result is missing.",
            )

            return

        references = [result.run_id]

        if result.outcome in {
            "failed",
            "insufficient_data",
        }:

            self._add_issue(
                issues,
                f"unusable_{resource}_result",
                resource,
                f"{resource.title()} agent outcome is unusable.",
                references,
            )

        snapshot = result.snapshot

        assessment = result.assessment

        if assessment is None or snapshot is None:

            self._add_issue(
                issues,
                f"missing_{resource}_assessment",
                resource,
                f"{resource.title()} snapshot or assessment is missing.",
                references,
            )

            return

        snapshot_refs = [
            result.run_id,
            snapshot.snapshot_id,
        ]

        assessment_refs = [
            result.run_id,
            assessment.assessment_id,
        ]

        self._check_timestamp(
            timestamp=snapshot.captured_at,
            evaluated_at=evaluated_at,
            max_age_seconds=policy.max_resource_age_seconds,
            stale_code="stale_resource_snapshot",
            resource=resource,
            label=f"{resource.title()} snapshot",
            references=snapshot_refs,
            issues=issues,
        )

        self._check_timestamp(
            timestamp=assessment.created_at,
            evaluated_at=evaluated_at,
            max_age_seconds=policy.max_forecast_age_seconds,
            stale_code="stale_forecast_evidence",
            resource=resource,
            label=f"{resource.title()} assessment",
            references=assessment_refs,
            issues=issues,
        )


        forecast_timestamp = assessment.forecast_generated_at

        forecast_refs = [
            result.run_id,
            assessment.forecast_id,
        ]

        self._check_timestamp(
            timestamp=forecast_timestamp,
            evaluated_at=evaluated_at,
            max_age_seconds=policy.max_forecast_age_seconds,
            stale_code="stale_forecast_evidence",
            resource=resource,
            label=f"{resource.title()} original forecast",
            references=forecast_refs,
            issues=issues,
        )

        if forecast_timestamp is not None:

            if forecast_timestamp < snapshot.captured_at:

                self._add_issue(
                    issues,
                    "inconsistent_timestamp_order",
                    resource,
                    "Original forecast predates its resource snapshot.",
                    snapshot_refs + [assessment.forecast_id],
                )

            if assessment.created_at < forecast_timestamp:

                self._add_issue(
                    issues,
                    "inconsistent_timestamp_order",
                    resource,
                    "Assessment predates its original forecast.",
                    forecast_refs + [assessment.assessment_id],
                )

        if assessment.created_at < snapshot.captured_at:

            self._add_issue(
                issues,
                "inconsistent_timestamp_order",
                resource,
                "Assessment predates its resource snapshot.",
                snapshot_refs + [assessment.assessment_id],
            )

        observations.append(
            (
                snapshot.captured_at,
                snapshot.snapshot_id,
            )
        )

    def evaluate(
        self,
        evidence: EmergencyEvidence,
        *,
        evaluated_at: datetime | None = None,
    ) -> EmergencyReadinessResult:
        """Return a structured, non-executable readiness decision."""

        now = (
            evaluated_at
            if evaluated_at is not None
            else utc_now()
        )

        if (
            not isinstance(now, datetime)
            or now.utcoffset() is None
        ):

            raise ValueError(
                "Evaluation timestamp must be timezone-aware."
            )

        policy = EmergencyFreshnessPolicy.model_validate(
            self.policy.model_dump(mode="python")
        )

        if not isinstance(evidence, EmergencyEvidence):

            raise TypeError(
                "Expected an EmergencyEvidence instance."
            )

        # Reconstruct nested evidence before reading its contents.
        # Invalid evidence raises ValidationError and cannot proceed.
        validated = evidence.validated_copy()

        issues = []

        observations = []

        event = validated.agent_input.event

        context = validated.agent_input.context

        department = event.department_code.strip().upper()

        references = validated.collect_evidence_refs()

        self._check_timestamp(
            timestamp=event.created_at,
            evaluated_at=now,
            max_age_seconds=None,
            stale_code="stale_resource_snapshot",
            resource="emergency",
            label="Emergency event",
            references=[context.context_id],
            issues=issues,
        )

        if context.demand_scope == "unknown":

            self._add_issue(
                issues,
                "unknown_demand_scope",
                "emergency",
                "Emergency demand scope must be established.",
                [context.context_id],
            )

        self._check_agent_result(
            result=validated.bed_result,
            resource="bed",
            evaluated_at=now,
            policy=policy,
            issues=issues,
            observations=observations,
        )

        self._check_agent_result(
            result=validated.staff_result,
            resource="staff",
            evaluated_at=now,
            policy=policy,
            issues=issues,
            observations=observations,
        )

        equipment = validated.equipment_snapshot

        if equipment is None:

            self._add_issue(
                issues,
                "missing_equipment_snapshot",
                "equipment",
                "Equipment capacity evidence is missing.",
            )

        else:

            self._check_timestamp(
                timestamp=equipment.captured_at,
                evaluated_at=now,
                max_age_seconds=policy.max_resource_age_seconds,
                stale_code="stale_resource_snapshot",
                resource="equipment",
                label="Equipment snapshot",
                references=[equipment.snapshot_id],
                issues=issues,
            )

            observations.append(
                (
                    equipment.captured_at,
                    equipment.snapshot_id,
                )
            )

        if len(observations) >= 2:

            timestamps = [
                timestamp
                for timestamp, _ in observations
            ]

            skew_seconds = (
                max(timestamps) - min(timestamps)
            ).total_seconds()

            if skew_seconds > policy.max_resource_skew_seconds:

                self._add_issue(
                    issues,
                    "resource_observation_skew",
                    "combined",
                    "Resource observation times exceed the configured skew limit.",
                    [
                        reference
                        for _, reference in observations
                    ],
                )

        return EmergencyReadinessResult(
            evidence_id=validated.evidence_id,
            department_code=department,
            evaluated_at=now,
            policy=policy,
            ready=not issues,
            issues=issues,
            evidence_refs=references,
        )
