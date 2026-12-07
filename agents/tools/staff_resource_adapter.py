"""Validated read-only staff resource adapter."""

from collections import Counter, defaultdict
from statistics import mean

from pydantic import ValidationError

from agents.core.enums import (
    DataSource,
    StaffShift,
    StaffStatus,
)

from agents.core.exceptions import (
    AgentError,
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.staff_models import (
    StaffResource,
    StaffRoleSummary,
    StaffCapacitySnapshot,
)

from agents.tools.interfaces import StaffResourceProvider

from agents.tools.resource_adapter import ResourceAdapter


class StaffResourceAdapter:
    """Validate and aggregate staff resource information."""

    def __init__(
        self,
        provider: StaffResourceProvider,
    ):

        self.provider = provider

    @staticmethod
    def normalize_department(
        department_code: str,
    ) -> str:

        return ResourceAdapter.normalize_department(
            department_code
        )

    @staticmethod
    def normalize_shift(
        shift: str,
    ) -> StaffShift:

        if not isinstance(shift, str):

            raise InvalidResourceDataError(
                "Staff shift must be a string."
            )

        try:

            return StaffShift(
                shift.strip().lower()
            )

        except ValueError as exc:

            raise InvalidResourceDataError(
                "Invalid staff shift."
            ) from exc

    def _fetch_staff(
        self,
        department_code: str,
        shift: str,
    ) -> tuple[list[StaffResource], DataSource]:

        code = self.normalize_department(
            department_code
        )

        requested_shift = self.normalize_shift(
            shift
        )

        try:

            raw_records = self.provider.list_staff(
                code,
                requested_shift.value,
            )

            raw_source = self.provider.data_source

        except AgentError:

            raise

        except Exception as exc:

            raise ProviderUnavailableError(
                "Unable to retrieve staff resource data."
            ) from exc

        try:

            source = DataSource(raw_source)

        except (ValueError, TypeError) as exc:

            raise InvalidResourceDataError(
                "Invalid staff resource data source."
            ) from exc

        if source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):

            raise InvalidResourceDataError(
                "Unsupported staff resource data source."
            )

        if not isinstance(raw_records, list):

            raise InvalidResourceDataError(
                "Staff provider must return a list."
            )

        try:

            staff = [
                StaffResource.model_validate(record)
                for record in raw_records
            ]

        except ValidationError as exc:

            raise InvalidResourceDataError(
                "Staff records failed schema validation."
            ) from exc

        seen_employees = set()

        for member in staff:

            if member.department_code != code:

                raise InvalidResourceDataError(
                    "Staff member belongs to a different department."
                )

            if member.shift != requested_shift:

                raise InvalidResourceDataError(
                    "Staff member belongs to a different shift."
                )

            if member.employee_code in seen_employees:

                raise InvalidResourceDataError(
                    "Duplicate employee identifier detected."
                )

            seen_employees.add(
                member.employee_code
            )

        return staff, source

    def get_staff_resources(
        self,
        department_code: str,
        shift: str,
    ) -> list[StaffResource]:

        staff, _ = self._fetch_staff(
            department_code,
            shift,
        )

        return staff

    @staticmethod
    def _summarize_roles(
        staff: list[StaffResource],
    ) -> list[StaffRoleSummary]:

        groups = defaultdict(list)

        for member in staff:

            role = member.role.strip().casefold()

            groups[role].append(member)

        summaries = []

        for role in sorted(groups):

            members = groups[role]

            counts = Counter(
                member.availability_status
                for member in members
            )

            average_workload = round(
                mean(
                    member.workload_score
                    for member in members
                ),
                2,
            )

            summaries.append(
                StaffRoleSummary(
                    role=role,
                    total_staff=len(members),

                    available_staff=counts[
                        StaffStatus.AVAILABLE
                    ],

                    on_duty_staff=counts[
                        StaffStatus.ON_DUTY
                    ],

                    busy_staff=counts[
                        StaffStatus.BUSY
                    ],

                    off_duty_staff=counts[
                        StaffStatus.OFF_DUTY
                    ],

                    on_leave_staff=counts[
                        StaffStatus.ON_LEAVE
                    ],

                    average_workload_score=average_workload,
                )
            )

        return summaries

    def get_staff_snapshot(
        self,
        department_code: str,
        shift: str,
    ) -> StaffCapacitySnapshot:

        code = self.normalize_department(
            department_code
        )

        requested_shift = self.normalize_shift(
            shift
        )

        staff, source = self._fetch_staff(
            code,
            requested_shift,
        )

        summaries = self._summarize_roles(
            staff
        )

        return StaffCapacitySnapshot(
            department_code=code,
            shift=requested_shift,
            total_staff=len(staff),
            role_summaries=summaries,
            data_source=source,
            captured_at=utc_now(),
        )
