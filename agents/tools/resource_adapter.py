"""Validated read-only resource adapter for HospitalAgent."""

from collections import Counter

from pydantic import ValidationError

from agents.core.enums import BedStatus, DataSource

from agents.core.exceptions import (
    AgentError,
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import (
    BedCapacitySnapshot,
    BedResource,
    utc_now,
)

from agents.tools.interfaces import ResourceProvider


class ResourceAdapter:
    """Validate and aggregate operational resource information."""

    def __init__(
        self,
        provider: ResourceProvider,
    ):
        self.provider = provider

    @staticmethod
    def normalize_department(
        department_code: str,
    ) -> str:

        if not isinstance(department_code, str):
            raise InvalidResourceDataError(
                "Department code must be a string."
            )

        code = department_code.strip().upper()

        if not code or len(code) > 32:
            raise InvalidResourceDataError(
                "Invalid department code."
            )

        return code

    def _fetch_beds(
        self,
        department_code: str,
    ) -> tuple[list[BedResource], DataSource]:

        code = self.normalize_department(
            department_code
        )

        try:
            raw_records = self.provider.list_beds(code)
            raw_source = self.provider.data_source

        except AgentError:
            raise

        except Exception as exc:
            raise ProviderUnavailableError(
                "Unable to retrieve bed resource data."
            ) from exc

        try:
            source = DataSource(raw_source)

        except (ValueError, TypeError) as exc:
            raise InvalidResourceDataError(
                "Invalid resource data source."
            ) from exc

        if source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):
            raise InvalidResourceDataError(
                "Unsupported resource data source."
            )

        if not isinstance(raw_records, list):
            raise InvalidResourceDataError(
                "Resource provider must return a list."
            )

        if not raw_records:
            raise InvalidResourceDataError(
                "No bed records returned for department."
            )

        try:
            beds = [
                BedResource.model_validate(record)
                for record in raw_records
            ]

        except ValidationError as exc:
            raise InvalidResourceDataError(
                "Bed records failed schema validation."
            ) from exc

        seen_beds = set()

        for bed in beds:

            if bed.department_code != code:
                raise InvalidResourceDataError(
                    "Bed belongs to a different department."
                )

            if bed.bed_number in seen_beds:
                raise InvalidResourceDataError(
                    "Duplicate bed identifier detected."
                )

            seen_beds.add(bed.bed_number)

        return beds, source

    def get_bed_resources(
        self,
        department_code: str,
    ) -> list[BedResource]:

        beds, _ = self._fetch_beds(
            department_code
        )

        return beds

    def get_bed_snapshot(
        self,
        department_code: str,
    ) -> BedCapacitySnapshot:

        code = self.normalize_department(
            department_code
        )

        beds, source = self._fetch_beds(code)

        counts = Counter(
            bed.status for bed in beds
        )

        return BedCapacitySnapshot(
            department_code=code,
            total_beds=len(beds),

            occupied_beds=counts[
                BedStatus.OCCUPIED
            ],

            available_beds=counts[
                BedStatus.AVAILABLE
            ],

            reserved_beds=counts[
                BedStatus.RESERVED
            ],

            maintenance_beds=counts[
                BedStatus.MAINTENANCE
            ],

            data_source=source,
            captured_at=utc_now(),
        )
