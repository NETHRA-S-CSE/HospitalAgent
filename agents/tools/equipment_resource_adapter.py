"""Validated read-only equipment resource adapter."""

from collections import Counter, defaultdict

from pydantic import ValidationError

from agents.core.enums import (
    DataSource,
    EquipmentStatus,
)

from agents.core.exceptions import (
    AgentError,
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.equipment_models import (
    EquipmentResource,
    EquipmentCategorySummary,
    EquipmentCapacitySnapshot,
)

from agents.tools.interfaces import (
    EquipmentResourceProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)


class EquipmentResourceAdapter:
    """Convert provider records into validated equipment evidence."""

    def __init__(
        self,
        provider: EquipmentResourceProvider,
    ):

        self.provider = provider

    @staticmethod
    def normalize_department(
        department_code: str,
    ) -> str:

        return ResourceAdapter.normalize_department(
            department_code
        )

    def _read(self, department: str):
        return self.provider.data_source, self.provider.list_equipment(department)

    def _fetch_equipment(
        self,
        department_code: str,
        *,
        standalone: bool = False,
    ) -> tuple[list[EquipmentResource], DataSource]:

        department = self.normalize_department(
            department_code
        )

        if standalone:
            # The standalone workflow translates only expected provider failures.
            source, raw_resources = self._read(department)
        else:
            # Preserve the existing Emergency and resource-only failure boundary.
            try:
                source, raw_resources = self._read(department)
            except AgentError:
                raise
            except Exception as exc:
                raise ProviderUnavailableError(
                    "Equipment resource provider unavailable."
                ) from exc

        try:

            source = DataSource(source)

        except (ValueError, TypeError) as exc:

            raise InvalidResourceDataError(
                "Invalid equipment provider data source."
            ) from exc

        if source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):

            raise InvalidResourceDataError(
                "Unsupported equipment resource data source."
            )

        if not isinstance(raw_resources, list):

            raise InvalidResourceDataError(
                "Equipment provider must return a list."
            )

        resources = []

        seen_asset_tags = set()

        observed_at = utc_now()

        for raw_resource in raw_resources:

            if not isinstance(raw_resource, dict):

                raise InvalidResourceDataError(
                    "Equipment record must be a dictionary."
                )

            try:

                resource = EquipmentResource.model_validate(
                    raw_resource
                )

            except ValidationError as exc:

                raise InvalidResourceDataError(
                    "Invalid equipment resource record."
                ) from exc

            if resource.department_code != department:

                raise InvalidResourceDataError(
                    "Equipment resource department mismatch."
                )

            if resource.asset_tag in seen_asset_tags:

                raise InvalidResourceDataError(
                    "Duplicate equipment asset tag."
                )

            if resource.updated_at > observed_at:

                raise InvalidResourceDataError(
                    "Equipment update timestamp is in the future."
                )

            seen_asset_tags.add(
                resource.asset_tag
            )

            resources.append(resource)

        resources.sort(
            key=lambda resource: resource.asset_tag
        )

        return resources, source

    def get_equipment_resources(
        self,
        department_code: str,
    ) -> list[EquipmentResource]:

        resources, _ = self._fetch_equipment(
            department_code
        )

        return resources

    @staticmethod
    def _summarize_categories(
        resources: list[EquipmentResource],
    ) -> list[EquipmentCategorySummary]:

        grouped = defaultdict(list)

        for resource in resources:

            grouped[resource.category].append(
                resource
            )

        summaries = []

        for category in sorted(grouped):

            items = grouped[category]

            counts = Counter(
                item.status
                for item in items
            )

            average_utilization = (
                sum(
                    item.utilization_pct
                    for item in items
                )
                / len(items)
            )

            summaries.append(

                EquipmentCategorySummary(

                    category=category,

                    total_equipment=len(items),

                    available_equipment=counts[
                        EquipmentStatus.AVAILABLE
                    ],

                    in_use_equipment=counts[
                        EquipmentStatus.IN_USE
                    ],

                    maintenance_equipment=counts[
                        EquipmentStatus.MAINTENANCE
                    ],

                    reserved_equipment=counts[
                        EquipmentStatus.RESERVED
                    ],

                    average_utilization_pct=average_utilization,

                )

            )

        return summaries

    def get_equipment_snapshot(
        self,
        department_code: str,
    ) -> EquipmentCapacitySnapshot:
        snapshot, _ = self._observe(department_code, standalone=False)
        return snapshot

    def observe_equipment(
        self, department_code: str,
    ) -> tuple[EquipmentCapacitySnapshot, tuple[EquipmentResource, ...]]:
        """Retain matching asset evidence without a second provider read."""
        try:
            return self._observe(department_code, standalone=True)
        except (TimeoutError, ConnectionError):
            raise ProviderUnavailableError("Equipment unavailable.") from None
        except ValidationError:
            raise InvalidResourceDataError("Malformed equipment record.") from None

    def _observe(self, department_code: str, *, standalone: bool):


        department = self.normalize_department(
            department_code
        )

        resources, source = self._fetch_equipment(department, standalone=standalone)

        summaries = self._summarize_categories(
            resources
        )

        snapshot = EquipmentCapacitySnapshot(

            department_code=department,

            total_equipment=len(resources),

            category_summaries=summaries,

            data_source=source,

            captured_at=utc_now(),

        )
        return snapshot, tuple(resources)
