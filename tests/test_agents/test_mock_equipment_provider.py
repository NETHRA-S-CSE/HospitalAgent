"""Tests for the synthetic equipment resource provider."""

from collections import Counter

import pytest

from agents.core.enums import DataSource

from agents.core.exceptions import InvalidResourceDataError

from agents.core.equipment_models import EquipmentResource

from agents.core.models import utc_now

from agents.tools.mock_equipment_provider import (
    DEPARTMENT_CODES,
    EQUIPMENT_FIXTURES,
    MockEquipmentProvider,
)


@pytest.fixture
def provider():

    return MockEquipmentProvider()


def get_all_resources(provider):

    return [

        resource

        for department in sorted(DEPARTMENT_CODES)

        for resource in provider.list_equipment(
            department
        )

    ]


def test_provider_source(provider):

    assert (
        provider.data_source
        == DataSource.SYNTHETIC_MOCK
    )


def test_total_fixture_count():

    assert len(EQUIPMENT_FIXTURES) == 10


def test_fixture_immutability():

    assert isinstance(
        EQUIPMENT_FIXTURES,
        tuple,
    )

    assert all(
        isinstance(fixture, tuple)
        for fixture in EQUIPMENT_FIXTURES
    )


def test_department_codes():

    assert DEPARTMENT_CODES == {

        "ER",
        "MED",
        "ICU",
        "SURG",
        "PED",

    }


@pytest.mark.parametrize(
    "department,expected",
    [
        ("ER", 2),
        ("MED", 2),
        ("ICU", 3),
        ("SURG", 2),
        ("PED", 1),
    ],
)
def test_department_counts(
    provider,
    department,
    expected,
):

    resources = provider.list_equipment(
        department
    )

    assert len(resources) == expected


@pytest.mark.parametrize(
    "department",
    sorted(DEPARTMENT_CODES),
)
def test_department_filtering(
    provider,
    department,
):

    resources = provider.list_equipment(
        department
    )

    assert all(

        resource["department_code"] == department

        for resource in resources

    )


@pytest.mark.parametrize(
    "department",
    sorted(DEPARTMENT_CODES),
)
def test_resources_are_sorted(
    provider,
    department,
):

    resources = provider.list_equipment(
        department
    )

    tags = [
        resource["asset_tag"]
        for resource in resources
    ]

    assert tags == sorted(tags)


@pytest.mark.parametrize(
    "department",
    [
        "UNKNOWN",
        "CARD",
        "icu",
        " ICU ",
        "",
        " ",
        None,
        1,
        True,
        [],
        {},
    ],
)
def test_invalid_department(
    provider,
    department,
):

    with pytest.raises(
        InvalidResourceDataError
    ):

        provider.list_equipment(
            department
        )


def test_all_resources_count(provider):

    assert len(
        get_all_resources(provider)
    ) == 10


def test_unique_asset_tags(provider):

    tags = [

        resource["asset_tag"]

        for resource in get_all_resources(
            provider
        )

    ]

    assert len(tags) == len(set(tags))


def test_status_distribution(provider):

    counts = Counter(

        resource["status"]

        for resource in get_all_resources(
            provider
        )

    )

    assert counts == {

        "available": 5,

        "in_use": 4,

        "maintenance": 1,

    }


def test_category_distribution(provider):

    counts = Counter(

        resource["category"]

        for resource in get_all_resources(
            provider
        )

    )

    assert counts == {

        "ventilator": 3,

        "wheelchair": 2,

        "patient_monitor": 3,

        "infusion_pump": 2,

    }


@pytest.mark.parametrize(
    "department,available,in_use,maintenance",
    [
        ("ER", 2, 0, 0),
        ("MED", 1, 1, 0),
        ("ICU", 1, 2, 0),
        ("SURG", 1, 1, 0),
        ("PED", 0, 0, 1),
    ],
)
def test_department_status_distribution(
    provider,
    department,
    available,
    in_use,
    maintenance,
):

    counts = Counter(

        resource["status"]

        for resource in provider.list_equipment(
            department
        )

    )

    assert counts["available"] == available

    assert counts["in_use"] == in_use

    assert counts["maintenance"] == maintenance

    assert counts["reserved"] == 0


@pytest.mark.parametrize(
    "tag,department,category,status,utilization",
    [

        (
            "EQ-VENT-001",
            "ICU",
            "ventilator",
            "in_use",
            88.0,
        ),

        (
            "EQ-VENT-002",
            "ICU",
            "ventilator",
            "available",
            22.0,
        ),

        (
            "EQ-VENT-003",
            "ER",
            "ventilator",
            "available",
            35.0,
        ),

        (
            "EQ-WCH-001",
            "ER",
            "wheelchair",
            "available",
            40.0,
        ),

        (
            "EQ-WCH-002",
            "MED",
            "wheelchair",
            "in_use",
            65.0,
        ),

        (
            "EQ-MON-001",
            "ICU",
            "patient_monitor",
            "in_use",
            92.0,
        ),

        (
            "EQ-MON-002",
            "SURG",
            "patient_monitor",
            "available",
            18.0,
        ),

        (
            "EQ-MON-003",
            "PED",
            "patient_monitor",
            "maintenance",
            0.0,
        ),

        (
            "EQ-INF-001",
            "MED",
            "infusion_pump",
            "available",
            30.0,
        ),

        (
            "EQ-INF-002",
            "SURG",
            "infusion_pump",
            "in_use",
            75.0,
        ),

    ],
)
def test_fixture_values(
    provider,
    tag,
    department,
    category,
    status,
    utilization,
):

    resources = provider.list_equipment(
        department
    )

    resource = next(

        resource

        for resource in resources

        if resource["asset_tag"] == tag

    )

    assert resource["department_code"] == department

    assert resource["category"] == category

    assert resource["status"] == status

    assert resource["utilization_pct"] == utilization


def test_all_records_validate(provider):

    for resource in get_all_resources(
        provider
    ):

        validated = EquipmentResource.model_validate(
            resource
        )

        assert validated.asset_tag

        assert validated.name


def test_exact_resource_fields(provider):

    expected_fields = {

        "asset_tag",

        "name",

        "department_code",

        "category",

        "status",

        "utilization_pct",

        "updated_at",

    }

    for resource in get_all_resources(
        provider
    ):

        assert set(resource) == expected_fields


def test_timezone_aware_timestamps(provider):

    resources = provider.list_equipment(
        "ICU"
    )

    for resource in resources:

        timestamp = resource["updated_at"]

        assert timestamp.tzinfo is not None

        assert timestamp.utcoffset() is not None


def test_timestamp_generation(provider):

    before = utc_now()

    resources = provider.list_equipment(
        "ICU"
    )

    after = utc_now()

    for resource in resources:

        assert (

            before

            <= resource["updated_at"]

            <= after

        )


def test_consistent_timestamp_per_request(
    provider,
):

    resources = provider.list_equipment(
        "ICU"
    )

    timestamps = {

        resource["updated_at"]

        for resource in resources

    }

    assert len(timestamps) == 1


def test_independent_resource_lists(provider):

    first = provider.list_equipment(
        "ICU"
    )

    second = provider.list_equipment(
        "ICU"
    )

    assert first is not second

    first.clear()

    assert len(second) == 3

    assert len(
        provider.list_equipment("ICU")
    ) == 3


def test_independent_resource_dictionaries(
    provider,
):

    first = provider.list_equipment(
        "ICU"
    )

    first[0]["status"] = "available"

    first[0]["utilization_pct"] = 0.0

    first[0]["asset_tag"] = "TAMPERED"

    second = provider.list_equipment(
        "ICU"
    )

    assert second[0]["asset_tag"] == "EQ-MON-001"

    assert second[0]["status"] == "in_use"

    assert second[0]["utilization_pct"] == 92.0


def test_independent_provider_instances():

    first = MockEquipmentProvider()

    second = MockEquipmentProvider()

    records = first.list_equipment(
        "ER"
    )

    records[0]["status"] = "maintenance"

    assert all(

        record["status"] == "available"

        for record in second.list_equipment(
            "ER"
        )

    )


def test_provider_is_read_only(provider):

    assert not hasattr(
        provider,
        "allocate_equipment",
    )

    assert not hasattr(
        provider,
        "transfer_equipment",
    )

    assert not hasattr(
        provider,
        "update_equipment",
    )


def test_interface_import():

    from agents.tools.interfaces import (
        EquipmentResourceProvider,
    )

    assert hasattr(
        EquipmentResourceProvider,
        "list_equipment",
    )

    assert hasattr(
        EquipmentResourceProvider,
        "data_source",
    )


def test_provider_interface_usage():

    from agents.tools.interfaces import (
        EquipmentResourceProvider,
    )

    provider: EquipmentResourceProvider = (
        MockEquipmentProvider()
    )

    assert len(
        provider.list_equipment("ICU")
    ) == 3

    assert (
        provider.data_source
        == DataSource.SYNTHETIC_MOCK
    )
