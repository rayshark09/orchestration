from unittest.mock import patch
import pytest

from data_generator.utils.process_function import generate_and_save_actors
from agent.models import Customer, Employee, EngagedVisitor
from data_generator.schema.process import RunRegistry


def _fake_profile(index: int, role: str) -> dict[str, str]:
    return {
        "prenom": f"Prenom{index}",
        "nom": f"Nom{index}",
        "email": f"{role}{index}@example.com",
        "phone": f"+22170000000{index}",
        "username": f"{role}_user_{index}",
    }


@pytest.mark.django_db
def test_generate_and_save_actors_minimal():
    registry = RunRegistry()

    with patch("data_generator.utils.process_function._fetch_random_users") as mock_fetch:
        mock_fetch.side_effect = [
            [_fake_profile(1, "emp")],
            [_fake_profile(1, "cust"), _fake_profile(2, "cust")],
        ]

        (_, _, _), counts = generate_and_save_actors(
            registry=registry,
            add=False,
            nb_engaged_visitors=2,
            nb_employees=1,
            nb_customers=2,
        )

    assert counts == {"engaged_visitors": 2, "employees": 1, "customers": 2}
    assert EngagedVisitor.objects.count() == 2
    assert Employee.objects.count() == 1
    assert Customer.objects.count() == 2
    assert len(registry.visitor_ids) == 2
    assert len(registry.employee_ids) == 1
    assert len(registry.customer_ids) == 2


@pytest.mark.django_db
def test_generate_and_save_actors_add():
    registry = RunRegistry()

    with patch("data_generator.utils.process_function._fetch_random_users") as mock_fetch:
        mock_fetch.side_effect = [
            [_fake_profile(2, "emp")],
            [_fake_profile(3, "cust")],
        ]

        (_, _, _), counts = generate_and_save_actors(
            registry=registry,
            add=True,
            nb_engaged_visitors=1,
            nb_employees=1,
            nb_customers=1,
        )

    assert counts == {"engaged_visitors": 1, "employees": 1, "customers": 1}
    assert len(registry.visitor_ids) == 1
    assert len(registry.employee_ids) == 1
    assert len(registry.customer_ids) == 1


@pytest.mark.django_db
def test_generate_and_save_actors_invalid_count():
    registry = RunRegistry()

    with pytest.raises(ValueError):
        _, _, _ = generate_and_save_actors(
            registry=registry,
            add=False,
            nb_engaged_visitors=-1,
        )
