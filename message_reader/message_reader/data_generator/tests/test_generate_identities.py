from unittest.mock import patch
import pytest

from django.db import transaction
from data_generator.utils.process_function import (generate_and_save_sender_identities)
from agent.models import Customer, Employee, EngagedVisitor, SenderIdentity
from data_generator.schema.process import RunRegistry


def _fake_Employee(index: int) -> dict[str, str]:
    return Employee(
        id = f"E000{index:02d}",
        prenom= f"Prenom{index}",
        nom= f"Nom{index}",
        username= f"emp_user_{index}",
    )

def _fake_Customer(index: int) -> dict[str, str]:
    return Customer(
        id = f"C000{index:02d}",
        prenom= f"Prenom{index}",
        nom= f"Nom{index}",
        email= f"cust{index}@example.com",
        phone= f"+22170000000{index}",
    )


def _fake_EngagedVisitor(index: int) -> dict[str, str]:
    return EngagedVisitor(
        id = f"V000{index:02d}",
        session_id= f"visitor_session_V000{index:02d}"
    )

@pytest.mark.django_db
def test_generate_and_save_identities(add=False):
    registry = RunRegistry()
    _, count = generate_and_save_sender_identities(
        registry=registry,
        add=add,
    )
    nb_identities = Customer.objects.count() + Employee.objects.count() + EngagedVisitor.objects.count()
    assert count == nb_identities
    assert len(registry.sender_identity_ids) == nb_identities


@pytest.mark.django_db
def test_generate_and_save_identities_add(add=True):
    registry = RunRegistry()
    employee = [_fake_Employee(99)]
    customer = [_fake_Customer(99)]
    engaged_visitor = [_fake_EngagedVisitor(99)]
    with transaction.atomic():
        _ = Employee.objects.bulk_create(employee)
        _ = Customer.objects.bulk_create(customer)
        _ = EngagedVisitor.objects.bulk_create(engaged_visitor)
    
    _, count = generate_and_save_sender_identities(registry=registry, add=add,
                employees=employee, customers=customer, visitors=engaged_visitor)

    assert count == 3
    assert len(registry.sender_identity_ids) == 3
    assert SenderIdentity.objects.filter(id__in=registry.sender_identity_ids).count() == 3


@pytest.mark.django_db
def test_generate_and_save_identities_missing_input(add=True):
    registry = RunRegistry()
    with pytest.raises(ValueError):
        _, _ = generate_and_save_sender_identities(registry=registry, add=add,
                    employees=None, customers=None, visitors=None)

