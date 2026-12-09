from unittest.mock import patch
import pytest

from django.db import transaction
from data_generator.utils.process_function import (generate_and_save_conversations)
from agent.models import Customer, Employee, EngagedVisitor, SenderIdentity, Conversation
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
def test_generate_and_save_conversations(add=False):
    registry = RunRegistry()

    employee = [_fake_Employee(99), _fake_Employee(100)]
    engaged_visitor = [_fake_EngagedVisitor(99), _fake_EngagedVisitor(100), 
                       _fake_EngagedVisitor(98)]
    customer = [_fake_Customer(99), _fake_Customer(100)]
    with transaction.atomic():
        _ = Employee.objects.bulk_create(employee)
        _ = EngagedVisitor.objects.bulk_create(engaged_visitor)
        _ = Customer.objects.bulk_create(customer)
    _, count = generate_and_save_conversations(
        nb_conversations=5,
        registry=registry,
        add=add,
    )
    nb_conv = Conversation.objects.count()
    assert count == nb_conv
    assert len(registry.conversation_ids) == nb_conv


@pytest.mark.django_db
def test_generate_and_save_conversations_add(add=True):
    registry = RunRegistry()
    employee = [_fake_Employee(77)]
    engaged_visitor = [_fake_EngagedVisitor(77)]
    with transaction.atomic():
        _ = Employee.objects.bulk_create(employee)
        _ = EngagedVisitor.objects.bulk_create(engaged_visitor)
    
    _, count = generate_and_save_conversations(
        nb_conversations=1, registry=registry, add=add,
                employees=employee, customers=None, visitors=engaged_visitor)

    assert count == 1
    assert len(registry.conversation_ids) == 1
    assert Conversation.objects.filter(id__in=registry.conversation_ids).count() == 1


@pytest.mark.django_db
def test_generate_and_save_conversations_missing_employee(add=True):
    registry = RunRegistry()
    customer = [_fake_Customer(99)]
    engaged_visitor = [_fake_EngagedVisitor(99)]
    with transaction.atomic():
        _ = Customer.objects.bulk_create(customer)
        _ = EngagedVisitor.objects.bulk_create(engaged_visitor)

    with pytest.raises(ValueError):
        _, count = generate_and_save_conversations(
            nb_conversations=1, registry=registry, add=add,
                    employees=None, customers=customer, visitors=engaged_visitor)

        
@pytest.mark.django_db
def test_generate_and_save_conversations_missing_customer_and_visitors(add=True):
    registry = RunRegistry()
    employee = [_fake_Employee(99)]
    with transaction.atomic():
        _ = Employee.objects.bulk_create(employee)

    with pytest.raises(ValueError):
        _, count = generate_and_save_conversations(
            nb_conversations=1, registry=registry, add=add,
                    employees=employee, customers=None, visitors=None)


@pytest.mark.parametrize("nb", [-1, -2])
@pytest.mark.django_db
def test_generate_and_save_conversations_nb_negative(nb,add=True):
    registry = RunRegistry()
    employee = [_fake_Employee(99)]
    engaged_visitor = [_fake_EngagedVisitor(99)]
    with transaction.atomic():
        _ = Employee.objects.bulk_create(employee)
        _ = EngagedVisitor.objects.bulk_create(engaged_visitor)

    with pytest.raises(ValueError):
        _, _ = generate_and_save_conversations(nb_conversations=nb, registry=registry, add=add,
                    employees=employee, customers=None, visitors=engaged_visitor)

