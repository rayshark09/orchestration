from decimal import Decimal
import threading
import pytest

from data_generator.utils.process_function import cleanup_created_objects
from data_generator.schema.process import RunRegistry
from agent.models import Conversation, Product, Employee, Customer, EngagedVisitor


def _make_registry(**kwargs) -> RunRegistry:
    defaults = {
        "conversation_ids": [],
        "failed_conversation_ids": [],
        "message_ids": [],
        "sender_identity_ids": [],
        "product_ids": [],
        "customer_ids": [],
        "visitor_ids": [],
        "employee_ids": [],
    }
    defaults.update(kwargs)
    return RunRegistry(**defaults)


@pytest.mark.django_db
def test_cleanup_full_run_deletes_only_registered_objects():
    employee = Employee.objects.create(
        id="E00001", prenom="John", nom="Doe", username="emp_user_1"
    )
    customer = Customer.objects.create(
        id="C00001",
        prenom="Jane",
        nom="Smith",
        email="jane@example.com",
        phone="+221770000002",
    )
    visitor = EngagedVisitor.objects.create(
        id="V00001",
        session_id="visitor_session_V00001",
    )
    c1 = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )
    c2 = Conversation.objects.create(
        id="CONV-00011",
        employee=employee,
        engagedVisitor=visitor,
    )
    p1 = Product.objects.create(
        id="P00001", title="Prod 1", sku="SKU-1", price=Decimal("100.00"), category="tech"
    )

    registry = _make_registry(conversation_ids=[c1.pk], product_ids=[p1.pk])
    deleted = cleanup_created_objects(
        registry=registry,
        nb_conversation=1,
        nb_failed_conversation=0,
        db_lock=threading.Lock(),
        just_failed_conversation=False,
    )

    assert deleted["conversations"] == 1
    assert deleted["products"] == 1
    assert Conversation.objects.filter(pk=c2.pk).exists()
    assert not Product.objects.filter(pk=p1.pk).exists()


@pytest.mark.django_db
def test_cleanup_just_failed_conversation_below_threshold():
    employee = Employee.objects.create(
        id="E00001", prenom="John", nom="Doe", username="emp_user_1"
    )
    customer = Customer.objects.create(
        id="C00001",
        prenom="Jane",
        nom="Smith",
        email="jane@example.com",
        phone="+221770000002",
    )
    c_failed = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )
    p1 = Product.objects.create(
        id="P00002", title="Prod 2", sku="SKU-2", price=Decimal("100.00"), category="tech"
    )

    registry = _make_registry(
        conversation_ids=[c_failed.pk],
        failed_conversation_ids=[c_failed.pk],
        product_ids=[p1.pk],
    )
    deleted = cleanup_created_objects(
        registry=registry,
        nb_conversation=10,
        nb_failed_conversation=1,  # 1 < 0.5 * 10
        just_failed_conversation=True,
    )

    assert deleted == {"conversations": 1}
    assert Product.objects.filter(pk=p1.pk).exists()