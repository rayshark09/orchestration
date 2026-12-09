from decimal import Decimal
from unittest.mock import patch
import pytest

from data_generator.utils.process_function import generate_conversation_ground_truth
from agent.models import Product, Conversation, Employee, Customer, EngagedVisitor

def _fake_identity() -> dict[str, str]:
    return {
        "customer_nom": "Diop",
        "customer_prenom": "Amina",
        "customer_phone": "+221770000001",
        "customer_email": "amina@example.com",
        "customer_address": "Dakar",
    }


def _make_product(idx: int) -> Product:
    return Product(
        id=f"P{idx:05d}",
        title=f"Produit {idx}",
        sku=f"SKU-{idx}",
        price=Decimal("1000.00"),
        category="tech",
        is_active=True,
    )


@pytest.mark.django_db
def test_ground_truth_from_db():
    Product.objects.bulk_create([_make_product(1), _make_product(2)])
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
    conv = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )
    product = _make_product(1)
    product.save()
    with patch(
        "data_generator.utils.process_function._fetch_single_random_user_identity",
        return_value=_fake_identity(),
    ):
        gt = generate_conversation_ground_truth(
            conversation=conv,
            seed=99,
            num_items=2,
            use_new_product=False,
        )

    assert gt.conversation_id == str(conv.id)
    assert gt.outcome in {"no_order", "complete_order", "incomplete_order"}


@pytest.mark.django_db
def test_ground_truth_with_provided_products():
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
    conv = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )
    prods = [_make_product(1), _make_product(2)]

    with patch(
        "data_generator.utils.process_function._fetch_single_random_user_identity",
        return_value=_fake_identity(),
    ):
        gt = generate_conversation_ground_truth(
            conversation=conv,
            products=prods,
            seed=99,
            num_items=1,
            use_new_product=True,
        )

    assert gt.conversation_id == "CONV-00009"


@pytest.mark.django_db
def test_ground_truth_invalid_inputs():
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
    conv = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )

    with pytest.raises(ValueError):
        generate_conversation_ground_truth(conversation=conv, use_new_product=True, products=None)

    with pytest.raises(ValueError):
        generate_conversation_ground_truth(conversation=conv, num_items=5, use_new_product=False)
        #num_items > len(products)