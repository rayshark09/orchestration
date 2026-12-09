from decimal import Decimal
from unittest.mock import patch
import pytest

from data_generator.utils.process_function import generate_and_save_products
from agent.models import Product
from data_generator.schema.process import RunRegistry

def _fake_raw_products(count: int) -> list[dict]:
    return [
        {
            "title": f"Produit {i}",
            "sku": f"SKU-{i}",
            "price": Decimal("10.00"),
            "category": "tech",
            "description": "Desc",
        }
        for i in range(1, count + 1)
    ]


@pytest.mark.django_db
def test_generate_and_save_products_add_false():
    registry = RunRegistry()

    with patch("data_generator.utils.process_function._fetch_dummyjson_products", return_value=_fake_raw_products(2)):
        products, count = generate_and_save_products(
            nbre_produit=2,
            registry=registry,
            add=False,
        )

    assert count == 2
    assert len(products) == 2
    assert Product.objects.count() == 2


@pytest.mark.django_db
def test_generate_and_save_products_add_true():
    Product.objects.create(
        id="P00001",
        title="Existant",
        sku="SKU-EXIST",
        price=Decimal("550.00"),
        category="tech",
        is_active=True,
    )
    registry = RunRegistry()

    with patch("data_generator.utils.process_function._fetch_dummyjson_products", return_value=_fake_raw_products(1)):
        products, count = generate_and_save_products(
            nbre_produit=1,
            registry=registry,
            add=True,
        )

    assert count == 1
    assert Product.objects.count() == 2
    assert products[0].id != "P00001"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nbre_produit": -1, "add": False, "inactive_ratio": 0.2},
        {"nbre_produit": 2, "add": False, "inactive_ratio": 2},
    ],
)
def test_generate_and_save_products_invalid_args(kwargs):
    registry = RunRegistry()

    with pytest.raises(ValueError):
        generate_and_save_products(registry=registry, **kwargs)