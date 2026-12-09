from decimal import Decimal
from unittest.mock import MagicMock, patch
import pytest


from data_generator.utils.process_function import _fetch_dummyjson_products
import data_generator.utils.process_function as process_function


def _fake_products_response(count: int, start: int = 1, same_sku: bool = False) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "products": [
            {
                "title": f"Produit {i}",
                "sku": "SKU-DUP" if same_sku else f"SKU-{i}",
                "price": 10.5 * i,
                "category": "tech",
                "description": f"Desc {i}",
            }
            for i in range(start, start + count)
        ]
    }
    return resp


def test_fetch_dummyjson_products(monkeypatch):
    monkeypatch.setattr(process_function, "MAX_LIMIT_PER_REQUEST2", 2)

    with patch("data_generator.utils.process_function.requests.get") as mock_get:
        mock_get.side_effect = [
            _fake_products_response(2, start=1, same_sku=True),
            _fake_products_response(1, start=3, same_sku=True),
        ]
        items = _fetch_dummyjson_products(3)

    assert len(items) == 3
    assert mock_get.call_count == 2
    assert len({p["sku"] for p in items}) == 3
    assert isinstance(items[0]["price"], Decimal)


def test_fetch_dummyjson_products_fallback_on_error():
    with patch("data_generator.utils.process_function.requests.get") as mock_get:
        mock_get.side_effect = ValueError("DummyJSON KO")
        items = _fetch_dummyjson_products(2)

    assert len(items) == 2
    assert len({p["sku"] for p in items}) == 2


@pytest.mark.parametrize("n", [0, -2])
def test_fetch_dummyjson_products_non_positive(n):
    with patch("data_generator.utils.process_function.requests.get") as mock_get:
        assert _fetch_dummyjson_products(n) == []
        mock_get.assert_not_called()