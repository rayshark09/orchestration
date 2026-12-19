import base64
import csv
import json
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
import pytest

from main.app import app
from main.extractor import (
    coerce_value,
    extract_ledger_rows,
    normalize_schema,
    sanitize_rows,
    write_results_to_csv,
)


def test_normalize_schema_valid():
    cols = normalize_schema({"Article": "string", "Montant": "number"})
    assert cols == [("Article", "string"), ("Montant", "number")]


def test_normalize_schema_empty_raises():
    with pytest.raises(ValueError):
        normalize_schema({})


def test_coerce_value_types_and_nulls():
    assert coerce_value("1 500 FCFA", "number") == 1500
    assert coerce_value("12,5", "number") == 12.5
    assert coerce_value("raturé", "number") is None
    assert coerce_value(True, "number") is None

    assert coerce_value("payé", "boolean") is True
    assert coerce_value("crédit", "boolean") is False
    assert coerce_value("peut-être", "boolean") is None

    assert coerce_value("2026-12-13", "date") == "2026-12-13"
    assert coerce_value("   ", "date") is None

    assert coerce_value(42, "string") == "42"
    assert coerce_value("", "string") is None


def test_sanitize_rows():
    cols = normalize_schema({"Article": "string", "Montant": "number"})
    rows = [
        {"Article": "Riz", "Montant": "3 500"},
        {"Article": "Huile", "Montant": "illisible"},
    ]
    clean = sanitize_rows(rows, cols)
    assert clean == [
        {"Article": "Riz", "Montant": 3500},
        {"Article": "Huile", "Montant": None},
    ]


def test_write_results_to_csv(tmp_path):
    result = {
        "schema": {"Article": "string", "Montant": "number"},
        "rows": [
            {"Article": "Savon", "Montant": 500},
            {"Article": "Sucre", "Montant": None},
        ],
    }
    out_file = write_results_to_csv(result, tmp_path / "out.csv")
    with out_file.open("r", encoding="utf-8-sig", newline="") as f:
        lines = list(csv.reader(f))

    assert lines == [
        ["Article", "Montant"],
        ["Savon", "500"],
        ["Sucre", ""],
    ]

#***************** Version pour le sdk google genai ****************************
def test_extract_ledger_rows_mocked():
    fake_llm_response = SimpleNamespace(
        text=json.dumps({
            "rows": [
                {"Article": "Pain", "Montant": "200"},
                {"Article": "Lait", "Montant": "raturé"},
            ]
        })
    )

    with patch("main.extractor.genai.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value
        mock_client.models.generate_content.return_value = fake_llm_response

        res = extract_ledger_rows(
            image_bytes=b"fake-image-bytes",
            mime_type="image/jpeg",
            schema_map={"Article": "string", "Montant": "number"},
            sdk="genai"
        )

    assert res == {
        "schema": {"Article": "string", "Montant": "number"},
        "rows": [
            {"Article": "Pain", "Montant": 200},
            {"Article": "Lait", "Montant": None},
        ],
    }


def test_fastapi_extract_endpoint():
    fake_llm_response = SimpleNamespace(
        text=json.dumps({"rows": [{"Article": "Eau", "Montant": 1000}]})
    )

    with patch("main.extractor.genai.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value
        mock_client.models.generate_content.return_value = fake_llm_response

        client = TestClient(app)
        b64 = base64.b64encode(b"img-data").decode("utf-8")
        response = client.post(
            "/extract",
            json={
                "image_base64": b64,
                "mime_type": "image/jpeg",
                "schema": {"Article": "string", "Montant": "number"},
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "schema": {"Article": "string", "Montant": "number"},
        "rows": [{"Article": "Eau", "Montant": 1000}],
    }

#***************** Version pour le sdk OpenAI ****************************

# def test_extract_ledger_rows_mocked():
#     fake_completion = SimpleNamespace(
#         choices=[
#             SimpleNamespace(
#                 message=SimpleNamespace(
#                     content=json.dumps(
#                         [
#                             {"Article": "Pain", "Montant": "200"},
#                             {"Article": "Lait", "Montant": "raturé"},
#                         ]
#                     )
#                 )
#             )
#         ]
#     )

#     with patch("main.extractor.OpenAI") as mock_openai_cls:
#         mock_client = mock_openai_cls.return_value
#         mock_client.chat.completions.create.return_value = fake_completion

#         res = extract_ledger_rows(
#             image_bytes=b"fake-image-bytes",
#             mime_type="image/jpeg",
#             schema_map={"Article": "string", "Montant": "number"},
#             sdk="openai"
#         )

#     assert res == {
#         "schema": {"Article": "string", "Montant": "number"},
#         "rows": [
#             {"Article": "Pain", "Montant": 200},
#             {"Article": "Lait", "Montant": None},
#         ],
#     }


# def test_fastapi_extract_endpoint():
#     fake_completion = SimpleNamespace(
#         choices=[
#             SimpleNamespace(
#                 message=SimpleNamespace(
#                     content=json.dumps([{"Article": "Eau", "Montant": 1000}])
#                 )
#             )
#         ]
#     )

#     with patch("main.extractor.OpenAI") as mock_openai_cls:
#         mock_client = mock_openai_cls.return_value
#         mock_client.chat.completions.create.return_value = fake_completion

#         client = TestClient(app)
#         b64 = base64.b64encode(b"img-data").decode("utf-8")
#         response = client.post(
#             "/extract",
#             json={
#                 "image_base64": b64,
#                 "mime_type": "image/jpeg",
#                 "schema": {"Article": "string", "Montant": "number"},
#             },
#         )

#     assert response.status_code == 200
#     assert response.json() == {
#         "schema": {"Article": "string", "Montant": "number"},
#         "rows": [{"Article": "Eau", "Montant": 1000}],
#     }