from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch
import pytest

from agent.schema.resolution import MatchStatus
from agent.schema.tools import ErrorCode, ToolError, ToolResponse, ConversationView
from agent.tools.nodes import Nodes, build_candidate


# ===========================================================================
# 1. build_candidate
# ===========================================================================
def test_build_candidate_merges_resolutions_filters_empty_and_sets_customer():
    state = {
        "conversation": SimpleNamespace(
            conversation_id="10",
            customer_id="353",
            counterpart=SimpleNamespace(type="customer", id="42"),
        ),
        "extraction": SimpleNamespace(
            order=SimpleNamespace(
                identity={"customer_nom": "Diop", "customer_prenom": "Awa"},
                items=[
                    SimpleNamespace(product_mention="sac", product_description="cuir", quantity=2),
                    SimpleNamespace(product_mention=None, product_description=None, quantity=None),  # vide -> ignorée
                ],
                discount=Decimal("500"),
                status=None,
                cancel_reason=None,
                ambiguities=[],
            )
        ),
        "resolutions": [
            SimpleNamespace(item_index=0, product_sku="SKU-1", match_status=MatchStatus.MATCHED, candidates=["SKU-1"]),
            SimpleNamespace(item_index=99, product_sku="SKU-X", match_status=MatchStatus.MATCHED, candidates=[]),
        ],
    }

    cand = build_candidate(state)
    assert cand.customer_id == "42"
    assert len(cand.items) == 1
    assert cand.items[0].product_sku == "SKU-1"
    assert cand.items[0].match_status is MatchStatus.MATCHED


def test_build_candidate_raises_when_no_order():
    state = {"extraction": SimpleNamespace(order=None), "conversation": SimpleNamespace()}
    with pytest.raises(ValueError):
        build_candidate(state)


# ===========================================================================
# 2. load_conversation
# ===========================================================================
@patch("agent.tools.nodes.get_conversation")
def test_load_conversation_ok_noop_and_error(mock_get_conv):
    nodes = Nodes()
    base_state = {"conversation_id": "10", "last_processed_message_id": "5"}

    # Cas 1 : nominal (ok)
    mock_get_conv.return_value = ToolResponse(
        status="ok",
        data=ConversationView(
            conversation_id= "10",
            counterpart= {"type": "visitor", "id": "1"},
            messages= [{"id":"10", "role":"client", "content": "Bonjour"}],
            employee="53",
            customer_id=None,
            last_processed_message_id="10",
        ),
    )
    res_ok = nodes.load_conversation(base_state)
    assert "conversation" in res_ok
    assert res_ok["conversation"].conversation_id == "10"

    # Cas 2 : noop (déjà à jour)
    mock_get_conv.return_value = ToolResponse(status="noop")
    res_noop = nodes.load_conversation(base_state)
    assert res_noop["reply"].status == "up_to_date"

    # Cas 3 : erreur outil
    mock_get_conv.return_value = ToolResponse(
        status="error",
        error=ToolError(code=ErrorCode.NOT_FOUND, message="introuvable", retryable=False),
    )
    res_err = nodes.load_conversation(base_state)
    assert res_err["reply"].status == "error"
    assert res_err["errors"][0].code is ErrorCode.NOT_FOUND


# ===========================================================================
# 3. load_catalogue
# ===========================================================================
@patch("agent.tools.nodes.list_products")
def test_load_catalogue_ok_and_invalid_or_empty(mock_list_products):
    nodes = Nodes()
    base_state = {"conversation_id": "10"}

    # Cas 1 : nominal (ok)
    mock_list_products.return_value = ToolResponse(
        status="ok",
        data={
            "products": [
                {
                    "sku": "SKU-1",
                    "title": "Sac",
                    "description": "Cuir",
                    "price": "10000",
                    "category": "Mode",
                    "is_active": True,
                }
            ]
        },
    )
    res_ok = nodes.load_catalogue(base_state)
    assert len(res_ok["catalogue"]) == 1
    assert res_ok["catalogue"][0].sku == "SKU-1"

    # Cas 2 : catalogue vide -> erreur interne
    mock_list_products.return_value = ToolResponse(status="ok", data={"products": []})
    res_empty = nodes.load_catalogue(base_state)
    assert res_empty["reply"].status == "error"
    assert res_empty["errors"][0].code is ErrorCode.INTERNAL