from types import SimpleNamespace
from unittest.mock import patch

from agent.schema.resolution import TriageOutcome
from agent.schema.tools import (
    CreateOrderOutput,
    CreateOrderWarningOutput,
    ErrorCode,
    ToolError,
    ToolResponse,
    WorkflowReply,
)
from agent.tools.nodes import Nodes


# ===========================================================================
# 1. write_order
# ===========================================================================
@patch("agent.tools.nodes.create_order")
def test_write_order_ok_and_validation_fallback(mock_create_order):
    nodes = Nodes()
    base_state = {
        "conversation_id": "10",
        "last_processed_message_id": "5",
        "extractor_model": "gpt-ext",
        "resolver_model": "gpt-res",
        "triage": SimpleNamespace(valid_order={"sku": "SKU-1", "qty": 1}),
    }

    # Cas 1 : succès
    mock_create_order.return_value = ToolResponse(
        status="ok",
        data={"order_id": "101", "total_amount": "1000.00", "payment_status": "none", "already_existed": False},
    )
    res_ok = nodes.write_order(base_state)
    print(res_ok)
    assert isinstance(res_ok["order"], CreateOrderOutput)
    assert res_ok["order"].order_id == "101"

    # Cas 2 : rejet métier validation_failed -> ne stoppe pas le graphe (stop=False) pour repli warning
    mock_create_order.return_value = ToolResponse(
        status="error",
        error=ToolError(code=ErrorCode.VALIDATION_FAILED, message="rejet métier", retryable=False),
    )
    res_reject = nodes.write_order(base_state)
    assert "reply" not in res_reject
    assert res_reject["errors"][0].code is ErrorCode.VALIDATION_FAILED


# ===========================================================================
# 2. write_warning
# ===========================================================================
@patch("agent.tools.nodes.create_order_warning")
def test_write_warning_incomplete_and_server_rejected_fallback(mock_create_warning):
    nodes = Nodes()
    mock_create_warning.return_value = ToolResponse(
        status="ok",
        data={"warning_id": "55", "already_existed": False},
    )

    # Cas 1 : triage INCOMPLETE
    state_incomplete = {
        "conversation_id": "10",
        "last_processed_message_id": "5",
        "extractor_model": "gpt-ext",
        "resolver_model": "gpt-res",
        "conversation": SimpleNamespace(conversation_id="10"),
        "triage": SimpleNamespace(
            outcome=TriageOutcome.INCOMPLETE,
            partial_payload={"nom": "Diop"},
            missing_fields=["phone"],
        ),
    }
    res_inc = nodes.write_warning(state_incomplete)
    assert isinstance(res_inc["warning"], CreateOrderWarningOutput)
    assert res_inc["warning"].warning_id == "55"
    assert mock_create_warning.call_args.args[2] == ["phone"]

    # Cas 2 : repli après rejet serveur (triage COMPLETE mais rejeté par write_order)
    state_fallback = {
        "conversation_id": "10",
        "last_processed_message_id": "5",
        "extractor_model": "gpt-ext",
        "resolver_model": "gpt-res",
        "conversation": SimpleNamespace(conversation_id="10"),
        "candidate": SimpleNamespace(model_dump=lambda mode="json": {"nom": "Diop"}),
        "triage": SimpleNamespace(
            outcome=TriageOutcome.COMPLETE,
            partial_payload=None,
            missing_fields=[],
        ),
    }
    res_fb = nodes.write_warning(state_fallback)
    assert isinstance(res_fb["warning"], CreateOrderWarningOutput)
    assert mock_create_warning.call_args.args[2] == ["order"]
    assert mock_create_warning.call_args.args[1]["issues"] == [
        {"field": "order", "reason": "server_rejected"}
    ]


# ===========================================================================
# 3. finalize
# ===========================================================================
def test_finalize_early_reply_created_needs_review_and_no_order():
    nodes = Nodes()

    # Early reply déjà posé (ex: noop ou no_order)
    early = WorkflowReply(status="up_to_date", conversation_id="10")
    out_early = nodes.finalize({"conversation_id": "10", "reply": early})
    assert out_early["trace"][0].detail.startswith("early")

    # Commande créée
    out_created = nodes.finalize({
        "conversation_id": "10",
        "order": SimpleNamespace(order_id="101"),
    })
    assert out_created["reply"].status == "created"
    assert out_created["reply"].order_id == "101"

    # Warning créé -> needs_review
    out_review = nodes.finalize({
        "conversation_id": "10",
        "warning": SimpleNamespace(warning_id="55"),
        "triage": SimpleNamespace(outcome=TriageOutcome.INCOMPLETE, missing_fields=["phone"]),
    })
    assert out_review["reply"].status == "needs_review"
    assert out_review["reply"].warning_id == "55"
    assert out_review["reply"].missing_fields == ["phone"]

    # Triage NO_ORDER
    out_no_order = nodes.finalize({
        "conversation_id": "10",
        "triage": SimpleNamespace(outcome=TriageOutcome.NO_ORDER, missing_fields=[]),
    })
    assert out_no_order["reply"].status == "no_order"