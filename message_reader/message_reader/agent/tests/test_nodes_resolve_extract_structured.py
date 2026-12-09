from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from langchain_core.runnables import RunnableConfig

from agent.schema.extraction import ExtractionResult
from agent.schema.resolution import MatchStatus
from agent.schema.tools import ErrorCode, ItemResolution, ProductView, ResolutionResult
from agent.tools.nodes import Nodes


config = RunnableConfig(configurable={"extractor_llm_client":MagicMock(),
                                "resolver_llm_client":MagicMock()})

def _make_llm_client(parsed_payload=None, side_effect=None):
    parse_mock = MagicMock()
    if side_effect is not None:
        parse_mock.side_effect = side_effect
    else:
        parse_mock.return_value = SimpleNamespace(output_parsed=parsed_payload)

    responses_mock = SimpleNamespace(parse=parse_mock)
    return SimpleNamespace(
        responses=responses_mock,  # au cas où un appel tape directement sur client.responses
    )


# ===========================================================================
# 1. _structured
# ===========================================================================
def test_structured_retries_once_on_error_and_succeeds():
    valid = ExtractionResult(
        conversation_id="22",
        employee_id="22",
        counterpart_type="customer",
        counterpart_id="63",
        last_processed_message="53",
        customer_id="34",
        has_order_intent=False,
        order=None,
    )
    client = _make_llm_client(
        side_effect=[
            RuntimeError("timeout"),
            SimpleNamespace(output_parsed=valid),
        ]
    )

    res, err = Nodes._structured(
        client, "gpt-test", ExtractionResult, "system", "human"
    )

    assert err is None
    assert res == valid
    assert client.responses.parse.call_count == 2


def test_structured_returns_error_when_exhausted_or_empty():
    client = _make_llm_client(side_effect=RuntimeError("boom"))
    res, err = Nodes._structured(
        client, "gpt-test", ExtractionResult, "system", "human"
    )
    assert res is None
    assert err == "RuntimeError"

    empty_client = _make_llm_client(parsed_payload=None)
    res2, err2 = Nodes._structured(
        empty_client, "gpt-test", ExtractionResult, "system", "human"
    )
    assert res2 is None
    assert err2 == "refusal_or_empty"


# ===========================================================================
# 2. extract
# ===========================================================================
@patch.object(Nodes, "_structured")
def test_extract_missing_config_no_order_and_ok(mock_structured):
    nodes = Nodes()
    base_state = {
        "conversation_id": "10",
        "conversation": SimpleNamespace(
            messages=[SimpleNamespace(role="user", content="Salut")]
        ),
    }

    # Config manquante
    res_unconfigured = nodes.extract(base_state, {})
    assert res_unconfigured["reply"].status == "error"
    assert res_unconfigured["errors"][0].code is ErrorCode.INTERNAL
    mock_structured.assert_not_called()

    # Sans intention de commande -> reply no_order
    no_intent_obj = ExtractionResult(
        conversation_id="22",
        employee_id="22",
        counterpart_type="customer",
        counterpart_id="63",
        last_processed_message="53",
        customer_id="34",
        has_order_intent=False,
        order=None,
    )
    mock_structured.return_value = (no_intent_obj, None)
    state_no_intent = {
        **base_state,
        "extractor_model": "gpt-test",
    }
    res_no = nodes.extract(state_no_intent, config)
    assert res_no["reply"].status == "no_order"

    # Avec intention de commande
    ok_obj = ExtractionResult(
        conversation_id="22",
        employee_id="22",
        counterpart_type="customer",
        counterpart_id="63",
        last_processed_message="53",
        customer_id="34",
        has_order_intent=True,
        order={"identity":{}, "items":[]},
    )
    mock_structured.return_value = (ok_obj, None)
    state_ok = {
        **base_state,
        "extractor_model": "gpt-test",
    }
    res_ok = nodes.extract(state_ok, config=config)
    assert "reply" not in res_ok
    assert res_ok["extraction"].has_order_intent is True


# ===========================================================================
# 3. resolve
# ===========================================================================
@patch("agent.tools.nodes.build_candidate")
def test_resolve_filters_inactive_candidates_and_builds_candidate(mock_build):
    mock_build.return_value = "CANDIDATE_OK"
    nodes = Nodes()

    catalogue = [
        ProductView(
            sku="SKU-1",
            title="Sac",
            description="Cuir",
            price=Decimal("10000"),
            category="Mode",
            is_active=True,
        ),
        ProductView(
            sku="SKU-OFF",
            title="Ancien sac",
            description="Stock épuisé",
            price=Decimal("8000"),
            category="Mode",
            is_active=False,
        ),
    ]
    llm_res = ResolutionResult(
        resolutions=[
            ItemResolution(
                item_index=0,
                product_sku="SKU-1",
                match_status=MatchStatus.AMBIGUOUS,
                candidates=["SKU-1", "SKU-OFF", "SKU-INCONNU"],
            )
        ]
    )
    state = {
        "conversation_id": "10",
        "conversation": SimpleNamespace(
            conversation_id=10,
            trigger_message_id=6,
            counterpart=SimpleNamespace(type="visitor", id=1),
        ),
        "extraction": SimpleNamespace(
            order=SimpleNamespace(
                items=[
                    SimpleNamespace(
                        product_mention="sac",
                        product_description="cuir",
                        quantity=1,
                    )
                ]
            )
        ),
        "catalogue": catalogue,
        "resolver_model": "gpt-test",
    }

    out = nodes.resolve(state, 
            config=RunnableConfig(
                configurable={"extractor_llmc_lient":MagicMock(),
                    "resolver_llm_client":_make_llm_client(parsed_payload=llm_res)})
    )
    print(out)
    assert out["candidate"] == "CANDIDATE_OK"
    assert out["resolutions"][0].candidates == ["SKU-1"]