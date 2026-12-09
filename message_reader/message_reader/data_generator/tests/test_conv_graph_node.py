import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from django.http import Http404
from langgraph.graph import END
from data_generator.utils.conversation_graph import ConversationGraphNode
from data_generator.schema.process import (RunRegistry, 
    ConversationGroundTruth, LLMConversationMessagesResponse)


@pytest.fixture
def node_runner():
    llm_client = MagicMock()
    return ConversationGraphNode(
        llmclient=llm_client,
        model="gpt-4o-mini",
        schema_model=MagicMock(),
        registry=RunRegistry(),
        products=[],
        db_lock=threading.Lock(),
    )


@pytest.fixture
def base_state():
    return {
        "conversation_id": "10",
        "seed": 42,
        "fallback_index": 1,
        "employee_sender_id": "emp_1",
        "counterpart_sender_id": "cust_1",
        "counterpart_role": "customer",
        "llm_retry_count": 0,
        "max_llm_retries": 3,
    }



GROUND_TRUTH = ConversationGroundTruth(
           conversation_id="64",
           outcome="COMPLETE",
           scenario="order",
           order_ground_truth={"items":[{"product_id":"1", "sku":"fake", "title":"mascara",
                                "quantity":2, "unit_price":200.0}]},
           message_count= 3)

# --- node_generate_ground_truth ---


@patch("data_generator.utils.conversation_graph.generate_conversation_ground_truth", 
       return_value=GROUND_TRUTH)
@patch("data_generator.utils.conversation_graph.get_object_or_404")
def test_node_generate_ground_truth_success(mock_get_404, mock_gen_gt, node_runner, base_state):
    mock_get_404.return_value = SimpleNamespace(id=10)

    out = node_runner.node_generate_ground_truth(base_state)

    assert out["ground_truth_valid"] is True
    assert out["ground_truth"] == GROUND_TRUTH
    assert out["llm_retry_count"] == 0
    assert out["error_step"] is None


@patch("data_generator.utils.conversation_graph.get_object_or_404", side_effect=Http404)
def test_node_generate_ground_truth_not_found(mock_get_404, node_runner, base_state):
    with pytest.raises(Http404):
        node_runner.node_generate_ground_truth(base_state)


INV_GROUND_TRUTH = ConversationGroundTruth(
           conversation_id="64",
           outcome="COMPLETE",
           scenario="order",
           order_ground_truth={"items":[{"product_id":"1", "sku":"fake", "title":"mascara",
                                "quantity":2, "unit_price":200.0}]},
           message_count= -1)
@patch("data_generator.utils.conversation_graph.generate_conversation_ground_truth", 
       return_value=INV_GROUND_TRUTH)
@patch("data_generator.utils.conversation_graph.get_object_or_404")
def test_node_generate_ground_truth_invalid_count(mock_get_404, mock_gen_gt, node_runner, base_state):
    mock_get_404.return_value = SimpleNamespace(id=10)

    out = node_runner.node_generate_ground_truth(base_state)

    assert out["ground_truth_valid"] is False
    assert out["status"] == "failed"
    assert out["error_step"] == "generate_ground_truth"


# --- node_llm_generate_messages ---

LLM_RESPONSE_VALID = LLMConversationMessagesResponse(
        conversation_id= '63',
        messages= [
            {"id":"m1", "sender_id": "s1", "content": "  Bonjour  "},
            {"id":"m2", "sender_id": "s2", "content": "Salut"},
        ],
    )
@patch("data_generator.utils.conversation_graph.build_messages_generation_prompt", 
       return_value="prompt")
@patch("data_generator.utils.conversation_graph.build_message_ids", return_value=["10_1", "10_2"])
def test_node_llm_generate_messages_success(mock_ids, mock_prompt, node_runner, base_state):
    parsed = MagicMock()
    parsed.model_dump.return_value = LLM_RESPONSE_VALID
    node_runner.llmclient.responses.parse.return_value = SimpleNamespace(output_parsed=parsed)
    state = {**base_state, "ground_truth": GROUND_TRUTH}

    out = node_runner.node_llm_generate_messages(state)

    assert out["validated_response"] == LLM_RESPONSE_VALID
    assert out["llm_retry_count"] == 1
    assert out["error_step"] is None


@patch("data_generator.utils.conversation_graph.build_messages_generation_prompt", 
       return_value="prompt")
@patch("data_generator.utils.conversation_graph.build_message_ids", return_value=["10_1"])
def test_node_llm_generate_messages_empty_response(mock_ids, mock_prompt, node_runner, base_state):
    node_runner.llmclient.responses.parse.return_value = SimpleNamespace(output_parsed=None)
    state = {**base_state, "ground_truth": GROUND_TRUTH}

    out = node_runner.node_llm_generate_messages(state)

    assert out["validated_response"] is None
    assert out["llm_retry_count"] == 1
    assert out["error_step"] == "llm_generate_messages"


# --- node_validate_messages ---


@patch("data_generator.utils.conversation_graph.message_validate",
        return_value={"messages": [{"id": "10_1"}]})
@patch("data_generator.utils.conversation_graph.build_message_ids", return_value=["10_1"])
def test_node_validate_messages_success(mock_ids, mock_validate, node_runner, base_state):

    state = {
        **base_state,
        "ground_truth": GROUND_TRUTH,
        "validated_response": LLMConversationMessagesResponse(
        conversation_id= '63',
        messages= [
            {"id":"m1", "sender_id": "s1", "content": "  Bonjour  "},
            {"id":"m2", "sender_id": "s2", "content": "Salut"},
        ],
    ),
    }

    out = node_runner.node_validate_messages(state)

    assert out["messages_valid"] is True
    assert out["validated_response"] == {"messages": [{"id": "10_1"}]}
    assert out["error_step"] is None


@patch("data_generator.utils.conversation_graph.message_validate", 
       side_effect=ValueError("invalid sender"))
@patch("data_generator.utils.conversation_graph.build_message_ids", return_value=["10_1"])
def test_node_validate_messages_failure(mock_ids, mock_validate, node_runner, base_state):
    state = {
        **base_state,
        "ground_truth": GROUND_TRUTH,
        "validated_response": {
                "conversation_id":'63',
                "messages": [
                    {"id":"m1", "sender_id": "s1", "content": "  Bonjour  "},
                    {"id":"m2", "sender_id": "s2", "content": "Salut"},
            ]}, # invalid response 
    }

    out = node_runner.node_validate_messages(state)

    assert out["messages_valid"] is False
    assert out["status"] == "failed"
    assert out["error_step"] == "validate_messages"


# --- node_save_messages ---


@patch("data_generator.utils.conversation_graph.build_and_save_messages")
@patch("data_generator.utils.conversation_graph.get_object_or_404")
def test_node_save_messages_success(mock_get_404, mock_save, node_runner, base_state):
    conv = SimpleNamespace(id=10)
    mock_get_404.return_value = conv
    mock_save.return_value = ([SimpleNamespace(id=101), SimpleNamespace(id=102)], None)
    state = {
        **base_state,
        "ground_truth": {"message_count": 2},
        "validated_response": {"messages": []},
    }

    out = node_runner.node_save_messages(state)

    assert out["status"] == "success"
    assert out["saved_message_ids"] == ["101", "102"]
    assert out["error_step"] is None


@patch("data_generator.utils.conversation_graph.build_and_save_messages", 
       side_effect=RuntimeError("db error"))
@patch("data_generator.utils.conversation_graph.get_object_or_404")
def test_node_save_messages_error(mock_get_404, mock_save, node_runner, base_state):
    mock_get_404.return_value = SimpleNamespace(id=10)
    state = {**base_state, "validated_response": {}}

    out = node_runner.node_save_messages(state)

    assert out["status"] == "failed"
    assert out["error_step"] == "save_messages"


# --- Routing ---


def test_routing_helpers(node_runner):
    assert node_runner.route_after_ground_truth({"ground_truth_valid": True}) == "llm_generate_messages"
    assert node_runner.route_after_ground_truth({"ground_truth_valid": False}) == END

    assert node_runner.route_after_validation({"messages_valid": True}) == "save_messages"
    assert (
        node_runner.route_after_validation({"messages_valid": False, "llm_retry_count": 1, "max_llm_retries": 3})
        == "llm_generate_messages"
    )
    assert (
        node_runner.route_after_validation({"messages_valid": False, "llm_retry_count": 3, "max_llm_retries": 3})
        == END
    )