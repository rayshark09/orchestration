from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from data_generator.utils.conversation_graph import build_conversation_graph
from data_generator.schema.process import RunRegistry, LLMConversationMessagesResponse


@patch("data_generator.utils.conversation_graph.build_and_save_messages")
@patch("data_generator.utils.conversation_graph.message_validate")
@patch("data_generator.utils.conversation_graph.build_messages_generation_prompt", return_value="prompt")
@patch("data_generator.utils.conversation_graph.build_message_ids", return_value=["10_1"])
@patch("data_generator.utils.conversation_graph.generate_conversation_ground_truth", 
       return_value=SimpleNamespace(
           conversation_id="64",
           outcome="COMPLETE",
           scenario="order",
           order_ground_truth={"items":[{"product_id":"1", "sku":"fake", "title":"mascara",
                                "quantity":2, "unit_price":200.0}]},
           message_count= 1))
@patch("data_generator.utils.conversation_graph.get_object_or_404")
def test_build_conversation_graph_happy_path(
    mock_get_404,
    mock_gen_gt,
    mock_ids,
    mock_prompt,
    mock_validate,
    mock_save,
):
    llm_client = MagicMock()
    parsed = MagicMock()
    parsed.model_dump.return_value = LLMConversationMessagesResponse(
        conversation_id='64',
        messages= [{"id":"m1", "sender_id": "s1", "content": "  Bonjour  "},])
    llm_client.responses.parse.return_value = SimpleNamespace(output_parsed=parsed)

    mock_get_404.return_value = SimpleNamespace(id=10)
    mock_validate.return_value = LLMConversationMessagesResponse(
        conversation_id='64',
        messages= [{"id":"m1", "sender_id": "s1", "content": "  Bonjour  "},])
    mock_save.return_value = ([SimpleNamespace(id="msg_1")], None)

    app = build_conversation_graph(
        llmclient=llm_client,
        registry=RunRegistry(),
        model="gpt-4o-mini",
        schema_model=MagicMock(),
    )

    final_state = app.invoke(
        {
            "conversation_id": "10",
            "employee_sender_id": "emp_1",
            "counterpart_sender_id": "cust_1",
            "counterpart_role": "customer",
            "max_llm_retries": 2,
        }
    )

    assert final_state["status"] == "success"
    assert final_state["ground_truth_valid"] is True
    assert final_state["messages_valid"] is True
    assert final_state["saved_message_ids"] == ["msg_1"]
    mock_save.assert_called_once()


@patch("data_generator.utils.conversation_graph.generate_conversation_ground_truth", return_value={"message_count": 0})
@patch("data_generator.utils.conversation_graph.get_object_or_404")
def test_build_conversation_graph_stops_on_invalid_ground_truth(mock_get_404, mock_gen_gt):
    llm_client = MagicMock()
    mock_get_404.return_value = SimpleNamespace(id=10)

    app = build_conversation_graph(
        llmclient=llm_client,
        registry=RunRegistry(),
        model="gpt-4o-mini",
        schema_model=MagicMock(),
    )

    final_state = app.invoke({"conversation_id": 10})

    assert final_state["ground_truth_valid"] is False
    assert final_state["status"] == "failed"
    assert final_state["error_step"] == "generate_ground_truth"
    llm_client.responses.parse.assert_not_called()