from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from django.http import Http404

from agent.models import Conversation
from data_generator.utils.process_function import (_run_single_conversation_thread, 
                    orchestrate, build_conversation_ground_truth_model)
from data_generator.schema.process import ConversationGroundTruth

@pytest.fixture
def registry():
    return SimpleNamespace(
        record_ground_truth=MagicMock(),
        add_messages=MagicMock(),
        failed_conversation_ids=[],
    )


# --- Tests _run_single_conversation_thread ---


@patch("data_generator.utils.process_function.connection")
def test_run_single_conversation_thread_success_and_closes_connection(mock_conn, registry):
    compiled_graph = MagicMock()
    compiled_graph.invoke.return_value = {
        "ground_truth": ConversationGroundTruth(
           conversation_id="64",
           outcome="COMPLETE",
           scenario="order",
           order_ground_truth={"items":[{"product_id":"1", "sku":"fake", "title":"mascara",
                                "quantity":2, "unit_price":200.0}]},
           message_count= 1),
        "saved_message_ids": [10, 11],
    }
    base_state = {"conversation_id": 42}

    res = _run_single_conversation_thread(compiled_graph, base_state, registry)

    assert res["ground_truth"] ==  ConversationGroundTruth(
           conversation_id="64",
           outcome="COMPLETE",
           scenario="order",
           order_ground_truth={"items":[{"product_id":"1", "sku":"fake", "title":"mascara",
                                "quantity":2, "unit_price":200.0}]},
           message_count= 1)
    compiled_graph.invoke.assert_called_once_with(
        base_state,
        config={"configurable": {"thread_id": 42}},
    )
    registry.add_messages.assert_called_once_with([10, 11])
    mock_conn.close.assert_called_once()


@patch("data_generator.utils.process_function.connection")
def test_run_single_conversation_thread_closes_connection_on_error(mock_conn, registry):
    compiled_graph = MagicMock()
    compiled_graph.invoke.side_effect = RuntimeError("graph boom")

    with pytest.raises(RuntimeError, match="graph boom"):
        _run_single_conversation_thread(compiled_graph, {"conversation_id": 1}, registry)

    mock_conn.close.assert_called_once()


# --- Tests orchestrate ---


@patch("data_generator.utils.process_function.export_models_to_csv", return_value={"msg": "out.csv"})
@patch("data_generator.utils.process_function.cleanup_created_objects")
@patch("data_generator.utils.process_function._run_single_conversation_thread")
def test_orchestrate_success_exports_csv(mock_run_thread, mock_cleanup, mock_export, registry, tmp_path):
    mock_run_thread.return_value = {"status": "success"}
    jobs = [{"conversation_id": 1}, {"conversation_id": 2}]

    out = orchestrate(
        conversation_jobs=jobs,
        compiled_graph=MagicMock(),
        registry=registry,
        output_dir=tmp_path,
        max_workers=2,
    )

    assert out["status"] == "success"
    assert out["processed_count"] == 2
    assert out["failed_conversations"] == []
    assert out["csv_exports"] == {"msg": "out.csv"}
    mock_cleanup.assert_not_called()
    mock_export.assert_called_once_with(registry, output_dir=tmp_path, export_only_run_ids=True)


@patch("data_generator.utils.process_function.export_models_to_csv")
@patch("data_generator.utils.process_function.cleanup_created_objects", 
       return_value={"employee": 1, "message": 3})
@patch("data_generator.utils.process_function._run_single_conversation_thread")
def test_orchestrate_failure_triggers_with_errors(mock_run_thread, mock_cleanup, mock_export, registry, tmp_path):
    mock_run_thread.side_effect = [
        {"status": "success"},
        {"status": "error", "error_step": "extract", "error_message": "bad json"},
    ]
    jobs = [{"conversation_id": 10}, {"conversation_id": 20}]

    out = orchestrate(
        conversation_jobs=jobs,
        compiled_graph=MagicMock(),
        registry=registry,
        output_dir=tmp_path,
    )

    assert out["status"] == "completed_with_errors"
    assert out["processed_count"] == 1
    assert len(out["failed_conversations"]) == 1
    assert out["failed_conversations"][0]["conversation_id"] == 20
    assert registry.failed_conversation_ids == [20]
    assert out["csv_exports"] == {}
    mock_cleanup.assert_called_once()
    mock_export.assert_not_called()


@patch("data_generator.utils.process_function.cleanup_created_objects", return_value={"employee": 0})
@patch("data_generator.utils.process_function._run_single_conversation_thread", 
       side_effect=ValueError("thread crash"))
def test_orchestrate_unhandled_thread_exception(mock_run_thread, mock_cleanup, registry, tmp_path):
    out = orchestrate(
        conversation_jobs=[{"conversation_id": 99}],
        compiled_graph=MagicMock(),
        registry=registry,
        output_dir=tmp_path,
    )

    assert out["status"] == "completed_with_errors"
    assert out["failed_conversations"][0]["error_step"] == "thread_execution"
    assert "thread crash" in out["failed_conversations"][0]["error_message"]
    assert registry.failed_conversation_ids == [99]


# --- Tests build_conversation_ground_truth_model ---


@patch("data_generator.utils.process_function.ConversationGroundTruthModel")
@patch("data_generator.utils.process_function.get_object_or_404")
def test_build_conversation_ground_truth_model_maps_fields(mock_get_404, mock_model_cls):
    fake_conv = SimpleNamespace(id=5)
    mock_get_404.return_value = fake_conv

    order_gt = SimpleNamespace(
        customer_nom="Diop",
        customer_prenom="Amina",
        customer_phone="+221770000000",
        customer_email="amina@example.com",
        customer_address="Dakar",
        total_amount=15000,
        model_dump=MagicMock(return_value={"total_amount": 15000}),
    )
    gt = SimpleNamespace(
        conversation_id=5,
        outcome="confirmed",
        scenario="standard_order",
        message_count=[4, 2],
        order_ground_truth=order_gt,
    )

    build_conversation_ground_truth_model(gt)

    mock_get_404.assert_called_once_with(Conversation, pk=5)
    order_gt.model_dump.assert_called_once_with(mode="json")
    mock_model_cls.assert_called_once_with(
        conversation=fake_conv,
        outcome="confirmed",
        scenario="standard_order",
        message_count=[4, 2],
        customer_nom="Diop",
        customer_prenom="Amina",
        customer_phone="+221770000000",
        customer_email="amina@example.com",
        customer_address="Dakar",
        total_amount=15000,
        order_ground_truth={"total_amount": 15000},
    )


@patch("data_generator.utils.process_function.get_object_or_404", side_effect=Http404)
def test_build_conversation_ground_truth_model_missing_conversation(mock_get_404):
    gt = SimpleNamespace(
        conversation_id=999,
        order_ground_truth=SimpleNamespace(model_dump=lambda mode="json": {}),
    )

    with pytest.raises(Http404):
        build_conversation_ground_truth_model(gt)