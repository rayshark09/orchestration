from unittest.mock import MagicMock, patch
from types import SimpleNamespace
from langgraph.graph import END
import pytest

from data_generator.utils.all_process_graph import build_global_graph

@pytest.mark.django_db
@patch("data_generator.utils.all_process_graph.export_models_to_csv", return_value={"conversations": "out/conv.csv"})
@patch("data_generator.utils.all_process_graph.generate_and_save_conversations")
@patch("data_generator.utils.all_process_graph.generate_and_save_products", return_value=([], None))
@patch("data_generator.utils.all_process_graph.generate_and_save_sender_identities", return_value=([], None))
@patch("data_generator.utils.all_process_graph.generate_and_save_actors", return_value=(([], [], []), None))
@patch("data_generator.utils.all_process_graph.orchestrate", return_value={"status": "success", "failed_conversations": []})
@patch("data_generator.utils.all_process_graph.build_conversation_graph", return_value=MagicMock())
def test_build_global_graph_happy_path(
    mock_conv_graph,
    mock_orch,
    mock_actors,
    mock_ids,
    mock_products,
    mock_convs,
    mock_export,
    tmp_path,
):
    mock_convs.return_value = (
        [
            SimpleNamespace(
                id= 1,
                employee= SimpleNamespace(msg_identity= SimpleNamespace(id= "emp_1")),
                customer= SimpleNamespace(msg_identity= SimpleNamespace(id= "cust_1")),
                engagedVisitor= None,
            )
        ],
        None,
    )

    app = build_global_graph(
        schema_model=MagicMock(),
        model="gpt-4o-mini",
        llmclient=MagicMock(),
        add_data=False,
        add_product=False,
    )

    final_state = app.invoke(
        {
            "nb_visitors": 1,
            "nb_customers": 1,
            "nb_employees": 1,
            "nb_products": 1,
            "nb_conversations": 1,
            "max_workers": 1,
            "output_dir": str(tmp_path),
        }
    )

    assert final_state["actors_ok"] is True
    assert final_state["identities_ok"] is True
    assert final_state["catalog_ok"] is True
    assert final_state["conversations_ok"] is True
    assert final_state["csv_exports"] == {"conversations": "out/conv.csv"}
    assert "deleted_counts" not in final_state


@patch("data_generator.utils.all_process_graph.cleanup_created_objects", return_value={"actors": 1})
@patch("data_generator.utils.all_process_graph.generate_and_save_actors", side_effect=RuntimeError("boom"))
def test_build_global_graph_routes_to_cleanup_on_failure(mock_actors, mock_cleanup):
    app = build_global_graph(
        schema_model=MagicMock(),
        model="gpt-4o-mini",
        llmclient=MagicMock(),
        add_data=False,
        add_product=False,
    )

    final_state = app.invoke({})

    assert final_state["actors_ok"] is False
    assert final_state["error_step"] == "create_actors"
    assert final_state["deleted_counts"] == {"actors": 1}
    mock_cleanup.assert_called_once()