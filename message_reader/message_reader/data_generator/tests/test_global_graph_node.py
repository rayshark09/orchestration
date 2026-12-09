from unittest.mock import MagicMock, patch
from types import SimpleNamespace
import pytest
from langgraph.graph import END

from data_generator.utils.all_process_graph import GlobalGraphNode


@pytest.fixture
def make_node():
    def _factory(add_data: bool = False, add_product: bool = False):
        registry = MagicMock()
        return GlobalGraphNode(
            schema_model=MagicMock(),
            model="gpt-4o-mini",
            llmclient=MagicMock(),
            add_data=add_data,
            add_product=add_product,
            registry=registry,
        )
    return _factory


# --- node_create_actors ---


@patch("data_generator.utils.all_process_graph.generate_and_save_actors",
        return_value=((["v1"], ["e1"], ["c1"]), None))
def test_node_create_actors_success(mock_gen, make_node):
    node = make_node(add_data=True)
    out = node.node_create_actors({"nb_visitors": 1, "nb_employees": 1, "nb_customers": 1})

    assert out == {"actors_ok": True, "error_step": None, "error_message": None}
    assert node.shared_context["employees"] == ["e1"]


@patch("data_generator.utils.all_process_graph.generate_and_save_actors",
        side_effect=RuntimeError("db fail"))
def test_node_create_actors_error(mock_gen, make_node):
    node = make_node()
    out = node.node_create_actors({})

    assert out["actors_ok"] is False
    assert out["error_step"] == "create_actors"


# --- node_create_identities ---


@patch("data_generator.utils.all_process_graph.generate_and_save_sender_identities",
        return_value=(["id1"], None))
def test_node_create_identities_success(mock_gen, make_node):
    node = make_node(add_data=True)
    out = node.node_create_identities({})

    assert out == {"identities_ok": True, "error_step": None, "error_message": None}
    assert node.shared_context["identities"] == ["id1"]


@patch("data_generator.utils.all_process_graph.generate_and_save_sender_identities",
        side_effect=RuntimeError("id fail"))
def test_node_create_identities_error(mock_gen, make_node):
    node = make_node()
    out = node.node_create_identities({})

    assert out["identities_ok"] is False
    assert out["error_step"] == "create_identities"


# --- node_create_catalog ---


@patch("data_generator.utils.all_process_graph.generate_and_save_products", 
       return_value=(["p1"], None))
def test_node_create_catalog_success(mock_gen, make_node):
    node = make_node(add_product=True)
    out = node.node_create_catalog({"nb_products": 1})

    assert out == {"catalog_ok": True, "error_step": None, "error_message": None}
    assert node.shared_context["products"] == ["p1"]


@patch("data_generator.utils.all_process_graph.generate_and_save_products", 
       side_effect=RuntimeError("prod fail"))
def test_node_create_catalog_error(mock_gen, make_node):
    node = make_node()
    out = node.node_create_catalog({})

    assert out["catalog_ok"] is False
    assert out["error_step"] == "create_catalog"


# --- node_create_conversations ---


@patch("data_generator.utils.all_process_graph.generate_and_save_conversations")
def test_node_create_conversations_success(mock_gen, make_node):
    node = make_node()
    mock_gen.return_value = (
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

    out = node.node_create_conversations({"nb_conversations": 1, "seed": 10})
    print(out)
    assert out == {"conversations_ok": True, "error_step": None, "error_message": None}
    jobs = node.shared_context["conversation_jobs"]
    assert len(jobs) == 1
    assert jobs[0]["conversation_id"] == "1"
    assert jobs[0]["counterpart_role"] == "customer"
    assert jobs[0]["seed"] == 11


@patch("data_generator.utils.all_process_graph.generate_and_save_conversations",
        side_effect=RuntimeError("conv fail"))
def test_node_create_conversations_error(mock_gen, make_node):
    node = make_node()
    out = node.node_create_conversations({})

    assert out["conversations_ok"] is False
    assert out["error_step"] == "create_catalog_and_conversations"


# --- node_generate_messages_concurrent ---


@patch("data_generator.utils.all_process_graph.orchestrate", return_value={"status": "rolled_back"})
@patch("data_generator.utils.all_process_graph.build_conversation_graph", return_value=MagicMock())
def test_node_generate_messages_concurrent_rolled_back(mock_graph, mock_orch, make_node):
    node = make_node()
    out = node.node_generate_messages_concurrent({})

    assert out["messages_ok"] is False
    assert out["error_step"] == "generate_messages_concurrent"


@patch(
    "data_generator.utils.all_process_graph.orchestrate",
    return_value={
        "status": "completed_with_errors",
        "failed_conversations": [{"conversation_id": "1", "error_message": "boom"}],
    },
)
@patch("data_generator.utils.all_process_graph.build_conversation_graph", return_value=MagicMock())
def test_node_generate_messages_concurrent_partial_errors(mock_graph, mock_orch, make_node):
    node = make_node()
    out = node.node_generate_messages_concurrent({})

    assert out["messages_ok"] is True
    assert "1 conversation(s) en échec" in out["error_message"]


# --- node_cleanup_db & node_export_csv ---


@patch("data_generator.utils.all_process_graph.cleanup_created_objects", 
       return_value={"messages": 2})
def test_node_cleanup_db(mock_cleanup, make_node):
    node = make_node()
    assert node.node_cleanup_db({}) == {"deleted_counts": {"messages": 2}}


@patch("data_generator.utils.all_process_graph.export_models_to_csv", 
       return_value={"conv": "conv.csv"})
def test_node_export_csv(mock_export, make_node, tmp_path):
    node = make_node()
    out = node.node_export_csv({"output_dir": tmp_path})
    assert out == {"csv_exports": {"conv": "conv.csv"}}


# --- Routing ---


def test_global_routing(make_node):
    node = make_node()

    assert node.route_after_actors({"actors_ok": True}) == "create_identities"
    assert node.route_after_actors({"actors_ok": False}) == "cleanup_db"

    assert node.route_after_identities({"identities_ok": True}) == "create_catalog"
    assert node.route_after_identities({"identities_ok": False}) == "cleanup_db"

    assert node.route_after_catalog({"catalog_ok": True}) == "create_conversations"
    assert node.route_after_catalog({"catalog_ok": False}) == "cleanup_db"

    assert node.route_after_conversation({"conversations_ok": True}) == "generate_messages_concurrent"
    assert node.route_after_conversation({"conversations_ok": False}) == "cleanup_db"

    assert node.route_after_messages({"messages_ok": True}) == "export_csv"
    assert node.route_after_messages({"messages_ok": False}) == END