"""Configuration pytest partagée pour les tests du graphe."""
import importlib

import pytest

# ⚠ À ADAPTER : chemin d'import du module qui définit `build_graph` et `run_graph_batch`
# (le fichier avec `from agent.tools.nodes import Nodes, _stop_or, ...`).
GRAPH_MODULE = "agent.workflow.graph"


@pytest.fixture
def graph_module():
    return importlib.import_module(GRAPH_MODULE)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: LangGraph réel + vrais Nodes, seules les I/O (MCP, LLM, tri) sont simulées",
    )