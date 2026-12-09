"""
Tests unitaires du graphe : `build_graph`, routage et `run_graph_batch`.

On ne teste ici que le CÂBLAGE : quels nœuds s'exécutent, dans quel ordre, selon ce que
chaque étape écrit dans l'état. Les nœuds qui font des I/O sont remplacés par des nœuds
« scriptés » ; seul `finalize` reste réel (il est pur et détermine la réponse finale).
"""
import logging
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent.schema.graph import StepTrace, WorkflowState
from agent.schema.resolution import TriageOutcome
from agent.schema.tools import WorkflowReply
from agent.tools.nodes import Nodes, _after_triage, _after_write_order, _stop_or

CID = "11111111-1111-4111-8111-111111111111"
ORDER_ID = "22222222-2222-4222-8222-222222222222"
WARNING_ID = "33333333-3333-4333-8333-333333333333"
GRAPH_INPUT = {
    "conversation_id": CID, "last_processed_message_id": None,
    "extractor_model": "m", "resolver_model": "m",
}

PIPELINE = ["load_conversation", "load_catalogue", "extract", "resolve", "triage"]


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def _reply(status: str) -> WorkflowReply:
    return WorkflowReply(status=status, conversation_id=CID)


def _triage(outcome, missing=()):
    return SimpleNamespace(
        outcome=outcome, missing_fields=list(missing), valid_order=None, partial_payload=None
    )


def _error_trace(step: str) -> list[StepTrace]:
    return [StepTrace(step=step, outcome="error", detail="internal")]


def happy_script(**overrides) -> dict:
    """Script du chemin nominal : triage complet, commande créée."""
    script = {
        "triage": {"triage": _triage(TriageOutcome.COMPLETE)},
        "write_order": {"order": SimpleNamespace(order_id=ORDER_ID)},
    }
    script.update(overrides)
    return script


class ScriptedNodes(Nodes):
    """Nodes dont chaque étape renvoie la mise à jour d'état prévue par le test.

    - `calls` enregistre l'ordre d'exécution (finalize compris).
    - Sans script pour une étape : elle réussit en n'écrivant que sa trace.
    - `finalize` est le vrai : la réponse finale vient donc de la vraie logique.
    """

    def __init__(self, script: dict | None = None):
        super().__init__()
        self.script = script or {}
        self.calls: list[str] = []

    def _play(self, step: str) -> dict:
        self.calls.append(step)
        update = dict(self.script.get(step, {}))
        update.setdefault("trace", [StepTrace(step=step, outcome="ok")])
        return update

    def load_conversation(self, state: WorkflowState) -> dict:
        return self._play("load_conversation")

    def load_catalogue(self, state: WorkflowState) -> dict:
        return self._play("load_catalogue")

    def extract(self, state: WorkflowState) -> dict:
        return self._play("extract")

    def resolve(self, state: WorkflowState) -> dict:
        return self._play("resolve")

    def triage(self, state: WorkflowState) -> dict:
        return self._play("triage")

    def write_order(self, state: WorkflowState) -> dict:
        return self._play("write_order")

    def write_warning(self, state: WorkflowState) -> dict:
        return self._play("write_warning")

    def finalize(self, state: WorkflowState) -> dict:
        self.calls.append("finalize")
        return super().finalize(state)


@pytest.fixture
def build(graph_module, monkeypatch):
    """build(nodes) -> graphe compilé qui utilise ces `nodes` à la place de `Nodes()`."""

    def _build(nodes: ScriptedNodes):
        monkeypatch.setattr(graph_module, "Nodes", lambda: nodes)
        return graph_module.build_graph()

    return _build


# ---------------------------------------------------------------------------
# Topologie
# ---------------------------------------------------------------------------
EXPECTED_EDGES = {
    ("__start__", "load_conversation"),
    ("load_conversation", "load_catalogue"),
    ("load_conversation", "finalize"),
    ("load_catalogue", "extract"),
    ("load_catalogue", "finalize"),
    ("extract", "resolve"),
    ("extract", "finalize"),
    ("resolve", "triage"),
    ("resolve", "finalize"),
    ("triage", "write_order"),
    ("triage", "write_warning"),
    ("triage", "finalize"),
    ("write_order", "write_warning"),
    ("write_order", "finalize"),
    ("write_warning", "finalize"),
    ("finalize", "__end__"),
}


def test_graph_topology(build):
    compiled = build(ScriptedNodes())
    drawable = compiled.get_graph()

    assert {e.source for e in drawable.edges} | {e.target for e in drawable.edges} >= set(
        PIPELINE + ["write_order", "write_warning", "finalize"]
    )
    assert {(e.source, e.target) for e in drawable.edges} == EXPECTED_EDGES


def test_output_exposes_only_reply_and_trace(build):
    out = build(ScriptedNodes(happy_script())).invoke(GRAPH_INPUT)
    assert set(out) == {"reply", "trace"}


# ---------------------------------------------------------------------------
# Chemins du graphe
# ---------------------------------------------------------------------------
def test_happy_path_creates_order(build):
    nodes = ScriptedNodes(happy_script())
    out = build(nodes).invoke(GRAPH_INPUT)

    assert nodes.calls == PIPELINE + ["write_order", "finalize"]
    assert out["reply"].status == "created"
    assert str(out["reply"].order_id) == ORDER_ID


@pytest.mark.parametrize(
    "stop_step, status",
    [
        pytest.param("load_conversation", "up_to_date", id="rien-de-neuf"),
        pytest.param("load_conversation", "error", id="conversation-en-erreur"),
        pytest.param("load_catalogue", "error", id="catalogue-en-erreur"),
        pytest.param("extract", "no_order", id="pas-d-intention-de-commande"),
        pytest.param("extract", "error", id="extraction-en-erreur"),
        pytest.param("resolve", "error", id="resolution-en-erreur"),
    ],
)
def test_early_reply_short_circuits_to_finalize(build, stop_step, status):
    nodes = ScriptedNodes({stop_step: {"reply": _reply(status)}})
    out = build(nodes).invoke(GRAPH_INPUT)

    stop_index = PIPELINE.index(stop_step)
    assert nodes.calls == PIPELINE[: stop_index + 1] + ["finalize"]
    assert out["reply"].status == status


@pytest.mark.parametrize(
    "outcome, script, expected_tail, status",
    [
        pytest.param(
            TriageOutcome.COMPLETE,
            {"write_order": {"order": SimpleNamespace(order_id=ORDER_ID)}},
            ["write_order", "finalize"],
            "created",
            id="complete",
        ),
        pytest.param(
            TriageOutcome.INCOMPLETE,
            {"write_warning": {"warning": SimpleNamespace(warning_id=WARNING_ID)}},
            ["write_warning", "finalize"],
            "needs_review",
            id="incomplete",
        ),
        pytest.param(TriageOutcome.NO_ORDER, {}, ["finalize"], "no_order", id="no_order"),
    ],
)
def test_triage_outcome_selects_branch(build, outcome, script, expected_tail, status):
    nodes = ScriptedNodes(
        {**script, "triage": {"triage": _triage(outcome, missing=["items[0].quantity"])}}
    )
    out = build(nodes).invoke(GRAPH_INPUT)

    assert nodes.calls == PIPELINE + expected_tail
    assert out["reply"].status == status


def test_incomplete_order_reports_missing_fields(build):
    nodes = ScriptedNodes(
        {
            "triage": {"triage": _triage(TriageOutcome.INCOMPLETE, ["identity.phone"])},
            "write_warning": {"warning": SimpleNamespace(warning_id=WARNING_ID)},
        }
    )
    out = build(nodes).invoke(GRAPH_INPUT)

    assert out["reply"].status == "needs_review"
    assert str(out["reply"].warning_id) == WARNING_ID
    assert out["reply"].missing_fields == ["identity.phone"]


def test_server_rejection_falls_back_to_warning(build):
    """write_order n'écrit ni `order` ni `reply` (rejet métier) → write_warning."""
    nodes = ScriptedNodes(
        happy_script(
            write_order={"trace": _error_trace("write_order")},
            write_warning={"warning": SimpleNamespace(warning_id=WARNING_ID)},
        )
    )
    out = build(nodes).invoke(GRAPH_INPUT)

    assert nodes.calls == PIPELINE + ["write_order", "write_warning", "finalize"]
    assert out["reply"].status == "needs_review"
    assert out["reply"].missing_fields == ["order"]  # repli de finalize


def test_fatal_write_order_error_skips_warning(build):
    nodes = ScriptedNodes(
        happy_script(write_order={"reply": _reply("error"), "trace": _error_trace("write_order")})
    )
    out = build(nodes).invoke(GRAPH_INPUT)

    assert nodes.calls == PIPELINE + ["write_order", "finalize"]
    assert out["reply"].status == "error"


def test_failed_warning_write_ends_in_error(build):
    nodes = ScriptedNodes(
        {
            "triage": {"triage": _triage(TriageOutcome.INCOMPLETE, ["identity.phone"])},
            "write_warning": {"reply": _reply("error"), "trace": _error_trace("write_warning")},
        }
    )
    out = build(nodes).invoke(GRAPH_INPUT)

    assert nodes.calls == PIPELINE + ["write_warning", "finalize"]
    assert out["reply"].status == "error"


def test_trace_accumulates_across_steps(build):
    """`trace` doit s'accumuler (reducer) : une entrée par étape exécutée, dans l'ordre."""
    out = build(ScriptedNodes(happy_script())).invoke(GRAPH_INPUT)

    assert [t.step for t in out["trace"]] == PIPELINE + ["write_order", "finalize"]


# ---------------------------------------------------------------------------
# Routage (fonctions pures qui portent les arêtes conditionnelles)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "state, expected",
    [
        pytest.param({}, "next", id="pas-de-reply"),
        pytest.param({"reply": None}, "next", id="reply-None"),
        pytest.param({"reply": _reply("error")}, "finalize", id="reply-posee"),
    ],
)
def test_stop_or(state, expected):
    assert _stop_or("next")(state) == expected


@pytest.mark.parametrize(
    "outcome, expected",
    [
        (TriageOutcome.COMPLETE, "write_order"),
        (TriageOutcome.INCOMPLETE, "write_warning"),
        (TriageOutcome.NO_ORDER, "finalize"),
    ],
)
def test_after_triage(outcome, expected):
    assert _after_triage({"triage": _triage(outcome)}) == expected


@pytest.mark.parametrize(
    "state, expected",
    [
        pytest.param({"order": SimpleNamespace(order_id=ORDER_ID)}, "finalize", id="commande-creee"),
        pytest.param({"reply": _reply("error")}, "finalize", id="erreur-fatale"),
        pytest.param({}, "write_warning", id="rejet-serveur"),
    ],
)
def test_after_write_order(state, expected):
    assert _after_write_order(state) == expected


# ===========================================================================
# run_graph_batch
# ===========================================================================
class FakeGraph:
    """Double minimal d'un graphe compilé : seule `invoke` est utilisée par le batch."""

    def __init__(self, fn=None, delay=None):
        self.fn = fn or (lambda state: {"echo": state["conversation_id"]})
        self.delay = delay or (lambda state: 0)
        self.calls: list[tuple[dict, dict]] = []
        self.max_active = 0
        self._active = 0
        self._lock = threading.Lock()

    def invoke(self, state, config=None):
        with self._lock:
            self.calls.append((state, config))
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(self.delay(state))
            return self.fn(state)
        finally:
            with self._lock:
                self._active -= 1


def _items(n: int) -> list[dict]:
    return [{"conversation_id": f"c{i}", "last_processed_message_id": f"m{i}"} for i in range(n)]


def _boom_on(bad_id: str):
    def fn(state):
        if state["conversation_id"] == bad_id:
            raise RuntimeError("boom")
        return {"echo": state["conversation_id"]}

    return fn


def test_batch_empty_input_returns_empty_list(graph_module):
    graph = FakeGraph()
    assert graph_module.run_graph_batch(graph, []) == []
    assert graph.calls == []


def test_batch_invokes_each_item_once_with_its_state(graph_module):
    items = _items(4)
    graph = FakeGraph()

    graph_module.run_graph_batch(graph, items, max_workers=2)

    assert sorted(s["conversation_id"] for s, _ in graph.calls) == ["c0", "c1", "c2", "c3"]
    assert all(state in items for state, _ in graph.calls)


def test_batch_preserves_input_order_even_if_completion_order_differs(graph_module):
    items = _items(5)
    # le premier élément est le plus lent : il termine en dernier
    graph = FakeGraph(delay=lambda s: 0.05 * (4 - int(s["conversation_id"][1:])))

    results = graph_module.run_graph_batch(graph, items, max_workers=5)

    assert [r["echo"] for r in results] == [f"c{i}" for i in range(5)]


def test_batch_thread_id_is_unique_per_conversation_and_message(graph_module):
    items = [
        {"conversation_id": "c1", "last_processed_message_id": "m1"},
        {"conversation_id": "c1", "last_processed_message_id": "m2"},
        {"conversation_id": "c2", "last_processed_message_id": None},
        {"conversation_id": "c3"},  # clé absente : ne doit pas planter
    ]
    graph = FakeGraph()

    graph_module.run_graph_batch(graph, items)

    thread_ids = {
        s["conversation_id"] + "|" + str(s.get("last_processed_message_id")): cfg["configurable"][
            "thread_id"
        ]
        for s, cfg in graph.calls
    }
    assert len(set(thread_ids.values())) == len(items)
    assert all(tid.startswith(key.split("|")[0] + "-") for key, tid in thread_ids.items())


def test_batch_accepts_uuid_values(graph_module):
    cid, mid = uuid4(), uuid4()
    graph = FakeGraph()

    graph_module.run_graph_batch(
        graph, [{"conversation_id": cid, "last_processed_message_id": mid}]
    )

    (_, config), = graph.calls
    assert str(cid) in config["configurable"]["thread_id"]
    assert str(mid) in config["configurable"]["thread_id"]


def test_batch_is_sequential_with_one_worker(graph_module):
    graph = FakeGraph(delay=lambda s: 0.02)
    graph_module.run_graph_batch(graph, _items(4), max_workers=1)
    assert graph.max_active == 1


def test_batch_runs_in_parallel_but_never_above_max_workers(graph_module):
    graph = FakeGraph(delay=lambda s: 0.05)
    graph_module.run_graph_batch(graph, _items(6), max_workers=3)
    assert 1 < graph.max_active <= 3


def test_batch_failure_without_fail_fast_keeps_other_results(graph_module, caplog):
    graph = FakeGraph(fn=_boom_on("c1"))

    with caplog.at_level(logging.ERROR):
        results = graph_module.run_graph_batch(graph, _items(3), max_workers=2)

    assert results[0] == {"echo": "c0"}
    assert results[1] is None  # l'élément en échec reste à None, à sa place
    assert results[2] == {"echo": "c2"}
    assert any("Échec de graph.invoke" in r.getMessage() for r in caplog.records)


def test_batch_fail_fast_raises(graph_module):
    graph = FakeGraph(fn=_boom_on("c0"))
    with pytest.raises(RuntimeError, match="boom"):
        graph_module.run_graph_batch(graph, _items(3), max_workers=1, fail_fast=True)


def test_batch_fail_fast_cancels_pending_items(graph_module):
    items = _items(6)
    graph = FakeGraph(fn=_boom_on("c0"), delay=lambda s: 0.05)

    with pytest.raises(RuntimeError):
        graph_module.run_graph_batch(graph, items, max_workers=1, fail_fast=True)

    assert len(graph.calls) < len(items)


def test_batch_moves_llm_clients_to_config(graph_module):
    client = object()
    item = {
        "conversation_id": "c0", "last_processed_message_id": "m0",
        "extractor_llm_client": client, "resolver_llm_client": client,
        "extractor_model": "e", "resolver_model": "r",
    }
    graph = FakeGraph()

    graph_module.run_graph_batch(graph, [item])

    (state, config), = graph.calls
    assert "extractor_llm_client" not in state and "resolver_llm_client" not in state
    assert state["extractor_model"] == "e"
    assert config["configurable"]["extractor_llm_client"] is client
    assert config["configurable"]["resolver_llm_client"] is client