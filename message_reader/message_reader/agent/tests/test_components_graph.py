"""
Tests d'intégration du graphe.

Ce qui est RÉEL : le moteur LangGraph, `build_graph`, la classe `Nodes` (tous les nœuds, y
compris leur gestion d'erreurs), les arêtes conditionnelles, les reducers d'état, `finalize`
et `run_graph_batch`.

Ce qui est SIMULÉ (aux frontières de `agent.tools.nodes`) :
- les appels MCP : get_conversation, list_products, create_order, create_order_warning ;
- les appels LLM (`Nodes._structured`) ;
- `run_triage` et `build_candidate` (testés ailleurs) ;
- `_validate` (passe-plat) : les réponses simulées sont de simples objets, pas des modèles
  pydantic. Si vous préférez de vraies instances, remplacez les `make_*` ci-dessous.
"""
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent.schema.resolution import TriageOutcome
from agent.schema.tools import ErrorCode
from agent.tools import nodes as nodes_module
from agent.tools.nodes import Nodes

pytestmark = pytest.mark.integration

CID = "11111111-1111-4111-8111-111111111111"
LAST = "44444444-4444-4444-8444-444444444444"
ORDER_ID = "22222222-2222-4222-8222-222222222222"
WARNING_ID = "33333333-3333-4333-8333-333333333333"
SECRET = "SECRET-CLIENT-XYZ"  # contenu de conversation : ne doit jamais fuiter dans la sortie
LLM_MODELS = {"extractor_model": "fake-extractor", "resolver_model": "fake-resolver"}
LLM_CLIENTS = {"extractor_llm_client": object(), "resolver_llm_client": object()}


# ---------------------------------------------------------------------------
# Fabriques de données simulées
# ---------------------------------------------------------------------------
def env_ok(data=None):
    return SimpleNamespace(status="ok", data=data, error=None)


def env_noop():
    return SimpleNamespace(status="noop", data=None, error=None)


def env_error(code=ErrorCode.INTERNAL, message="boom", retryable=False):
    err = SimpleNamespace(code=code, message=message, retryable=retryable)
    return SimpleNamespace(status="error", data=None, error=err)


def make_conversation(cid):
    return SimpleNamespace(
        conversation_id=cid,
        messages=[
            SimpleNamespace(role="customer", content=f"Je voudrais deux sacs rouges ({SECRET})"),
            SimpleNamespace(role="employee", content="Très bien, c'est noté."),
        ],
        counterpart=SimpleNamespace(type="customer", id="cust-1"),
    )


def make_product(sku, title, is_active=True):
    return SimpleNamespace(
        sku=sku, title=title, description=title, price=10, category="sacs", is_active=is_active
    )


def make_extraction(has_order_intent=True):
    if not has_order_intent:
        return SimpleNamespace(has_order_intent=False, order=None)
    item = SimpleNamespace(product_mention="sac rouge", product_description="sac rouge", quantity=2)
    return SimpleNamespace(
        has_order_intent=True,
        order=SimpleNamespace(
            items=[item], identity=None, discount=None, status=None,
            cancel_reason=None, ambiguities=[],
        ),
    )


class FakeResolution:
    def __init__(self, item_index, product_sku, match_status="matched", candidates=()):
        self.item_index = item_index
        self.product_sku = product_sku
        self.match_status = match_status
        self.candidates = list(candidates)

    def model_copy(self, update):
        clone = FakeResolution(self.item_index, self.product_sku, self.match_status, self.candidates)
        for key, value in update.items():
            setattr(clone, key, value)
        return clone


class FakeCandidate:
    def model_dump(self, mode="json"):
        return {"conversation_id": CID, "items": []}


def make_triage(outcome, missing=(), partial=None):
    return SimpleNamespace(
        outcome=outcome,
        valid_order=SimpleNamespace(tag="valid-order") if outcome is TriageOutcome.COMPLETE else None,
        missing_fields=list(missing),
        partial_payload=partial,
    )


# ---------------------------------------------------------------------------
# Double de toutes les frontières
# ---------------------------------------------------------------------------
class Backend:
    """Configurable par test ; enregistre les appels (noms + arguments)."""

    def __init__(self):
        self.calls: list[str] = []
        self.args: dict[str, tuple] = {}
        # conversation_env = None → conversation fabriquée à partir du cid demandé
        self.conversation_env = None
        self.catalogue_env = env_ok(
            {"products": [make_product("SKU-1", "Sac rouge"), make_product("SKU-X", "Ancien", False)]}
        )
        self.extraction = make_extraction()
        self.resolution = SimpleNamespace(resolutions=[FakeResolution(0, "SKU-1")])
        self.llm_errors: dict[str, str] = {}  # {"ExtractionResult": "TimeoutError"}
        self.triage = make_triage(TriageOutcome.COMPLETE)
        self.order_env = env_ok(SimpleNamespace(order_id=ORDER_ID))
        self.warning_env = env_ok(SimpleNamespace(warning_id=WARNING_ID))

    def _record(self, name, *args):
        self.calls.append(name)
        self.args[name] = args

    # --- MCP
    def get_conversation(self, cid, last_message_id):
        self._record("get_conversation", cid, last_message_id)
        if self.conversation_env is not None:
            return self.conversation_env
        return env_ok(make_conversation(cid))

    def list_products(self):
        self._record("list_products")
        return self.catalogue_env

    def create_order(self, valid_order, last_message_id, model):
        self._record("create_order", valid_order, last_message_id, model)
        return self.order_env

    def create_order_warning(self, conversation_id, payload, missing, last_message_id, model):
        self._record("create_order_warning", conversation_id, payload, missing, last_message_id, model)
        return self.warning_env

    # --- LLM
    def structured(self, client, model, schema, system, human):
        name = schema.__name__
        self._record(f"llm:{name}", model)
        expected = {"ExtractionResult": "fake-extractor", "ResolutionResult": "fake-resolver"}[name]
        assert client is not None and model == expected
        if name in self.llm_errors:
            return None, self.llm_errors[name]
        return {"ExtractionResult": self.extraction, "ResolutionResult": self.resolution}[name], None

    # --- logique locale
    def run_triage(self, state):
        self._record("run_triage")
        return self.triage

    def build_candidate(self, state):
        self._record("build_candidate")
        return FakeCandidate()

@pytest.fixture
def backend(monkeypatch):
    b = Backend()
    monkeypatch.setattr(nodes_module, "get_conversation", b.get_conversation)
    monkeypatch.setattr(nodes_module, "list_products", b.list_products)
    monkeypatch.setattr(nodes_module, "create_order", b.create_order)
    monkeypatch.setattr(nodes_module, "create_order_warning", b.create_order_warning)
    monkeypatch.setattr(nodes_module, "run_triage", b.run_triage)
    monkeypatch.setattr(nodes_module, "build_candidate", b.build_candidate)
    monkeypatch.setattr(nodes_module, "_validate", lambda model, data: data)
    monkeypatch.setattr(Nodes, "_structured", staticmethod(b.structured))
    return b


@pytest.fixture
def run(graph_module, backend):
    """run(cid=..., last=...) → sortie du graphe réel."""

    def _run(*, cid=CID, last=LAST):
        graph = graph_module.build_graph()
        return graph.invoke(
             {"conversation_id": cid, "last_processed_message_id": last, **LLM_MODELS},
             config={"configurable": LLM_CLIENTS},
        )

    return _run


def steps(out):
    return [t.step for t in out["trace"]]


def outcome_of(out, step):
    return next(t.outcome for t in out["trace"] if t.step == step)


FULL_RUN_STEPS = [
    "load_conversation", "load_catalogue", "extract", "resolve", "triage", "write_order", "finalize",
]


# ---------------------------------------------------------------------------
# Chemin nominal
# ---------------------------------------------------------------------------
def test_complete_order_is_created(run, backend):
    out = run()

    assert out["reply"].status == "created"
    assert str(out["reply"].order_id) == ORDER_ID
    assert str(out["reply"].conversation_id) == CID
    assert steps(out) == FULL_RUN_STEPS
    assert {t.outcome for t in out["trace"]} == {"ok"}
    assert backend.calls == [
        "get_conversation", "list_products",
        "llm:ExtractionResult", "llm:ResolutionResult",
        "build_candidate", "run_triage", "create_order",
    ]
    assert "create_order_warning" not in backend.calls


def test_state_flows_between_steps(run, backend):
    run()

    assert backend.args["get_conversation"] == (CID, LAST)
    # la commande validée par le tri est exactement ce qui part à create_order
    valid_order, last_message_id, _model = backend.args["create_order"]
    assert valid_order is backend.triage.valid_order
    assert last_message_id == LAST


def test_trace_and_reply_never_contain_conversation_text(run):
    out = run()
    assert SECRET not in repr(out)


# ---------------------------------------------------------------------------
# Arrêts précoces
# ---------------------------------------------------------------------------
def test_nothing_new_returns_up_to_date(run, backend):
    backend.conversation_env = env_noop()

    out = run()

    assert out["reply"].status == "up_to_date"
    assert steps(out) == ["load_conversation", "finalize"]
    assert outcome_of(out, "load_conversation") == "noop"
    assert backend.calls == ["get_conversation"]


def test_conversation_error_ends_in_error(run, backend):
    backend.conversation_env = env_error()

    out = run()

    assert out["reply"].status == "error"
    assert steps(out) == ["load_conversation", "finalize"]
    assert outcome_of(out, "load_conversation") == "error"
    assert backend.calls == ["get_conversation"]


def test_catalogue_error_ends_in_error(run, backend):
    backend.catalogue_env = env_error()

    out = run()

    assert out["reply"].status == "error"
    assert steps(out) == ["load_conversation", "load_catalogue", "finalize"]
    assert not any(c.startswith("llm:") for c in backend.calls)


def test_empty_catalogue_ends_in_error(run, backend):
    backend.catalogue_env = env_ok({"products": []})

    out = run()

    assert out["reply"].status == "error"
    assert outcome_of(out, "load_catalogue") == "error"
    assert not any(c.startswith("llm:") for c in backend.calls)


def test_no_order_intent_stops_after_extraction(run, backend):
    backend.extraction = make_extraction(has_order_intent=False)

    out = run()

    assert out["reply"].status == "no_order"
    assert steps(out) == ["load_conversation", "load_catalogue", "extract", "finalize"]
    assert "llm:ResolutionResult" not in backend.calls
    assert "run_triage" not in backend.calls
    assert not {"create_order", "create_order_warning"} & set(backend.calls)



def test_resolver_llm_failure_ends_in_error(run, backend):
    backend.llm_errors["ResolutionResult"] = "RateLimitError"

    out = run()

    assert out["reply"].status == "error"
    assert outcome_of(out, "resolve") == "error"
    assert "run_triage" not in backend.calls



def test_triage_no_order_writes_nothing(run, backend):
    backend.triage = make_triage(TriageOutcome.NO_ORDER)

    out = run()

    assert out["reply"].status == "no_order"
    assert steps(out)[-2:] == ["triage", "finalize"]
    assert not {"create_order", "create_order_warning"} & set(backend.calls)


# ---------------------------------------------------------------------------
# Commande incomplète → warning
# ---------------------------------------------------------------------------
def test_incomplete_order_creates_warning(run, backend):
    partial = {"items": [{"product_mention": "sac rouge"}]}
    backend.triage = make_triage(TriageOutcome.INCOMPLETE, ["items[0].quantity"], partial)

    out = run()

    assert out["reply"].status == "needs_review"
    assert str(out["reply"].warning_id) == WARNING_ID
    assert out["reply"].missing_fields == ["items[0].quantity"]
    assert steps(out)[-3:] == ["triage", "write_warning", "finalize"]
    assert "create_order" not in backend.calls

    conversation_id, payload, missing, last_message_id, _model = backend.args["create_order_warning"]
    assert conversation_id == CID
    assert payload == partial
    assert missing == ["items[0].quantity"]
    assert last_message_id == LAST


def test_warning_write_failure_ends_in_error(run, backend):
    backend.triage = make_triage(TriageOutcome.INCOMPLETE, ["identity.phone"], {})
    backend.warning_env = env_error()

    out = run()

    assert out["reply"].status == "error"
    assert outcome_of(out, "write_warning") == "error"


# ---------------------------------------------------------------------------
# Rejet serveur de la commande
# ---------------------------------------------------------------------------
def test_server_rejection_falls_back_to_warning(run, backend):
    backend.order_env = env_error(ErrorCode.VALIDATION_FAILED, "rejeté")

    out = run()

    assert out["reply"].status == "needs_review"
    assert str(out["reply"].warning_id) == WARNING_ID
    assert out["reply"].missing_fields == ["order"]
    assert steps(out)[-3:] == ["write_order", "write_warning", "finalize"]
    assert outcome_of(out, "write_order") == "error"
    assert outcome_of(out, "write_warning") == "ok"

    _cid, payload, missing, _last, _model = backend.args["create_order_warning"]
    assert payload["issues"] == [{"field": "order", "reason": "server_rejected"}]
    assert missing == ["order"]


def test_non_validation_order_error_does_not_fall_back(run, backend):
    backend.order_env = env_error(ErrorCode.INTERNAL)

    out = run()

    assert out["reply"].status == "error"
    assert steps(out)[-2:] == ["write_order", "finalize"]
    assert "create_order_warning" not in backend.calls


def test_rejection_then_warning_failure_ends_in_error(run, backend):
    backend.order_env = env_error(ErrorCode.VALIDATION_FAILED)
    backend.warning_env = env_error()

    out = run()

    assert out["reply"].status == "error"
    assert steps(out)[-3:] == ["write_order", "write_warning", "finalize"]


# ---------------------------------------------------------------------------
# Isolation des runs et batch
# ---------------------------------------------------------------------------
def test_successive_runs_do_not_share_state(run, backend):
    first = run(cid=str(uuid4()), last="m-1")
    backend.conversation_env = env_noop()
    second = run(cid=str(uuid4()), last="m-2")

    assert first["reply"].status == "created"
    assert second["reply"].status == "up_to_date"
    assert steps(second) == ["load_conversation", "finalize"]  # pas de trace du run précédent


def test_run_graph_batch_with_real_graph(graph_module, backend):
    graph = graph_module.build_graph()
    cids = [str(uuid4()) for _ in range(4)]
    inputs = [
        {"conversation_id": cid, "last_processed_message_id": f"m-{i}", **LLM_MODELS, **LLM_CLIENTS}
        for i, cid in enumerate(cids)
    ]

    results = graph_module.run_graph_batch(graph, inputs, max_workers=4)

    assert [str(r["reply"].conversation_id) for r in results] == cids
    assert {r["reply"].status for r in results} == {"created"}
    assert all(steps(r) == FULL_RUN_STEPS for r in results)


def test_missing_llm_client_ends_in_error(graph_module, backend):
    graph = graph_module.build_graph()
    out = graph.invoke(
        {"conversation_id": CID, "last_processed_message_id": LAST, **LLM_MODELS}
    )
    assert out["reply"].status == "error"
    assert outcome_of(out, "extract") == "error"
    assert not any(c.startswith("llm:") for c in backend.calls)